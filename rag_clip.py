import os
import sys
import pickle
import json
import re
import hashlib
import chromadb
from typing import List, Tuple, Dict, Any
from openai import OpenAI
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from functools import lru_cache
import torch
import torch.nn.functional as F
import clip

# Add parent directory to path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))
from userlib.log.log_config import setup_logging
from config import BaseConfig, TextEmbedding, MLLMConfig, DenseRetrievalConfig, BM25RetrievalConfig, ClipRetrievalConfig
# Initialize logging
logger = setup_logging(os.path.splitext(os.path.basename(__file__))[0])

class HamRAGHybridTextClipImg:
    def __init__(self, mode: int, top_k: int, top_n: int,
                dense_weight: float, bm25_weight: float, system_prompt: str):
        self.mode = mode
        self.top_k = top_k
        self.top_n = top_n
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight 
        self.system_prompt = system_prompt
        
        self.baseconfig = BaseConfig()
        self.textembedding3largeconfig = TextEmbedding()
        self.mllmconfig = MLLMConfig()

        # Load CLIP model for image processing
        self._load_clip_model()

        self.client_embedding = OpenAI(
            base_url = self.baseconfig.EMBEDDING_URL,
            api_key = self.baseconfig.EMBEDDING_API
        )

        self.client_generation = OpenAI(
            base_url=self.baseconfig.MLLM_URL,
            api_key=self.baseconfig.MLLM_API
        )

    @lru_cache(maxsize=16)
    def _load_clip_model(self):
        try:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            logger.info(f"Using device: {self.device}")
            
            # Load CLIP model
            logger.info("Loading CLIP model: ViT-L/14")
            self.clip_model, self.clip_preprocess = clip.load("ViT-L/14", device=self.device)
            logger.info("CLIP model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load CLIP model: {e}")
            raise

    def _load_vectorstore(self, vectorstore_path: str, collection_name: str):

        client = chromadb.PersistentClient(path=vectorstore_path)
        collection = client.get_collection(name=collection_name)
        
        return collection

    def _load_bm25_index(self, index_path: str, metadata_path: str, documents_path: str):
        # Load BM25 index
        with open(index_path, 'rb') as f:
            bm25_index = pickle.load(f)
        
        # Load metadata
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
            
        # Load documents
        with open(documents_path, 'rb') as f:
            documents = pickle.load(f)
        
        return bm25_index, metadata, documents

    def _load_retrieval_components(self):
        try:
            # Get configurations for text 
            bm25_config = BM25RetrievalConfig(self.mode)
            dense_config = DenseRetrievalConfig(self.mode)
            clip_config = ClipRetrievalConfig()

            # Load text BM25 indices
            self.text_bm25_index, self.text_bm25_metadata, self.text_bm25_documents = self._load_bm25_index(
                bm25_config.text_index_path, 
                bm25_config.text_metadata_path,
                bm25_config.text_documents_path
            )
            
            # Load text dense vectorstore
            self.text_collection = self._load_vectorstore(
                dense_config.text_vectorstore_path, 
                dense_config.text_collection_name
            )
            
            # Load CLIP image vectorstore

            self.img_collection = self._load_vectorstore(
                clip_config.img_vectorstore_path, 
                clip_config.img_collection_name
            )
            
            logger.info("All retrieval components loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load retrieval components: {e}")
            raise
    
    def _normalize_scores(self, scores: List[float]) -> List[float]:
        """Normalize scores to 0-1 range"""
        if not scores:
            return []
        
        min_score = min(scores)
        max_score = max(scores)
        
        if max_score > min_score:
            normalized_scores = [(score - min_score) / (max_score - min_score) for score in scores]
        else:
            normalized_scores = [1.0] * len(scores)
        
        return normalized_scores

    @lru_cache(maxsize=16)
    def _get_clip_features(self, query: str):
        """Get CLIP features with caching"""
        try:
            # Create a hash of the query for caching
            query_hash = hashlib.md5(query.encode()).hexdigest()
            
            # Tokenize and encode text query using CLIP
            text_tokens = clip.tokenize([query]).to(self.device)
            with torch.no_grad():
                text_features = self.clip_model.encode_text(text_tokens)
                text_features = F.normalize(text_features, p=2, dim=1)
            
            # Convert to numpy array
            text_features_cpu = text_features.detach().cpu()
            feature_array = text_features_cpu.numpy().flatten()
            return feature_array
            
        except Exception as e:
            logger.error(f"CLIP text encoding failed: {e}")
            return None
    
    def _clip_retrieval(self, query: str,top_k: int) -> List[Tuple[float, Dict[str, Any], str]]:
        feature_array = self._get_clip_features(query)
        if feature_array is None:
            return []

        try:
            
            # Search in CLIP image vector store
            results = self.img_collection.query(
                query_embeddings=[feature_array.tolist()],
                n_results=top_k
            )
            
            formatted_results = []
            if results['distances'] and results['metadatas'] and results['documents']:
                # Convert distances to similarities and normalize
                similarities = [1 - distance for distance in results['distances'][0]]
                normalized_similarities = self._normalize_scores(similarities)
                
                for i in range(len(results['distances'][0])):
                    metadata = results['metadatas'][0][i]
                    document = results['documents'][0][i]
                    formatted_results.append((normalized_similarities[i], metadata, document))
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"CLIP image search failed: {e}")
            return []

    @lru_cache(maxsize=16)
    def _get_text_embedding_cached(self, question: str):
        try:
            response = self.client_embedding.embeddings.create(
                model=self.textembedding3largeconfig.EMBEDDING_MODEL,
                input=question
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Failed to get embedding: {e}")
            return None
    
    def _dense_retrieval(self, question: str, collection, top_num: int) -> List[Tuple[float, Dict[str, Any], str]]:
        
        question_vector = self._get_text_embedding_cached(question)
        if not question_vector:
            logger.error("Empty question vector")
            return []
        
        if collection is None:
            logger.error("Collection is None")
            return []
        
        results = collection.query(
            query_embeddings=[question_vector],
            n_results=top_num
        )

        # Format results
        formatted_results = []
        if results['distances'] and results['metadatas'] and results['documents']:
            # Convert distances to similarities and normalize
            similarities = [1 - distance for distance in results['distances'][0]]
            logger.info(f"Raw similarities: {similarities[:3]}")
            normalized_similarities = self._normalize_scores(similarities)
            logger.info(f"Normalized similarities: {normalized_similarities[:3]}")
            
            for i in range(len(results['distances'][0])):
                metadata = results['metadatas'][0][i]
                document = results['documents'][0][i]
                formatted_results.append((normalized_similarities[i], metadata, document))
        else:
            logger.error(f"Empty results from collection query: distances={bool(results.get('distances'))}, metadatas={bool(results.get('metadatas'))}, documents={bool(results.get('documents'))}")
        
        return formatted_results

    def _bm25_retrieval(self, question: str, bm25_index, metadata: List[Any], 
                            documents: List[str], top_num: int) -> List[Tuple[float, Any, str]]:
            
            #Tokenize question for BM25 search 
            question = question.lower()
            question = re.sub(r'[^\w\s]', ' ', question)
            tokens = word_tokenize(question)
            stop_words = set(stopwords.words('english'))
            tokens = [token.strip() for token in tokens if len(token.strip()) > 1 and token.lower() not in stop_words]
        
            scores = bm25_index.get_scores(tokens)

            min_score = min(scores)
            max_score = max(scores)

            if max_score > min_score:
                normalized_scores = [(score - min_score) / (max_score - min_score) for score in scores]
            else:
                normalized_scores = [1.0] * len(scores)

            results = [(normalized_scores[i], metadata[i], documents[i]) for i in range(len(normalized_scores))]
            
            results.sort(key=lambda x: x[0], reverse=True)
            return results[:top_num]

    def hybrid_retrieval(self, question: str):
        self._load_retrieval_components()

        bm25_text_results = self._bm25_retrieval(question, self.text_bm25_index, self.text_bm25_metadata, self.text_bm25_documents, self.top_k)
        clip_img_results = self._clip_retrieval(question, self.top_n)
        dense_text_results = self._dense_retrieval(question, self.text_collection, self.top_k)
        
        # text
        combined_text_scores = {}
        fused_text_results = []
        
        # Process BM25 results
        for score, metadata, document in bm25_text_results:
            if not metadata or "source_file" not in metadata or "chunk_index" not in metadata:
                continue
                
            doc_key = f"{metadata['source_file']}_{metadata['chunk_index']}"
                
            combined_text_scores[doc_key] = {
                'bm25_score': score,
                'dense_score': 0.0,  
                'metadata': metadata,
                'document': document
            }

        # Process Dense results
        for score, metadata, document in dense_text_results:
            if not metadata or "source_file" not in metadata or "chunk_index" not in metadata:
                continue
                
            doc_key = f"{metadata['source_file']}_{metadata['chunk_index']}"
                
            if doc_key in combined_text_scores:
                combined_text_scores[doc_key]['dense_score'] = score
            else:
                combined_text_scores[doc_key] = {
                    'bm25_score': 0.0,
                    'dense_score': score,
                    'metadata': metadata,
                    'document': document
                }

        for doc_key, scores_data in combined_text_scores.items():
            combined_score = (self.bm25_weight * scores_data['bm25_score'] + 
                             self.dense_weight * scores_data['dense_score'])
            fused_text_results.append((combined_score, scores_data['metadata'], scores_data['document'], scores_data['bm25_score'], scores_data['dense_score']))
        
        fused_text_results.sort(key=lambda x: x[0], reverse=True)
        

        # img
        fused_img_results = []
        
        for score, metadata, document in clip_img_results:
            fused_img_results.append((score, metadata, document))
        
        # Sort by score in descending order
        fused_img_results.sort(key=lambda x: x[0], reverse=True)
        
        return fused_text_results, fused_img_results  

    def generation(self, dataset: dict) -> str:
        try:
            question = dataset['question']
            fused_text_results = dataset['fused_text_results']
            fused_img_results = dataset['fused_img_results']

            # Build prompt
            context_parts = []
            
            # Add text results
            if fused_text_results:
                context_parts.append("Text Information:")
                for i, (score, metadata, document, bm25_score, dense_score) in enumerate(fused_text_results, 1):
                    context_parts.append(f"Text {i} (Fused Score: {score:.3f}):")
                    context_parts.append(f"Content: {document}")
                    if isinstance(metadata, dict):
                        context_parts.append(f"Metadata: {json.dumps(metadata, ensure_ascii=False)}")
                    context_parts.append("")
            
            # Add image results
            if fused_img_results:
                context_parts.append("Image Information:")
                for i, (score, metadata, document) in enumerate(fused_img_results, 1):
                    context_parts.append(f"Image {i} (CLIP Score: {score:.3f}):")
                    context_parts.append(f"Description: {document}")
                    if isinstance(metadata, dict):
                        context_parts.append(f"Metadata: {json.dumps(metadata, ensure_ascii=False)}")
                    context_parts.append("")
            
            retrive_info = "\n".join(context_parts)

            user_prompt = f"""Question: {question}
        Retrieved information:{retrive_info}
        """
            
            # Build user message content with text and images
            user_content = [
                {
                    "type": "text",
                    "text": user_prompt
                }
            ]
            
            # Add image URLs to user content
            if fused_img_results:
                for score, metadata, document in fused_img_results:
                    if isinstance(metadata, dict) and "img_url" in metadata:
                        user_content.append({
                            "type": "image_url",
                            "image_url": {
                                "url": metadata["img_url"],
                                "detail": "high"
                            }
                        })
            
            response = self.client_generation.chat.completions.create(
                model=self.mllmconfig.MMLLM,
                messages=[
                    {
                        "role": "system",
                        "content": self.system_prompt
                    },
                    {
                        "role": "user",
                        "content": user_content
                    }
                ],
                max_tokens = self.mllmconfig.MAX_TOKEN,
                temperature = self.mllmconfig.TEMPERATURE
            )
            
            answer = response.choices[0].message.content
            logger.info(f"Answer generation completed, length: {len(answer)} characters")
            return answer
            
        except Exception as e:
            logger.error(f"Failed to generate answer: {e}")
            return "Error generating answer"