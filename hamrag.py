import os
import sys
import pickle
import json
import re
import chromadb
from typing import List, Tuple, Dict, Any
from openai import OpenAI
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from functools import lru_cache


# Add parent directory to path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))
from userlib.log.log_config import setup_logging
from config import BaseConfig, TextEmbedding, MLLMConfig, DenseRetrievalConfig, BM25RetrievalConfig

# Initialize logging
logger = setup_logging(os.path.splitext(os.path.basename(__file__))[0])

class HamRAGHybridTextHybridImg:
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

        self.client_embedding = OpenAI(
            base_url = self.baseconfig.EMBEDDING_URL,
            api_key = self.baseconfig.EMBEDDING_API
        )

        self.client_generation = OpenAI(
            base_url=self.baseconfig.MLLM_URL,
            api_key=self.baseconfig.MLLM_API
        )
        
    def _load_bm25_index(self, index_path: str, metadata_path: str, documents_path: str):
 
        try:
            logger.info(f"Loading BM25 index: {index_path}")
            
            if not os.path.exists(index_path):
                logger.error(f"Index file not found: {index_path}")
                return None, None, None
                
            if not os.path.exists(metadata_path):
                logger.error(f"Metadata file not found: {metadata_path}")
                return None, None, None
                
            if not os.path.exists(documents_path):
                logger.error(f"Documents file not found: {documents_path}")
                return None, None, None
            
            # Load BM25 index
            with open(index_path, 'rb') as f:
                bm25_index = pickle.load(f)
            
            # Load metadata
            with open(metadata_path, 'rb') as f:
                metadata = pickle.load(f)
                
            # Load documents
            with open(documents_path, 'rb') as f:
                documents = pickle.load(f)
            
            logger.info(f"Successfully loaded BM25 index from {index_path}")
            logger.info(f"Loaded {len(metadata)} metadata items and {len(documents)} documents")
            return bm25_index, metadata, documents
            
        except Exception as e:
            logger.error(f"Failed to load BM25 index {index_path}: {e}")
            return None, None, None

    def _load_vectorstore(self, vectorstore_path: str, collection_name: str):

        try:
            logger.info(f"Loading vector store from: {vectorstore_path}")
            
            if not os.path.exists(vectorstore_path):
                logger.error(f"Vector store path not found: {vectorstore_path}")
                return None
            
            client = chromadb.PersistentClient(path=vectorstore_path)
            collection = client.get_collection(name=collection_name)
            
            logger.info(f"Vector store loaded successfully. Collection: {collection_name}, Count: {collection.count()}")
            return collection
            
        except Exception as e:
            logger.error(f"Failed to load vector store {vectorstore_path}: {e}")
            return None

    def _load_retrieval_components(self):

        bm25_config = BM25RetrievalConfig(self.mode)
        dense_config = DenseRetrievalConfig(self.mode)

        # Load BM25 indices
        self.text_bm25_index, self.text_bm25_metadata, self.text_bm25_documents = self._load_bm25_index(
            bm25_config.text_index_path, 
            bm25_config.text_metadata_path,
            bm25_config.text_documents_path
        )
        
        self.img_bm25_index, self.img_bm25_metadata, self.img_bm25_documents = self._load_bm25_index(
            bm25_config.img_index_path, 
            bm25_config.img_metadata_path,
            bm25_config.img_documents_path
        )

        # Load dense vectorstores
        self.text_collection = self._load_vectorstore(
            dense_config.text_vectorstore_path, 
            dense_config.text_collection_name
        )
        
        self.img_collection = self._load_vectorstore(
            dense_config.img_vectorstore_path, 
            dense_config.img_collection_name
        )

    def _bm25_retrieval(self, question: str, bm25_index, metadata: List[Any], documents: List[str], top_num: int) -> List[Tuple[float, Any, str]]:
        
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

    @lru_cache(maxsize=16)
    def _get_text_embedding(self, question: str):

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
        
        question_vector = self._get_text_embedding(question)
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

        formatted_results = []
        if results['distances'] and results['metadatas'] and results['documents']:
            for i in range(len(results['distances'][0])):
                # Convert distance to similarity (1 - distance)
                similarity = 1 - results['distances'][0][i]
                metadata = results['metadatas'][0][i]
                document = results['documents'][0][i]
                formatted_results.append((similarity, metadata, document))
        else:
            logger.error(f"Empty results from collection query: distances={bool(results.get('distances'))}, metadatas={bool(results.get('metadatas'))}, documents={bool(results.get('documents'))}")
        
        return formatted_results

    def hybrid_retrieval(self, question: str):
        self._load_retrieval_components()

        # text
        bm25_text_results = self._bm25_retrieval(question, self.text_bm25_index, self.text_bm25_metadata, self.text_bm25_documents, self.top_k)
        dense_text_results = self._dense_retrieval(question, self.text_collection, self.top_k)
        
        # img
        bm25_img_results = self._bm25_retrieval(question, self.img_bm25_index, self.img_bm25_metadata, self.img_bm25_documents, self.top_n)
        dense_img_results = self._dense_retrieval(question, self.img_collection, self.top_n)

        # text
        combined_text_scores = {}
        fused_text_results = []
        
        # Process BM25 results
        for score, metadata, document in bm25_text_results:
            if "source_file" not in metadata or "chunk_index" not in metadata:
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
            if "source_file" not in metadata or "chunk_index" not in metadata:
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
        combined_img_scores = {}
        fused_img_results = []
        
        try:
            # Process BM25 image results
            for score, metadata, document in bm25_img_results:
                if "source_file" not in metadata or "img_url" not in metadata:
                    continue
                    
                # Create a unique key using source_file and chunk_index
                doc_key = f"{metadata['source_file']}_{metadata['img_url']}"
                    
                combined_img_scores[doc_key] = {
                    'bm25_score': score,
                    'dense_score': 0.0,  # Set to 0 initially, will be updated by dense results later
                    'metadata': metadata,
                    'document': document
                }

            # Process Dense image results
            for score, metadata, document in dense_img_results:
                if "source_file" not in metadata or "img_url" not in metadata:
                    continue
                    
                # Create a unique key using source_file and chunk_index
                doc_key = f"{metadata['source_file']}_{metadata['img_url']}"
                    
                if doc_key in combined_img_scores:
                    # If already in combined_scores (from BM25), update dense score
                    combined_img_scores[doc_key]['dense_score'] = score
                else:
                    # If only found by Dense, BM25 score is 0
                    combined_img_scores[doc_key] = {
                        'bm25_score': 0.0,
                        'dense_score': score,
                        'metadata': metadata,
                        'document': document
                    }

            for doc_key, scores_data in combined_img_scores.items():
                combined_score = (self.bm25_weight * scores_data['bm25_score'] + 
                                 self.dense_weight * scores_data['dense_score'])
                fused_img_results.append((combined_score, scores_data['metadata'], scores_data['document'], scores_data['bm25_score'], scores_data['dense_score']))
            
            # Sort by combined score in descending order
            fused_img_results.sort(key=lambda x: x[0], reverse=True)
        except Exception as e:
            logger.error(f"Hybrid retrieval failed: {e}")
            fused_img_results = []
        
        return fused_text_results, fused_img_results
    
    def generation(self,dataset: dict) -> str:
        try:
            question = dataset['question']
            fused_text_results = dataset['fused_text_results']
            fused_img_results = dataset['fused_img_results']

            # Add text results
            context_parts = []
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
                for i, (score, metadata, document, bm25_score, dense_score) in enumerate(fused_img_results, 1):
                    context_parts.append(f"Image {i} (Fused Score: {score:.3f}):")
                    context_parts.append(f"Description: {document}")
                    if isinstance(metadata, dict):
                        context_parts.append(f"Metadata: {json.dumps(metadata, ensure_ascii=False)}")
                    context_parts.append("")
            retrive_info = "\n".join(context_parts)

            user_prompt = f"""Question: {question}
            Retrieved information:{retrive_info}
            """
            
            response = self.client_generation.chat.completions.create(
                model=self.mllmconfig.MMLLM,
                messages=[
                    {
                        "role": "system",
                        "content": self.system_prompt
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": user_prompt
                            },
                        ]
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