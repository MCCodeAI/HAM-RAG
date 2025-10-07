import os
import sys
import re
import json
import pickle
import numpy as np
from openai import OpenAI
from dataclasses import dataclass
from typing import List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import chromadb
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import nltk
from rank_bm25 import BM25Okapi

# Add parent directory to path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from userlib.log.log_config import setup_logging
from config import BaseConfig, SUMMARYConfig, TextEmbedding

# Initialize logging
logger = setup_logging(os.path.splitext(os.path.basename(__file__))[0])

# Initialize configurations
baseconfig = BaseConfig()
summaryconfig = SUMMARYConfig()
textembedding3largeconfig = TextEmbedding()
client_summary = OpenAI(
    base_url=baseconfig.SUMMARY_URL,
    api_key=baseconfig.SUMMARY_API
)
client_embedder = OpenAI(
    base_url=baseconfig.EMBEDDING_URL,
    api_key=baseconfig.EMBEDDING_API
)

@dataclass
class UnifiedImageData:
    source_file: str
    h1_title: str = ""
    h2_title: str = ""
    h3_title: str = ""
    img_url: str = ""
    alt_text: str = ""
    img_above_text: str = ""
    img_below_text: str = ""
    summary_prompt: str = ""
    img_summary_content: str = ""
    content_type: str = "img"
    hash: int = 0

class UnifiedImageProcessor:
    def __init__(self, mode: str, context: str):
        """
        Initialize the unified image processor.
        
        Args:
            mode: "embedder" or "bm25"
            context: "withcontext" or "withoutcontext"
        """
        self.mode = mode.lower()
        self.context = context.lower()
        
        if self.mode not in ["embedder", "bm25"]:
            raise ValueError("Mode must be 'embedder' or 'bm25'")
        if self.context not in ["withcontext", "withoutcontext"]:
            raise ValueError("Context must be 'withcontext' or 'withoutcontext'")
        
        self.IMAGE_REGEX = re.compile(r"!\[.*?\]\(.*?\)")
        
        # Set paths based on mode and context
        # Get the project root directory (two levels up from this script)
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))
        
        if self.mode == "embedder":
            self.input_dir = os.path.join(project_root, "docs")
            self.output_dir = os.path.join(project_root, "store", "Vectorstore", "img", self.context)
        else:  # bm25
            self.input_dir = os.path.join(project_root, "store", "Vectorstore", "img", self.context, "text_chunks_all.json")
            self.output_dir = os.path.join(project_root, "store", "BM25store", "img", self.context)
        
        logger.info(f"Initialized UnifiedImageProcessor with mode={self.mode}, context={self.context}")

    def extract_chunks_from_markdown(self, filename: str, input_dir: str) -> List[UnifiedImageData]:
        """Extract image chunks from markdown files."""
        input_path = os.path.join(input_dir, filename)
        try:
            with open(input_path, 'r', encoding='utf-8') as f:
                content = f.read()
                if not content.strip():
                    logger.warning(f"File is empty: {filename}")
                    return []
        except Exception as e:
            logger.error(f"Failed to read file {filename}: {e}")
            return []

        if self.context == "withoutcontext":
            return self._extract_chunks_without_context(filename, content)
        else:
            return self._extract_chunks_with_context(filename, content)

    def _extract_chunks_without_context(self, filename: str, content: str) -> List[UnifiedImageData]:
        """Extract image chunks without context information."""
        pattern = r'!\[([^\]]*?)\]\(\s*(<.*?>|[^)\s]+(?:\s[^)\s]+)*)\s*\)'
        matches = list(re.finditer(pattern, content))
        
        chunks = []
        for match in matches:
            alt_text = match.group(1).strip()
            img_url = match.group(2).strip('<>')
            content_hash = hash(img_url)
            
            chunks.append(UnifiedImageData(
                source_file=filename,
                img_url=img_url,
                alt_text=alt_text,
                summary_prompt=self._build_simple_prompt(),
                hash=content_hash
            ))
        
        return chunks

    def _extract_chunks_with_context(self, filename: str, content: str) -> List[UnifiedImageData]:
        """Extract image chunks with context information."""
        lines = content.split('\n')
        chunks = []
        
        # Store all header information
        all_headers: List[Tuple[int, str, int]] = []
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith("# "):
                all_headers.append((i, stripped[2:].strip(), 1))
            elif stripped.startswith("## "):
                all_headers.append((i, stripped[3:].strip(), 2))
            elif stripped.startswith("### "):
                all_headers.append((i, stripped[4:].strip(), 3))
        
        # Find images and extract context
        for i, line in enumerate(lines):
            stripped = line.strip()
            if self.IMAGE_REGEX.search(stripped) or (stripped.startswith("![") and "](" in stripped and ")" in stripped):
                
                # Determine current heading
                current_h1, current_h2, current_h3 = "", "", ""
                current_level = 0
                current_header_index = -1
                
                # Search backwards for nearest heading
                for h_index, h_text, h_level in reversed(all_headers):
                    if h_index < i:
                        if h_level == 1 and not current_h1:
                            current_h1 = h_text
                            current_level = max(current_level, 1)
                            if current_header_index == -1:
                                current_header_index = h_index
                        elif h_level == 2 and not current_h2:
                            current_h2 = h_text
                            current_level = max(current_level, 2)
                            if current_header_index == -1:
                                current_header_index = h_index
                        elif h_level == 3 and not current_h3:
                            current_h3 = h_text
                            current_level = max(current_level, 3)
                            if current_header_index == -1:
                                current_header_index = h_index
                
                # Build img_above_text
                img_above_text = self._build_above_text(lines, all_headers, current_h1, current_h2, current_h3, 
                                                      current_level, current_header_index, i)
                
                # Build img_below_text
                img_below_text = self._build_below_text(lines, i)
                
                # Extract image information
                match = re.search(r"!\[(.*?)\]\((.*?)\)", stripped)
                if not match:
                    continue
                alt_text, img_url = match.groups()
                
                content_hash = hash(img_url + img_above_text + img_below_text)
                
                chunks.append(UnifiedImageData(
                    source_file=filename,
                    h1_title=current_h1,
                    h2_title=current_h2,
                    h3_title=current_h3,
                    img_url=img_url,
                    alt_text=alt_text,
                    img_above_text=img_above_text,
                    img_below_text=img_below_text,
                    hash=content_hash
                ))
        
        return chunks

    def _build_above_text(self, lines: List[str], all_headers: List[Tuple[int, str, int]], 
                         current_h1: str, current_h2: str, current_h3: str, 
                         current_level: int, current_header_index: int, img_index: int) -> str:
        """Build the text above the image with proper context."""
        img_above_text_parts = []
        
        if current_level == 2:
            if current_h1:
                img_above_text_parts.append(f"# {current_h1}")
                # Add content between h1 and h2
                h1_index = -1
                for h_index, h_text, h_level in all_headers:
                    if h_level == 1 and h_text == current_h1:
                        h1_index = h_index
                        break
                
                if h1_index != -1:
                    h1_end_index = current_header_index
                    for h_index, _, h_level in all_headers:
                        if h_index > h1_index and h_index < current_header_index:
                            h1_end_index = h_index
                            break
                    
                    h1_content_lines = lines[h1_index + 1:h1_end_index]
                    h1_content = "\n".join(
                        l.strip() for l in h1_content_lines if l.strip() and not self.IMAGE_REGEX.search(l)
                    ).strip()
                    if h1_content:
                        img_above_text_parts.append(h1_content)
            
            if current_h2:
                img_above_text_parts.append(f"## {current_h2}")
        
        elif current_level == 3:
            if current_h1:
                img_above_text_parts.append(f"# {current_h1}")
                # Add h1 content logic similar to above
            
            if current_h2:
                img_above_text_parts.append(f"## {current_h2}")
                # Add h2 content logic
            
            if current_h3:
                img_above_text_parts.append(f"### {current_h3}")
        
        elif current_level == 1:
            if current_h1:
                img_above_text_parts.append(f"# {current_h1}")
        
        # Add content above image under current heading
        current_section_start = current_header_index + 1 if current_header_index != -1 else 0
        current_section_above_img = lines[current_section_start:img_index]
        current_section_content = "\n".join(
            l.strip() for l in current_section_above_img if l.strip() and not self.IMAGE_REGEX.search(l)
        ).strip()
        if current_section_content:
            img_above_text_parts.append(current_section_content)
        
        return "\n\n".join(img_above_text_parts)

    def _build_below_text(self, lines: List[str], img_index: int) -> str:
        """Build the text below the image."""
        img_below_text_parts = []
        
        j = img_index + 1
        while j < len(lines):
            line = lines[j]
            stripped_line = line.strip()
            
            # Stop at any header
            if stripped_line.startswith("# ") or stripped_line.startswith("## ") or stripped_line.startswith("### "):
                break
            
            # Skip image lines, keep other non-empty content
            if stripped_line and not self.IMAGE_REGEX.search(stripped_line):
                img_below_text_parts.append(stripped_line)
            
            j += 1
        
        return "\n".join(img_below_text_parts).strip()

    def _build_simple_prompt(self) -> str:
        """Build simple prompt for without context mode."""
        return """
        You are given an image.

        Your task:
        1. Generate a **short, clear, and informative English summary** of the image.
        2. Do **not** speculate beyond the visible content.
        """.strip()

    def _build_context_prompt(self, chunk_data: UnifiedImageData) -> str:
        """Build context-aware prompt."""
        if chunk_data.h3_title:
            return f"""
            You are given an image and related metadata and context.

            Metadata:
            - Document Title: {chunk_data.h1_title}
            - Section Title: {chunk_data.h2_title}
            - Sub-Section Title: {chunk_data.h3_title}

            Context:
            - Preceding Text: "{chunk_data.img_above_text}"
            - Following Text: "{chunk_data.img_below_text}"

            Your task:
            1. Generate a **short, clear, and informative English summary** of the image.
            2. Focus primarily on the **preceding and following text** to infer the image's **purpose, content, or narrative role**.
            3. Incorporate any relevant metadata to improve coherence, **but do not assume any domain-specific knowledge** unless explicitly stated.
            4. Do **not** speculate beyond the visible content.

            Output Format:
            Preceding Text Summary:
            Provide a concise summary of the preceding text that gives context to the image.
            Image Summary:
            Provide a summary of the image, describing its purpose and content based on the context.
            Following Text Summary:
            Provide a concise summary of the following text that gives context to the image.
            """.strip()
        elif chunk_data.h2_title:
            return f"""
            You are given an image and related metadata and context.

            Metadata:
            - Document Title: {chunk_data.h1_title}
            - Section Title: {chunk_data.h2_title}

            Context:
            - Preceding Text: "{chunk_data.img_above_text}"
            - Following Text: "{chunk_data.img_below_text}"

            Your task:
            1. Generate a **short, clear, and informative English summary** of the image.
            2. Focus primarily on the **preceding and following text** to infer the image's **purpose, content, or narrative role**.
            3. Incorporate any relevant metadata to improve coherence, **but do not assume any domain-specific knowledge** unless explicitly stated.
            4. Do **not** speculate beyond the visible content.

            Output Format:
            Preceding Text Summary:
            Provide a concise summary of the preceding text that gives context to the image.
            Image Summary:
            Provide a summary of the image, describing its purpose and content based on the context.
            Following Text Summary:
            Provide a concise summary of the following text that gives context to the image.
            """.strip()
        else:
            return f"""
            You are given an image and related metadata and context.

            Metadata:
            - Document Title: {chunk_data.h1_title}

            Context:
            - Preceding Text: "{chunk_data.img_above_text}"
            - Following Text: "{chunk_data.img_below_text}"

            Your task:
            1. Generate a **short, clear, and informative English summary** of the image.
            2. Focus primarily on the **preceding and following text** to infer the image's **purpose, content, or narrative role**.
            3. Incorporate any relevant metadata to improve coherence, **but do not assume any domain-specific knowledge** unless explicitly stated.
            4. Do **not** speculate beyond the visible content.
            
            Output Format:
            Preceding Text Summary:
            Provide a concise summary of the preceding text that gives context to the image.
            Image Summary:
            Provide a summary of the image, describing its purpose and content based on the context.
            Following Text Summary:
            Provide a concise summary of the following text that gives context to the image.
            """.strip()

    def process_chunk_summary(self, index: int, chunk_data: UnifiedImageData) -> Optional[Tuple[int, UnifiedImageData]]:
        """Generate summary for a chunk."""
        try:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": chunk_data.summary_prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": chunk_data.img_url,
                                "detail": "high"
                            }
                        }
                    ]
                }
            ]
            
            response = client_summary.chat.completions.create(
                model=summaryconfig.SUMMARY_MODEL,
                messages=messages,
                max_tokens=summaryconfig.MAX_TOKEN,
                temperature=summaryconfig.TEMPERATURE,
                timeout=summaryconfig.TIMEOUT
            )

            summary = response.choices[0].message.content.strip()
            chunk_data.img_summary_content = summary
            return index, chunk_data

        except Exception as e:
            logger.error(f"Error occurred while generating summary: {str(e)}")
            return None

    def process_chunk_embedding(self, chunk_data: UnifiedImageData) -> Optional[np.ndarray]:
        """Generate embedding for a chunk."""
        try:
            response = client_embedder.embeddings.create(
                input=chunk_data.img_summary_content,
                model=textembedding3largeconfig.EMBEDDING_MODEL
            )
            embedding = np.array(response.data[0].embedding, dtype=np.float32)
            return embedding
        except Exception as e:
            logger.error(f"Error occurred while calculating vectors: {str(e)}")
            return None

    def tokenize_text(self, text: str) -> List[str]:
        """Tokenize text for BM25."""
        if not text or not text.strip():
            return []
        text = text.lower().strip()
        tokens = word_tokenize(text)
        stop_words = set(stopwords.words('english'))
        filtered_tokens = [token for token in tokens if len(token.strip()) > 1 and token.lower() not in stop_words]
        return filtered_tokens

    def get_md_files(self, input_dir: str) -> List[str]:
        """Get all markdown files from input directory."""
        md_files = []
        for filename in os.listdir(input_dir):
            if filename.endswith('.md'):
                md_files.append(filename)
        
        if not md_files:
            logger.warning("No Markdown files found for processing")
            return []
        
        logger.debug(f'Found {len(md_files)} Markdown files to process')
        return md_files

    def load_json_data(self, json_file_path: str) -> List[dict]:
        """Load data from JSON file for BM25 mode."""
        try:
            with open(json_file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            logger.info(f"Successfully loaded {len(data)} image chunks from {json_file_path}")
            return data
        except Exception as e:
            logger.error(f"Failed to load JSON file {json_file_path}: {e}")
            return []

    def convert_to_unified_data(self, json_data: List[dict]) -> List[UnifiedImageData]:
        """Convert JSON data to UnifiedImageData objects."""
        unified_data_list = []
        
        for item in json_data:
            try:
                unified_data = UnifiedImageData(
                    source_file=item.get('source_file', ''),
                    h1_title=item.get('h1_title', ''),
                    h2_title=item.get('h2_title', ''),
                    h3_title=item.get('h3_title', ''),
                    img_url=item.get('img_url', ''),
                    alt_text=item.get('alt_text', ''),
                    img_above_text=item.get('img_above_text', ''),
                    img_below_text=item.get('img_below_text', ''),
                    img_summary_content=item.get('img_summary_content', ''),
                    content_type=item.get('type', 'img'),
                    hash=item.get('hash', 0)
                )
                unified_data_list.append(unified_data)
            except Exception as e:
                logger.error(f"Error converting JSON item to UnifiedImageData: {e}")
                continue
        
        logger.info(f"Successfully converted {len(unified_data_list)} items to UnifiedImageData")
        return unified_data_list

    def deduplicate_chunks(self, chunks: List[UnifiedImageData]) -> List[UnifiedImageData]:
        """Remove duplicate chunks based on hash values."""
        original_count = len(chunks)
        seen_hashes = set()
        unique_chunks = []
        duplicate_count = 0
        
        for chunk in chunks:
            if chunk.hash not in seen_hashes:
                seen_hashes.add(chunk.hash)
                unique_chunks.append(chunk)
            else:
                duplicate_count += 1
        
        logger.info(f"Deduplication: Original count: {original_count}, "
                   f"After deduplication: {len(unique_chunks)}, "
                   f"Removed duplicates: {duplicate_count}")
        
        return unique_chunks

    def run_embedder_mode(self):
        """Run the processor in embedder mode."""
        # Download required NLTK data
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Get markdown files
        md_files = self.get_md_files(self.input_dir)
        if not md_files:
            return
        
        # Extract chunks from all files
        all_chunks = []
        for filename in md_files:
            chunks = self.extract_chunks_from_markdown(filename, self.input_dir)
            all_chunks.extend(chunks)
        
        # Deduplicate
        all_chunks = self.deduplicate_chunks(all_chunks)
        
        # Build prompts for context mode
        if self.context == "withcontext":
            for chunk in all_chunks:
                chunk.summary_prompt = self._build_context_prompt(chunk)
        else:
            for chunk in all_chunks:
                chunk.summary_prompt = self._build_simple_prompt()
        
        # Generate summaries
        with ThreadPoolExecutor(max_workers=20) as executor:
            futures = []
            for i, chunk in enumerate(all_chunks):
                future = executor.submit(self.process_chunk_summary, i, chunk)
                futures.append(future)

            for future in as_completed(futures):
                result = future.result()
                if result is not None:
                    i, updated_chunk = result
                    all_chunks[i] = updated_chunk
                    logger.info(f"Successfully generated image summary for chunk {i}")
        
        # Initialize ChromaDB
        chroma_client = chromadb.PersistentClient(path=self.output_dir)
        collection_name = f"img_embeddings_{self.context}"
        collection = chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
        # Generate embeddings and store in ChromaDB
        with ThreadPoolExecutor(max_workers=20) as executor:
            future_to_chunk = {executor.submit(self.process_chunk_embedding, chunk): chunk for chunk in all_chunks}
            embeddings_to_add = []
            ids_to_add = []
            metadatas_to_add = []
            documents_to_add = []
            
            for i, future in enumerate(as_completed(future_to_chunk)):
                result = future.result()
                if result is not None:
                    embedding = result
                    chunk_data = future_to_chunk[future]
                    
                    embeddings_to_add.append(embedding.tolist())
                    ids_to_add.append(f"chunk_{i}")
                    
                    # Build metadata based on context
                    if self.context == "withcontext":
                        metadata = {
                            "source_file": chunk_data.source_file,
                            "h1_title": chunk_data.h1_title,
                            "h2_title": chunk_data.h2_title,
                            "h3_title": chunk_data.h3_title,
                            "img_url": chunk_data.img_url,
                            "alt_text": chunk_data.alt_text,
                        }
                    else:
                        metadata = {
                            "source_file": chunk_data.source_file,
                            "img_url": chunk_data.img_url,
                            "alt_text": chunk_data.alt_text,
                        }
                    
                    metadatas_to_add.append(metadata)
                    documents_to_add.append(chunk_data.img_summary_content)
                    logger.info(f"Successfully processed chunk {i} content with vector")
            
            # Add all embeddings to ChromaDB
            if embeddings_to_add:
                collection.add(
                    embeddings=embeddings_to_add,
                    documents=documents_to_add,
                    metadatas=metadatas_to_add,
                    ids=ids_to_add
                )
                logger.info(f"Successfully added {len(embeddings_to_add)} embeddings to ChromaDB")
        
        # Save chunk data to JSON
        json_output_path = os.path.join(self.output_dir, "text_chunks_all.json")
        chunk_json_data = []
        
        for chunk_data in all_chunks:
            json_item = {
                "source_file": chunk_data.source_file,
                "img_url": chunk_data.img_url,
                "alt_text": chunk_data.alt_text,
                "img_summary_content": chunk_data.img_summary_content,
                "hash": chunk_data.hash,
                "type": "img"
            }
            
            if self.context == "withcontext":
                json_item.update({
                    "h1_title": chunk_data.h1_title,
                    "h2_title": chunk_data.h2_title,
                    "h3_title": chunk_data.h3_title,
                    "img_above_text": chunk_data.img_above_text,
                    "img_below_text": chunk_data.img_below_text,
                    "summary_promot": chunk_data.summary_prompt,
                })
            else:
                json_item["summary_promot"] = chunk_data.summary_prompt
            
            chunk_json_data.append(json_item)
        
        try:
            with open(json_output_path, 'w', encoding='utf-8') as f:
                json.dump(chunk_json_data, f, ensure_ascii=False, indent=4)
            logger.info(f"Successfully saved {len(chunk_json_data)} chunks to {json_output_path}")
        except Exception as e:
            logger.error(f"Error saving chunk data to JSON: {str(e)}")

    def run_bm25_mode(self):
        """Run the processor in BM25 mode."""
        # Download required NLTK data
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Load JSON data
        json_data = self.load_json_data(self.input_dir)
        if not json_data:
            return
        
        # Convert to unified data objects
        unified_data_list = self.convert_to_unified_data(json_data)
        if not unified_data_list:
            return
        
        # Deduplicate
        unified_data_list = self.deduplicate_chunks(unified_data_list)
        
        # Prepare documents for BM25
        documents = []
        chunk_metadata = []
        chunk_documents = []
        
        for chunk in unified_data_list:
            # Tokenize the content
            tokens = self.tokenize_text(chunk.img_summary_content)
            documents.append(tokens)
            chunk_documents.append(chunk.img_summary_content)
            
            # Build metadata based on context
            if self.context == "withcontext":
                if chunk.h3_title:
                    metadata = {
                        "source_file": chunk.source_file,
                        "h1_title": chunk.h1_title,
                        "h2_title": chunk.h2_title,
                        "h3_title": chunk.h3_title,
                        "img_url": chunk.img_url,
                        "alt_text": chunk.alt_text
                    }
                elif chunk.h2_title:
                    metadata = {
                        "source_file": chunk.source_file,
                        "h1_title": chunk.h1_title,
                        "h2_title": chunk.h2_title,
                        "img_url": chunk.img_url,
                        "alt_text": chunk.alt_text
                    }
                else:
                    metadata = {
                        "source_file": chunk.source_file,
                        "h1_title": chunk.h1_title,
                        "img_url": chunk.img_url,
                        "alt_text": chunk.alt_text
                    }
            else:
                metadata = {
                    "source_file": chunk.source_file,
                    "img_url": chunk.img_url,
                    "alt_text": chunk.alt_text
                }
            
            chunk_metadata.append(metadata)
        
        # Build BM25 index
        logger.info("Building BM25 index...")
        bm25 = BM25Okapi(documents)
        
        # Save BM25 index, metadata, and documents
        bm25_index_path = os.path.join(self.output_dir, f"bm25_img_index_{self.context}.pkl")
        metadata_path = os.path.join(self.output_dir, f"bm25_img_metadata_{self.context}.pkl")
        documents_path = os.path.join(self.output_dir, f"bm25_img_documents_{self.context}.pkl")
        
        with open(bm25_index_path, 'wb') as f:
            pickle.dump(bm25, f)
        logger.info(f"BM25 index saved to {bm25_index_path}")
        
        with open(metadata_path, 'wb') as f:
            pickle.dump(chunk_metadata, f)
        logger.info(f"Metadata saved to {metadata_path}")
        
        with open(documents_path, 'wb') as f:
            pickle.dump(chunk_documents, f)
        logger.info(f"Documents saved to {documents_path}")
        
        logger.info(f"Successfully built BM25 index with {len(documents)} documents")

    def run(self):
        """Run the processor based on the configured mode."""
        if self.mode == "embedder":
            self.run_embedder_mode()
        else:
            self.run_bm25_mode()
    
def main():
    """Run all four mode combinations automatically."""
    modes = ['embedder', 'bm25']
    contexts = ['withcontext', 'withoutcontext']
    
    for mode in modes:
        for context in contexts:
            try:
                logger.info(f"Executing: mode={mode}, context={context}")
                processor = UnifiedImageProcessor(mode=mode, context=context)
                processor.run()
                logger.info(f"Successfully completed: mode={mode}, context={context}")
            except Exception as e:
                logger.error(f"Execution failed: mode={mode}, context={context}, error: {str(e)}")
                continue



if __name__ == "__main__":
    main()