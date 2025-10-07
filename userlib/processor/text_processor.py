import os, sys, re, json, pickle
import numpy as np
import chromadb
from openai import OpenAI
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import nltk
from concurrent.futures import ThreadPoolExecutor, as_completed

# Get the project root directory (two levels up from this script)
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
sys.path.append(project_root)

from userlib.log.log_config import setup_logging
from config import BaseConfig, TextEmbedding

# Initialize runtime logging
logger = setup_logging(os.path.splitext(os.path.basename(__file__))[0])

# Initialize configurations
textembedding3largeconfig = TextEmbedding()
baseconfig = BaseConfig()
client = OpenAI(
    base_url=baseconfig.EMBEDDING_URL,
    api_key=baseconfig.EMBEDDING_API
)

@dataclass
class UnifiedTextData:
    source_file: str
    content_type: str
    h1_title: str            
    h2_title: str 
    h3_title: str             
    content: str
    h1_content: str
    h2_content: str                           
    hash: int
    chunk_index: int = 0

class UnifiedTextProcessor:
    def __init__(self, mode: str, context: str):
        """
        Initialize the unified text processor
        mode: 'embedder' or 'bm25'
        context: 'withcontext' or 'withoutcontext'
        """
        self.mode = mode
        self.context = context
        
        # Set input and output directories based on script location
        self.input_dir = os.path.join(project_root, "docs")
        
        if mode == 'embedder':
            self.output_dir = os.path.join(project_root, "store", "Vectorstore", "text", context)
        else:  # bm25
            self.output_dir = os.path.join(project_root, "store", "BM25store", "text", context)
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        logger.info(f"Initialized {mode} processor with {context} mode")
        logger.info(f"Input directory: {self.input_dir}")
        logger.info(f"Output directory: {self.output_dir}")

    def get_md_files(self):
        """Get all markdown files from input directory"""
        md_files = []
        for filename in os.listdir(self.input_dir):
            if filename.endswith('.md'):
                md_files.append(filename)   
        if not md_files:
            logger.warning("No Markdown files found for processing")
            return []
        logger.debug(f'Found {len(md_files)} Markdown files to process')
        return md_files

    def extract_chunks_without_context(self, file_path: str, filename: str) -> List[UnifiedTextData]:
        """Extract chunks without context (paragraph-based)"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                content = re.sub(r'!\[.*?\]\([^)]*\)', '', content)  # Remove image links
                if not content:
                    logger.warning(f"File is empty: {filename}")
                    return []
        except Exception as e:
            logger.error(f"Failed to read file {filename}: {e}")
            return []

        lines = content.split('\n')
        chunks = []
        chunk_index = 0
        
        current_h1 = ""
        current_h2 = ""
        current_h3 = ""
        paragraph_buffer = []

        for line in lines:
            stripped = line.strip()

            if stripped.startswith("# "):
                current_h1 = stripped[2:].strip()
                current_h2 = ""
                current_h3 = ""
            elif stripped.startswith("## "):
                current_h2 = stripped[3:].strip()
                current_h3 = ""
            elif stripped.startswith("### "):
                current_h3 = stripped[4:].strip()
            elif stripped == "":
                if paragraph_buffer:
                    paragraph_text = "\n".join(paragraph_buffer).strip()
                    if paragraph_text:
                        content_hash = hash(paragraph_text)
                        chunk_index += 1
                        chunks.append(
                            UnifiedTextData(
                                source_file=filename,
                                content_type="paragraph",
                                h1_title=current_h1,
                                h2_title=current_h2,
                                h3_title=current_h3,
                                content=paragraph_text,
                                h1_content="",
                                h2_content="",
                                hash=content_hash,
                                chunk_index=chunk_index
                            )
                        )
                    paragraph_buffer = []
            else:
                paragraph_buffer.append(line)

        # Handle paragraph at the end of file
        if paragraph_buffer:
            paragraph_text = "\n".join(paragraph_buffer).strip()
            if paragraph_text:
                content_hash = hash(paragraph_text)
                chunk_index += 1
                chunks.append(
                    UnifiedTextData(
                        source_file=filename,
                        content_type="paragraph",
                        h1_title=current_h1,
                        h2_title=current_h2,
                        h3_title=current_h3,
                        content=paragraph_text,
                        h1_content="",
                        h2_content="",
                        hash=content_hash,
                        chunk_index=chunk_index
                    )
                )

        return chunks

    def extract_chunks_with_context(self, file_path: str, filename: str) -> List[UnifiedTextData]:
        """Extract chunks with context (H1 and H1+H2 based)"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                content_cleaned = re.sub(r'!\[.*?\]\([^)]*\)', '', content)  # Remove image links
                if not content_cleaned:
                    logger.warning(f"File is empty or contains only images: {filename}")
                    return []
        except Exception as e:
            logger.error(f"Failed to read file {filename}: {e}")
            return []

        lines = content_cleaned.split('\n')
        all_chunks: List[UnifiedTextData] = []
        chunk_index = 0

        # First pass: identify H1 sections and their boundaries
        h1_sections_raw = [] 
        for i, line in enumerate(lines):
            h1_match = re.match(r'^#\s+(.+)', line)
            if h1_match:
                h1_sections_raw.append((h1_match.group(1).strip(), i))

        # Determine the end_idx for each H1 section
        h1_sections_boundaries = []
        for i, (h1_title, h1_start_idx) in enumerate(h1_sections_raw):
            end_idx = len(lines) - 1

            # Find the start line of the next heading (H1 or H2)
            next_heading_start_idx = -1
            for j in range(h1_start_idx + 1, len(lines)):
                if re.match(r'^#\s+', lines[j]) or re.match(r'^##\s+', lines[j]):
                    next_heading_start_idx = j
                    break

            if next_heading_start_idx != -1:
                end_idx = next_heading_start_idx - 1
            
            h1_sections_boundaries.append((h1_title, h1_start_idx, end_idx))

        # Create H1 chunks based on boundaries
        for h1_title, start_idx, end_idx in h1_sections_boundaries:
            h1_full_content = "\n".join(lines[start_idx + 1 : end_idx + 1]).strip()
            chunk_index += 1
            hash_value = hash(h1_full_content)        
            all_chunks.append(
                UnifiedTextData(
                    source_file=filename,
                    content_type="h1",
                    h1_title=h1_title,
                    h2_title="",
                    h3_title="",
                    content="",
                    h1_content=h1_full_content,
                    h2_content="",
                    hash=hash_value,
                    chunk_index=chunk_index
                )
            )

        # Second pass: identify H2 sections within their H1 context
        current_h1_title_p2 = ""
        current_h1_intro_content_lines = []
        in_h1_intro_section = False

        idx = 0
        while idx < len(lines):
            line = lines[idx].strip()
            h1_match = re.match(r'^#\s+(.+)', line)
            h2_match = re.match(r'^##\s+(.+)', line)

            if h1_match:
                current_h1_title_p2 = h1_match.group(1).strip()
                current_h1_intro_content_lines = []
                in_h1_intro_section = True
                idx += 1
                continue

            if h2_match:
                h2_title = h2_match.group(1).strip()
                in_h1_intro_section = False

                h2_content_lines = []
                temp_idx = idx + 1 
                while temp_idx < len(lines):
                    subline = lines[temp_idx].strip()
                    if re.match(r'^#\s+', subline) or re.match(r'^##\s+', subline):
                        break
                    if subline:
                        h2_content_lines.append(subline)
                    temp_idx += 1
                
                h1_content_for_h2_chunk = "\n".join(current_h1_intro_content_lines).strip()
                chunk_index += 1
                hash_value = hash(h1_content_for_h2_chunk+"\n".join(h2_content_lines).strip())
                all_chunks.append(
                    UnifiedTextData(
                        source_file=filename,
                        content_type="h1 and h2",
                        h1_title=current_h1_title_p2,
                        h2_title=h2_title,
                        h3_title="",
                        content="",
                        h1_content=h1_content_for_h2_chunk,
                        h2_content="\n".join(h2_content_lines).strip(),
                        hash=hash_value,
                        chunk_index=chunk_index
                    )
                )
                idx = temp_idx 
                continue

            if in_h1_intro_section:
                if line:
                    current_h1_intro_content_lines.append(line)
            
            idx += 1
        
        return all_chunks

    def tokenize_text(self, text: str) -> List[str]:
        """Tokenize text for BM25 processing"""
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        tokens = word_tokenize(text)
        stop_words = set(stopwords.words('english'))
        tokens = [token.strip() for token in tokens if len(token.strip()) > 1 and token.lower() not in stop_words]
        return tokens

    def process_chunk_embedding(self, chunk_data):
        """Generate embeddings for a chunk"""
        try:
            if self.context == 'withoutcontext':
                content_to_embed = chunk_data.content
            else:  # withcontext
                if chunk_data.content_type == 'h1':
                    content_to_embed = chunk_data.h1_content
                else:
                    content_to_embed = chunk_data.h2_content
            
            response = client.embeddings.create(
                input=content_to_embed,
                model=textembedding3largeconfig.EMBEDDING_MODEL
            )
            embedding = np.array(response.data[0].embedding, dtype=np.float32)
            return embedding
        except Exception as e:
            logger.error(f"Error occurred while calculating vectors: {str(e)}")
            return None

    def deduplicate_chunks(self, chunks: List[UnifiedTextData]) -> List[UnifiedTextData]:
        """Remove duplicate chunks based on hash values"""
        seen_hashes = set()
        unique_chunks = []
        duplicate_count = 0
        
        for chunk in chunks:
            if chunk.hash not in seen_hashes:
                seen_hashes.add(chunk.hash)
                unique_chunks.append(chunk)
            else:
                duplicate_count += 1
        
        logger.info(f"After deduplication: {len(unique_chunks)} unique chunks (removed {duplicate_count} duplicates)")
        return unique_chunks

    def run_embedder_mode(self):
        """Run embedder processing"""
        logger.info(f"Starting embedder mode with {self.context}")
        
        # Get markdown files
        md_files = self.get_md_files()
        if not md_files:
            return

        # Extract chunks
        all_chunk_data = []
        for filename in md_files:
            input_path = os.path.join(self.input_dir, filename)
            if self.context == 'withoutcontext':
                chunks = self.extract_chunks_without_context(input_path, filename)
            else:
                chunks = self.extract_chunks_with_context(input_path, filename)
            all_chunk_data.extend(chunks)
        
        logger.info(f"Successfully read {len(all_chunk_data)} chunks")
        
        # Deduplicate
        all_chunk_data = self.deduplicate_chunks(all_chunk_data)

        # Initialize ChromaDB
        chroma_client = chromadb.PersistentClient(path=self.output_dir)
        collection_name = f"text_embeddings_{self.context}"
        collection = chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        # Process chunks to generate vectors
        max_workers = 30 if self.context == 'withoutcontext' else 20
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_chunk = {executor.submit(self.process_chunk_embedding, chunk): chunk for chunk in all_chunk_data}
            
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
                    ids_to_add.append(str(i) if self.context == 'withoutcontext' else f"chunk_{i}")
                    
                    # Prepare metadata based on context
                    if self.context == 'withoutcontext':
                        if chunk_data.h3_title != '':
                            metadata = {
                                "source_file": chunk_data.source_file,
                                "h1_title": chunk_data.h1_title,
                                "h2_title": chunk_data.h2_title,
                                "h3_title": chunk_data.h3_title,
                                "chunk_index": chunk_data.chunk_index
                            }
                        elif chunk_data.h2_title != '':
                            metadata = {
                                "source_file": chunk_data.source_file,
                                "h1_title": chunk_data.h1_title,
                                "h2_title": chunk_data.h2_title,
                                "chunk_index": chunk_data.chunk_index
                            }
                        else:
                            metadata = {
                                "source_file": chunk_data.source_file,
                                "h1_title": chunk_data.h1_title,
                                "chunk_index": chunk_data.chunk_index
                            }
                        documents_to_add.append(chunk_data.content)
                    else:  # withcontext
                        if chunk_data.content_type == 'h1':
                            metadata = {
                                "source_file": chunk_data.source_file,
                                "h1_title": chunk_data.h1_title,
                                "chunk_index": chunk_data.chunk_index
                            }
                            documents_to_add.append(chunk_data.h1_content)
                        else:
                            metadata = {
                                "source_file": chunk_data.source_file,
                                "h1_title": chunk_data.h1_title,
                                "h1_content": chunk_data.h1_content,
                                "h2_title": chunk_data.h2_title,
                                "chunk_index": chunk_data.chunk_index
                            }
                            documents_to_add.append(chunk_data.h2_content)
                    
                    metadatas_to_add.append(metadata)
                    logger.info(f"Successfully processed chunk {i} content with vector")
            
            # Add embeddings to ChromaDB
            if embeddings_to_add:
                if self.context == 'withoutcontext':
                    # Add in batches for withoutcontext
                    batch_size = 5000
                    total_batches = (len(embeddings_to_add) + batch_size - 1) // batch_size
                    
                    for batch_idx in range(total_batches):
                        start_idx = batch_idx * batch_size
                        end_idx = min((batch_idx + 1) * batch_size, len(embeddings_to_add))
                        
                        batch_embeddings = embeddings_to_add[start_idx:end_idx]
                        batch_documents = documents_to_add[start_idx:end_idx]
                        batch_metadatas = metadatas_to_add[start_idx:end_idx]
                        batch_ids = ids_to_add[start_idx:end_idx]
                        
                        collection.add(
                            embeddings=batch_embeddings,
                            documents=batch_documents,
                            metadatas=batch_metadatas,
                            ids=batch_ids
                        )
                        logger.info(f"Successfully added batch {batch_idx + 1}/{total_batches} ({len(batch_embeddings)} embeddings) to ChromaDB")
                else:
                    # Add all at once for withcontext
                    collection.add(
                        embeddings=embeddings_to_add,
                        documents=documents_to_add,
                        metadatas=metadatas_to_add,
                        ids=ids_to_add
                    )
                
                logger.info(f"Successfully added {len(embeddings_to_add)} embeddings to ChromaDB")

        # Save all chunk data to JSON file
        json_output_path = os.path.join(self.output_dir, "text_chunks_all.json")
        chunk_json_data = []
        
        for chunk_data in all_chunk_data:
            if self.context == 'withoutcontext':
                chunk_json_data.append({
                    "source_file": chunk_data.source_file,
                    "content_type": chunk_data.content_type,
                    "h1_title": chunk_data.h1_title,
                    "h2_title": chunk_data.h2_title,
                    "h3_title": chunk_data.h3_title,   
                    "content": chunk_data.content,
                    "hash": chunk_data.hash,
                    "chunk_index": chunk_data.chunk_index,
                    "type": "text"
                })
            else:
                chunk_json_data.append({
                    "source_file": chunk_data.source_file,
                    "content_type": chunk_data.content_type,
                    "h1_title": chunk_data.h1_title,
                    "h2_title": chunk_data.h2_title,
                    "h1_content": chunk_data.h1_content,
                    "h2_content": chunk_data.h2_content,
                    "hash": chunk_data.hash,
                    "chunk_index": chunk_data.chunk_index,
                    "type": "text"
                })
        
        try:
            with open(json_output_path, 'w', encoding='utf-8') as f:
                json.dump(chunk_json_data, f, ensure_ascii=False, indent=4)
            logger.info(f"Successfully saved {len(chunk_json_data)} chunks to {json_output_path}")
        except Exception as e:
            logger.error(f"Error saving chunk data to JSON: {str(e)}")

    def run_bm25_mode(self):
        """Run BM25 processing"""
        logger.info(f"Starting BM25 mode with {self.context}")
        
        # Download required NLTK data
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        
        # Get markdown files
        md_files = self.get_md_files()
        if not md_files:
            return

        # Extract chunks
        all_chunk_data = []
        for filename in md_files:
            input_path = os.path.join(self.input_dir, filename)
            if self.context == 'withoutcontext':
                chunks = self.extract_chunks_without_context(input_path, filename)
            else:
                chunks = self.extract_chunks_with_context(input_path, filename)
            all_chunk_data.extend(chunks)
        
        logger.info(f"Successfully read {len(all_chunk_data)} chunks")
        
        # Deduplicate
        all_chunk_data = self.deduplicate_chunks(all_chunk_data)

        # Prepare documents for BM25
        documents = []
        chunk_metadata = []
        chunk_documents = []
        
        for chunk in all_chunk_data:
            if self.context == 'withoutcontext':
                # Use content for tokenization
                tokens = self.tokenize_text(chunk.content)
                documents.append(tokens)
                chunk_documents.append(chunk.content)
                
                # Prepare metadata
                if chunk.h3_title != '':
                    metadata = {
                        "source_file": chunk.source_file,
                        "h1_title": chunk.h1_title,
                        "h2_title": chunk.h2_title,
                        "h3_title": chunk.h3_title,
                        "chunk_index": chunk.chunk_index
                    }
                elif chunk.h2_title != '':
                    metadata = {
                        "source_file": chunk.source_file,
                        "h1_title": chunk.h1_title,
                        "h2_title": chunk.h2_title,
                        "chunk_index": chunk.chunk_index
                    }
                else:
                    metadata = {
                        "source_file": chunk.source_file,
                        "h1_title": chunk.h1_title,
                        "chunk_index": chunk.chunk_index
                    }
                chunk_metadata.append(metadata)
            else:  # withcontext
                if chunk.content_type == 'h1':
                    content_for_indexing = chunk.h1_content
                    tokens = self.tokenize_text(content_for_indexing)
                    documents.append(tokens)
                    chunk_documents.append(content_for_indexing)
                    
                    metadata = {
                        "source_file": chunk.source_file,
                        "h1_title": chunk.h1_title,
                        "chunk_index": chunk.chunk_index
                    }
                    chunk_metadata.append(metadata)
                else:  # h1 and h2
                    content_for_indexing = chunk.h2_content
                    tokens = self.tokenize_text(content_for_indexing)
                    documents.append(tokens)
                    chunk_documents.append(content_for_indexing)
                    
                    metadata = {
                        "source_file": chunk.source_file,
                        "h1_title": chunk.h1_title,
                        "h1_content": chunk.h1_content,
                        "h2_title": chunk.h2_title,
                        "chunk_index": chunk.chunk_index
                    }
                    chunk_metadata.append(metadata)

        # Build BM25 index
        logger.info("Building BM25 index...")
        bm25 = BM25Okapi(documents)
        
        # Save BM25 index, metadata, and documents
        context_suffix = self.context  # Use context directly to match actual file names
        bm25_index_path = os.path.join(self.output_dir, f"bm25_text_index_{context_suffix}.pkl")
        metadata_path = os.path.join(self.output_dir, f"bm25_text_metadata_{context_suffix}.pkl")
        documents_path = os.path.join(self.output_dir, f"bm25_text_documents_{context_suffix}.pkl")
        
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
        """Run the processor based on mode"""
        if self.mode == 'embedder':
            self.run_embedder_mode()
        elif self.mode == 'bm25':
            self.run_bm25_mode()
        else:
            logger.error(f"Unknown mode: {self.mode}")

def run_all_modes():
    """Run all four processing modes"""
    modes = ['embedder', 'bm25']
    contexts = ['withcontext', 'withoutcontext']
    
    for mode in modes:
        for context in contexts:
            logger.info(f"Executing {mode} mode with {context}")
            try:
                processor = UnifiedTextProcessor(mode, context)
                processor.run()
                logger.info(f"Successfully completed {mode} mode with {context}")
            except Exception as e:
                logger.error(f"Execution failed for {mode} mode with {context}: {str(e)}")

def main():
    """Main function that runs all processing modes"""
    logger.info("Starting unified text processing")
    run_all_modes()
    logger.info("Completed all text processing modes")

if __name__ == "__main__":
    main()