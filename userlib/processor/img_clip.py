import os, sys, re, json
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
import chromadb
from chromadb.config import Settings
import time
import random
import torch
import torch.nn.functional as F
import clip
from PIL import Image
import requests
from io import BytesIO
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from userlib.log.log_config import setup_logging
from config import BaseConfig

# Initialize runtime logging
logger = setup_logging(os.path.splitext(os.path.basename(__file__))[0])

baseconfig = BaseConfig()
@dataclass
class SummaryData:
    source_file: str
    img_url: str             
    alt_text: str                 
    hash: int       

USER_AGENTS = [
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/92.0.4515.107 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:90.0) Gecko/20100101 Firefox/90.0',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:91.0) Gecko/20100101 Firefox/91.0',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/14.1.1 Safari/605.1.15',
    'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
    'Mozilla/5.0 (X11; Ubuntu; Linux x86_64; rv:90.0) Gecko/20100101 Firefox/90.0'
]

class AntiCrawlManager:
    
    def __init__(self):
        self.last_request_time = 0
        self.request_count = 0

    def get_random_user_agent(self) -> str:
        """Get random User-Agent"""
        return random.choice(USER_AGENTS)
    
    def get_random_delay(self, min_delay: float = 0.5, max_delay: float = 3.0) -> float:
        """Get random delay time"""
        return random.uniform(min_delay, max_delay)
    
    def add_timestamp_param(self, url: str) -> str:
        """Add random timestamp parameter to URL"""
        separator = '&' if '?' in url else '?'
        timestamp = int(time.time() * 1000) + random.randint(0, 9999)
        return f"{url}{separator}_t={timestamp}&_r={random.randint(10000, 99999)}"
    
    def wait_if_needed(self):
        """Add delay based on last request time"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        delay = self.get_random_delay()
        if time_since_last < delay:
            sleep_time = delay - time_since_last
            logger.debug(f"Waiting {sleep_time:.2f} seconds to avoid frequent requests")
            time.sleep(sleep_time)
        
        self.last_request_time = time.time()
        self.request_count += 1

def extract_chunks_from_markdown(filename: str, input_dir: str) -> List[SummaryData]:
    
    input_path = os.path.join(input_dir, filename)
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
            if not content:
                logger.warning(f"File is empty: {filename}")
                return []
    except Exception as e:
        logger.error(f"Failed to read file {filename}: {e}")
        return []    
    
    pattern = r'!\[([^\]]*?)\]\(\s*(<.*?>|[^)\s]+(?:\s[^)\s]+)*)\s*\)'
    matches = list(re.finditer(pattern, content))

    summary_chunks = []

    for match in matches:
        alt_text = match.group(1).strip()
        img_url = match.group(2).strip('<>')
        content_hash = hash(img_url)
        summary_chunks.append(SummaryData(
            source_file=filename,
            img_url=img_url,
            alt_text=alt_text,
            hash=content_hash
        ))

    return summary_chunks

class CLIPVectorStore:
    def __init__(self, 
                 db_path: str,
                 model_name="openai/clip-vit-large-patch14",
                 collection_name="img_clip"):

        # Initialize device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        # Load CLIP model
        logger.info(f"Loading CLIP model: {model_name}")
        self.model, self.preprocess = clip.load(name = "ViT-L/14", device=self.device)

        # Initialize ChromaDB
        self.db_path = db_path
        logger.info(f"Initializing ChromaDB database: {self.db_path}")
        self.client = chromadb.PersistentClient(
            path=self.db_path,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Create or get collection
        try:
            # Delete existing collection to ensure new metadata structure
            try:
                self.client.delete_collection(name=collection_name)
                logger.info(f"Deleted existing collection: {collection_name}")
            except:
                pass
            
            self.collection = self.client.create_collection(
                name=collection_name,
            )
            logger.info(f"Created new collection: {collection_name}")
        except Exception as e:
            logger.error(f"Collection operation failed: {e}")
            raise
        
        logger.info("CLIP vector storage system initialization completed!")

    def encode_image(self, image: Image.Image) -> np.ndarray:

        try:
            # Use OpenAI CLIP
            image_input = self.preprocess(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                image_features = self.model.encode_image(image_input)
                image_features = F.normalize(image_features, p=2, dim=1)
                
            image_features_cpu = image_features.detach().cpu()
            
            # Convert to numpy array
            try:
                feature_array = image_features_cpu.numpy().flatten()
                return feature_array
            except Exception as numpy_error:
                logger.error(f"Numpy conversion failed: {numpy_error}")
                # Fallback: convert to list then to numpy
                feature_list = image_features_cpu.tolist()[0]  
                return np.array(feature_list, dtype=np.float32)

        except Exception as e:
            logger.error(f"Image encoding failed: {e}")
            return None

    def download_image(self, url: str, timeout: int = 15, max_retries: int = 3) -> Optional[Image.Image]:
        if not hasattr(self, 'anti_crawl'):
            self.anti_crawl = AntiCrawlManager()
        
        for attempt in range(max_retries):
            try:
                # Anti-crawling delay
                self.anti_crawl.wait_if_needed()
                
                # Prepare request headers
                headers = {
                    'User-Agent': self.anti_crawl.get_random_user_agent(),
                    'Accept': 'image/webp,image/apng,image/*,*/*;q=0.8',
                    'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
                    'Accept-Encoding': 'gzip, deflate, br',
                    'DNT': '1',
                    'Connection': 'keep-alive',
                    'Upgrade-Insecure-Requests': '1',
                }
                
                # Add random timestamp parameter
                modified_url = self.anti_crawl.add_timestamp_param(url)
                
                # Send request
                logger.debug(f"Attempting to download image (attempt {attempt + 1}): {url}")
                response = requests.get(
                    modified_url, 
                    headers=headers, 
                    timeout=timeout,
                    verify=False  
                )
                response.raise_for_status()
                
                # Check response content type
                content_type = response.headers.get('content-type', '').lower()
                if not content_type.startswith('image/'):
                    logger.warning(f"Response is not an image type: {content_type}")
                    continue
                
                # Parse image
                image = Image.open(BytesIO(response.content))
                logger.info(f"Successfully downloaded image: {url} (size: {image.size})")
                return image.convert('RGB')
                
            except requests.exceptions.RequestException as e:
                logger.warning(f"Failed to download image (attempt {attempt + 1}) {url}: {e}")
                if attempt < max_retries - 1:
                    # Wait longer before retry
                    retry_delay = self.anti_crawl.get_random_delay(2.0, 5.0)
                    logger.info(f"Waiting {retry_delay:.2f} seconds before retry...")
                    time.sleep(retry_delay)
                continue
            except Exception as e:
                logger.error(f"Error occurred while processing image {url}: {e}")
                break
        
        logger.error(f"Final failure to download image: {url}")
        return None

def get_md_files(input_dir):
    md_files = []  

    for filename in os.listdir(input_dir):
        if filename.endswith('.md'):
            md_files.append(filename)   
    if not md_files:
        logger.warning("No Markdown files found for processing")
        return []
    logger.debug(f'Found {len(md_files)} Markdown files to process')
    return md_files

def main():

    INPUT_DIR = "./docs"  
    OUTPUT_DIR = "./store/Vectorstore/img/clip"

    # Initialize components
    vector_store = CLIPVectorStore(db_path=OUTPUT_DIR)
    collection = vector_store.collection  

    # Get all filenames
    md_files = get_md_files(INPUT_DIR)  
    if not md_files:
        return

    # Build each chunk
    all_summary_data = []
    for filename in md_files:
        chunks = extract_chunks_from_markdown(filename, INPUT_DIR)
        all_summary_data.extend(chunks)
    
    # Deduplication: Remove duplicate images based on hash values
    original_count = len(all_summary_data)
    seen_hashes = set()
    unique_summary_data = []
    duplicate_count = 0
    
    for chunk in all_summary_data:
        if chunk.hash not in seen_hashes:
            seen_hashes.add(chunk.hash)
            unique_summary_data.append(chunk)
        else:
            duplicate_count += 1
    
    all_summary_data = unique_summary_data
    logger.info(f"Deduplication statistics: Original image count: {original_count}, Count after deduplication: {len(all_summary_data)}, Removed duplicate images: {duplicate_count}")
    
    # Initialize lists for batch processing
    embeddings_to_add = []
    documents_to_add = []
    metadatas_to_add = []
    ids_to_add = []
    
    # Process each chunk
    for i, chunk in enumerate(all_summary_data):
        # Download img
        image = vector_store.download_image(chunk.img_url)  
        if image is None:
            continue
            
        # Generate vector    
        vector = vector_store.encode_image(image)
        if vector is None:
            continue
            
        # Prepare data for batch insertion
        embeddings_to_add.append(vector.tolist())
        documents_to_add.append(chunk.alt_text or "")
        metadatas_to_add.append({
            "source_file": chunk.source_file,
            "img_url": chunk.img_url,
            "alt_text": chunk.alt_text,
            "hash": str(chunk.hash),
            "type": "img"
        })
        ids_to_add.append(str(i))
        
        logger.info(f"Processed image {i+1}/{len(all_summary_data)}: {chunk.img_url}")

    # Add all embeddings to ChromaDB at once
    if embeddings_to_add:
        collection.add(
            embeddings=embeddings_to_add,
            documents=documents_to_add,
            metadatas=metadatas_to_add,
            ids=ids_to_add
        )
        logger.info(f"Successfully added {len(embeddings_to_add)} embeddings to ChromaDB")
    
    # Save all chunk data to JSON file
    json_output_path = os.path.join(OUTPUT_DIR, "text_chunks_all.json")
    chunk_json_data = []
    
    for chunk_data in all_summary_data:
        chunk_json_data.append({
            "source_file": chunk_data.source_file,
            "img_url": chunk_data.img_url,
            "alt_text": chunk_data.alt_text,
            "hash": chunk_data.hash,
            "type": "img"
        })
    try:
        with open(json_output_path, 'w', encoding='utf-8') as f:
            json.dump(chunk_json_data, f, ensure_ascii=False, indent=4)
        logger.info(f"Successfully saved {len(chunk_json_data)} chunks to {json_output_path}")
    except Exception as e:
        logger.error(f"Error saving chunk data to JSON: {str(e)}")

if __name__ == "__main__":
    main()