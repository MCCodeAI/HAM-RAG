import os
import base64
import re
import json
import hashlib
import logging
import time
import threading
import numpy as np
from pymilvus import MilvusClient, DataType
from openai import OpenAI
from dataclasses import dataclass
from typing import List, Optional
from lib.tool import TextEmbedder
from lib.milvus_grpc_options import MILVUS_LITE_GRPC_OPTIONS
from config import SUMMARYConfig
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

logger = logging.getLogger(__name__)

@dataclass
class SingleImgSummaryData:
    source_file: str
    chunk_index: int
    img_url: str             
    alt_text: str                 
    h1_title: str
    h2_title: str
    h3_title: str
    summary_prompt: str       
    content: str   
    hash: str       

class SingleImg2Vec:
    def __init__(self,
                 model_path: str,
                 input_dir: str,
                 image_root_dir: str,
                 db_path: str = "VectorDatabase",
                 batch_size: int = 64,
                 collection_name: str = "SingleImg2Vec",
                 save_json_backup: bool = True,
                 milvus_insert_delay_sec: float = 0.05):

        if not image_root_dir or not str(image_root_dir).strip():
            raise ValueError("image_root_dir must be a non-empty string")

        self.batch_size = batch_size
        self.input_dir = input_dir
        self.save_json_backup = save_json_backup
        self.db_path = os.path.join(db_path, "SingleImg2Vec.db")
        self.collection_name = collection_name
        self.summaryconfig = SUMMARYConfig()
        self.image_root_dir = image_root_dir
        # Throttle insert to avoid Milvus Lite gRPC "too_many_pings" / ENHANCE_YOUR_CALM
        self.milvus_insert_delay_sec = milvus_insert_delay_sec
        
        # Milvus client + heartbeat to avoid idle connection triggering aggressive gRPC PINGs
        self._stop_heartbeat = threading.Event()
        self.heartbeat_thread = None
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.milvus_client = MilvusClient(
            uri=self.db_path, grpc_options=MILVUS_LITE_GRPC_OPTIONS
        )
        self._init_collection()
        self._start_heartbeat()
        
        # Initialize TextEmbedder
        try:
            self.embedding_model = TextEmbedder(model_path)
        except Exception:
            self.embedding_model = None

        self.client_summary = OpenAI(
            base_url=self.summaryconfig.SUMMARY_URL,
            api_key=self.summaryconfig.SUMMARY_API
        )

    def _init_collection(self):
        """Initialize Milvus collection"""
        if not self.milvus_client.has_collection(self.collection_name):
            schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=True)

            schema.add_field("id", DataType.VARCHAR, max_length=128, is_primary=True)
            schema.add_field("chunk_index", DataType.INT64)
            schema.add_field("source_file", DataType.VARCHAR, max_length=512) 
            schema.add_field("img_url", DataType.VARCHAR, max_length=1024)
            schema.add_field("alt_text", DataType.VARCHAR, max_length=2048)
            schema.add_field("content", DataType.VARCHAR, max_length=8192)
            

            schema.add_field("dense", DataType.FLOAT_VECTOR, dim=1024)
            schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
            
            index_params = self.milvus_client.prepare_index_params()
            index_params.add_index(field_name="dense", index_type="AUTOINDEX", metric_type="COSINE")
            index_params.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="IP")
            
            self.milvus_client.create_collection(collection_name=self.collection_name, schema=schema, index_params=index_params)

    def _heartbeat_task(self) -> None:
        """Background thread: light Milvus request every 8s to avoid idle gRPC PING burst."""
        while not self._stop_heartbeat.is_set():
            if self.milvus_client is not None:
                try:
                    self.milvus_client.has_collection(self.collection_name)
                except Exception:
                    pass
            self._stop_heartbeat.wait(timeout=8)

    def _start_heartbeat(self) -> None:
        if self.heartbeat_thread is None or not self.heartbeat_thread.is_alive():
            self._stop_heartbeat.clear()
            self.heartbeat_thread = threading.Thread(target=self._heartbeat_task, daemon=True)
            self.heartbeat_thread.start()

    def _ensure_milvus_client(self) -> None:
        """Recreate Milvus client if it was cleared (e.g. after GOAWAY) and restart heartbeat."""
        if self.milvus_client is not None:
            return
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.milvus_client = MilvusClient(
            uri=self.db_path, grpc_options=MILVUS_LITE_GRPC_OPTIONS
        )
        self._init_collection()
        self._start_heartbeat()

    def _filter_existing_hashes(self, chunks: List[SingleImgSummaryData]) -> List[SingleImgSummaryData]:
        """
        Incremental indexing helper:
        After we have collected and deduplicated all chunks for this run,
        check which hashes already exist in the current Milvus collection
        (by primary key `id`) and only keep truly new ones.
        """
        if not chunks:
            return []

        self._ensure_milvus_client()

        all_hashes = [c.hash for c in chunks]
        existing_ids = set()

        # Query in small batches to avoid over-long filter expressions
        batch_size = 512
        for i in range(0, len(all_hashes), batch_size):
            sub_hashes = all_hashes[i:i + batch_size]
            # Build `id in ["h1","h2",...]` style filter
            filter_expr = "id in [" + ",".join(f'"{h}"' for h in sub_hashes) + "]"
            try:
                results = self.milvus_client.query(
                    collection_name=self.collection_name,
                    filter=filter_expr,
                    output_fields=["id"],
                )
                for r in results:
                    _id = r.get("id")
                    if _id is not None:
                        existing_ids.add(_id)
            except Exception:
                # If query fails for any reason, fall back to not filtering further
                break

        if not existing_ids:
            return chunks

        return [c for c in chunks if c.hash not in existing_ids]

    def get_md_files(self) -> List[str]:
        md_files = []  
        if not os.path.exists(self.input_dir):
            return []
        for filename in os.listdir(self.input_dir):
            if filename.endswith('.md'):
                md_files.append(filename)

        if not md_files:
            return []

        # Sort markdown files in a stable numeric order, e.g. arxiv_0, arxiv_1, ...
        def _sort_key(name: str):
            base = os.path.splitext(name)[0]
            m = re.search(r"(\d+)", base)
            idx = int(m.group(1)) if m else -1
            prefix = re.sub(r"\d+", "", base)
            return (prefix, idx, name)

        return sorted(md_files, key=_sort_key)

    def extract_chunks_from_markdown(self, filename: str) -> List[SingleImgSummaryData]:
        input_path = os.path.join(self.input_dir, filename)
        try:
            with open(input_path, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                if not content:
                    return []
        except Exception:
            return []    

        # Regex to match all images within a single line
        # pattern = r'!\[([^\]]*?)\]\(\s*(<.*?>|[^)\s]+(?:\s[^)\s]+)*)\s*\)'
        # Modified to support nested brackets in alt text
        pattern = r'!\[(.*?)\]\(\s*(<.*?>|[^)\s]+(?:\s[^)\s]+)*)\s*\)'
        summary_chunks = []
        lines = content.split("\n")

        current_h1 = ""
        current_h2 = ""
        current_h3 = ""
        chunk_index = 0

        for line in lines:
            stripped = line.strip()

            # Update current heading context (hierarchical inheritance)
            if stripped.startswith("# "):
                current_h1 = stripped[2:].strip()
                current_h2 = ""
                current_h3 = ""
            elif stripped.startswith("## "):
                current_h2 = stripped[3:].strip()
                current_h3 = ""
            elif stripped.startswith("### "):
                current_h3 = stripped[4:].strip()

            # Find all images in the current line
            for match in re.finditer(pattern, line):
                chunk_index += 1
                alt_text = match.group(1).strip()
                img_url = match.group(2).strip('<>')

                # Build heading context for both prompt construction and hash calculation
                title_lines = []
                if current_h1:
                    title_lines.append(f"# {current_h1}")
                if current_h2:
                    title_lines.append(f"## {current_h2}")
                if current_h3:
                    title_lines.append(f"### {current_h3}")
                title_context = "\n".join(title_lines) if title_lines else "[No heading information available]"

                # Use sha256 over (titles + image url) to ensure a stable,
                # context-aware persistent ID: same image under different headings
                # will be treated as different entries.
                hash_input = f"{title_context}\n{img_url}"
                content_hash = hashlib.sha256(hash_input.encode('utf-8')).hexdigest()

                # System prompt that includes heading context
                summary_prompt = (
                    "You are given an image extracted from a markdown document.\n\n"
                    "The image appears under the following headings (from highest to lowest level):\n"
                    f"{title_context}\n\n"
                    "Your task:\n"
                    "1. Generate a short, clear, and informative English summary of the image.\n"
                    "2. Do not speculate beyond the visible content."
                )

                summary_chunks.append(SingleImgSummaryData(
                    source_file=filename,
                    chunk_index=chunk_index,
                    img_url=img_url,
                    alt_text=alt_text,
                    h1_title=current_h1,
                    h2_title=current_h2,
                    h3_title=current_h3,
                    summary_prompt=summary_prompt,
                    content='',
                    hash=content_hash
                ))
        return summary_chunks

    def _encode_image(self, image_path: str) -> str:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')

    def process_chunk_summary(self, chunk_data: SingleImgSummaryData) -> Optional[SingleImgSummaryData]:
        """Call the actual LLM to generate an image summary"""
        try:
            # Encode image to base64
            # Use the image_root_dir provided during initialization as the root directory, then concatenate img_url
            img_path = os.path.join(self.image_root_dir, chunk_data.img_url)
            base64_image = self._encode_image(img_path)

            # Build messages content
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
                                "url": f"data:image/jpeg;base64,{base64_image}",
                                "detail": "high"  
                            }
                        }
                    ]
                }
            ]
            
            # Use self.summaryconfig to get configuration
            response = self.client_summary.chat.completions.create(
                model=self.summaryconfig.SUMMARY_MODEL,
                messages=messages,
                max_tokens=self.summaryconfig.MAX_TOKEN,
                temperature=self.summaryconfig.TEMPERATURE,
                timeout=self.summaryconfig.TIMEOUT
            )

            summary = response.choices[0].message.content.strip()
            
            # Write summary back to chunk_data
            chunk_data.content = summary
            return chunk_data

        except Exception as e:
            # Log detailed error output to debug SUMMARY model call failures.
            err_msg = f"[SingleImg2Vec] LLM summary failed for {chunk_data.img_url}: {repr(e)}"
            try:
                # Most OpenAI client exceptions expose a ``response`` object.
                resp = getattr(e, "response", None)
                if resp is not None:
                    err_msg += f" | status={getattr(resp, 'status_code', None)} body={getattr(resp, 'text', None)}"
            except Exception:
                pass
            print(err_msg)
            return None

    def save_chunks_to_json(self, all_chunk_data: List[SingleImgSummaryData]):
        # Save JSON backup to disk
        json_output_path = os.path.join(os.path.dirname(self.db_path), "SingleImg2Vec.json")
        os.makedirs(os.path.dirname(json_output_path), exist_ok=True)
        
        chunk_json_data = []
        for chunk_data in all_chunk_data:
            # Only save to JSON when the summary has been successfully generated
            if chunk_data.content:
                chunk_json_data.append({
                    "source_file": chunk_data.source_file,
                    "chunk_index": chunk_data.chunk_index,  
                    "img_url": chunk_data.img_url,
                    "alt_text": chunk_data.alt_text,
                    "h1_title": chunk_data.h1_title,
                    "h2_title": chunk_data.h2_title,
                    "h3_title": chunk_data.h3_title,
                    "content": chunk_data.content,
                    "hash": chunk_data.hash,
                    "type": "image"
                })
        
        try:
            with open(json_output_path, 'w', encoding='utf-8') as f:
                json.dump(chunk_json_data, f, ensure_ascii=False, indent=4)
        except Exception:
            pass

    def process_and_insert_batch(self, batch_chunks: List[SingleImgSummaryData]):
        """Main pipeline: receive a batch -> generate summaries -> generate vectors -> insert into DB"""
        if not batch_chunks:
            return

        # 1. Generate summaries concurrently (IO bound)
        valid_chunks = []
        with ThreadPoolExecutor(max_workers=32) as executor:
            futures = {executor.submit(self.process_chunk_summary, chunk): chunk for chunk in batch_chunks}
            for future in tqdm(as_completed(futures), total=len(futures), desc="SingleImg2Vec: summarizing images", leave=False):
                try:
                    res = future.result()
                    # process_chunk_summary returns None on failure, so we must check here
                    if res and res.content: 
                        valid_chunks.append(res)
                except Exception as e:
                    logger.error(f"Failed to retrieve future result: {e}")

        if not valid_chunks:
            return
        
        # 2. Batch-generate embeddings (compute bound)
        contents = [chunk.content for chunk in valid_chunks]
        try:
            embeddings = self.embedding_model.get_vector(contents, return_sparse=True)
            dense_vecs = embeddings['dense_vecs']
            sparse_vecs = embeddings['lexical_weights']
            if hasattr(dense_vecs, 'tolist'):
                dense_vecs = dense_vecs.tolist()
        except Exception:
            return

        # 3. Assemble data and insert into Milvus
        data_to_insert = []
        for i, chunk in enumerate(valid_chunks):
            entry = {
                "id": chunk.hash,
                "dense": dense_vecs[i],
                "sparse": sparse_vecs[i],
                "source_file": chunk.source_file,
                "chunk_index": chunk.chunk_index,
                "img_url": chunk.img_url,
                "alt_text": chunk.alt_text,
                "h1_title": chunk.h1_title or "",
                "h2_title": chunk.h2_title or "",
                "h3_title": chunk.h3_title or "",
                "content": chunk.content,
                "type": "image"
            }
            data_to_insert.append(entry)

        # 4. Insert into Milvus (ensure client exists; recreate if previously cleared after GOAWAY)
        self._ensure_milvus_client()
        try:
            self.milvus_client.insert(collection_name=self.collection_name, data=data_to_insert)
        except Exception:
            self.milvus_client = None
            self._ensure_milvus_client()
            try:
                self.milvus_client.insert(collection_name=self.collection_name, data=data_to_insert)
            except Exception:
                pass
        if self.milvus_insert_delay_sec > 0:
            time.sleep(self.milvus_insert_delay_sec)

    def run(self, force_reset: bool = False):
        md_files = self.get_md_files()

        if not md_files:
            print(f"[SingleImg2Vec] No markdown files found under {self.input_dir}")
            return

        # Optional: drop and rebuild collection for a clean reindex
        if force_reset and self.milvus_client.has_collection(self.collection_name):
            self.milvus_client.drop_collection(self.collection_name)
            self._init_collection()

        all_summary_data = []
        for filename in tqdm(md_files, desc="SingleImg2Vec: scanning markdown for images"):
            chunks = self.extract_chunks_from_markdown(filename)
            all_summary_data.extend(chunks)

        print(f"[SingleImg2Vec] total image occurrences: {len(all_summary_data)}")
        # 2. Deduplicate by hash within this run
        seen_hashes = set()
        unique_summary_data = []
        for chunk in all_summary_data:
            if chunk.hash not in seen_hashes:
                seen_hashes.add(chunk.hash)
                unique_summary_data.append(chunk)
        print(f"[SingleImg2Vec] unique images after in-run dedup: {len(unique_summary_data)}")

        # 3. Incremental check against existing Milvus collection:
        #    only keep chunks whose hash is not yet in the vector DB.
        unique_summary_data = self._filter_existing_hashes(unique_summary_data)
        print(f"[SingleImg2Vec] new images to index after DB check: {len(unique_summary_data)}")

        if not unique_summary_data:
            # Nothing new to index; stop heartbeat and optionally exit early.
            self._stop_heartbeat.set()
            if self.save_json_backup:
                # Still write an empty JSON file so downstream tooling can detect "no new data".
                self.save_chunks_to_json([])
            return

        # 4. Process in batches through the pipeline
        current_batch = []

        for chunk in tqdm(unique_summary_data, desc="SingleImg2Vec: processing image batches"):
            current_batch.append(chunk)
            
            if len(current_batch) >= self.batch_size:
                self.process_and_insert_batch(current_batch)
                current_batch = [] 

        # 5. Process remaining data
        if current_batch:
            self.process_and_insert_batch(current_batch)

        self._stop_heartbeat.set()

        # Save JSON backup (only chunks that have been successfully processed)
        if self.save_json_backup:
            # Note: unique_summary_data may contain chunks that failed to generate content;
            # save_chunks_to_json itself has filtering logic inside.
            self.save_chunks_to_json(unique_summary_data)
