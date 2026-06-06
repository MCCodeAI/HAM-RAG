import os
import glob
import re
import gc
import time
import threading
from typing import List, Tuple
from tqdm import tqdm
import json
import sys
from pymilvus import MilvusClient, DataType
import hashlib
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from dataclasses import dataclass, field

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib.tool import ClipEmbedder, TextEmbedder
from lib.milvus_grpc_options import MILVUS_LITE_GRPC_OPTIONS


@dataclass
class ClipImg2VecData:
    source_file: str
    chunk_index: int
    img_url: str
    alt_text: str
    context: str
    content: str
    parent_text_hash: str
    hash: str


@dataclass
class FixedSizeText2VecData:
    source_file: str
    chunk_index: int
    content: str                          
    hash: str
    image_hashes: List[str] = field(default_factory=list)

class MRAGIndexer:
    def __init__(
        self,
        clip_model_path: str,
        embedding_model_path: str, 
        input_dir: str,
        db_path: str = "VectorDatabase",
        batch_size: int = 64,         
        img_collection_name: str = "ClipImg2Vec",
        text_collection_name: str = "FixedSizeText2Vec",
        save_json_backup: bool = True,
        milvus_insert_delay_sec: float = 0.05,
    ):
        self.clip_model_path = clip_model_path
        self.embedding_model_path = embedding_model_path
        self.input_dir = input_dir
        self.db_root = db_path
        self.batch_size = batch_size 
        self.img_collection_name = img_collection_name
        self.text_collection_name = text_collection_name
        self.save_json_backup = save_json_backup
        self.milvus_insert_delay_sec = milvus_insert_delay_sec

        # MRAMG-Bench §6.1: SentenceSplitter with chunk size 256 (LlamaIndex: 256 tokens)
        self._sentence_splitter = SentenceSplitter(chunk_size=256, chunk_overlap=0)

        # Initialize Milvus Clients
        try:
            os.makedirs(self.db_root, exist_ok=True)

            # Text and image collections are stored in separate local DB files,
            # each named after its collection.
            self.text_db_path = os.path.join(self.db_root, f"{self.text_collection_name}.db")
            self.img_db_path = os.path.join(self.db_root, f"{self.img_collection_name}.db")

            self.milvus_client_text = MilvusClient(
                uri=self.text_db_path, grpc_options=MILVUS_LITE_GRPC_OPTIONS
            )
            self.milvus_client_img = MilvusClient(
                uri=self.img_db_path, grpc_options=MILVUS_LITE_GRPC_OPTIONS
            )

            self._init_collection()

            # Milvus heartbeat to avoid idle gRPC "too_many_pings" / ENHANCE_YOUR_CALM (like SummaryImg2Vec)
            self._stop_heartbeat = threading.Event()
            self.heartbeat_thread = None
            self._start_heartbeat()
        except Exception as e:
            print(f"Failed to initialize Milvus clients: {e}")
            raise e

        # Initialize TextEmbedder
        try:
            print(f"Loading embedding model from {self.embedding_model_path}...")
            self.embedding_model = TextEmbedder(self.embedding_model_path)
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Failed to load TextEmbedder model from {self.embedding_model_path}: {e}")
            self.embedding_model = None

        # Initialize ClipEmbedder
        try:
            print(f"Loading clip model from {self.clip_model_path}...")
            self.clipembedding_model = ClipEmbedder(model_path=self.clip_model_path)
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Failed to load ClipEmbedder model from {self.clip_model_path}: {e}")
            self.clipembedding_model = None

    def _filter_existing_text_entries(self, text_data: List[FixedSizeText2VecData]) -> List[FixedSizeText2VecData]:
        """
        Incremental indexing helper for text collection:
        Given all fixed-size text chunks produced in this run, check which hashes
        already exist as primary keys in the Milvus text collection, and only
        keep truly new chunks.
        """
        if not text_data:
            return []

        self._ensure_milvus_clients()
        all_hashes = [t.hash for t in text_data]
        existing_ids = set()
        batch_size = 512

        for i in range(0, len(all_hashes), batch_size):
            sub_hashes = all_hashes[i:i + batch_size]
            filter_expr = "id in [" + ",".join(f'"{h}"' for h in sub_hashes) + "]"
            try:
                results = self.milvus_client_text.query(
                    collection_name=self.text_collection_name,
                    filter=filter_expr,
                    output_fields=["id"],
                )
                for r in results:
                    _id = r.get("id")
                    if _id is not None:
                        existing_ids.add(_id)
            except Exception:
                # If any query fails, stop further filtering and leave remaining chunks untouched.
                break

        if not existing_ids:
            return text_data

        return [t for t in text_data if t.hash not in existing_ids]

    def _filter_existing_image_entries(self, img_data: List[ClipImg2VecData]) -> List[ClipImg2VecData]:
        """
        Incremental indexing helper for image collection:
        Filter out images whose hash is already present as primary key in the
        Milvus image collection.
        """
        if not img_data:
            return []

        self._ensure_milvus_clients()
        all_hashes = [img.hash for img in img_data]
        existing_ids = set()
        batch_size = 512

        for i in range(0, len(all_hashes), batch_size):
            sub_hashes = all_hashes[i:i + batch_size]
            filter_expr = "id in [" + ",".join(f'"{h}"' for h in sub_hashes) + "]"
            try:
                results = self.milvus_client_img.query(
                    collection_name=self.img_collection_name,
                    filter=filter_expr,
                    output_fields=["id"],
                )
                for r in results:
                    _id = r.get("id")
                    if _id is not None:
                        existing_ids.add(_id)
            except Exception:
                break

        if not existing_ids:
            return img_data

        return [img for img in img_data if img.hash not in existing_ids]

    def _init_collection(self):
        """
        Initialize Milvus collections (supporting MRAMG bidirectional indexing structure).
        """

        # Text Collection: fixed-size text chunks with BGE-M3 dense vectors
        if not self.milvus_client_text.has_collection(self.text_collection_name):
            print(f"Creating Text Collection: {self.text_collection_name}")
            schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=True)
            schema.add_field("id", DataType.VARCHAR, max_length=128, is_primary=True)
            schema.add_field("source_file", DataType.VARCHAR, max_length=512)
            schema.add_field("content", DataType.VARCHAR, max_length=16384)
            schema.add_field("chunk_index", DataType.INT64)
            schema.add_field("dense", DataType.FLOAT_VECTOR, dim=1024)

            index_params = self.milvus_client_text.prepare_index_params()
            index_params.add_index(
                field_name="dense",
                index_type="IVF_FLAT",
                metric_type="COSINE",
            )

            self.milvus_client_text.create_collection(
                collection_name=self.text_collection_name,
                schema=schema,
                index_params=index_params,
            )

        # Image Collection: CLIP embeddings and basic metadata
        if not self.milvus_client_img.has_collection(self.img_collection_name):
            print(f"Creating Image Collection: {self.img_collection_name}")
            schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=True)
            schema.add_field("id", DataType.VARCHAR, max_length=128, is_primary=True)
            schema.add_field("source_file", DataType.VARCHAR, max_length=512)
            schema.add_field("img_url", DataType.VARCHAR, max_length=1024)
            schema.add_field("parent_text_hash", DataType.VARCHAR, max_length=128)
            schema.add_field("alt_text", DataType.VARCHAR, max_length=2048)
            schema.add_field("context", DataType.VARCHAR, max_length=8192)
            schema.add_field("content", DataType.VARCHAR, max_length=8192)
            schema.add_field("chunk_index", DataType.INT64)
            # CLIP image embeddings from the configured model are 768-dimensional
            schema.add_field("dense", DataType.FLOAT_VECTOR, dim=768)

            index_params = self.milvus_client_img.prepare_index_params()
            index_params.add_index(
                field_name="dense",
                index_type="IVF_FLAT",
                metric_type="COSINE",
            )

            self.milvus_client_img.create_collection(
                collection_name=self.img_collection_name,
                schema=schema,
                index_params=index_params,
            )

    def _heartbeat_task(self) -> None:
        """Background thread: light Milvus requests every 8s to avoid idle gRPC PING burst."""
        while not self._stop_heartbeat.is_set():
            if self.milvus_client_text is not None:
                try:
                    self.milvus_client_text.has_collection(self.text_collection_name)
                except Exception:
                    pass
            if self.milvus_client_img is not None:
                try:
                    self.milvus_client_img.has_collection(self.img_collection_name)
                except Exception:
                    pass
            self._stop_heartbeat.wait(timeout=8)

    def _start_heartbeat(self) -> None:
        if self.heartbeat_thread is None or not self.heartbeat_thread.is_alive():
            self._stop_heartbeat.clear()
            self.heartbeat_thread = threading.Thread(target=self._heartbeat_task, daemon=True)
            self.heartbeat_thread.start()

    def _ensure_milvus_clients(self) -> None:
        """Recreate Milvus clients if cleared (e.g. after GOAWAY) and restart heartbeat."""
        recreated = False
        if self.milvus_client_text is None:
            self.milvus_client_text = MilvusClient(
                uri=self.text_db_path, grpc_options=MILVUS_LITE_GRPC_OPTIONS
            )
            recreated = True
        if self.milvus_client_img is None:
            self.milvus_client_img = MilvusClient(
                uri=self.img_db_path, grpc_options=MILVUS_LITE_GRPC_OPTIONS
            )
            recreated = True
        if recreated:
            self._init_collection()
        self._start_heartbeat()

    def _resolve_image_path(self, img_url: str) -> str:
        """
        Resolve image path for CLIP encoding.
        - If img_url is absolute, return as-is.
        - Otherwise, treat it as relative to the parent directory of input_dir
          (i.e., the benchmark/<sub_name>/ root).
        """
        if os.path.isabs(img_url):
            return img_url
        # input_dir: benchmark/<sub_name>/source_docs
        subclass_root = os.path.dirname(self.input_dir)
        return os.path.join(subclass_root, img_url)

    def process_and_split_documents(self) -> Tuple[List[FixedSizeText2VecData], List[ClipImg2VecData]]:
        """
        Read all markdown files under input_dir, replace inline images with <PIC> placeholders,
        split text with LlamaIndex SentenceSplitter (chunk_size=256, §6.1), and align image metadata.

        Returns:
            text_data: List of FixedSizeText2VecData
            img_data : List of ClipImg2VecData
        """
        text_data: List[FixedSizeText2VecData] = []
        img_data: List[ClipImg2VecData] = []

        # Collect all markdown files
        md_files = sorted(glob.glob(os.path.join(self.input_dir, "*.md")))
        if not md_files:
            print(f"[MRAGIndexer] No markdown files found under {self.input_dir}")
            return text_data, img_data

        img_pattern = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<url>[^)]+)\)")

        for file_path in tqdm(md_files, desc="Processing MRAG documents"):
            filename = os.path.basename(file_path)
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    raw = f.read()

                # Normalize markdown newlines to reduce formatting-only breaks:
                # - unify Windows/Mac line endings
                # - collapse 3+ consecutive blank lines into a maximum of 2
                raw = raw.replace("\r\n", "\n").replace("\r", "\n")
                raw = re.sub(r"\n{3,}", "\n\n", raw)
            except Exception as e:
                print(f"[MRAGIndexer] Failed to read {file_path}: {e}")
                continue

            # Build a single text string with <PIC> placeholders and record image occurrences
            full_text_parts: List[str] = []
            image_occurrences = []  # list of (char_pos, ClipImg2VecData index in img_data)
            file_image_hashes: List[str] = []  # 本文件内全部图片 id，见下
            cursor = 0

            # Simple character-window context size for captions (around each image)
            context_window = 200

            for m in img_pattern.finditer(raw):
                start, end = m.span()
                # Append text before image
                full_text_parts.append(raw[cursor:start])

                # Position of this <PIC> in concatenated string
                current_len = sum(len(p) for p in full_text_parts)
                # Append placeholder
                full_text_parts.append("<PIC>")

                # 1) 原始 Alt 文本
                raw_alt = (m.group("alt") or "").strip()

                # 2) 前后上下文片段（字符级窗口）
                before_ctx = raw[max(0, start - context_window) : start]
                after_ctx = raw[end : end + context_window]
                before_ctx = before_ctx.strip()
                after_ctx = after_ctx.strip()

                ctx_str = " ".join(p for p in [before_ctx, after_ctx] if p)
                img_url = (m.group("url") or "").strip()

                # Full string for CLIP / retrieval semantics (English labels)
                combined = (
                    f"Image caption: {raw_alt}. Surrounding text: {ctx_str}"
                ).strip()
                if len(combined) > 8192:
                    combined = combined[:8192]

                # Create image record with temporary chunk_index and parent_text_hash
                img_hash = hashlib.sha256(
                    f"{img_url}|{combined}".encode("utf-8")
                ).hexdigest()
                img_record = ClipImg2VecData(
                    source_file=filename,
                    chunk_index=-1,
                    img_url=img_url,
                    alt_text=raw_alt,
                    context=ctx_str,
                    content=combined,
                    parent_text_hash="",
                    hash=img_hash,
                )
                img_data.append(img_record)
                image_occurrences.append((current_len, len(img_data) - 1))
                file_image_hashes.append(img_record.hash)

                cursor = end

            # Append remaining tail text
            full_text_parts.append(raw[cursor:])
            full_text = "".join(full_text_parts)
            if not full_text.strip():
                continue

            # 2) Split with SentenceSplitter (chunk_size=256, §6.1); map <PIC> by char offset
            #
            # 重要：切分后 <PIC> 往往只落在「某一个」chunk 里，向量检索命中的 top-k 多半是「不含 <PIC>」
            # 的纯文本段，导致检索结果既无 <PIC> 也无 image_hashes。此处将「本文件全部图片」的 hash
            # 挂到该文件的每一个文本 chunk，使任一段落命中时都能在图库中解析出同一文档内的图片。
            nodes = self._sentence_splitter.get_nodes_from_documents(
                [Document(text=full_text)]
            )
            for chunk_index, node in enumerate(nodes):
                start = node.start_char_idx
                end = node.end_char_idx
                content = node.get_content()

                image_hashes: List[str] = list(file_image_hashes)

                text_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()

                text_chunk = FixedSizeText2VecData(
                    source_file=filename,
                    chunk_index=chunk_index,
                    content=content,
                    image_hashes=image_hashes,
                    hash=text_hash,
                )
                text_data.append(text_chunk)

                for char_pos, img_idx in image_occurrences:
                    if start <= char_pos < end:
                        img_data[img_idx].chunk_index = chunk_index
                        img_data[img_idx].parent_text_hash = text_hash

        return text_data, img_data

    def _embed_and_save_texts(self, text_data: List[FixedSizeText2VecData]) -> None:
        """
        Encode text chunks with BGE-M3 and insert into the text collection.
        """
        if not self.embedding_model:
            print("[MRAGIndexer] Text embedding model is not initialized. Skipping text indexing.")
            return

        total = len(text_data)
        for i in range(0, total, self.batch_size):
            batch = text_data[i : i + self.batch_size]
            contents = [t.content for t in batch]

            try:
                emb_output = self.embedding_model.get_vector(contents, return_sparse=False)
            except Exception as e:
                print(f"[MRAGIndexer] Failed to encode text batch {i}: {e}")
                continue

            dense_vecs = emb_output
            if hasattr(dense_vecs, "tolist"):
                dense_vecs = dense_vecs.tolist()

            insert_rows = []
            for j, t in enumerate(batch):
                if j >= len(dense_vecs):
                    break
                insert_rows.append(
                    {
                        "id": t.hash,
                        "source_file": t.source_file,
                        "content": t.content,
                        "image_hashes": t.image_hashes,
                        "chunk_index": t.chunk_index,
                        "dense": dense_vecs[j],
                    }
                )

            if not insert_rows:
                continue

            try:
                self._ensure_milvus_clients()
                self.milvus_client_text.insert(self.text_collection_name, insert_rows)
            except Exception as e:
                print(f"[MRAGIndexer] Failed to insert text batch {i}: {e}")
                # Best-effort retry: recreate client (e.g. after GOAWAY) and re-insert once
                try:
                    self.milvus_client_text = None
                    self._ensure_milvus_clients()
                    self.milvus_client_text.insert(self.text_collection_name, insert_rows)
                    print(f"[MRAGIndexer] Retried and succeeded inserting text batch {i}.")
                except Exception as e2:
                    print(f"[MRAGIndexer] Retry failed for text batch {i}: {e2}")

            if self.milvus_insert_delay_sec > 0:
                time.sleep(self.milvus_insert_delay_sec)

    def _embed_and_save_images(self, img_data: List[ClipImg2VecData]) -> None:
        """
        Encode images with CLIP and insert into the image collection.
        """
        if not self.clipembedding_model:
            print("[MRAGIndexer] CLIP model is not initialized. Skipping image indexing.")
            return

        total = len(img_data)
        for i in range(0, total, self.batch_size):
            batch = img_data[i : i + self.batch_size]
            # Resolve image paths for CLIP
            img_paths = [self._resolve_image_path(img.img_url) for img in batch]

            try:
                emb_output = self.clipembedding_model.get_image_vector(img_paths)
            except Exception as e:
                print(f"[MRAGIndexer] Failed to encode image batch {i}: {e}")
                continue

            if emb_output.size == 0:
                continue

            dense_vecs = emb_output
            if hasattr(dense_vecs, "tolist"):
                dense_vecs = dense_vecs.tolist()

            insert_rows = []
            for j, img in enumerate(batch):
                if j >= len(dense_vecs):
                    break
                insert_rows.append(
                    {
                        "id": img.hash,
                        "source_file": img.source_file,
                        "img_url": img.img_url,
                        "parent_text_hash": img.parent_text_hash,
                        "alt_text": img.alt_text,
                        "context": img.context,
                        "content": img.content,
                        "chunk_index": img.chunk_index,
                        "dense": dense_vecs[j],
                    }
                )

            if not insert_rows:
                continue

            try:
                self._ensure_milvus_clients()
                self.milvus_client_img.insert(self.img_collection_name, insert_rows)
            except Exception as e:
                print(f"[MRAGIndexer] Failed to insert image batch {i}: {e}")
                # Best-effort retry: recreate client (e.g. after GOAWAY) and re-insert once
                try:
                    self.milvus_client_img = None
                    self._ensure_milvus_clients()
                    self.milvus_client_img.insert(self.img_collection_name, insert_rows)
                    print(f"[MRAGIndexer] Retried and succeeded inserting image batch {i}.")
                except Exception as e2:
                    print(f"[MRAGIndexer] Retry failed for image batch {i}: {e2}")

            if self.milvus_insert_delay_sec > 0:
                time.sleep(self.milvus_insert_delay_sec)

    def run(self, force_reset: bool = False):
        """
        Execute the full indexing pipeline.
        :param force_reset: whether to drop existing collections and rebuild (to avoid primary-key conflicts)
        """
        print("=== Starting MRAG Indexing ===")
        
        # --- 0. Optional: reset collections when force_reset=True ---
        if force_reset:
            print("force_reset=True: Dropping existing collections to rebuild...")
            if self.milvus_client_text.has_collection(self.text_collection_name):
                self.milvus_client_text.drop_collection(self.text_collection_name)
                print(f"Dropped {self.text_collection_name}")
            
            if self.milvus_client_img.has_collection(self.img_collection_name):
                self.milvus_client_img.drop_collection(self.img_collection_name)
                print(f"Dropped {self.img_collection_name}")
            
            # Reinitialize empty collections
            self._init_collection()

        # --- 1. Process documents and split into chunks ---
        # Note: text_data may consume a lot of memory for large corpora
        text_data, img_data = self.process_and_split_documents()

        if not text_data and not img_data:
            print("No data found. Exiting.")
            self._stop_heartbeat.set()
            return

        # --- 2. Insert into text collection ---
        if text_data:
            # Incremental filtering: keep only text chunks whose hash does not
            # already exist in the text collection.
            text_data = self._filter_existing_text_entries(text_data)
            if not text_data:
                print("All text chunks already indexed; skipping text insertion.")
            else:
                # Optional: JSON backup of text rows before vector DB insert
                if self.save_json_backup:
                    try:
                        json_dir = self.db_root
                        os.makedirs(json_dir, exist_ok=True)
                        # JSON filename follows the collection name
                        text_json_path = os.path.join(json_dir, f"{self.text_collection_name}.json")
                        with open(text_json_path, "w", encoding="utf-8") as f:
                            json.dump(
                                [
                                    {
                                        "source_file": t.source_file,
                                        "content": t.content,
                                        "hash": t.hash,
                                        "image_hashes": t.image_hashes,
                                        "chunk_index": t.chunk_index,
                                        "type": "fixed_text",
                                    }
                                    for t in text_data
                                ],
                                f,
                                ensure_ascii=False,
                                indent=4,
                            )
                        print(f"Saved text JSON backup to {text_json_path}")
                    except Exception as e:
                        print(f"Failed to save text JSON backup: {e}")

                self._embed_and_save_texts(text_data)
                
                # Optimization: release text data memory after insertion, to avoid OOM when processing images
                del text_data
                gc.collect() 
                print("Text data memory released.")

        # --- 3. Insert into image collection ---
        if img_data:
            # Incremental filtering for images as well
            img_data = self._filter_existing_image_entries(img_data)
            if not img_data:
                print("All images already indexed; skipping image insertion.")
            else:
                # Optional: save JSON backup describing image-side data that will be written into the vector DB
                if self.save_json_backup:
                    try:
                        json_dir = self.db_root
                        os.makedirs(json_dir, exist_ok=True)
                        img_json_path = os.path.join(json_dir, f"{self.img_collection_name}.json")
                        with open(img_json_path, "w", encoding="utf-8") as f:
                            json.dump(
                                [
                                    {
                                        "source_file": img.source_file,
                                        "img_url": img.img_url,
                                        "hash": img.hash,
                                        "parent_text_hash": img.parent_text_hash,
                                        "alt_text": img.alt_text,
                                        "context": img.context,
                                        "content": img.content,
                                        "chunk_index": img.chunk_index,
                                        "type": "clip_image",
                                    }
                                    for img in img_data
                                ],
                                f,
                                ensure_ascii=False,
                                indent=4,
                            )
                        print(f"Saved image JSON backup to {img_json_path}")
                    except Exception as e:
                        print(f"Failed to save image JSON backup: {e}")

                self._embed_and_save_images(img_data)

                # Release image data memory after insertion
                del img_data
                gc.collect()
                print("Image data memory released.")

        # Stop heartbeat thread before closing clients
        self._stop_heartbeat.set()

        # Explicitly close Milvus clients so that background gRPC threads can shut down cleanly
        try:
            if hasattr(self, "milvus_client_text") and self.milvus_client_text is not None:
                self.milvus_client_text.close()
        except Exception:
            pass
        try:
            if hasattr(self, "milvus_client_img") and self.milvus_client_img is not None:
                self.milvus_client_img.close()
        except Exception:
            pass