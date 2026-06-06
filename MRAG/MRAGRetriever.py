import json
import os
import hashlib
from typing import List, Dict, Any, Optional
from pymilvus import MilvusClient
from lib.tool import TextEmbedder
from lib.milvus_grpc_options import MILVUS_LITE_GRPC_OPTIONS


def _normalize_image_hash_list(raw: Any) -> List[str]:
    """将文本实体中的 image_hashes 规范为 str 列表（兼容 list / JSON 字符串 / 单 hash 字符串）。"""
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if x is not None and str(x).strip()]
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        if s.startswith("["):
            try:
                j = json.loads(s)
                if isinstance(j, list):
                    return [str(x).strip() for x in j if x is not None and str(x).strip()]
            except json.JSONDecodeError:
                pass
        return [s]
    return []


class MRAGRetriever: 

    def __init__(self, embedding_model_path: str, db_root: str):
        """
        MRAG Retriever:
        - Connects to text DB (FixedSizeText2Vec.db) and image DB (ClipImg2Vec.db)
        - Loads BGE-M3 text encoder for query embedding
        """
        # Basic configuration
        self.embedding_model_path = str(embedding_model_path)
        self.db_root = str(db_root)
        # Collection names are fixed by MRAGIndexer
        self.text_collection = "FixedSizeText2Vec"
        self.img_collection = "ClipImg2Vec"

        self.text_db_path = os.path.join(self.db_root, "FixedSizeText2Vec.db")
        self.img_db_path = os.path.join(self.db_root, "ClipImg2Vec.db")


        if not os.path.exists(self.text_db_path) or not os.path.exists(self.img_db_path):
            print(
                "\n[ERROR] MRAGRetriever: Vector database not found.\n"
                f"  Expected text DB : {self.text_db_path}\n"
                f"  Expected image DB: {self.img_db_path}\n"
                "Please run 'python Index.py' to build the vector databases first, "
                "then run MRAG experiments again.\n"
            )
            raise SystemExit(1)

        # 3) 连接文本库与图像库
        try:
            self.milvus_client_text = MilvusClient(
                uri=self.text_db_path, grpc_options=MILVUS_LITE_GRPC_OPTIONS
            )
            self.milvus_client_img = MilvusClient(
                uri=self.img_db_path, grpc_options=MILVUS_LITE_GRPC_OPTIONS
            )
        except Exception as e:
            print(
                f"\n[ERROR] MRAGRetriever: Failed to connect Milvus clients: {e}\n"
                "If the database is missing or corrupted, please rebuild it with 'python Index.py'.\n"
            )
            raise

        # 4) 加载文本嵌入模型（BGE-M3），用于查询编码
        try:
            print(f"Loading embedding model from {self.embedding_model_path}...")
            self.embedding_model = TextEmbedder()
            print("Embedding model loaded successfully.")
        except Exception as e:
            print(
                f"Failed to load TextEmbedder model from {self.embedding_model_path}: {e}"
            )
            raise SystemExit(1) # It is critical for retrieval

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:

        print(f"Retrieving for query: '{query}'")

        # --- 1) Encode Query: BGE-M3 dense embedding (paper Sec. 5.1) ---
        output = self.embedding_model.model.encode(
            [query],
            return_dense=True,
            return_sparse=False,
        )
        query_dense = output["dense_vecs"][0]

        # --- 2) Dense Search in text collection ---
        # image_hashes 为 dynamic 字段，存于 $meta；需显式请求 "$meta" 才能拿到
        text_output_fields = ["id", "source_file", "content", "chunk_index", "$meta"]
        results = self.milvus_client_text.search(
            collection_name=self.text_collection,
            data=[query_dense],
            anns_field="dense",
            limit=top_k * 5,
            output_fields=text_output_fields,
            search_params={"metric_type": "COSINE", "params": {}},
        )

        if not results or len(results[0]) == 0:
            return []

        # --- 3) Deduplicate by content fingerprint ---
        unique_results: List[Dict[str, Any]] = []
        seen_content_hashes = set()

        for hit in results[0]:
            entity = hit["entity"]
            content = entity.get("content", "") or ""

            # Hash over raw content to avoid near-duplicate texts being counted多次
            content_fingerprint = hashlib.sha256(content.encode("utf-8")).hexdigest()
            if content_fingerprint in seen_content_hashes:
                continue
            seen_content_hashes.add(content_fingerprint)

            # --- 4) Image metadata hydration from image collection ---
            # MRAGIndexer：文本行 id=内容 hash；图行 parent_text_hash=所属 chunk 的 id。
            # image_hashes 为 dynamic 字段，可能未被 search 返回；优先用 parent_text_hash 查图（不依赖 $meta）。
            retrieved_images: List[Dict[str, Any]] = []
            seen_image_ids: set = set()

            def _append_img_rows(rows: Optional[List[Dict[str, Any]]]) -> None:
                if not rows:
                    return
                for img in rows:
                    iid = img.get("id")
                    if iid is not None and iid in seen_image_ids:
                        continue
                    if iid is not None:
                        seen_image_ids.add(iid)
                    retrieved_images.append(
                        {
                            "hash": img.get("id"),
                            "id": img.get("id"),
                            "source_file": img.get("source_file"),
                            "img_url": img.get("img_url"),
                            "alt_text": img.get("alt_text"),
                            "context": img.get("context"),
                            "content": img.get("content"),
                            "chunk_index": img.get("chunk_index"),
                            "score": 0.0,
                        }
                    )

            img_fields = [
                "id",
                "source_file",
                "img_url",
                "alt_text",
                "context",
                "content",
                "chunk_index",
            ]

            # 主路径：按 parent_text_hash 查图，索引器已写入该字段，不依赖 dynamic 的 image_hashes
            text_chunk_id = entity.get("id")
            if text_chunk_id:
                try:
                    expr = f'parent_text_hash == "{text_chunk_id}"'
                    img_res = self.milvus_client_img.query(
                        collection_name=self.img_collection,
                        filter=expr,
                        output_fields=img_fields,
                    )
                    _append_img_rows(img_res)
                except Exception as e:
                    print(
                        f"Warning: Failed parent_text_hash lookup for {entity.get('source_file')} chunk {entity.get('chunk_index')}: {e}"
                    )

            # 若 parent_text_hash 未查到，回退到 image_hashes（需 $meta）
            if not retrieved_images:
                meta = entity.get("$meta")
                img_hashes_raw = meta.get("image_hashes") if isinstance(meta, dict) else None
                if img_hashes_raw is None:
                    img_hashes_raw = entity.get("image_hashes")
                img_hashes = _normalize_image_hash_list(img_hashes_raw)
                if img_hashes:
                    try:
                        hashes_str = ", ".join([f'"{h}"' for h in img_hashes])
                        expr = f"id in [{hashes_str}]"
                        img_res = self.milvus_client_img.query(
                            collection_name=self.img_collection,
                            filter=expr,
                            output_fields=img_fields,
                        )
                        _append_img_rows(img_res)
                    except Exception as e:
                        print(
                            f"Warning: Failed to retrieve images for hashes {img_hashes}: {e}"
                        )

            # Assemble final result object (HamRAG-compatible fields)
            unique_results.append(
                {
                    "score": hit["distance"],
                    "text_id": entity["id"],
                    "content": content,
                    "source_file": entity.get("source_file"),
                    "chunk_index": entity.get("chunk_index"),
                    "images": retrieved_images,
                }
            )

            if len(unique_results) >= top_k:
                break

        return unique_results

