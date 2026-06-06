import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pymilvus import MilvusClient
from tqdm import tqdm

from config import DB_PATH
from lib.milvus_grpc_options import MILVUS_LITE_GRPC_OPTIONS
from lib.milvus_keepalive import MilvusHeartbeatManager
from lib.SaveResult import save_hamrag_result
from lib.tool import LLMGenerator, TextEmbedder

logger = logging.getLogger(__name__)


DEFAULT_SYSTEM_PROMPT = """Based on the retrieved text segments, image content, and their associated metadata sparse relevant to the user's question, generate content that conforms to the following Markdown format specification, while preserving the global logical sequence and contextual relationships.

The format is as follows:
# title

Text Paragraph 1 

![Image 1 Description](Image 1 Path)

Text Paragraph 2 

![Image 2 Description](Image 2 Path)
... 

Requirements:
    1. The output format should adapt to the content; the example format provided is for reference only.
    2. Include only content directly relevant to the question. Exclude unrelated explanations, background information, or context.
    3. Integrate text and image information seamlessly to maintain narrative flow.
    4. Use image URLs/Paths exactly as retrieved, and include only relevant images.
    5. Place images in positions that logically match the surrounding text, either before or after the related paragraph.
    6. Preserve the source context and relationships within the retrieved information.
    7. Prioritize higher-ranked content based on hybrid relevance scores; omit any low-scoring or marginally related content.
    8. Depending on the nature of the response, there can be multiple levels of subheadings."""


# (text_db_filename, text_collection, img_db_filename, img_collection)
_HAMRAG_MODE_DB: Dict[str, Tuple[str, str, str, str]] = {
    # Default HamRAG: context text + summary image vectors
    "0": ("ContextText2Vec.db", "ContextText2Vec", "SummaryImg2Vec.db", "SummaryImg2Vec"),
    # Ablations: fix the image encoder or text encoder and compare the remaining variants
    "5": ("SectionText2Vec.db", "SectionText2Vec", "SummaryImg2Vec.db", "SummaryImg2Vec"),
    "6": ("Paragraph2Vec.db", "Paragraph2Vec", "SummaryImg2Vec.db", "SummaryImg2Vec"),
    "7": ("ContextText2Vec.db", "ContextText2Vec", "SingleImg2Vec.db", "SingleImg2Vec"),
    "8": ("SectionText2Vec.db", "SectionText2Vec", "SingleImg2Vec.db", "SingleImg2Vec"),
    "9": ("Paragraph2Vec.db", "Paragraph2Vec", "SingleImg2Vec.db", "SingleImg2Vec"),
}


def _normalize_metadata(md: Any) -> dict:
    if md is None:
        return {}
    if isinstance(md, dict):
        return dict(md)
    if hasattr(md, "entity"):
        e = getattr(md, "entity", None)
        return dict(e) if isinstance(e, dict) and e else {}
    try:
        e = md.get("entity") if hasattr(md, "get") else None
        return dict(e) if isinstance(e, dict) and e else {}
    except (AttributeError, TypeError):
        return {}


def _prompt_metadata_text(md: Any) -> str:
    """LLM user-prompt line for text hits: source_file first, chunk index only (no duplicate body in metadata)."""
    try:
        if not isinstance(md, dict):
            return json.dumps({"value": str(md)}, ensure_ascii=False, sort_keys=True)
        obj = {
            "source_file": md.get("source_file", ""),
            "chunk position in document(1 = first chunk)": md.get("chunk_index"),
        }
        return json.dumps(obj, ensure_ascii=False)
    except Exception:
        return str(md)


def _prompt_metadata_image(md: Any) -> str:
    """LLM user-prompt line for image hits: source_file first, image segment index only."""
    try:
        if not isinstance(md, dict):
            return json.dumps({"value": str(md)}, ensure_ascii=False, sort_keys=True)
        obj = {
            "source_file": md.get("source_file", ""),
            "image position in document(0 = first image)": md.get("chunk_index"),
        }
        return json.dumps(obj, ensure_ascii=False)
    except Exception:
        return str(md)


def build_hamrag_user_prompt(
    question: str, text_results: List[Tuple], img_results: List[Tuple]
) -> str:
    """Build the full user prompt string sent to the LLM (retrieval context + question). Single source of truth."""
    parts: List[str] = []
    if text_results:
        parts.append("Relevant Text Context:\n")
        for i, (score, metadata, content, _, _) in enumerate(text_results):
            parts.append(
                f"[{i + 1}] (Score: {score:.4f})\nMetadata: {_prompt_metadata_text(metadata)}\nText: {content}\n\n"
            )
    if img_results:
        parts.append("Relevant Image Context:\n")
        for i, (score, metadata, content, _, _) in enumerate(img_results):
            img_url = metadata.get("img_url", "Unknown URL") if isinstance(metadata, dict) else "Unknown URL"
            parts.append(
                f"[{i + 1}] (Score: {score:.4f})\nMetadata: {_prompt_metadata_image(metadata)}\n"
                f"ImageURL: {img_url}\nDescription: {content}\n\n"
            )
    context_str = "".join(parts)
    return f"Question: {question}\n\nContext:\n{context_str}."


def _entity_from_hit(h: Any) -> Dict[str, Any]:
    """Resolve Milvus hit to a flat entity dict (dict hit['entity'], object .entity, or top-level fields)."""
    entity: Dict[str, Any] = {}
    if isinstance(h, dict):
        entity = h.get("entity") or {}
    if not entity and hasattr(h, "entity"):
        entity = getattr(h, "entity") or {}
    if not entity:
        try:
            e = h["entity"] if hasattr(h, "__getitem__") else None
            entity = dict(e) if isinstance(e, dict) and e else {}
        except (KeyError, TypeError):
            pass
    if not entity and isinstance(h, dict):
        entity = {k: v for k, v in h.items() if k not in ("id", "distance", "entity")}
    return dict(entity) if entity else {}


def _iter_milvus_hits(search_res: Any):
    """Flatten pymilvus client.search() return shape to individual hits."""
    batches = (
        search_res
        if isinstance(search_res, list)
        else list(search_res)
        if hasattr(search_res, "__iter__")
        else [search_res]
    )
    for hits in batches:
        yield from hits if isinstance(hits, (list, tuple)) else [hits]


def _safe_score_range(values: List[float]) -> Tuple[float, float, float]:
    """Return (min, max, range) with range at least 1.0 for division."""
    lo, hi = min(values), max(values)
    span = hi - lo if hi > lo else 1.0
    return lo, hi, span


class HamRAGGenerator:
    def __init__(
        self,
        mode: int,
        top_k: int,
        top_n: int,
        dense_weight: float,
        sparse_weight: float,
        dataset_name: str,
        generation_model: str = None,
    ):
        """
        dataset_name: dataset name under benchmark (e.g. "arxiv", "recipe", "wukong").
                      Used to resolve db_root as VectorDatabase/<dataset_name>.
        """
        self.mode = mode
        self.top_k = top_k
        self.top_n = top_n
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.system_prompt = DEFAULT_SYSTEM_PROMPT
        self.dataset_name = dataset_name
        self.db_root = str(DB_PATH / self.dataset_name)
        if not os.path.exists(self.db_root):
            raise SystemExit(f"Vector Database path does not exist: {self.db_root}")
        self.generation_model_name = generation_model

        cfg = _HAMRAG_MODE_DB.get(str(mode))
        if cfg:
            text_db_file, tc, img_db_file, ic = cfg
            # Full paths to Milvus local .db files (see _HAMRAG_MODE_DB for filenames)
            self.text_milvus_db_path = os.path.join(self.db_root, text_db_file)
            self.text_collection = tc
            self.img_milvus_db_path = os.path.join(self.db_root, img_db_file)
            self.img_collection = ic

        self.text_embedder: Optional[TextEmbedder] = None
        self.llm_generator: Optional[LLMGenerator] = None
        self._milvus_heartbeat: Optional[MilvusHeartbeatManager] = None

        try:
            self.text_embedder = TextEmbedder()
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            sys.exit(1)

    def init_milvus_client(self, db_path: str) -> MilvusClient:
        if not os.path.exists(db_path):
            logger.error(f"Vector database not found: {db_path}")
            print(
                "\n[ERROR] Vector database does not exist. "
                "Please run 'python Index.py' to create the vector database first, then run this script again.\n",
                file=sys.stderr,
            )
            sys.exit(1)
        try:
            client = MilvusClient(uri=db_path, grpc_options=MILVUS_LITE_GRPC_OPTIONS)
            logger.info(f"Connected to Milvus DB: {db_path}")
            return client
        except Exception as e:
            logger.error(f"Failed to connect to Milvus DB {db_path}: {e}")
            print(
                f"\n[ERROR] Failed to connect to vector database: {e}\n"
                "If the database is missing or corrupted, run 'python Index.py' to recreate it, then try again.\n",
                file=sys.stderr,
            )
            sys.exit(1)

    def _get_query_embeddings(self, question: str) -> Tuple[Optional[List[float]], Optional[Dict]]:
        if not self.text_embedder:
            logger.error("TextEmbedder is not initialized.")
            return None, None

        try:
            embeddings = self.text_embedder.get_vector(question, return_sparse=True)
            raw_dense = embeddings["dense_vecs"]
            if hasattr(raw_dense, "ndim") and raw_dense.ndim > 1:
                dense_vec = raw_dense[0].tolist()
            else:
                dense_vec = raw_dense.tolist() if hasattr(raw_dense, "tolist") else list(raw_dense)
            raw_sparse = embeddings["lexical_weights"]
            sparse_vec = raw_sparse[0] if isinstance(raw_sparse, list) and len(raw_sparse) > 0 else raw_sparse
            return dense_vec, sparse_vec
        except Exception as e:
            logger.error(f"Failed to generate embeddings for query: {e}")
            return None, None

    _TEXT_OUTPUT_FIELDS = ["content", "source_file", "chunk_index"]
    _IMG_OUTPUT_FIELDS = ["content", "source_file", "chunk_index", "img_url", "alt_text"]

    def _search_collection(
        self,
        client: MilvusClient,
        collection_name: str,
        dense_vec: List[float],
        sparse_vec: Dict,
        top_k: int,
        content_field: str = "content",
        output_fields: Optional[List[str]] = None,
    ) -> List[Tuple[float, Dict[str, Any], str, float, float]]:
        """
        Dense + sparse search, manual fusion with configurable weights.
        Returns: List of (combined_score, metadata, document_content, sparse_score, dense_score)
        """
        if not client:
            return []

        if not client.has_collection(collection_name):
            logger.warning(f"Collection {collection_name} not found in client.")
            return []

        of = output_fields or self._TEXT_OUTPUT_FIELDS
        limit = top_k * 5

        dense_results: List[Any] = []
        try:
            dense_res = client.search(
                collection_name=collection_name,
                data=[dense_vec],
                anns_field="dense",
                limit=limit,
                output_fields=of,
                search_params={"metric_type": "COSINE", "params": {}},
            )
            dense_results = list(_iter_milvus_hits(dense_res))
        except Exception as e:
            logger.error(f"Dense search failed for {collection_name}: {e}")

        sparse_results: List[Any] = []
        try:
            sparse_res = client.search(
                collection_name=collection_name,
                data=[sparse_vec],
                anns_field="sparse",
                limit=limit,
                output_fields=of,
                search_params={"metric_type": "IP", "params": {}},
            )
            sparse_results = list(_iter_milvus_hits(sparse_res))
        except Exception as e:
            logger.error(f"Sparse search failed for {collection_name}: {e}")

        combined_scores: Dict[Any, Dict[str, Any]] = {}
        all_dense_scores = [0.0]
        all_sparse_scores = [0.0]

        def _hit_id_distance(hit: Any) -> Tuple[Any, Any]:
            doc_id = hit["id"] if isinstance(hit, dict) else getattr(hit, "id", None)
            score = hit["distance"] if isinstance(hit, dict) else getattr(hit, "distance", 0.0)
            return doc_id, score

        for hit in dense_results:
            doc_id, score = _hit_id_distance(hit)
            entity = _entity_from_hit(hit)
            if isinstance(entity, dict) and doc_id is not None and not entity.get("hash"):
                entity["hash"] = str(doc_id)
            all_dense_scores.append(score)
            content = (entity or {}).get(content_field, "")
            combined_scores[doc_id] = {
                "dense_score": score,
                "sparse_score": 0.0,
                "metadata": entity,
                "content": content,
            }

        for hit in sparse_results:
            doc_id, score = _hit_id_distance(hit)
            entity = _entity_from_hit(hit)
            if isinstance(entity, dict) and doc_id is not None and not entity.get("hash"):
                entity["hash"] = str(doc_id)
            all_sparse_scores.append(score)
            content = (entity or {}).get(content_field, "")
            if doc_id in combined_scores:
                combined_scores[doc_id]["sparse_score"] = score
                # Keep non-empty hash/source metadata when one branch misses fields.
                if entity and not combined_scores[doc_id]["metadata"].get("hash"):
                    combined_scores[doc_id]["metadata"]["hash"] = entity.get("hash", "")
            else:
                combined_scores[doc_id] = {
                    "dense_score": 0.0,
                    "sparse_score": score,
                    "metadata": entity,
                    "content": content,
                }

        min_d, max_d, range_d = _safe_score_range(all_dense_scores)
        min_s, max_s, range_s = _safe_score_range(all_sparse_scores)

        fused_results: List[Tuple[float, Dict[str, Any], str, float, float]] = []
        for doc_id, data in combined_scores.items():
            norm_dense = (data["dense_score"] - min_d) / range_d
            norm_sparse = (data["sparse_score"] - min_s) / range_s
            final_score = (self.dense_weight * norm_dense) + (self.sparse_weight * norm_sparse)
            fused_results.append(
                (
                    final_score,
                    data["metadata"],
                    data["content"],
                    data["sparse_score"],
                    data["dense_score"],
                )
            )

        fused_results.sort(key=lambda x: x[0], reverse=True)
        return fused_results[:top_k]

    def hybrid_retrieval(self, question: str):
        """
        Retrieve from the configured text and image Milvus DBs (must run after run() wires clients).
        """
        if not getattr(self, "client_text", None) or not getattr(self, "client_img", None):
            logger.error("Milvus clients not initialized. Call run() first or init_milvus_client for text/img db.")
            return [], []
        dense_vec, sparse_vec = self._get_query_embeddings(question)
        if dense_vec is None or sparse_vec is None:
            return [], []

        text_results = self._search_collection(
            self.client_text,
            self.text_collection,
            dense_vec,
            sparse_vec,
            self.top_k,
            content_field="content",
            output_fields=self._TEXT_OUTPUT_FIELDS,
        )

        img_results = self._search_collection(
            self.client_img,
            self.img_collection,
            dense_vec,
            sparse_vec,
            self.top_n,
            content_field="content",
            output_fields=self._IMG_OUTPUT_FIELDS,
        )

        return text_results, img_results

    def _generate_answer(self, question: str, text_results: List[Tuple], img_results: List[Tuple]) -> str:
        user_prompt = build_hamrag_user_prompt(question, text_results, img_results)
        try:
            return self.llm_generator.generate_text(system_prompt=self.system_prompt, user_prompt=user_prompt)
        except Exception as e:
            logger.error(f"Failed to generate answer with LLMGenerator: {e}")
            return "Failed to generate answer."

    def _save_hamrag_result(self, result: Dict[str, Any], output_dir: str) -> None:
        save_hamrag_result(result, output_dir, mode=self.mode)

    def run(
        self,
        dataset_items: List[Dict[str, Any]],
        output_dir: str = "experiment_result",
        max_concurrency: int = 4,
    ) -> List[str]:
        """
        Run retrieval + generation per item; persist HamRAG markdown + eval JSON via _save_hamrag_result.
        """
        if self.llm_generator is None:
            try:
                self.llm_generator = LLMGenerator(model_name=self.generation_model_name)
                logger.info(f"Initialized LLMGenerator. model={self.generation_model_name}")
            except Exception as e:
                logger.error(f"Failed to initialize LLMGenerator: {e}")
                sys.exit(1)

        self.client_text = self.init_milvus_client(self.text_milvus_db_path)
        self.client_img = self.init_milvus_client(self.img_milvus_db_path)
        if self._milvus_heartbeat is None:
            self._milvus_heartbeat = MilvusHeartbeatManager(
                targets=[
                    (lambda: getattr(self, "client_text", None), lambda: self.text_collection),
                    (lambda: getattr(self, "client_img", None), lambda: self.img_collection),
                ]
            )
        self._milvus_heartbeat.start()

        answers: List[str] = []
        try:
            items_to_process = [(i, it) for i, it in enumerate(dataset_items, start=1) if "Question" in it]
            prepared_items: List[Dict[str, Any]] = []
            for idx, item in tqdm(items_to_process, desc="Retrieving questions", unit="q"):
                question = item["Question"]
                doc_name = item.get("Doc_Name", "")
                filename = Path(doc_name).stem if doc_name else f"q_{idx}"

                text_results, img_results = self.hybrid_retrieval(question)
                logger.info(f"Retrieved {len(text_results)} text chunks and {len(img_results)} image chunks.")
                prepared_items.append(
                    {
                        "idx": idx,
                        "item": item,
                        "question": question,
                        "filename": filename,
                        "text_results": text_results,
                        "img_results": img_results,
                    }
                )

            def _process_one(prepared: Dict[str, Any]) -> str:
                question = prepared["question"]
                filename = prepared["filename"]
                text_results = prepared["text_results"]
                img_results = prepared["img_results"]
                item = prepared["item"]

                answer = self._generate_answer(question, text_results, img_results)
                logger.info("Answer generated.")
                result_data = {
                    "question": question,
                    "generated_answer": answer,
                    "filename": filename,
                    "top_k": self.top_k,
                    "top_n": self.top_n,
                    "dense_weight": self.dense_weight,
                    "bm25_weight": self.sparse_weight,
                    "generation_model": self.generation_model_name,
                    "fused_text_results": text_results,
                    "fused_img_results": img_results,
                    "ground_true": item.get("Answer_Interleaved", ""),
                    "Image_Difficulty": item.get("Image_Difficulty", ""),
                    "Doc_Difficulty": item.get("Doc_Difficulty", ""),
                    "Reference_Documents": item.get("Reference_Documents", []),
                    "Reference_Images_Benchmark": item.get("Reference_Images", []),
                }
                self._save_hamrag_result(result_data, output_dir)
                logger.info(f"Results saved to {output_dir}/{filename}")
                return answer

            worker_count = max(1, int(max_concurrency))
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                futures = [executor.submit(_process_one, p) for p in prepared_items]
                for fut in tqdm(
                    as_completed(futures),
                    total=len(futures),
                    desc="Generating answers",
                    unit="q",
                ):
                    answers.append(fut.result())
        finally:
            self._milvus_heartbeat.stop()

        return answers
