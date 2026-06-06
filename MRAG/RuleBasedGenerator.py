"""
MRAMG-Bench（Yu et al., SIGIR'25）中的 **Rule-based Generator**：检索后由纯文本 LLM 生成答案，
再通过 BLEU + BGE-M3 语义相似度做句子-图片匹配，插入图文混合答案。

流程概览
--------
1. MRAGRetriever 返回带文本与图片的文档。
2. LLM 基于纯文本上下文生成纯文本答案。
3. 句子切分 + 候选图片描述 → BLEU + BGE-M3 混合相似度 → 二分图最大权匹配。
4. 在答案中插入 [Visual Insert: img_path] 占位符。
5. run 返回答案列表；_save_hamrag_result 落盘（与 HamRAG 结果格式对齐）。

参考 LLMBasedGenerator / MLLMBasedGenerator 结构，直接由 experiment.py 调用，内置保存逻辑。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import networkx as nx
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from tqdm import tqdm

from lib.milvus_keepalive import MilvusHeartbeatManager
from lib.SaveResult import save_hamrag_result
from lib.tool import LLMGenerator

logger = logging.getLogger(__name__)


class RuleBasedGenerator:
    """
    检索 → LLM 纯文本生成 → 句子-图片混合相似度匹配 → 插入 [Visual Insert] 占位符。
    结构与 LLMBasedGenerator / MLLMBasedGenerator 对齐，由 experiment.py 直接调用。
    """

    SYSTEM_PROMPT = """
        # Task
        Imagine you are a text QA expert, skilled in delivering contextually relevant answers. You will receive:    
        1. Query.   
        2. Contexts. 

        Your task is to answer the query based solely on the content of the context. 

        # Requirements     
        Ensure that your answer does not include any additional information outside the context. Please note that your answer should be in pure text format.

        # Output Format     
        Provide the answer in pure text format. Do not include any information beyond what is contained in the context.
    """
    FAILED_ANSWER = "Failed to generate answer."

    def __init__(
        self,
        retriever,
        top_k: int,
        dataset_name: str,
        generation_model: Optional[str] = None,
        lambda_val: float = 0.6,
        alpha_threshold: float = 0.4,
        beta_threshold: float = 0.7,
        matching_mode: str = "graph",
    ):
        self.retriever = retriever
        self.top_k = top_k
        self.dataset_name = dataset_name
        self.generation_model_name = generation_model
        self.lambda_val = lambda_val
        self.alpha_threshold = alpha_threshold
        self.beta_threshold = beta_threshold
        if matching_mode not in {"max_similarity", "graph"}:
            raise ValueError("matching_mode must be 'max_similarity' or 'graph'")
        self.matching_mode = matching_mode
        self.llm_generator: Optional[LLMGenerator] = None
        self._milvus_heartbeat: Optional[MilvusHeartbeatManager] = None

        try:
            nltk.data.find("tokenizers/punkt")
        except LookupError:
            nltk.download("punkt")
        try:
            nltk.data.find("tokenizers/punkt_tab")
        except LookupError:
            nltk.download("punkt_tab")

    def _calculate_edge_weight(self, sentence: str, img_desc: str) -> float:
        """
        计算句子与图片描述的混合相似度：
        w = λ * BLEU + (1-λ) * Semantic
        若 BLEU ≤ α 且 Semantic ≤ β 则返回 0。
        """
        smooth = SmoothingFunction().method1
        ref_tokens = nltk.word_tokenize(img_desc.lower())
        cand_tokens = nltk.word_tokenize(sentence.lower())

        if not ref_tokens or not cand_tokens:
            bleu_score = 0.0
        else:
            bleu_score = sentence_bleu(
                [ref_tokens], cand_tokens, weights=(1, 0, 0, 0), smoothing_function=smooth
            )

        embeddings = self.retriever.embedding_model.model.encode(
            [sentence, img_desc],
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )["dense_vecs"]

        vec_s = embeddings[0]
        vec_i = embeddings[1]
        norm_s = np.linalg.norm(vec_s)
        norm_i = np.linalg.norm(vec_i)

        if norm_s == 0 or norm_i == 0:
            semantic_score = 0.0
        else:
            semantic_score = np.dot(vec_s, vec_i) / (norm_s * norm_i)

        if bleu_score <= self.alpha_threshold and semantic_score <= self.beta_threshold:
            return 0.0

        weight = self.lambda_val * bleu_score + (1 - self.lambda_val) * semantic_score
        return weight

    def _generate_one(
        self, query: str, retrieved_docs: List[Dict[str, Any]]
    ) -> Tuple[str, Dict[str, Any]]:
        """
        单次生成：纯文本 LLM → 句子-图片匹配 → 带 [Visual Insert] 的答案。
        Returns (final_answer, meta).
        """
        context_texts = []
        candidate_images = []

        for i, doc in enumerate(retrieved_docs):
            content = doc.get("content", "")
            clean_content = content.replace("<PIC>", "")
            context_texts.append(f"[Context {i+1}]: {clean_content}")

            if doc.get("images"):
                for img in doc["images"]:
                    _img_text = (img.get("content") or img.get("alt_text") or "").strip()
                    candidate_images.append(
                        {
                            "id": f"IMG_{len(candidate_images)}",
                            "img_url": img.get("img_url"),
                            "alt_text": img.get("alt_text", ""),
                            "context": img.get("context", ""),
                            "content": img.get("content", ""),
                            "text_for_match": _img_text,
                            "chunk_index": img.get("chunk_index"),
                        }
                    )

        full_context_str = "\n\n".join(context_texts)
        prompt = f"{self.SYSTEM_PROMPT}\n\nQuery: {query}\nContexts:\n{full_context_str}"

        pure_answer = self.llm_generator.generate_text(
            system_prompt="", user_prompt=prompt
        )
        sentences = nltk.sent_tokenize(pure_answer)

        if not candidate_images:
            return pure_answer, {
                "pipeline": "rule",
                "pure_text_answer": pure_answer,
                "matching_mode": self.matching_mode,
                "candidate_images": [],
                "insertions": [],
            }

        num_sentences = len(sentences)
        num_images = len(candidate_images)
        weight_matrix = [[0.0 for _ in range(num_images)] for _ in range(num_sentences)]

        for s_idx, sent in enumerate(sentences):
            for img_idx, img in enumerate(candidate_images):
                w = self._calculate_edge_weight(sent, img["text_for_match"])
                weight_matrix[s_idx][img_idx] = w

        insertion_map: Dict[int, List[Tuple[str, str]]] = {}

        if self.matching_mode == "max_similarity":
            for img_idx, img in enumerate(candidate_images):
                best_s = None
                best_w = 0.0
                for s_idx in range(num_sentences):
                    w = weight_matrix[s_idx][img_idx]
                    if w > best_w:
                        best_w = w
                        best_s = s_idx
                if best_s is not None and best_w > 0.0:
                    alt = (img.get("alt_text") or "").strip() or img["img_url"]
                    insertion_map.setdefault(best_s, []).append(
                        (img["img_url"], alt)
                    )
        else:
            G = nx.Graph()
            for s_idx in range(num_sentences):
                for img_idx, img in enumerate(candidate_images):
                    w = weight_matrix[s_idx][img_idx]
                    if w > 0.0:
                        G.add_edge(f"SENT_{s_idx}", img["id"], weight=w)

            if G.number_of_edges() > 0:
                matches = nx.max_weight_matching(G, maxcardinality=False)
                for u, v in matches:
                    if u.startswith("SENT_"):
                        s_node, i_node = u, v
                    else:
                        s_node, i_node = v, u
                    s_idx = int(s_node.split("_")[1])
                    matched_img = next(
                        img for img in candidate_images if img["id"] == i_node
                    )
                    alt = (matched_img.get("alt_text") or "").strip() or matched_img["img_url"]
                    insertion_map.setdefault(s_idx, []).append(
                        (matched_img["img_url"], alt)
                    )

        final_output_parts: List[str] = []
        for i, sent in enumerate(sentences):
            clean_sent = sent.strip()
            if clean_sent:
                final_output_parts.append(clean_sent)
            if i in insertion_map:
                for img_url, alt in insertion_map[i]:
                    # Keep exactly one blank line before and after each image.
                    final_output_parts.append("")
                    final_output_parts.append(f"![{alt}]({img_url})")
                    final_output_parts.append("")

        # Remove duplicate blank lines introduced by consecutive images.
        normalized_parts: List[str] = []
        for part in final_output_parts:
            if part == "" and normalized_parts and normalized_parts[-1] == "":
                continue
            normalized_parts.append(part)

        # Do not add extra blank lines between normal text blocks.
        final_answer = "\n".join(normalized_parts).strip()

        insertions = [
            {
                "sentence_index": s_idx,
                "sentence": sentences[s_idx],
                "img_urls": [url for url, _ in insertion_map[s_idx]],
            }
            for s_idx in sorted(insertion_map.keys())
        ]

        meta = {
            "pipeline": "rule",
            "pure_text_answer": pure_answer,
            "matching_mode": self.matching_mode,
            "candidate_images": [
                {
                    "id": c["id"],
                    "img_url": c.get("img_url"),
                    "alt_text": c.get("alt_text", ""),
                    "context": c.get("context", ""),
                    "content": c.get("content", ""),
                    "chunk_index": c.get("chunk_index"),
                }
                for c in candidate_images
            ],
            "insertions": insertions,
        }
        return final_answer, meta

    def run(
        self,
        dataset_items: List[Dict[str, Any]],
        output_dir: str = "experiment_result",
        max_concurrency: int = 4,
    ) -> List[str]:
        """遍历 dataset_items，检索 → 生成 → 保存，与 LLMBasedGenerator / MLLMBasedGenerator 接口一致。"""
        if self.llm_generator is None:
            try:
                self.llm_generator = LLMGenerator(model_name=self.generation_model_name)
                logger.info(
                    f"Initialized LLMGenerator for Rule-based. model={self.generation_model_name}"
                )
            except Exception as e:
                logger.error(f"Failed to initialize LLMGenerator: {e}")
                sys.exit(1)

        if self._milvus_heartbeat is None:
            self._milvus_heartbeat = MilvusHeartbeatManager(
                targets=[
                    (
                        lambda: getattr(self.retriever, "milvus_client_text", None),
                        lambda: getattr(self.retriever, "text_collection", None),
                    ),
                    (
                        lambda: getattr(self.retriever, "milvus_client_img", None),
                        lambda: getattr(self.retriever, "img_collection", None),
                    ),
                ]
            )
        self._milvus_heartbeat.start()

        answers: List[str] = []
        try:
            items_to_process = [
                (i, it) for i, it in enumerate(dataset_items, start=1) if "Question" in it
            ]
            prepared_items: List[Dict[str, Any]] = []
            for idx, item in tqdm(
                items_to_process, desc="Rule-based retrieval", unit="q"
            ):
                question = item["Question"]
                doc_name = item.get("Doc_Name", "")
                filename = Path(doc_name).stem if doc_name else f"q_{idx}"

                print(f"Searching for: {question}...")
                results = self.retriever.search(question, top_k=self.top_k)
                if not results:
                    print("No results found.")
                    continue
                prepared_items.append(
                    {
                        "idx": idx,
                        "item": item,
                        "question": question,
                        "filename": filename,
                        "results": results,
                    }
                )

            def _process_one(prepared: Dict[str, Any]) -> str:
                question = prepared["question"]
                filename = prepared["filename"]
                results = prepared["results"]
                item = prepared["item"]

                print("Rule-based generating...")
                try:
                    final_answer, meta = self._generate_one(question, results)
                except Exception as e:
                    logger.error(f"Failed to generate answer with RuleBasedGenerator: {e}")
                    final_answer = self.FAILED_ANSWER
                    meta = {
                        "pipeline": "rule",
                        "pure_text_answer": self.FAILED_ANSWER,
                        "matching_mode": self.matching_mode,
                        "candidate_images": [],
                        "insertions": [],
                        "error": str(e),
                    }
                if not final_answer or not final_answer.strip():
                    final_answer = self.FAILED_ANSWER

                result_data = {
                    "question": question,
                    "generated_answer": final_answer,
                    "filename": filename,
                    "top_k": self.top_k,
                    "generation_model": self.generation_model_name,
                    "retrieved_docs": results,
                    "ground_true": item.get("Answer_Interleaved", ""),
                    "Image_Difficulty": item.get("Image_Difficulty", ""),
                    "Doc_Difficulty": item.get("Doc_Difficulty", ""),
                    "Reference_Documents": item.get("Reference_Documents", []),
                    "Reference_Images_Benchmark": item.get("Reference_Images", []),
                    "mrag_trace": meta,
                }
                save_hamrag_result(result_data, output_dir, use_rule_parse_use_images=True)
                logger.info(f"Results saved to {output_dir}/{filename}")
                return final_answer

            worker_count = max(1, int(max_concurrency))
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                futures = [executor.submit(_process_one, p) for p in prepared_items]
                for fut in tqdm(
                    as_completed(futures),
                    total=len(futures),
                    desc="Rule-based generation",
                    unit="q",
                ):
                    answers.append(fut.result())
        finally:
            self._milvus_heartbeat.stop()

        return answers
