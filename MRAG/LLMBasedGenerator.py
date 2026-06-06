"""
**LLM-based generator** for MRAMG-Bench (Yu et al., SIGIR'25): after retrieval, a text-only LLM
produces answers with Markdown image references.

Pipeline
--------
1. ``MRAGRetriever`` returns text segments with ``<PIC>`` placeholders and associated image lists.
2. ``_construct_prompt`` replaces each ``<PIC>`` with global ``<imgN>`` tags and fills the paper prompt template.
3. ``LLMGenerator`` produces Markdown containing ``![](imgN)``.
4. ``resolve_markdown_image_placeholders`` resolves ``imgN`` to real ``img_url`` values.
5. ``run`` returns answer strings; ``_save_hamrag_result`` writes disk output aligned with HamRAG format.

Module layout
-------------
- Persisted retrieval: reference images come only from ``retrieved_docs`` (same as ``MRAGRetriever.search``).
- Markdown image reference resolution in the answer.
- ``LLMBasedGenerator``: prompt construction, placeholder resolution, batched inference, and saving.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from tqdm import tqdm

from lib.milvus_keepalive import MilvusHeartbeatManager
from lib.SaveResult import save_hamrag_result
from lib.tool import LLMGenerator

logger = logging.getLogger(__name__)


class LLMBasedGenerator:
    """Retrieval → prompt (<PIC>→<imgN>) → LLM → resolve ``![](imgN)`` to real paths."""
    FAILED_ANSWER = "Failed to generate answer."

    PROMPT_TEMPLATE = """# Input
Query: {query}    
Context: {context}    
Image Caption: {captions}

# Task
Imagine you are an expert in handling multimodal input queries and producing coherent text-image responses. You will receive:
1. Query: The user query to be answered.
2. Contexts containing multiple images represented as placeholders <img>.    
- The input context follows the format: 
[context_1] <img1>, [context_2] <img2>, ...   
- Each [text_context_x] represents a pure text passage, while each <img> serves as a placeholder for an image.  
3. A set of image captions.   
- Each caption is sequentially aligned in a one-to-one correspondence with its respective image placeholder <img>.     
Your task is to answer the query based solely on the content of the context and input image information. Firstly, you should select appropriate images from the provided context (if none are suitable, you may choose not to include any). And then generate a mixed media response to the query, combining text and the selected images.    

# Requirements 
Ensure that your answer does not include any additional information outside the context.    
Image Insert: When inserting images, use Markdown image format `![](imgN)`, where you embed the image in the most appropriate point within the answer. Ensure that the images enhance the explanation, like when describing specific locations, historical events, or notable buildings.

# Output Format
Please output your answer in an interwoven text-image format, where you select images from the context and include them in the corresponding Markdown image format `![Image N Description](imgN)`. 

# Output Example
Doing household chores is a daily task that helps maintain a clean home. At the kitchen, dishes are neatly washed and placed in the drying rack, ready to be put away once they dry. 

![Dishes in the drying rack](img10) 

Similarly, in the living room, the sofa cushions are fluffed and arranged properly, creating a comfortable space for relaxation.

![Fluffed sofa cushions](img11)"""

    def __init__(
        self,
        retriever,
        top_k: int,
        dataset_name: str,
        generation_model: str = None,
    ):
        self.top_k = top_k
        self.dataset_name = dataset_name
        self.retriever = retriever
        self.generation_model_name = generation_model
        self.llm_generator: Optional[LLMGenerator] = None
        self.current_image_map: Dict[str, str] = {}
        self._milvus_heartbeat: Optional[MilvusHeartbeatManager] = None


    @staticmethod
    def _align_content_pics_to_images(content: str, images: List[Dict]) -> str:
        """Segments often lack ``<PIC>`` when the image lives in another chunk; if image metadata exists, append ``<PIC>`` at the segment end to align with ``images``."""
        n = len(images)
        if n == 0:
            return content
        k = content.count("<PIC>")
        if k >= n:
            return content
        return content.rstrip() + "\n" + "\n".join(["<PIC>"] * (n - k))

    def _construct_prompt(self, query: str, retrieved_docs: List[Dict]) -> tuple[str, Dict[str, str]]:
        """
        Replace each ``<PIC>`` in every doc with ``<img1>``, ``<img2>``, … and fill the paper template.
        Also populate ``current_image_map[<imgN>] = img_url`` for later ``![](imgN)`` resolution.
        """
        context_str_list: List[str] = []
        caption_str_list: List[str] = []

        global_img_id = 1
        current_image_map: Dict[str, str] = {}

        for i, doc in enumerate(retrieved_docs):
            content = self._align_content_pics_to_images(
                doc["content"], doc.get("images", [])
            )
            images = doc.get("images", [])
            current_doc_img_idx = 0
            parts = content.split("<PIC>")
            new_content = ""

            for part_idx, part in enumerate(parts):
                new_content += part
                if part_idx >= len(parts) - 1:
                    break
                if current_doc_img_idx < len(images):
                    img_info = images[current_doc_img_idx]
                    img_tag = f"<img{global_img_id}>"
                    new_content += img_tag
                    caption_text = (
                        img_info.get("content")
                        or img_info.get("alt_text")
                        or "No description"
                    )
                    caption_str_list.append(f"{img_tag}: {caption_text}")
                    current_image_map[img_tag] = img_info.get("img_url")
                    global_img_id += 1
                    current_doc_img_idx += 1

            context_str_list.append(f"[context_{i+1}] {new_content}")

        final_context = "\n".join(context_str_list)
        final_captions = "\n".join(caption_str_list)
        prompt = self.PROMPT_TEMPLATE.format(
            query=query, context=final_context, captions=final_captions
        )
        return prompt, current_image_map

    @staticmethod
    def resolve_markdown_image_placeholders(
        answer: str, image_placeholder_map: Dict[str, str]
    ) -> str:
        """Replace ``imgN`` in ``![alt](imgN)`` with the real URL from ``image_placeholder_map['<imgN>']``."""
        if not answer or not image_placeholder_map:
            return answer

        def repl(m: re.Match) -> str:
            alt, num = m.group(1), m.group(2)
            tag = f"<img{num}>"
            url = image_placeholder_map.get(tag)
            if not url:
                return m.group(0)
            return f"![{alt}]({url})"

        return re.sub(
            r"!\[([^\]]*)\]\(\s*img(\d+)\s*\)",
            repl,
            answer,
            flags=re.IGNORECASE,
        )


    def run(
        self,
        dataset_items: List[Dict[str, Any]],
        output_dir: str = "experiment_result",
        max_concurrency: int = 4,
    ) -> List[str]:

        if self.llm_generator is None:
            try:
                self.llm_generator = LLMGenerator(model_name=self.generation_model_name)
                logger.info(
                    f"Initialized LLMGenerator. model={self.generation_model_name}"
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
            for idx, item in tqdm(items_to_process, desc="Retrieving questions", unit="q"):
                question = item["Question"]
                doc_name = item.get("Doc_Name", "")
                filename = Path(doc_name).stem if doc_name else f"q_{idx}"

                print(f"Searching for: {question}...")
                results = self.retriever.search(question, top_k=self.top_k)
                if not results:
                    print("No results found.")
                    continue

                # Debug: 打印检索结果中每条 doc 的 images 概况
                total_imgs = sum(len(d.get("images") or []) for d in results)
                print(f"Found {len(results)} docs, total images={total_imgs}")
                for i, d in enumerate(results[:5]):
                    imgs = d.get("images") or []
                    urls = [x.get("img_url") for x in imgs if x.get("img_url")]
                    print(f"  doc[{i}] {d.get('source_file')} chunk={d.get('chunk_index')} images={len(imgs)} urls={urls[:3]}")
                if len(results) > 5:
                    print(f"  ... and {len(results)-5} more docs")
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

                print("Constructing prompt...")
                prompt, image_map = self._construct_prompt(question, results)

                print("LLM Generating Answer...")
                try:
                    raw_answer = self.llm_generator.generate_text(
                        system_prompt="", user_prompt=prompt
                    )
                except Exception as e:
                    logger.error(f"Failed to generate answer with LLMGenerator: {e}")
                    raw_answer = self.FAILED_ANSWER
                if not raw_answer or not raw_answer.strip():
                    raw_answer = self.FAILED_ANSWER

                final_answer = self.resolve_markdown_image_placeholders(
                    raw_answer, image_map
                )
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
                }
                save_hamrag_result(result_data, output_dir)
                logger.info(f"Results saved to {output_dir}/{filename}")
                return final_answer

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
