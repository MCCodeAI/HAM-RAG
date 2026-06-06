"""
MRAMG-Bench（Yu et al., SIGIR'25）中的 **MLLM-based Generator**：检索后经 CLIP 图像重排序，
由多模态 LLM 看图生成含 Markdown 图片的答案。

流程概览
--------
1. `MRAGRetriever` 返回带文本与图片的文档。
2. `_rank_images_with_clip`：用 ClipEmbedder 对查询与候选图做相似度排序，取 Top-N。
3. `_construct_prompt`：将 Top-N 图片对应的上下文与 Caption 填入 Prompt 模板。
4. `LLMGenerator.generate_text`：传入 prompt + 图片路径（经 VL 侧尺寸约束预处理），生成含 `![](imgN)` 的 Markdown。
5. `resolve_markdown_image_placeholders`：把 `imgN` 解析为真实 `img_url`。
6. `run` 返回答案列表；`_save_hamrag_result` 落盘（与 HamRAG 结果格式对齐）。

模块结构
--------
- 参考 LLMBasedGenerator：批量推理、保存、占位符解析
- 差异：MLLM 分支引入 CLIP 重排序与真实图像输入
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import math
import os
import warnings
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from PIL import Image
from tqdm import tqdm

from config import DATA_DIR
from lib.milvus_keepalive import MilvusHeartbeatManager
from lib.SaveResult import save_hamrag_result
from lib.tool import ClipEmbedder, LLMGenerator

logger = logging.getLogger(__name__)


class MLLMBasedGenerator:
    FAILED_ANSWER = "Failed to generate answer."
    # 传给 VL / MLLM 前的统一约束：等比例缩小，不放大；合规原图不写临时文件
    VL_MAX_SIDE = 1024
    VL_MAX_PIXELS = 786432


    PROMPT_TEMPLATE = """# Input
Query: {query} 
Context: {context} 
Image Caption: {captions}

# Task
Imagine you are an expert in handling multimodal input queries and producing coherent text-image responses.
You will receive: 
1. Query: The user query to be answered.
2. Contexts. 
3. A set of images.
4. A set of image captions. 
- Each caption is sequentially aligned in a one-to-one correspondence with its respective input image.

Your task is to answer the query based solely on the content of the context and input image information. Firstly, you should visually and textually understand the images based on the given images and image captions to select appropriate images from the input images (if none are suitable, you may choose not to include any). Next, based on the provided contexts and query, generate a multi-modal answer combining text and the selected images. 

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
        generation_model: Optional[str] = None,
        clip_model_path: Union[str, ClipEmbedder, None] = None,
        top_n_images: int = 10,
        clip_use_fp16: bool = False,
    ):
        self.top_k = top_k
        self.dataset_name = dataset_name
        self.retriever = retriever
        self.generation_model_name = generation_model
        # 即使单张图经 VL 预处理缩小，多图仍可能显著提高视觉 token 与调用成本；若关注费用/上下文，可考虑减小 top_n_images。
        self.top_n_images = top_n_images
        self.llm_generator: Optional[LLMGenerator] = None

        if isinstance(clip_model_path, ClipEmbedder):
            self.clip_embedder = clip_model_path
        else:
            self.clip_embedder = ClipEmbedder(
                model_path=clip_model_path, use_fp16=clip_use_fp16
            )

        self.current_image_map: Dict[str, str] = {}
        self._milvus_heartbeat: Optional[MilvusHeartbeatManager] = None

    def _resolve_image_path(self, img_url: str) -> str:
        """将相对路径 image/xxx.jpg 解析为 benchmark/<dataset_name>/image/xxx.jpg。"""
        if not img_url:
            return img_url
        if os.path.isabs(img_url) and os.path.isfile(img_url):
            return img_url
        resolved = Path(DATA_DIR) / self.dataset_name / img_url
        if resolved.is_file():
            return str(resolved)
        return img_url  # 无法解析时返回原值

    @staticmethod
    def _vl_target_wh(w0: int, h0: int) -> Tuple[int, int]:
        """
        计算传给 VL 的目标宽高：已合规则返回 (w0,h0)；否则按最长边与总像素约束等比例缩小（不放大）。
        """
        if w0 <= 0 or h0 <= 0:
            return (w0, h0)
        max_side = max(w0, h0)
        pixels = w0 * h0
        if max_side <= MLLMBasedGenerator.VL_MAX_SIDE and pixels <= MLLMBasedGenerator.VL_MAX_PIXELS:
            return (w0, h0)
        scale_by_side = MLLMBasedGenerator.VL_MAX_SIDE / float(max_side)
        scale_by_pixels = math.sqrt(
            MLLMBasedGenerator.VL_MAX_PIXELS / float(pixels)
        )
        scale = min(scale_by_side, scale_by_pixels, 1.0)
        tw = max(1, int(w0 * scale))
        th = max(1, int(h0 * scale))
        return (tw, th)

    def _prepare_one_vl_image(self, src_path: str) -> Tuple[str, Optional[str]]:
        """
        为 VL 调用准备单张图片路径。无需缩放时返回原路径且 tmp 为 None；否则写入临时文件并返回临时路径。
        打开失败或非文件则回退原路径，避免整批中断。
        """
        if not src_path or not str(src_path).strip():
            return (src_path, None)
        if not os.path.isfile(src_path):
            logger.warning("VL prep: file missing, using path as-is: %s", src_path)
            return (src_path, None)

        old_max = getattr(Image, "MAX_IMAGE_PIXELS", None)
        try:
            Image.MAX_IMAGE_PIXELS = 200_000_000
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                warnings.simplefilter("ignore", UserWarning)
                pil = Image.open(src_path)
                pil.load()
        except Exception as e:
            logger.warning(
                "VL prep: open failed for %s, fallback original path: %s",
                src_path,
                e,
            )
            return (src_path, None)
        finally:
            if old_max is not None:
                Image.MAX_IMAGE_PIXELS = old_max

        try:
            w0, h0 = pil.size
            tw, th = self._vl_target_wh(w0, h0)
            if (tw, th) == (w0, h0):
                pil.close()
                return (src_path, None)
            rgb = pil.convert("RGB")
            pil.close()
            resized = rgb.resize((tw, th), Image.Resampling.LANCZOS)
            fd, tmp_path = tempfile.mkstemp(
                prefix="hamrag_vl_", suffix=".png", dir=None
            )
            os.close(fd)
            try:
                resized.save(tmp_path, format="PNG")
            except Exception as e:
                logger.warning(
                    "VL prep: save temp failed for %s, fallback original: %s",
                    src_path,
                    e,
                )
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                return (src_path, None)
            return (tmp_path, tmp_path)
        except Exception as e:
            logger.warning(
                "VL prep: resize failed for %s, fallback original path: %s",
                src_path,
                e,
            )
            try:
                pil.close()
            except Exception:
                pass
            return (src_path, None)

    def _rank_images_with_clip(
        self, query: str, candidate_images: List[Dict]
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Returns:
            selected: top-N image dicts (each includes clip_rerank_score)
            all_ranked: all valid candidates sorted by clip_rerank_score descending
        """
        if not candidate_images:
            return [], []

        pil_images = []
        valid_candidates = []
        for img_info in candidate_images:
            path = img_info.get("img_url")
            if not path:
                continue
            resolved_path = self._resolve_image_path(path)
            try:
                image = Image.open(resolved_path).convert("RGB")
                pil_images.append(image)
                valid_candidates.append(img_info)
            except Exception as e:
                print(f"Warning: Could not load image {resolved_path} for CLIP scoring: {e}")

        if not valid_candidates:
            return [], []

        try:
            text_vec = self.clip_embedder.get_text_vector(query)
            image_vecs = self.clip_embedder.get_image_vector(pil_images)

            if image_vecs.size == 0:
                fallback = [dict(c) for c in valid_candidates[: self.top_n_images]]
                for row in fallback:
                    row.setdefault("clip_rerank_score", 0.0)
                    row["clip_rerank_note"] = "fallback_no_vectors"
                return fallback, fallback

            scores = (text_vec @ image_vecs.T).flatten()

            scored_candidates = []
            for i, score in enumerate(scores):
                row = dict(valid_candidates[i])
                row["clip_rerank_score"] = float(score)
                scored_candidates.append(row)

            scored_candidates.sort(key=lambda x: x["clip_rerank_score"], reverse=True)
            selected = scored_candidates[: self.top_n_images]
            print(
                f"CLIP Reranking: Selected top {len(selected)} from {len(valid_candidates)} images."
            )
            return selected, scored_candidates

        except Exception as e:
            print(f"CLIP processing failed: {e}")
            fallback = [dict(c) for c in valid_candidates[: self.top_n_images]]
            for row in fallback:
                row.setdefault("clip_rerank_score", 0.0)
                row["clip_rerank_note"] = "fallback_no_clip_score"
            return fallback, fallback

    def _construct_prompt(
        self, query: str, retrieved_docs: List[Dict], selected_images: List[Dict]
    ) -> tuple[str, Dict[str, str]]:
        """构造 Prompt：上下文 + Top-N 图片 Caption，并填充 current_image_map。"""
        context_str_list: List[str] = []
        caption_str_list: List[str] = []
        current_image_map: Dict[str, str] = {}

        for i, doc in enumerate(retrieved_docs):
            clean_content = doc["content"].replace("<PIC>", "")
            context_str_list.append(f"[context_{i+1}] {clean_content.strip()}")

        for i, img_info in enumerate(selected_images):
            img_id = f"<img{i+1}>"
            caption = (
                img_info.get("content")
                or img_info.get("alt_text")
                or "No description"
            )
            caption_str_list.append(f"{img_id}: {caption}")
            current_image_map[img_id] = img_info.get("img_url")

        final_context = "\n\n".join(context_str_list)
        final_captions = "\n".join(caption_str_list)
        prompt = self.PROMPT_TEMPLATE.format(
            query=query, context=final_context, captions=final_captions
        )
        return prompt, current_image_map

    @staticmethod
    def resolve_markdown_image_placeholders(
        answer: str, image_placeholder_map: Dict[str, str]
    ) -> str:
        """将 `![alt](imgN)` 中的 `imgN` 换为 `image_placeholder_map['<imgN>']` 的真实 URL。"""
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
                self.llm_generator = LLMGenerator(
                    model_name=self.generation_model_name
                )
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

                all_candidate_images = []
                seen_img_paths = set()
                for doc in results:
                    if doc.get("images"):
                        for img in doc["images"]:
                            path = img.get("img_url")
                            if path and path not in seen_img_paths:
                                all_candidate_images.append(img)
                                seen_img_paths.add(path)

                selected_images, _ = self._rank_images_with_clip(
                    question, all_candidate_images
                )
                prepared_items.append(
                    {
                        "idx": idx,
                        "item": item,
                        "question": question,
                        "filename": filename,
                        "results": results,
                        "selected_images": selected_images,
                    }
                )

            def _process_one(prepared: Dict[str, Any]) -> str:
                question = prepared["question"]
                filename = prepared["filename"]
                results = prepared["results"]
                selected_images = prepared["selected_images"]
                item = prepared["item"]

                prompt, image_map = self._construct_prompt(question, results, selected_images)
                image_path_list = [
                    self._resolve_image_path(img["img_url"]) for img in selected_images
                ]

                print(
                    f"MLLM Generating Answer (Inputting {len(image_path_list)} images)..."
                )
                vl_temp_files: List[str] = []
                try:
                    vl_paths: List[str] = []
                    for p in image_path_list:
                        use_p, tmp_p = self._prepare_one_vl_image(p)
                        vl_paths.append(use_p)
                        if tmp_p:
                            vl_temp_files.append(tmp_p)
                    raw_answer = self.llm_generator.generate_text(
                        system_prompt="",
                        user_prompt=prompt,
                        img_paths=vl_paths if vl_paths else None,
                    )
                except Exception as e:
                    logger.error(f"Failed to generate answer with LLMGenerator: {e}")
                    raw_answer = self.FAILED_ANSWER
                finally:
                    for tp in vl_temp_files:
                        try:
                            os.unlink(tp)
                        except OSError as oe:
                            logger.warning(
                                "VL temp cleanup failed for %s: %s", tp, oe
                            )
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
                    "selected_images": selected_images,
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
