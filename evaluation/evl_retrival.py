from __future__ import annotations

import argparse
import csv
import copy
import json
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from config import ModelManager, PROJECT_ROOT, RESULT_DIR
from evaluation.eval_shared import (
    MODE_PATTERN,
    REFERENCE_DOCUMENT_BLOCKS_KEYS,
    collect_result_files,
    load_json,
    normalize_image_path,
    parallel_map_ordered,
    result_doc_difficulty,
    result_image_difficulty,
    result_question,
    result_ground_truth,
    result_reference_images_benchmark_raw,
    result_retrieved_image_list_for_url_extraction,
    sample_stem_sort_key,
    strip_markdown_images,
)

DEFAULT_OUTPUT_DIR = "evaluation_result/retrieval"
DEFAULT_LLM_MODEL = ModelManager.GPT_4o

# cd /data/main/ziyang/HamRAG
# # 四个数据集，图片+文本（默认）
# python3 evaluation/evl_retrival.py wukong recipe wiki arxiv

# # 只跑 wukong 前 20 条，只要文本
# python3 evaluation/evl_retrival.py wukong --text --max_samples 20

# # 只要图片
# python3 evaluation/evl_retrival.py recipe --image


def eval_runs_from_flags(image_flag: bool, text_flag: bool) -> Tuple[bool, bool]:
    """Neither flag -> run both; otherwise run only the selected side(s)."""
    if not image_flag and not text_flag:
        return True, True
    return image_flag, text_flag


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate RAG retrieval directly from experiment_result/<name>/.../result.json. "
            "Pass dataset names (e.g. wukong recipe) or omit names to run all discovered datasets."
        ),
    )
    parser.add_argument(
        "datasets",
        nargs="*",
        metavar="NAME",
        help=(
            "Dataset folder names, e.g. wukong recipe wiki arxiv. "
            "Omit to auto-discover under experiment_result/."
        ),
    )
    parser.add_argument(
        "--mode_ids",
        nargs="*",
        default=None,
        help="Optional mode ids to evaluate, e.g. mode_0 mode_1",
    )
    parser.add_argument(
        "--image",
        action="store_true",
        help="Only image retrieval metrics (omit both --image and --text to run image + text).",
    )
    parser.add_argument(
        "--text",
        action="store_true",
        help="Only text LLM set-level context-recall evaluation (omit both flags to run both).",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=0,
        help=(
            "Use only the first N rows of the benchmark (0 = all). Applies to both image "
            "and text side for each evaluated mode."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Thread workers for parallel text LLM context-recall evaluation.",
    )
    return parser.parse_args()


# When multiple runs exist under the same mode_* (different LLM suffixes), pick one
# folder by this order. Suffix is the part after "mode_<n>_" in the directory name.
MODE_EXPERIMENT_SUFFIX_PRIORITY: Tuple[str, ...] = (
    "gpt-4o",
    "gpt-5",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "qwen2.5-72b-instruct",
    "qwen2.5-7b-instruct",
    "deepseek-v3",
)

# Text retrieval LLM eval: fixed top-k aligned with downstream generation.
TEXT_RETRIEVAL_EVAL_K = 15
TEXT_EQUIV_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("mode_2", "mode_3", "mode_4"),
    ("mode_5", "mode_8"),
    ("mode_0", "mode_7"),
    ("mode_6", "mode_9"),
)

IMAGE_EQUIV_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("mode_3",),
    ("mode_0", "mode_5", "mode_6"),
    ("mode_2", "mode_4"),
    ("mode_7", "mode_8", "mode_9"),
)
TEXT_ENABLED_MODES = {m for g in TEXT_EQUIV_GROUPS for m in g}
IMAGE_ENABLED_MODES = {m for g in IMAGE_EQUIV_GROUPS for m in g}


TEXT_CONTEXT_RECALL_SYSTEM_PROMPT = (
    "You are a strict evaluator for retrieval sufficiency in a RAG system. "
    "Return the result exactly in the requested format."
)

TEXT_CONTEXT_RECALL_USER_PROMPT = """# Input
Query: {question}
Ground-truth answer (text only): {ground_truth_answer}
Retrieved document passages (concatenated text from retrieval): {retrieved_passages}

# Task
You evaluate whether the retrieved passages contain sufficient textual information to support the ground-truth answer text. Focus on whether the retrieved content covers the necessary facts, steps, and supporting details needed for the answer. Do not consider images.

# Rules
- Use only the query, the ground-truth answer text, and the retrieved passages.
- Do not use external knowledge.
- The retrieved passages do not need to match the wording of the ground-truth answer exactly.
- Mark insufficient if important textual information needed for the answer is missing or contradicted.

# Output
Reply with exactly two lines:
Line 1: A short justification.
Line 2: A binary score wrapped in tags: <context_recall>1</context_recall> if the retrieval is sufficient to support the ground-truth answer text, or <context_recall>0</context_recall> if important information is missing or contradicted.
"""

@dataclass
class ResultSample:
    question_id: Optional[str]
    doc_name: str
    doc_stem: str
    question: str
    ground_truth_answer: str
    reference_images_benchmark: List[str]
    image_difficulty: Optional[Any]
    doc_difficulty: Optional[Any]
    result_path: Path


def relpath_from_project(path: Path) -> str:
    """Path relative to PROJECT_ROOT; forward slashes in JSON."""
    root = PROJECT_ROOT.resolve()
    try:
        rel = path.resolve().relative_to(root)
    except ValueError:
        return str(path)
    return rel.as_posix()


def parse_mode_dir_parts(dir_name: str) -> Optional[Tuple[str, str]]:
    """Return (mode_id, model_suffix), e.g. ('mode_0', 'gpt-4o'). Suffix '' if none."""
    m = MODE_PATTERN.match(dir_name)
    if not m:
        return None
    mode_id = f"mode_{m.group(1)}"
    tail = dir_name[len(mode_id) :]
    suffix = tail[1:] if tail.startswith("_") else tail
    return mode_id, suffix


def mode_experiment_suffix_rank(suffix: str) -> Tuple[int, str]:
    """Lower (rank, suffix) wins. Unknown suffixes sort after the priority list."""
    s = suffix.strip().lower()
    try:
        idx = MODE_EXPERIMENT_SUFFIX_PRIORITY.index(s)
    except ValueError:
        return (len(MODE_EXPERIMENT_SUFFIX_PRIORITY), s)
    return (idx, s)


def pick_unique_mode_dirs(experiment_dataset_dir: Path) -> Dict[str, Path]:
    """Pick one folder per mode_x; prefer GPT-4o, then GPT-5, Gemini, Qwen, DeepSeek."""
    by_mode: Dict[str, List[Path]] = {}
    for child in experiment_dataset_dir.iterdir():
        if not child.is_dir():
            continue
        parts = parse_mode_dir_parts(child.name)
        if parts is None:
            continue
        mode_id, _suffix = parts
        by_mode.setdefault(mode_id, []).append(child)

    def _pick_key(p: Path) -> Tuple[int, str]:
        pr = parse_mode_dir_parts(p.name)
        if pr is None:
            return (10**9, p.name.lower())
        return mode_experiment_suffix_rank(pr[1])

    picked: Dict[str, Path] = {}
    for mode_id in sorted(by_mode.keys(), key=lambda x: (int(x.split("_")[1]), x)):
        paths = by_mode[mode_id]
        best = min(paths, key=_pick_key)
        picked[mode_id] = best
    return picked


def load_result_samples_from_mode_dir(
    mode_dir: Path,
    max_samples: int = 0,
) -> List[ResultSample]:
    """Load evaluation samples directly from each per-question ``result.json``."""
    result_files = collect_result_files(mode_dir)
    samples: List[ResultSample] = []
    for stem in sorted(result_files.keys(), key=sample_stem_sort_key):
        result_path = result_files[stem]
        try:
            result_obj = load_json(result_path)
        except (json.JSONDecodeError, OSError):
            continue
        question = result_question(result_obj)
        qid = result_obj.get("question_id")
        if qid is None:
            qid = result_obj.get("Question_ID")
        if qid is None:
            qid = stem
        ref_imgs = [
            normalize_image_path(str(x))
            for x in (result_reference_images_benchmark_raw(result_obj) or [])
            if str(x).strip()
        ]
        samples.append(
            ResultSample(
                question_id=str(qid).strip() if qid is not None else None,
                doc_name=f"{stem}.json",
                doc_stem=stem,
                question=question,
                ground_truth_answer=strip_markdown_images(
                    result_ground_truth(result_obj)
                ).strip(),
                reference_images_benchmark=ref_imgs,
                image_difficulty=result_image_difficulty(result_obj),
                doc_difficulty=result_doc_difficulty(result_obj),
                result_path=result_path,
            )
        )
        if max_samples > 0 and len(samples) >= max_samples:
            break
    return samples


def extract_retrieved_image_urls(result_obj: Dict[str, Any]) -> List[str]:
    imgs = result_retrieved_image_list_for_url_extraction(result_obj)
    urls: List[str] = []
    for item in imgs:
        if isinstance(item, dict):
            u = str(item.get("url", "")).strip()
            if u:
                urls.append(normalize_image_path(u))
        elif isinstance(item, str):
            s = item.strip()
            if s:
                urls.append(normalize_image_path(s))
    return urls


def _reference_document_blocks(result_obj: Dict[str, Any]) -> List[Any]:
    """Resolve retrieved document blocks from unified key."""
    for key in REFERENCE_DOCUMENT_BLOCKS_KEYS:
        raw = result_obj.get(key)
        if isinstance(raw, list) and len(raw) > 0:
            return raw
    return []


def extract_retrieved_chunks(
    result_obj: Dict[str, Any], max_chunks: int = TEXT_RETRIEVAL_EVAL_K
) -> List[str]:
    """
    Extract ordered text chunks for top-k text-retrieval evaluation.
    Keep existing doc/chunk traversal order; only trim by max_chunks.
    """
    docs = _reference_document_blocks(result_obj)
    chunks_out: List[str] = []
    for d in docs:
        if not isinstance(d, dict):
            continue
        filename = str(d.get("filename", "")).strip()
        chunks = d.get("chunk") or []
        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue
            index = str(chunk.get("index", "")).strip()
            content = str(chunk.get("content", "")).strip()
            if not content:
                continue
            if filename or index:
                chunks_out.append(f"[{filename}#{index}] {content}")
            else:
                chunks_out.append(content)
            if max_chunks > 0 and len(chunks_out) >= max_chunks:
                return chunks_out
    return chunks_out


def build_passages_text(chunks: List[str]) -> str:
    """Format retrieved chunks as concatenated passages for set-level recall prompt."""
    lines: List[str] = []
    for i, chunk in enumerate(chunks, start=1):
        content = (chunk or "").strip()
        if not content:
            content = "N/A"
        lines.append(f"[{i}] {content}")
    return "\n\n".join(lines).strip()


def parse_context_recall_output(text: str) -> Tuple[Optional[int], str]:
    """
    Parse <context_recall>[0|1]</context_recall> and extract first-line justification.
    Returns (score, justification). score=None means parse failure.
    """
    raw = (text or "").strip()
    if not raw:
        return None, ""
    m = re.search(
        r"<context_recall>\s*([01])\s*</context_recall>",
        raw,
        flags=re.IGNORECASE,
    )
    score = int(m.group(1)) if m else None
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    justification = ""
    for ln in lines:
        if "<context_recall>" in ln.lower():
            continue
        justification = ln
        break
    return score, justification


def maybe_retry_llm_call(
    model_client: Any,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    max_retries: int = 2,
) -> Dict[str, Any]:
    """Call LLM for text context recall and parse <context_recall> tag with retries."""
    last_error = ""
    last_raw = ""
    total_attempts = max(1, max_retries + 1)
    for attempt in range(1, total_attempts + 1):
        try:
            if hasattr(model_client, "client") and hasattr(model_client, "model_name"):
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
                resp = model_client.client.chat.completions.create(
                    model=model_name or model_client.model_name,
                    messages=messages,
                    temperature=0,
                    stream=False,
                )
                raw = str(resp.choices[0].message.content or "")
            else:
                raw = str(model_client.generate_text(system_prompt, user_prompt) or "")
        except Exception as e:
            last_error = f"llm_call_error: {e}"
            continue

        last_raw = raw
        score, justification = parse_context_recall_output(raw)
        if score in (0, 1):
            return {
                "ok": True,
                "text_context_recall": int(score),
                "justification": justification,
                "raw": raw,
                "attempts": attempt,
                "error": None,
            }
        last_error = "context_recall_parse_error: missing <context_recall>[0|1]</context_recall>"

    return {
        "ok": False,
        "text_context_recall": None,
        "justification": "",
        "raw": last_raw,
        "attempts": total_attempts,
        "error": last_error or "unknown_error",
    }


class TextRetrievalEvaluator:
    def __init__(
        self,
        model_client: Any,
        model_name: str,
        max_retries: int = 2,
    ):
        self.model_client = model_client
        self.model_name = model_name
        self.max_retries = max_retries

    def evaluate_text_context_recall(
        self,
        question: str,
        ground_truth_answer: str,
        retrieved_chunks: List[str],
    ) -> Dict[str, Any]:
        chunks = [str(c).strip() for c in retrieved_chunks if str(c).strip()]
        if not chunks:
            return {
                "text_context_recall": 0,
                "justification": "",
                "error": "empty_retrieved_chunks",
            }

        user_prompt = (
            TEXT_CONTEXT_RECALL_USER_PROMPT.replace("{question}", question)
            .replace("{ground_truth_answer}", str(ground_truth_answer or "").strip() or "N/A")
            .replace("{retrieved_passages}", build_passages_text(chunks))
        )
        call_result = maybe_retry_llm_call(
            model_client=self.model_client,
            model_name=self.model_name,
            system_prompt=TEXT_CONTEXT_RECALL_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_retries=self.max_retries,
        )

        if not call_result["ok"]:
            return {
                "text_context_recall": 0,
                "justification": "",
                "error": call_result["error"],
                "raw_output": call_result.get("raw"),
            }

        return {
            "text_context_recall": int(call_result.get("text_context_recall", 0) or 0),
            "justification": str(call_result.get("justification", "")).strip(),
            "error": None,
            "raw_output": call_result.get("raw"),
        }

    def evaluate_at_15(
        self,
        question: str,
        ground_truth_answer: str,
        retrieved_chunks: List[str],
    ) -> Dict[str, Any]:
        """
        Text retrieval at fixed K=15 only: set-level text context recall.
        """
        k = TEXT_RETRIEVAL_EVAL_K
        all_chunks = [str(c).strip() for c in retrieved_chunks if str(c).strip()]
        topk = all_chunks[:k]
        result = self.evaluate_text_context_recall(
            question=question,
            ground_truth_answer=ground_truth_answer,
            retrieved_chunks=topk,
        )
        return {
            "k": k,
            "actual_k": len(topk),
            "text_context_recall": int(result.get("text_context_recall", 0) or 0),
            "justification": result.get("justification", ""),
            "error": result.get("error"),
            "raw_output": result.get("raw_output"),
        }


def _text_eval_metrics_block_complete(block: Dict[str, Any]) -> bool:
    """True when @15 metrics are present and evaluate_at_15 did not record a failure (error is None)."""
    if "text_context_recall" not in block:
        return False
    return block.get("error") is None


def is_text_eval_complete(report: Dict[str, Any]) -> bool:
    """Text retrieval @15 complete in current flat text_eval format."""
    te = report.get("text_eval")
    if not isinstance(te, dict):
        return False
    if te.get("k") != TEXT_RETRIEVAL_EVAL_K:
        return False
    return _text_eval_metrics_block_complete(te)


def is_image_eval_complete(report: Dict[str, Any]) -> bool:
    ie = report.get("image_eval")
    return isinstance(ie, dict) and "image_recall" in ie


def load_sample_reports_for_resume(path: Optional[Path]) -> List[Dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    try:
        prev = load_json(path)
        rows = prev.get("sample_reports")
        return rows if isinstance(rows, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def row_matches_sample(report: Dict[str, Any], sample: ResultSample) -> bool:
    report_qid = str(report.get("question_id", "")).strip()
    sample_qid = str(sample.question_id or "").strip()
    if report_qid and sample_qid:
        return report_qid == sample_qid
    return (
        report.get("doc_name") == sample.doc_name
        and report.get("question") == sample.question
    )


def should_reuse_image_row(
    report: Optional[Dict[str, Any]], sample: ResultSample
) -> bool:
    if report is None or not row_matches_sample(report, sample):
        return False
    if report.get("missing_result"):
        return False
    return is_image_eval_complete(report)


def should_reuse_text_row(
    report: Optional[Dict[str, Any]], sample: ResultSample
) -> bool:
    if report is None or not row_matches_sample(report, sample):
        return False
    if report.get("missing_result"):
        return False
    return is_text_eval_complete(report)


def report_row_image_only(row: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "question_id": row.get("question_id"),
        "doc_name": row["doc_name"],
        "question": row["question"],
        "Image_Difficulty": row.get("Image_Difficulty"),
        "Doc_Difficulty": row.get("Doc_Difficulty"),
        "missing_result": bool(row.get("missing_result", False)),
    }
    if out["missing_result"]:
        return out
    ie = row.get("image_eval")
    if isinstance(ie, dict):
        out["image_eval"] = copy.deepcopy(ie)
    return out


def report_row_text_only(row: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "question_id": row.get("question_id"),
        "doc_name": row["doc_name"],
        "question": row["question"],
        "Image_Difficulty": row.get("Image_Difficulty"),
        "Doc_Difficulty": row.get("Doc_Difficulty"),
        "missing_result": bool(row.get("missing_result", False)),
    }
    if out["missing_result"]:
        return out
    te = row.get("text_eval")
    if isinstance(te, dict):
        out["text_eval"] = copy.deepcopy(te)
    return out


def load_split_resume_rows(
    image_path: Optional[Path],
    text_path: Optional[Path],
    run_image: bool,
    run_text: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Resume from current split JSON outputs only."""
    img_rows = (
        load_sample_reports_for_resume(image_path) if run_image else []
    )
    txt_rows = (
        load_sample_reports_for_resume(text_path)
        if run_text and text_path is not None
        else []
    )

    return img_rows, txt_rows


def summarize_image_rows(
    image_rows: List[Dict[str, Any]],
) -> Tuple[List[float], int]:
    image_recalls: List[float] = []
    missing_results = sum(1 for r in image_rows if r.get("missing_result"))
    for r in image_rows:
        if r.get("missing_result"):
            continue
        ie = r.get("image_eval") or {}
        if "image_recall" in ie:
            image_recalls.append(float(ie["image_recall"]))
    return image_recalls, missing_results


def summarize_text_retrieval_rows(
    text_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregate set-level text_context_recall@15."""
    k = TEXT_RETRIEVAL_EVAL_K
    recall_vals: List[float] = []
    failed_samples = 0
    for r in text_rows:
        if r.get("missing_result"):
            continue
        te = r.get("text_eval") or {}
        if te.get("k") != k:
            continue
        if te.get("error") is not None:
            failed_samples += 1
            continue
        tcr = te.get("text_context_recall")
        try:
            if tcr is not None:
                recall_vals.append(float(tcr))
        except (TypeError, ValueError):
            pass
    return {
        "k": k,
        "mean_text_context_recall": statistics.mean(recall_vals) if recall_vals else None,
        "scored_samples_text_context_recall": len(recall_vals),
        "failed_samples_text_context_recall": failed_samples,
    }


def evaluate_mode(
    mode_id: str,
    mode_dir: Path,
    eval_samples: List[ResultSample],
    run_image: bool,
    run_text: bool,
    llm_model: str,
    resume_image_path: Optional[Path] = None,
    resume_text_path: Optional[Path] = None,
    workers: int = 4,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    if not run_image and not run_text:
        raise ValueError("evaluate_mode requires run_image and/or run_text")

    llm = None
    text_retrieval_evaluator: Optional[TextRetrievalEvaluator] = None
    if run_text:
        # Lazy import avoids requiring torch/transformers when running image-only evaluation.
        from lib.tool import LLMGenerator

        llm = LLMGenerator(llm_model)
        text_retrieval_evaluator = TextRetrievalEvaluator(
            model_client=llm,
            model_name=llm_model,
            max_retries=2,
        )

    existing_image, existing_text = load_split_resume_rows(
        resume_image_path,
        resume_text_path,
        run_image,
        run_text,
    )

    image_rows: List[Optional[Dict[str, Any]]] = [None] * len(eval_samples)
    text_rows: List[Optional[Dict[str, Any]]] = [None] * len(eval_samples)
    pending_text_tasks: List[Tuple[int, ResultSample, List[str]]] = []

    for idx, sample in tqdm(
        enumerate(eval_samples),
        total=len(eval_samples),
        desc=f"{mode_id} retrieval",
        unit="sample",
    ):
        prev_img = existing_image[idx] if idx < len(existing_image) else None
        prev_txt = existing_text[idx] if idx < len(existing_text) else None

        result_path = sample.result_path

        need_result_obj = False
        if run_image and not should_reuse_image_row(prev_img, sample):
            need_result_obj = True
        if run_text and llm is not None and not should_reuse_text_row(
            prev_txt, sample
        ):
            need_result_obj = True

        result_obj: Optional[Dict[str, Any]] = None
        if need_result_obj:
            result_obj = load_json(result_path)

        if run_image:
            if should_reuse_image_row(prev_img, sample):
                image_rows[idx] = report_row_image_only(prev_img)
            else:
                assert result_obj is not None
                retrieved_imgs = set(extract_retrieved_image_urls(result_obj))
                gt_imgs = [
                    normalize_image_path(x)
                    for x in sample.reference_images_benchmark
                ]
                gt_set = set(gt_imgs)
                hit_set = gt_set.intersection(retrieved_imgs)
                image_recall = (len(hit_set) / len(gt_set)) if gt_set else 1.0
                image_rows[idx] = (
                    {
                        "question_id": sample.question_id,
                        "doc_name": sample.doc_name,
                        "question": sample.question,
                        "Image_Difficulty": sample.image_difficulty,
                        "Doc_Difficulty": sample.doc_difficulty,
                        "missing_result": False,
                        "image_eval": {
                            "gt_images": sorted(gt_set),
                            "retrieved_images_count": len(retrieved_imgs),
                            "matched_images": sorted(hit_set),
                            "image_recall": image_recall,
                        },
                    }
                )

        if run_text:
            if should_reuse_text_row(prev_txt, sample):
                text_rows[idx] = report_row_text_only(prev_txt)
            else:
                assert result_obj is not None
                assert text_retrieval_evaluator is not None
                retrieved_chunks = extract_retrieved_chunks(result_obj)
                pending_text_tasks.append((idx, sample, retrieved_chunks))

    if run_text and pending_text_tasks:
        assert text_retrieval_evaluator is not None

        def _eval_text_task(
            item: Tuple[int, ResultSample, List[str]]
        ) -> Tuple[int, Dict[str, Any]]:
            i, sample, retrieved_chunks = item
            tr_metrics = text_retrieval_evaluator.evaluate_at_15(
                question=sample.question,
                ground_truth_answer=sample.ground_truth_answer,
                retrieved_chunks=retrieved_chunks,
            )
            row = {
                "question_id": sample.question_id,
                "doc_name": sample.doc_name,
                "question": sample.question,
                "Image_Difficulty": sample.image_difficulty,
                "Doc_Difficulty": sample.doc_difficulty,
                "missing_result": False,
                "text_eval": {
                    **tr_metrics,
                    "retrieved_chunks_for_eval": retrieved_chunks,
                },
            }
            return i, row

        computed = parallel_map_ordered(
            pending_text_tasks,
            _eval_text_task,
            workers=max(1, int(workers)),
            desc=f"{mode_id} text-llm",
        )
        for i, row in computed:
            text_rows[i] = row

    final_image_rows: List[Dict[str, Any]] = [
        r for r in image_rows if isinstance(r, dict)
    ]
    final_text_rows: List[Dict[str, Any]] = [r for r in text_rows if isinstance(r, dict)]

    image_report: Optional[Dict[str, Any]] = None
    if run_image:
        image_recalls, missing_results = summarize_image_rows(final_image_rows)
        image_summary = {
            "mean_image_recall": statistics.mean(image_recalls)
            if image_recalls
            else None,
            "evaluated_samples": len(image_recalls),
            "missing_results": missing_results,
        }
        image_report = {
            "mode_id": mode_id,
            "mode_dir": relpath_from_project(mode_dir),
            "total_samples_in_benchmark": len(eval_samples),
            "evaluated_samples": len(eval_samples),
            "image_summary": image_summary,
            "sample_reports": final_image_rows,
        }
        if not run_text:
            image_report["text_summary"] = {
                "enabled": False,
                "llm_model": None,
                "text_retrieval_summary": None,
            }

    text_report: Optional[Dict[str, Any]] = None
    if run_text:
        text_retrieval_summary = summarize_text_retrieval_rows(final_text_rows)
        text_summary = {
            "enabled": True,
            "llm_model": llm_model,
            "text_retrieval_summary": text_retrieval_summary,
        }
        text_report = {
            "mode_id": mode_id,
            "mode_dir": relpath_from_project(mode_dir),
            "total_samples_in_benchmark": len(eval_samples),
            "evaluated_samples": len(eval_samples),
            "text_summary": text_summary,
            "sample_reports": final_text_rows,
        }

    return image_report, text_report


def save_json(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def save_jsonl(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_csv_rows(rows: List[Dict[str, Any]], path: Path, fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})


def build_image_report_csv_rows(image_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in image_rows:
        ie = r.get("image_eval") or {}
        out.append(
            {
                "question_id": r.get("question_id"),
                "doc_name": r.get("doc_name"),
                "question": r.get("question"),
                "Image_Difficulty": r.get("Image_Difficulty"),
                "Doc_Difficulty": r.get("Doc_Difficulty"),
                "missing_result": r.get("missing_result"),
                "image_recall": ie.get("image_recall"),
                "retrieved_images_count": ie.get("retrieved_images_count"),
                "matched_images": json.dumps(ie.get("matched_images", []), ensure_ascii=False),
                "gt_images": json.dumps(ie.get("gt_images", []), ensure_ascii=False),
            }
        )
    return out


def build_text_report_csv_rows(text_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in text_rows:
        te = r.get("text_eval") or {}
        out.append(
            {
                "question_id": r.get("question_id"),
                "doc_name": r.get("doc_name"),
                "question": r.get("question"),
                "Image_Difficulty": r.get("Image_Difficulty"),
                "Doc_Difficulty": r.get("Doc_Difficulty"),
                "missing_result": r.get("missing_result"),
                "k": te.get("k"),
                "actual_k": te.get("actual_k"),
                "text_context_recall": te.get("text_context_recall"),
                "justification": te.get("justification"),
                "error": te.get("error"),
            }
        )
    return out


def build_text_retrieval_rows(
    text_rows: List[Dict[str, Any]],
    model_name: str,
) -> List[Dict[str, Any]]:
    """One export row per question, K=15 only."""
    rows: List[Dict[str, Any]] = []
    k = TEXT_RETRIEVAL_EVAL_K
    for r in text_rows:
        if r.get("missing_result"):
            continue
        question = r.get("question")
        question_id = r.get("question_id")
        te = r.get("text_eval") or {}
        if te.get("k") != k:
            continue
        rows.append(
            {
                "question_id": question_id,
                "question": question,
                "k": k,
                "text_context_recall": te.get("text_context_recall"),
                "model_name": model_name,
            }
        )
    return rows


def output_filename_suffix(run_image: bool, run_text: bool) -> str:
    """Summary file tag for this run."""
    if run_image and run_text:
        return "image_text"
    if run_image:
        return "image"
    return "text"


def effective_eval_flags_for_mode(
    mode_id: str, run_image: bool, run_text: bool
) -> Tuple[bool, bool]:
    # Fixed mode policy: membership comes from TEXT_EQUIV_GROUPS -> TEXT_ENABLED_MODES and
    # IMAGE_EQUIV_GROUPS -> IMAGE_ENABLED_MODES (see definitions near TEXT_RETRIEVAL_EVAL_K).
    ri = run_image and (mode_id in IMAGE_ENABLED_MODES)
    rt = run_text and (mode_id in TEXT_ENABLED_MODES)
    return ri, rt


def _mode_num(mode_id: str) -> int:
    try:
        return int(str(mode_id).split("_", 1)[1])
    except Exception:
        return 10**9


def equivalent_source_mode(
    mode_id: str,
    groups: Tuple[Tuple[str, ...], ...],
    available_modes: set[str],
) -> str:
    """
    Pick one representative mode to actually evaluate.
    Prefer the smallest mode number that exists in current available modes.
    """
    for g in groups:
        if mode_id not in g:
            continue
        present = [m for m in g if m in available_modes]
        if present:
            return sorted(present, key=lambda x: (_mode_num(x), x))[0]
        return mode_id
    return mode_id


def clone_report_for_mode(
    report: Optional[Dict[str, Any]],
    target_mode_id: str,
    target_mode_dir: Path,
) -> Optional[Dict[str, Any]]:
    if report is None:
        return None
    out = copy.deepcopy(report)
    out["mode_id"] = target_mode_id
    out["mode_dir"] = relpath_from_project(target_mode_dir)
    return out


def build_summary_result_row(
    mode_id: str,
    out_tag: str,
    image_report: Optional[Dict[str, Any]],
    text_report: Optional[Dict[str, Any]],
    image_out: Path,
    text_out: Path,
) -> Dict[str, Any]:
    """Compact row for summary_*.json (no per-sample sample_reports)."""
    image_summary_out: Optional[Dict[str, Any]] = None
    text_summary_out: Optional[Dict[str, Any]] = None
    image_json: Optional[str] = None
    text_json: Optional[str] = None
    mode_dir: Optional[str] = None

    if image_report is not None:
        mode_dir = str(image_report["mode_dir"])
        total_bench = image_report["total_samples_in_benchmark"]
        eval_n = image_report["evaluated_samples"]
        image_summary_out = dict(image_report["image_summary"])
        image_summary_out["total_samples_in_benchmark"] = total_bench
        image_json = relpath_from_project(image_out)
        ts_stub = image_report.get("text_summary")
        if ts_stub is not None:
            text_summary_out = dict(ts_stub)
            text_summary_out["evaluated_samples"] = eval_n
            text_summary_out["total_samples_in_benchmark"] = total_bench

    if text_report is not None:
        mode_dir = str(text_report["mode_dir"])
        total_bench = text_report["total_samples_in_benchmark"]
        eval_n = text_report["evaluated_samples"]
        text_summary_out = dict(text_report["text_summary"])
        text_summary_out["evaluated_samples"] = eval_n
        text_summary_out["total_samples_in_benchmark"] = total_bench
        text_json = relpath_from_project(text_out)

    row: Dict[str, Any] = {
        "mode_id": mode_id,
        "output_tag": out_tag,
        "mode_dir": mode_dir,
    }
    if image_summary_out is not None:
        row["image_summary"] = image_summary_out
    if text_summary_out is not None:
        row["text_summary"] = text_summary_out
    if image_json is not None:
        row["image_result_json"] = image_json
    if text_json is not None:
        row["text_result_json"] = text_json
    return row


def run_one_dataset(
    experiment_dataset_dir: Path,
    output_dir: Path,
    args: argparse.Namespace,
) -> None:
    unique_modes = pick_unique_mode_dirs(experiment_dataset_dir)

    if args.mode_ids:
        unique_modes = {k: v for k, v in unique_modes.items() if k in set(args.mode_ids)}

    if not unique_modes:
        raise RuntimeError(f"No mode dirs found in {experiment_dataset_dir}")

    dataset_name = experiment_dataset_dir.name
    out_tag = output_filename_suffix(args.run_image, args.run_text)
    run_summary: Dict[str, Any] = {
        "experiment_dataset_dir": relpath_from_project(experiment_dataset_dir),
        "dataset_name": dataset_name,
        "output_tag": out_tag,
        "results": [],
    }

    dataset_out = output_dir / dataset_name
    available_modes = set(unique_modes.keys())
    eval_samples_cache: Dict[str, List[ResultSample]] = {}
    image_report_cache: Dict[str, Optional[Dict[str, Any]]] = {}
    text_report_cache: Dict[str, Optional[Dict[str, Any]]] = {}

    def _get_eval_samples(mode_id: str) -> List[ResultSample]:
        if mode_id in eval_samples_cache:
            return eval_samples_cache[mode_id]
        mode_dir = unique_modes[mode_id]
        rows = load_result_samples_from_mode_dir(mode_dir, max_samples=args.max_samples)
        eval_samples_cache[mode_id] = rows
        return rows

    def _ensure_source_reports(source_mode_id: str, need_image: bool, need_text: bool) -> None:
        do_image = need_image and (source_mode_id not in image_report_cache)
        do_text = need_text and (source_mode_id not in text_report_cache)
        if not do_image and not do_text:
            return
        source_mode_dir = unique_modes[source_mode_id]
        eval_samples = _get_eval_samples(source_mode_id)
        if not eval_samples:
            if do_image:
                image_report_cache[source_mode_id] = None
            if do_text:
                text_report_cache[source_mode_id] = None
            return
        image_out = dataset_out / f"{source_mode_id}_image.json"
        text_out = dataset_out / f"{source_mode_id}_text.json"
        img_report, txt_report = evaluate_mode(
            mode_id=source_mode_id,
            mode_dir=source_mode_dir,
            eval_samples=eval_samples,
            run_image=do_image,
            run_text=do_text,
            llm_model=DEFAULT_LLM_MODEL,
            resume_image_path=image_out if do_image else None,
            resume_text_path=text_out if do_text else None,
            workers=args.workers,
        )
        if do_image:
            image_report_cache[source_mode_id] = img_report
        if do_text:
            text_report_cache[source_mode_id] = txt_report

    for mode_id, mode_dir in sorted(unique_modes.items(), key=lambda x: x[0]):
        run_img, run_txt = effective_eval_flags_for_mode(
            mode_id, args.run_image, args.run_text
        )
        if not run_img and not run_txt:
            continue
        image_source_mode = equivalent_source_mode(
            mode_id, IMAGE_EQUIV_GROUPS, available_modes
        )
        text_source_mode = equivalent_source_mode(
            mode_id, TEXT_EQUIV_GROUPS, available_modes
        )

        if run_img and run_txt and image_source_mode == text_source_mode:
            _ensure_source_reports(image_source_mode, need_image=True, need_text=True)
        else:
            if run_img:
                _ensure_source_reports(image_source_mode, need_image=True, need_text=False)
            if run_txt:
                _ensure_source_reports(text_source_mode, need_image=False, need_text=True)

        image_report = clone_report_for_mode(
            image_report_cache.get(image_source_mode),
            mode_id,
            mode_dir,
        ) if run_img else None
        text_report = clone_report_for_mode(
            text_report_cache.get(text_source_mode),
            mode_id,
            mode_dir,
        ) if run_txt else None

        image_out = dataset_out / f"{mode_id}_image.json"
        text_out = dataset_out / f"{mode_id}_text.json"

        if image_report is not None:
            save_json(image_report, image_out)
            print(f"[Saved] {image_out}")
            image_csv_out = dataset_out / f"{mode_id}_image.csv"
            image_csv_rows = build_image_report_csv_rows(
                image_report.get("sample_reports", [])
            )
            save_csv_rows(
                image_csv_rows,
                image_csv_out,
                fieldnames=[
                    "question_id",
                    "doc_name",
                    "question",
                    "Image_Difficulty",
                    "Doc_Difficulty",
                    "missing_result",
                    "image_recall",
                    "retrieved_images_count",
                    "matched_images",
                    "gt_images",
                ],
            )
            print(f"[Saved] {image_csv_out}")

        if text_report is not None:
            save_json(text_report, text_out)
            print(f"[Saved] {text_out}")
            text_csv_out = dataset_out / f"{mode_id}_text.csv"
            text_csv_rows = build_text_report_csv_rows(
                text_report.get("sample_reports", [])
            )
            save_csv_rows(
                text_csv_rows,
                text_csv_out,
                fieldnames=[
                    "question_id",
                    "doc_name",
                    "question",
                    "Image_Difficulty",
                    "Doc_Difficulty",
                    "missing_result",
                    "k",
                    "actual_k",
                    "text_context_recall",
                    "justification",
                    "error",
                ],
            )
            print(f"[Saved] {text_csv_out}")
            retrieval_rows = build_text_retrieval_rows(
                text_report.get("sample_reports", []),
                model_name=DEFAULT_LLM_MODEL,
            )
            if retrieval_rows:
                text_metrics_jsonl_out = dataset_out / f"{mode_id}_text_retrieval_metrics.jsonl"
                save_jsonl(retrieval_rows, text_metrics_jsonl_out)
                print(f"[Saved] {text_metrics_jsonl_out}")

        run_summary["results"].append(
            build_summary_result_row(
                mode_id, out_tag, image_report, text_report, image_out, text_out
            )
        )

    run_summary["mode_count"] = len(run_summary["results"])

    summary_out = output_dir / dataset_name / f"summary_{out_tag}.json"
    save_json(run_summary, summary_out)
    print(f"[Saved] {summary_out}")


def main() -> None:
    args = parse_args()
    args.run_image, args.run_text = eval_runs_from_flags(args.image, args.text)

    output_dir = Path(DEFAULT_OUTPUT_DIR)
    if not output_dir.is_absolute():
        output_dir = (PROJECT_ROOT / output_dir).resolve()

    if args.datasets:
        dataset_dirs = [
            (RESULT_DIR / str(name).strip()).resolve()
            for name in args.datasets
            if str(name).strip()
        ]
    else:
        dataset_dirs = [p.resolve() for p in sorted(RESULT_DIR.iterdir()) if p.is_dir()]
        if not dataset_dirs:
            raise SystemExit(
                f"No dataset dirs found under {RESULT_DIR}. "
                "Expected experiment_result/<name>/, or pass dataset names explicitly."
            )

    for experiment_dataset_dir in dataset_dirs:
        if not experiment_dataset_dir.is_dir():
            print(f"[Skip] missing dataset dir: {experiment_dataset_dir}")
            continue
        print(
            f"[Dataset] {experiment_dataset_dir.name}: "
            f"{relpath_from_project(experiment_dataset_dir)}"
        )
        run_one_dataset(experiment_dataset_dir, output_dir, args)


if __name__ == "__main__":
    main()
