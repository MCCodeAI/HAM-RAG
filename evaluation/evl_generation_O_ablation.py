#!/usr/bin/env python3
"""
LLM-based overall answer quality evaluation for generated RAG responses.

The evaluation compares:
- Query / question
- Reference answer (ground truth)
- Generated response

The judge is an external LLM called through ``lib.tool.LLMGenerator`` and is
asked to output exactly two lines:
1. scoring rationale
2. ``<overall_quality_score>n</overall_quality_score>``

Supported input layouts:
- Default ``experiment_result`` layout (same resolution as
  ``evaluation/evl_generation_T.py`` via ``eval_shared``).
- ``--from_file`` JSONL/CSV with unified columns ``question``, ``reference_answer``,
  ``generated_answer`` (optional ``id``, default ``row_<n>``).

If ``generated_answer`` is exactly the failure placeholder ``Failed to generate answer.`` (e.g. from
``Interleaved_answer.md``), the sample is ``missing_generation``: the LLM judge is skipped,
``overall_quality_score`` is 0, and aggregates use ``all_samples_mean`` (all rows, failures as 0) and
``valid_samples_mean`` (``status == 'ok'`` only).

Outputs:
- CSV with one row per sample
- JSON with aggregate statistics and full sample records

By default, existing outputs are reused incrementally when the same sample id
has unchanged ``question``, ``reference_answer``, and ``generated_answer``.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tqdm import tqdm

_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from config import ModelManager
from evaluation.eval_shared import (
    collect_result_files,
    is_generation_failure_placeholder,
    iter_mode_dirs,
    load_generated_answer,
    load_json,
    metrics_input_fingerprint,
    parallel_map_ordered,
    resolve_reference_answer,
    sample_stem_sort_key,
    result_doc_difficulty,
    result_question,
)
from lib.tool import LLMGenerator

_logger = logging.getLogger(__name__)
DEFAULT_OUTPUT_DIR = "evaluation_result/generation"
DEFAULT_LLM_MODEL = ModelManager.GPT_4o
DEFAULT_MAX_RETRIES = 2

QUALITY_METRIC_KEYS = ["overall_quality_score"]

OVERALL_QUALITY_SYSTEM_PROMPT = (
    "You are an expert in multimodal question answering evaluation. "
    "Strictly follow the requested output format and do not add extra content."
)

OVERALL_QUALITY_USER_PROMPT = """Input
Query: {question}
Reference Answer: {ground_truth}
Response: {generated_answer}

Task
You are an expert evaluator for multimodal question answering.

Your goal is to evaluate the quality of the given Response strictly and conservatively based only on:
- the Query
- the Reference Answer
- the Response

IMPORTANT:
You are NOT required to answer the question yourself.
You MUST NOT generate a new answer.
You MUST ONLY evaluate the given Response.
Be strict. Do not give high scores unless the Response clearly deserves them.

Evaluation Principles

1. Role of the Reference Answer
- The Reference Answer is the primary anchor for correctness and completeness.
- It may be incomplete, but it is still the main basis for evaluation.
- Do NOT require exact wording match.
- Accept paraphrasing only when the semantic meaning is clearly equivalent.
- Additional details should NOT be rewarded automatically.
- Additional details are acceptable only if they are clearly consistent with the Reference Answer.
- If additional details are weakly supported, unnecessary, overly speculative, or not clearly grounded, lower the score.
- Penalize the Response if it contradicts the Reference Answer or contains unsupported claims.

2. Avoid Re-solving the Question
- Do NOT infer a new answer from the Query.
- Do NOT judge based on what YOU think is correct from prior knowledge.
- Only compare the Response against the Reference Answer.

3. Key Evaluation Aspects
In your reasoning, explicitly consider:
- factual correctness (consistency with the Reference Answer)
- completeness (coverage of key information in the Reference Answer)
- faithfulness (absence of unsupported or hallucinated claims)
- clarity and structure

4. Handling Imperfect Reference or Evidence
- If the Reference Answer appears incomplete, do not automatically reward extra details.
- Only accept extra details when they are clearly compatible with the Reference Answer.
- When uncertain, prefer a lower score rather than a higher one.

Scoring Criteria (1–5)

1 (Poor):
The Response fails to answer the Query, or contains major factual errors, contradictions, or serious unsupported content.
It is severely incomplete, confusing, or misleading.

2 (Fair):
The Response addresses the Query only partially and contains noticeable inaccuracies, unsupported details, or important omissions.
Its structure is weak or uneven.

3 (Moderate):
The Response is broadly relevant and partially correct, but it misses important information, includes some weakly supported details, or lacks sufficient precision.
Its structure is acceptable but not strong.

4 (Good):
The Response is correct, mostly complete, and well-structured.
It is well aligned with the Reference Answer and does not contain meaningful unsupported content.
However, minor omissions or slight over-explanations prevent a perfect score.

5 (Excellent):
The Response is highly accurate, complete, and well-organized.
It is strongly grounded in the Reference Answer.
It contains no meaningful hallucination, no unnecessary unsupported additions, and no important omissions.
Assign a score of 5 only when the Response is clearly superior and leaves little room for criticism.

Output Format (STRICT)

First line: reasoning
Second line:
<overall_quality_score>n</overall_quality_score>

Do NOT output anything else.
"""

SCORE_TAG_RE = re.compile(
    r"<overall_quality_score>\s*([1-5])\s*</overall_quality_score>",
    flags=re.IGNORECASE,
)

FILE_REQUIRED_COLUMNS = ("question", "reference_answer", "generated_answer")


def normalize_newlines(text: Any) -> str:
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return text.replace("\r\n", "\n").replace("\r", "\n")


def load_input_rows(path: Path) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Load JSONL/CSV; required columns match ``FILE_REQUIRED_COLUMNS`` (``id`` optional)."""
    suffix = path.suffix.lower()
    rows: List[Dict[str, Any]] = []

    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{line_num}: invalid JSON") from e
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                raise ValueError(f"{path}: CSV has no header.")
            for row in reader:
                rows.append(dict(row))
    else:
        raise ValueError(f"Unsupported format: {suffix} (use .jsonl or .csv)")

    if not rows:
        return [], []

    for i, row in enumerate(rows):
        for col in FILE_REQUIRED_COLUMNS:
            if col not in row:
                raise KeyError(
                    f"Row {i} missing column {col!r}; required: {FILE_REQUIRED_COLUMNS}"
                )
            val = row[col]
            if val is None or not str(val).strip():
                raise KeyError(
                    f"Row {i} missing or empty required field {col!r}."
                )
        sample_id = str(row.get("id") or "").strip()
        row["id"] = sample_id if sample_id else f"row_{i + 1}"

    seen: List[str] = []
    key_set = set()
    for row in rows:
        for key in row.keys():
            if key not in key_set:
                key_set.add(key)
                seen.append(key)

    return rows, seen


def build_rows_from_mode_dir(
    dataset_name: str,
    mode_dir: Path,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Build evaluation rows from one ``mode_*`` experiment directory."""
    rows: List[Dict[str, Any]] = []
    result_map = collect_result_files(mode_dir)

    for stem in sorted(result_map.keys(), key=sample_stem_sort_key):
        result_path = result_map[stem]
        sample_dir = result_path.parent
        try:
            result_obj = load_json(result_path)
        except (json.JSONDecodeError, OSError) as e:
            _logger.warning("Skip %s: %s", result_path, e)
            continue

        question = result_question(result_obj)
        reference_answer = resolve_reference_answer(result_obj)
        generated_answer = load_generated_answer(sample_dir, result_obj)
        row = {
            "id": f"{dataset_name}/{mode_dir.name}/{stem}",
            "dataset": dataset_name,
            "mode": mode_dir.name,
            "sample": stem,
            "question": question,
            "reference_answer": reference_answer,
            "generated_answer": generated_answer,
            "Doc_Difficulty": result_doc_difficulty(result_obj),
        }
        rows.append(row)

    base_keys = [
        "id",
        "dataset",
        "mode",
        "sample",
        "question",
        "reference_answer",
        "generated_answer",
        "Doc_Difficulty",
    ]
    return rows, base_keys


def safe_parse_quality_output(text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Parse the required 2-line LLM output with a tolerant fallback."""
    raw = normalize_newlines(text).strip()
    if not raw:
        return None, "empty response"

    candidates: List[str] = [raw]
    fenced = re.findall(r"```(?:\w+)?\s*([\s\S]*?)```", raw, flags=re.IGNORECASE)
    candidates.extend(x.strip() for x in fenced if x.strip())

    seen = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)

        match = SCORE_TAG_RE.search(candidate)
        if not match:
            continue

        score = int(match.group(1))
        lines = [line.strip() for line in normalize_newlines(candidate).split("\n") if line.strip()]
        rationale = ""
        for line in lines:
            if not SCORE_TAG_RE.search(line):
                rationale = line
                break
        if not rationale:
            prefix = candidate[: match.start()].strip()
            rationale = prefix.splitlines()[0].strip() if prefix else ""
        if not rationale:
            rationale = "No rationale provided."

        return {"overall_quality_rationale": rationale, "overall_quality_score": score}, None

    return None, "failed to parse <overall_quality_score> tag"


def maybe_retry_quality_eval(
    model_client: Any,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    max_retries: int = 2,
) -> Dict[str, Any]:
    """Call the judge LLM and retry if the required output format is not met."""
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
                response = model_client.client.chat.completions.create(
                    model=model_name or model_client.model_name,
                    messages=messages,
                    temperature=0,
                    stream=False,
                )
                raw = str(response.choices[0].message.content or "")
            else:
                raw = str(model_client.generate_text(system_prompt, user_prompt) or "")
        except Exception as e:
            last_error = f"llm_call_error: {e}"
            continue

        last_raw = raw
        parsed, parse_err = safe_parse_quality_output(raw)
        if parsed is not None:
            return {
                "ok": True,
                "parsed": parsed,
                "raw": raw,
                "attempts": attempt,
                "error": None,
            }
        last_error = f"parse_error: {parse_err}"

    return {
        "ok": False,
        "parsed": None,
        "raw": last_raw,
        "attempts": total_attempts,
        "error": last_error or "unknown_error",
    }


class OverallQualityEvaluator:
    def __init__(self, model_client: Any, model_name: str, max_retries: int = 2) -> None:
        self.model_client = model_client
        self.model_name = model_name
        self.max_retries = max_retries

    def evaluate_sample(
        self,
        question: str,
        reference_answer: str,
        generated_answer: str,
    ) -> Dict[str, Any]:
        user_prompt = OVERALL_QUALITY_USER_PROMPT.format(
            question=question,
            ground_truth=reference_answer,
            generated_answer=generated_answer,
        )
        return maybe_retry_quality_eval(
            model_client=self.model_client,
            model_name=self.model_name,
            system_prompt=OVERALL_QUALITY_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_retries=self.max_retries,
        )


def _metrics_fingerprint(row: Dict[str, Any]) -> Tuple[str, str, str]:
    q = str(row.get("question", "") or "")
    ref_fp, gen_fp = metrics_input_fingerprint(row)
    return (q, ref_fp, gen_fp)


def _cached_row_metrics_ok(cached: Dict[str, Any]) -> bool:
    try:
        score = int(cached["overall_quality_score"])
    except (KeyError, TypeError, ValueError):
        return False
    if score < 0 or score > 5:
        return False
    return bool(str(cached.get("overall_quality_rationale", "")).strip())


def _can_reuse_cached(row: Dict[str, Any], cached: Dict[str, Any]) -> bool:
    if not _cached_row_metrics_ok(cached):
        return False
    if _metrics_fingerprint(row) != _metrics_fingerprint(cached):
        return False
    return True


def load_cached_samples_json(json_path: Path) -> Dict[str, Dict[str, Any]]:
    if not json_path.is_file():
        return {}
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        _logger.warning("Unreadable cache JSON %s: %s", json_path, e)
        return {}
    samples = data.get("samples")
    if not isinstance(samples, list):
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        sid = sample.get("id")
        if sid is not None and str(sid):
            out[str(sid)] = sample
    return out


def load_cached_samples_csv(csv_path: Path) -> Dict[str, Dict[str, Any]]:
    if not csv_path.is_file():
        return {}
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                return {}
            out: Dict[str, Dict[str, Any]] = {}
            for row in reader:
                sid = row.get("id")
                if sid:
                    out[str(sid)] = dict(row)
            return out
    except OSError as e:
        _logger.warning("Unreadable cache CSV %s: %s", csv_path, e)
        return {}


def load_cached_samples(out_path: Path) -> Dict[str, Dict[str, Any]]:
    json_path = out_path.with_suffix(".json")
    by_id = load_cached_samples_json(json_path)
    if by_id:
        return by_id
    return load_cached_samples_csv(out_path)


def evaluate_rows(
    rows: List[Dict[str, Any]],
    input_column_order: List[str],
    out_path: Path,
    evaluator: OverallQualityEvaluator,
    progress_desc: str = "Samples",
    incremental: bool = True,
    workers: int = 1,
) -> None:
    cached_by_id = load_cached_samples(out_path) if incremental else {}
    n_cached = 0

    out_rows: List[Optional[Dict[str, Any]]] = [None] * len(rows)
    score_sum = 0.0
    status_counts: Dict[str, int] = {}

    def _status(question: str, reference_answer: str, generated_answer: str) -> str:
        q_ok = bool(str(question or "").strip())
        ref_ok = bool(str(reference_answer or "").strip())
        gen_raw = str(generated_answer or "")
        if is_generation_failure_placeholder(gen_raw):
            gen_ok = False
        else:
            gen_ok = bool(gen_raw.strip())
        if not q_ok:
            return "missing_question"
        if not ref_ok and not gen_ok:
            return "both_empty"
        if not ref_ok:
            return "missing_reference"
        if not gen_ok:
            return "missing_generation"
        return "ok"

    pending: List[Tuple[int, Dict[str, Any], str, str, str]] = []
    for idx, row in enumerate(tqdm(rows, desc=f"{progress_desc} scan")):
        sid = str(row.get("id", ""))
        question = str(row.get("question", "") or "")
        reference_answer = str(row.get("reference_answer", "") or "")
        generated_answer = str(row.get("generated_answer", "") or "")
        status = _status(question, reference_answer, generated_answer)
        status_counts[status] = status_counts.get(status, 0) + 1

        cached = cached_by_id.get(sid) if sid else None
        if incremental and status == "ok" and cached is not None and _can_reuse_cached(row, cached):
            merged = {
                **dict(row),
                "overall_quality_rationale": str(cached.get("overall_quality_rationale", "")).strip(),
                "overall_quality_score": int(cached["overall_quality_score"]),
                "status": str(cached.get("status", "ok") or "ok"),
                "error": str(cached.get("error", "") or ""),
                "attempts": int(cached.get("attempts", 0) or 0),
                "raw_output": str(cached.get("raw_output", "") or ""),
            }
            n_cached += 1
            out_rows[idx] = merged
        elif status == "ok":
            pending.append((idx, row, question, reference_answer, generated_answer))
        else:
            if status == "missing_generation" and is_generation_failure_placeholder(
                generated_answer
            ):
                merged = {
                    **dict(row),
                    "overall_quality_rationale": (
                        "Pipeline reported generation failure (Failed to generate answer.); "
                        "skipped LLM judge; score 0."
                    ),
                    "overall_quality_score": 0,
                    "status": status,
                    "error": "",
                    "attempts": 0,
                    "raw_output": "",
                }
            else:
                reason_map = {
                    "missing_question": "Missing question; defaulted to score 1.",
                    "missing_reference": "Missing reference answer; defaulted to score 1.",
                    "missing_generation": "Missing generated answer; defaulted to score 1.",
                    "both_empty": "Reference answer and generated answer are both empty; defaulted to score 1.",
                }
                merged = {
                    **dict(row),
                    "overall_quality_rationale": reason_map.get(
                        status, "Invalid sample; defaulted to score 1."
                    ),
                    "overall_quality_score": 1,
                    "status": status,
                    "error": "",
                    "attempts": 0,
                    "raw_output": "",
                }
            out_rows[idx] = merged

    def _eval_one(
        item: Tuple[int, Dict[str, Any], str, str, str]
    ) -> Tuple[int, Dict[str, Any]]:
        idx, row, question, reference_answer, generated_answer = item
        result = evaluator.evaluate_sample(question, reference_answer, generated_answer)
        if result["ok"]:
            parsed = result["parsed"] or {}
            merged = {
                **dict(row),
                "overall_quality_rationale": parsed["overall_quality_rationale"],
                "overall_quality_score": int(parsed["overall_quality_score"]),
                "status": "ok",
                "error": "",
                "attempts": int(result.get("attempts", 0) or 0),
                "raw_output": str(result.get("raw", "") or ""),
            }
        else:
            merged = {
                **dict(row),
                "overall_quality_rationale": "LLM evaluation failed; defaulted to score 1.",
                "overall_quality_score": 1,
                "status": "llm_failed",
                "error": str(result.get("error", "") or ""),
                "attempts": int(result.get("attempts", 0) or 0),
                "raw_output": str(result.get("raw", "") or ""),
            }
        return idx, merged

    computed = parallel_map_ordered(
        pending,
        _eval_one,
        workers=max(1, int(workers)),
        desc=progress_desc,
    )
    for idx, merged in computed:
        out_rows[idx] = merged

    final_rows: List[Dict[str, Any]] = [r for r in out_rows if isinstance(r, dict)]
    for merged in final_rows:
        score_sum += float(merged["overall_quality_score"])

    n = len(final_rows)
    if n == 0:
        _logger.warning("No rows to write for %s", out_path)
        return

    all_mean = score_sum / n
    valid_rows = [row for row in final_rows if row.get("status") == "ok"]
    valid_mean = (
        sum(float(row["overall_quality_score"]) for row in valid_rows) / len(valid_rows)
        if valid_rows
        else None
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    extra_output = [
        c
        for c in (
            [
                "overall_quality_rationale",
                "overall_quality_score",
                "status",
                "error",
                "attempts",
                "raw_output",
            ]
        )
        if c not in input_column_order
    ]
    fieldnames = list(dict.fromkeys(list(input_column_order) + extra_output))

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in final_rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})

    _logger.info("Wrote per-sample overall-quality metrics to %s", out_path)
    if incremental:
        _logger.info(
            "Incremental: %d rows reused from cache, %d newly evaluated",
            n_cached,
            n - n_cached,
        )

    json_path = out_path.with_suffix(".json")
    payload = {
        "n": n,
        "all_samples_mean": {"overall_quality_score": all_mean},
        "valid_samples_mean": (
            None if valid_mean is None else {"overall_quality_score": valid_mean}
        ),
        "status_counts": status_counts,
        "samples": final_rows,
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    _logger.info("Wrote overall-quality JSON to %s", json_path)

    print(
        "\n%s + %s — overall quality metrics (all rows, n=%d)"
        % (out_path.name, json_path.name, n)
    )
    if incremental:
        print(
            "  incremental: %d reused from cache, %d newly computed"
            % (n_cached, n - n_cached)
        )
    print("  all_samples_mean overall_quality_score: %.6f" % all_mean)
    if valid_mean is None:
        print("  valid_samples_mean overall_quality_score: no valid samples")
    else:
        print(
            "  valid_samples_mean overall_quality_score (status == 'ok', n=%d): %.6f"
            % (len(valid_rows), valid_mean)
        )
    print(
        "  status_counts: "
        + ", ".join(
            f"{key}={status_counts.get(key, 0)}"
            for key in (
                "ok",
                "llm_failed",
                "missing_question",
                "missing_reference",
                "missing_generation",
                "both_empty",
            )
        )
    )


def run_experiment_suite(args: argparse.Namespace, evaluator: OverallQualityEvaluator) -> None:
    base_out = Path(DEFAULT_OUTPUT_DIR)
    result_root = _PKG_ROOT / "experiment_result"
    if args.datasets:
        dataset_dirs = [(result_root / str(name).strip()) for name in args.datasets if str(name).strip()]
    else:
        dataset_dirs = [p for p in sorted(result_root.iterdir()) if p.is_dir()]

    if not dataset_dirs:
        _logger.warning("No dataset dirs found under %s.", result_root)
        return

    for exp_root in dataset_dirs:
        if not exp_root.is_dir():
            _logger.warning("Skip missing dataset dir: %s", exp_root)
            continue
        dataset_name = exp_root.name
        mode_dirs = iter_mode_dirs(exp_root)
        if args.mode_dirs:
            wanted = {str(x).strip() for x in args.mode_dirs if str(x).strip()}
            mode_dirs = [m for m in mode_dirs if m.name in wanted]
        for mode_dir in mode_dirs:
            rows, col_order = build_rows_from_mode_dir(
                dataset_name,
                mode_dir,
            )
            if args.max_samples > 0:
                rows = rows[: args.max_samples]
            if not rows:
                _logger.info("Skip empty mode dir: %s", mode_dir)
                continue
            out_csv = (
                base_out
                / dataset_name
                / f"{mode_dir.name}_overall_quality_metrics_ablation.csv"
            )
            evaluate_rows(
                rows,
                col_order,
                out_csv,
                evaluator,
                progress_desc=f"{dataset_name}/{mode_dir.name}",
                incremental=not args.no_incremental,
                workers=args.workers,
            )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "LLM-based overall answer quality evaluation for generated RAG responses."
        )
    )
    parser.add_argument(
        "datasets",
        nargs="*",
        metavar="NAME",
        help=(
            "Dataset folder names (e.g. arxiv recipe wukong wiki). "
            "Omit to auto-discover under experiment_result/."
        ),
    )
    parser.add_argument(
        "--no-incremental",
        action="store_true",
        help="Recompute every row; do not reuse existing CSV/JSON outputs.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Thread workers for parallel LLM judging.",
    )
    parser.add_argument(
        "--mode_dirs",
        nargs="*",
        default=None,
        help=(
            "Only run specific mode directory names, e.g. "
            "mode_0_qwen2.5-72b-instruct mode_0_deepseek-v3"
        ),
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=0,
        help="Only evaluate first N samples per mode (0 = all).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args(argv)
    evaluator = OverallQualityEvaluator(
        model_client=LLMGenerator(DEFAULT_LLM_MODEL),
        model_name=DEFAULT_LLM_MODEL,
        max_retries=DEFAULT_MAX_RETRIES,
    )
    run_experiment_suite(args, evaluator)


if __name__ == "__main__":
    main(sys.argv[1:])
