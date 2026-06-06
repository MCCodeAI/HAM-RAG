#!/usr/bin/env python3
"""
Image-related generation metrics (ported from MMRAG_eval/eval_all.py).

- Image Precision / Image Recall / Image F1-Score: overlap between ``used_images`` and ``reference_images``.
- Image Context BERTScore: mean BERTScore of markdown context around each reference image path.

**Data layout** (``evaluation/evl_generation_T.py``):
  - Benchmark: ``benchmark/<dataset>/<dataset>_mqa.jsonl`` (``Reference_Images`` or legacy ``Reference Images``, ``Answer_Interleaved``, …).
  - Runs: ``experiment_result/<dataset>/mode_*_.../<SAMPLE>/result.json`` + optional ``Interleaved_answer.md``.
  - Ground-truth / generated answers resolved like ``evl_generation_T`` (canonical ``Question`` / ``Answer`` in JSON).
  - ``Use_Images`` (legacy ``Use Images``); reference image paths from benchmark rows for overlap metrics.

**Outputs** (parallel to text generation eval):
  - Default: ``evaluation_result/generation/<dataset>/<mode_dir>_image_metrics.csv``
    and ``.../<mode_dir>_image_metrics.json`` (``means`` + ``samples``).
  - ``--from_file``: ``--output_csv`` path plus the same basename with ``.json``.

**Incremental (default):** if the ``.json`` next to the CSV exists (else tries CSV),
  rows are skipped when ``id`` matches and inputs are unchanged (reference/generated
  answer + image lists) and all metric columns are present. New samples or updated
  answers are evaluated; then CSV/JSON are rewritten in full. Use ``--no-incremental``
  to ignore cache and recompute everything.

If ``generated_answer`` is the failure placeholder ``Failed to generate answer.``, status is
``missing_generation``: image metrics and image-context BERTScore are skipped (all zeros).
Aggregates include ``all_samples_mean`` (all rows) and ``valid_samples_mean`` (``status == 'ok'`` only).

Example::

  cd /data/main/ziyang/HamRAG
  python evaluation/evl_generation_I.py
  python evaluation/evl_generation_I.py arxiv wukong
  python evaluation/evl_generation_I.py --device cuda:0
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import sys
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from bert_score import score as bert_scorer
from tqdm import tqdm

_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from evaluation.eval_shared import (
    collect_result_files,
    is_generation_failure_placeholder,
    iter_mode_dirs,
    load_generated_answer,
    load_json,
    metrics_input_fingerprint,
    normalize_image_path,
    parallel_map_ordered,
    resolve_reference_answer,
    sample_stem_sort_key,
    result_doc_difficulty,
    result_image_difficulty,
    result_reference_images_benchmark_raw,
    result_use_images_raw,
)
LOCAL_MODEL_DIR = "model"

_logger = logging.getLogger(__name__)
DEFAULT_OUTPUT_DIR = "evaluation_result/generation"
IMAGE_CONTEXT_WINDOW_CHARS = 500


def clean_text(text: str) -> str:
    text = re.sub(r"\[source_file:.*?\]", "", text)
    text = re.sub(r"!\[.*?\]\(.*?\)", "", text)
    return text.strip()


def evaluate_image_generation(used_images, relevant_images):
    """Image Precision, Image Recall, Image F1-Score (set overlap vs reference images)."""
    used_set = set(used_images)
    relevant_set = set(relevant_images)
    if not used_set and not relevant_set:
        return {
            "Image Precision": 1.0,
            "Image Recall": 1.0,
            "Image F1-Score": 1.0,
        }
    true_positives = len(used_set.intersection(relevant_set))
    precision = true_positives / len(used_set) if len(used_set) > 0 else 0.0
    recall = true_positives / len(relevant_set) if len(relevant_set) > 0 else 0.0
    f1 = (
        2 * (precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "Image Precision": precision,
        "Image Recall": recall,
        "Image F1-Score": f1,
    }


def _extract_image_contexts(text: str) -> dict:
    """Extract image contexts using a fixed local character window around each image markdown."""
    image_pattern = re.compile(r"!\[.*?\]\((.*?)\)")
    contexts = {}

    for match in image_pattern.finditer(text):
        image_path = match.group(1).strip()
        start, end = match.span()

        left_start = max(0, start - IMAGE_CONTEXT_WINDOW_CHARS)
        right_end = min(len(text), end + IMAGE_CONTEXT_WINDOW_CHARS)
        local_context = f"{text[left_start:start]} {text[end:right_end]}"

        local_context = image_pattern.sub("", local_context)
        local_context = re.sub(r"\s+", " ", local_context).strip()
        contexts[image_path] = local_context

    return contexts


def evaluate_image_context_consistency(
    generated_text, reference_text, reference_images, text_evaluator
):
    """
    Per reference image, compare surrounding markdown context in generated vs reference answer.
    Returns mean Image Context BERTScore.
    """
    if not reference_images:
        return {"Image Context BERTScore": 1.0}
    reference_contexts = _extract_image_contexts(reference_text)
    generated_contexts = _extract_image_contexts(generated_text)
    list_bertscore: List[float] = []
    for ref_image in reference_images:
        ref_image = str(ref_image).strip()
        if ref_image not in generated_contexts:
            list_bertscore.append(0.0)
        else:
            ref_context = reference_contexts.get(ref_image, "")
            gen_context = generated_contexts.get(ref_image, "")
            if not ref_context or not gen_context:
                list_bertscore.append(0.0)
            else:
                list_bertscore.append(
                    text_evaluator.evaluate(gen_context, ref_context)["BERTScore"]
                )
    return {
        "Image Context BERTScore": mean(list_bertscore) if list_bertscore else 0.0,
    }


class TextGenerationEvaluator:
    """Loads local BERT for BERTScore only (image-context pairs)."""

    def __init__(self, device: Optional[str] = None):
        print("\nInitializing BERTScore model, this may take some time...")
        if device is not None:
            self.device = device
        elif torch.cuda.is_available():
            self.device = "cuda:0"
        else:
            self.device = "cpu"
        print(f" Device to be used: {self.device}")
        self.bert_model_path = os.path.join(LOCAL_MODEL_DIR, "bert-base-uncased")
        if not os.path.exists(self.bert_model_path):
            raise FileNotFoundError(
                f"Error: BERTScore model folder 'bert-base-uncased' not found in '{LOCAL_MODEL_DIR}'. "
                "Please download the model manually."
            )
        print(" BERTScore model path ready.")

    def evaluate(self, generated_text, reference_text):
        cleaned_generated_text = clean_text(generated_text)
        cleaned_reference_text = clean_text(reference_text)
        if cleaned_generated_text and cleaned_reference_text:
            _, _, f1 = bert_scorer(
                [cleaned_generated_text],
                [cleaned_reference_text],
                model_type=self.bert_model_path,
                num_layers=12,
                verbose=False,
                device=self.device,
            )
            return {"BERTScore": f1.mean().item()}
        return {"BERTScore": 0.0}


# --- I/O (aligned with evl_generation_T) ---

IMAGE_METRIC_KEYS = [
    "image_precision",
    "image_recall",
    "image_f1",
    "image_context_bertscore",
]


def normalize_image_field(raw: Any) -> List[str]:
    """Parse ``Reference_Images`` / ``Use_Images``-style list (strings or {\"url\": ...})."""
    out: List[str] = []
    for item in raw or []:
        if isinstance(item, dict):
            u = str(item.get("url", "")).strip()
            if u:
                out.append(normalize_image_path(u))
        elif isinstance(item, str):
            s = item.strip()
            if s:
                out.append(normalize_image_path(s))
    return out


def _parse_json_list_cell(val: Any) -> List[str]:
    if val is None or (isinstance(val, str) and not str(val).strip()):
        return []
    if isinstance(val, list):
        return normalize_image_field(val)
    s = str(val).strip()
    try:
        data = json.loads(s)
        if isinstance(data, list):
            return normalize_image_field(data)
    except json.JSONDecodeError:
        pass
    return normalize_image_field([s])


FILE_REQUIRED_COLUMNS = (
    "id",
    "reference_answer",
    "generated_answer",
    "reference_images",
    "used_images",
)


def load_input_rows(path: Path) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Load JSONL or CSV; ``reference_images`` / ``used_images`` as JSON array strings."""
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

    seen: List[str] = []
    key_set = set()
    for row in rows:
        for k in row.keys():
            if k not in key_set:
                key_set.add(k)
                seen.append(k)

    return rows, seen


def build_rows_from_mode_dir(
    dataset_name: str,
    mode_dir: Path,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """One row per ``result.json``: answers like evl_generation_T + image lists."""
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
        ref = resolve_reference_answer(result_obj)
        gen = load_generated_answer(sample_dir, result_obj)
        ref_images = normalize_image_field(result_reference_images_benchmark_raw(result_obj))
        used_images = normalize_image_field(result_use_images_raw(result_obj))
        row = {
            "id": f"{dataset_name}/{mode_dir.name}/{stem}",
            "dataset": dataset_name,
            "mode": mode_dir.name,
            "sample": stem,
            "reference_answer": ref,
            "generated_answer": gen,
            "reference_images": ref_images,
            "used_images": used_images,
            "Image_Difficulty": result_image_difficulty(result_obj),
            "Doc_Difficulty": result_doc_difficulty(result_obj),
        }
        rows.append(row)
    base_keys = [
        "id",
        "dataset",
        "mode",
        "sample",
        "reference_answer",
        "generated_answer",
        "reference_images",
        "used_images",
        "Image_Difficulty",
        "Doc_Difficulty",
    ]
    return rows, base_keys


def _row_reference_images(row: Dict[str, Any]) -> List[str]:
    ri = row.get("reference_images")
    if isinstance(ri, list):
        return normalize_image_field(ri)
    return _parse_json_list_cell(ri)


def _row_used_images(row: Dict[str, Any]) -> List[str]:
    ui = row.get("used_images")
    if isinstance(ui, list):
        return normalize_image_field(ui)
    return _parse_json_list_cell(ui)


def _metrics_fingerprint(row: Dict[str, Any]) -> Tuple[str, str, Tuple[str, ...], Tuple[str, ...]]:
    """Stable comparison key for whether cached metrics still apply to this row."""
    ref_fp, gen_fp = metrics_input_fingerprint(row)
    ri = tuple(_row_reference_images(row))
    ui = tuple(_row_used_images(row))
    return ref_fp, gen_fp, ri, ui


def _cached_row_metrics_ok(cached: Dict[str, Any]) -> bool:
    for k in IMAGE_METRIC_KEYS:
        if k not in cached:
            return False
        try:
            float(cached[k])
        except (TypeError, ValueError):
            return False
    return True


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
    for s in samples:
        if not isinstance(s, dict):
            continue
        sid = s.get("id")
        if sid is not None and str(sid):
            out[str(sid)] = s
    return out


def load_cached_samples_csv(csv_path: Path) -> Dict[str, Dict[str, Any]]:
    """Fallback when JSON is missing (e.g. older runs); list columns parsed when possible."""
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
                if not sid:
                    continue
                rec = dict(row)
                for k in ("reference_images", "used_images"):
                    v = rec.get(k, "")
                    if isinstance(v, str) and v.strip().startswith("["):
                        try:
                            rec[k] = json.loads(v)
                        except json.JSONDecodeError:
                            pass
                out[str(sid)] = rec
            return out
    except OSError as e:
        _logger.warning("Unreadable cache CSV %s: %s", csv_path, e)
        return {}


def load_cached_samples(out_path: Path) -> Dict[str, Dict[str, Any]]:
    """Prefer JSON next to ``out_path``; fall back to CSV."""
    json_path = out_path.with_suffix(".json")
    by_id = load_cached_samples_json(json_path)
    if by_id:
        return by_id
    return load_cached_samples_csv(out_path)


def evaluate_rows(
    rows: List[Dict[str, Any]],
    input_column_order: List[str],
    out_path: Path,
    text_evaluator: TextGenerationEvaluator,
    progress_desc: str = "Samples",
    incremental: bool = True,
    workers: int = 1,
) -> None:
    """Compute image + image-context metrics; write CSV and JSON (same basename, .json)."""
    cached_by_id = load_cached_samples(out_path) if incremental else {}
    n_cached = 0

    out_rows: List[Optional[Dict[str, Any]]] = [None] * len(rows)
    sum_metrics = {k: 0.0 for k in IMAGE_METRIC_KEYS}
    status_counts: Dict[str, int] = {}

    def _status(ref_t: str, gen_t: str) -> str:
        ref_ok = bool((ref_t or "").strip())
        gen_raw = str(gen_t or "")
        if is_generation_failure_placeholder(gen_raw):
            gen_ok = False
        else:
            gen_ok = bool(gen_raw.strip())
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
        ref_t = str(row.get("reference_answer", "") or "")
        gen_t = str(row.get("generated_answer", "") or "")
        status = _status(ref_t, gen_t)
        status_counts[status] = status_counts.get(status, 0) + 1

        cached = cached_by_id.get(sid) if sid else None
        if incremental and cached is not None and _can_reuse_cached(row, cached):
            merged = {
                **dict(row),
                **{k: float(cached[k]) for k in IMAGE_METRIC_KEYS},
                "status": cached.get("status", status),
            }
            n_cached += 1
            out_rows[idx] = merged
            continue

        if status == "ok":
            pending.append((idx, row, ref_t, gen_t, status))
        else:
            flat = {k: 0.0 for k in IMAGE_METRIC_KEYS}
            out_rows[idx] = {**dict(row), **flat, "status": status}

    def _eval_one(item: Tuple[int, Dict[str, Any], str, str, str]) -> Tuple[int, Dict[str, Any]]:
        idx, row, ref_t, gen_t, status = item
        ref_imgs = _row_reference_images(row)
        used_imgs = _row_used_images(row)
        img_d = evaluate_image_generation(used_imgs, ref_imgs)
        ctx_d = evaluate_image_context_consistency(
            gen_t, ref_t, ref_imgs, text_evaluator
        )
        flat = {
            "image_precision": img_d["Image Precision"],
            "image_recall": img_d["Image Recall"],
            "image_f1": img_d["Image F1-Score"],
            "image_context_bertscore": ctx_d["Image Context BERTScore"],
        }
        return idx, {**dict(row), **flat, "status": status}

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
        for k in IMAGE_METRIC_KEYS:
            sum_metrics[k] += float(merged[k])

    n = len(final_rows)
    if n == 0:
        _logger.warning("No rows to write for %s", out_path)
        return

    all_samples_mean = {k: sum_metrics[k] / n for k in IMAGE_METRIC_KEYS}
    valid_rows = [r for r in final_rows if r.get("status") == "ok"]
    valid_n = len(valid_rows)
    valid_samples_mean: Optional[Dict[str, float]] = None
    if valid_n > 0:
        valid_sums = {k: 0.0 for k in IMAGE_METRIC_KEYS}
        for r in valid_rows:
            for k in IMAGE_METRIC_KEYS:
                valid_sums[k] += float(r[k])
        valid_samples_mean = {k: valid_sums[k] / valid_n for k in IMAGE_METRIC_KEYS}

    means = all_samples_mean

    out_path.parent.mkdir(parents=True, exist_ok=True)
    extra = [c for c in (["status"] + IMAGE_METRIC_KEYS) if c not in input_column_order]
    fieldnames = list(dict.fromkeys(list(input_column_order) + extra))

    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in final_rows:
            csv_row = dict(r)
            for list_key in ("reference_images", "used_images"):
                v = csv_row.get(list_key)
                if isinstance(v, list):
                    csv_row[list_key] = json.dumps(v, ensure_ascii=False)
            w.writerow({k: csv_row.get(k, "") for k in fieldnames})

    _logger.info("Wrote per-sample image metrics to %s", out_path)
    if incremental:
        _logger.info(
            "Incremental: %d rows reused from cache, %d newly evaluated",
            n_cached,
            n - n_cached,
        )

    json_path = out_path.with_suffix(".json")
    payload = {
        "n": n,
        "all_samples_mean": all_samples_mean,
        "valid_samples_mean": valid_samples_mean,
        "status_counts": status_counts,
        "means": means,
        "samples": final_rows,
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    _logger.info("Wrote image metrics JSON to %s", json_path)

    print(
        "\n%s + %s — image metrics (all rows, n=%d)"
        % (out_path.name, json_path.name, n)
    )
    if incremental:
        print(
            "  incremental: %d reused from cache, %d newly computed"
            % (n_cached, n - n_cached)
        )
    print("  all_samples_mean (n=%d):" % n)
    print("    image_precision:          %.6f" % all_samples_mean["image_precision"])
    print("    image_recall:             %.6f" % all_samples_mean["image_recall"])
    print("    image_f1:                 %.6f" % all_samples_mean["image_f1"])
    print("    image_context_bertscore:  %.6f" % all_samples_mean["image_context_bertscore"])
    if valid_samples_mean is None:
        print("  valid_samples_mean:         no valid samples (status == 'ok')")
    else:
        print("  valid_samples_mean (status == 'ok', n=%d):" % valid_n)
        print("    image_precision:          %.6f" % valid_samples_mean["image_precision"])
        print("    image_recall:             %.6f" % valid_samples_mean["image_recall"])
        print("    image_f1:                 %.6f" % valid_samples_mean["image_f1"])
        print("    image_context_bertscore:  %.6f" % valid_samples_mean["image_context_bertscore"])
    print(
        "  status_counts: "
        + ", ".join(
            f"{k}={status_counts.get(k, 0)}"
            for k in ("ok", "missing_generation", "missing_reference", "both_empty")
        )
    )


def run_experiment_suite(args: argparse.Namespace, text_evaluator: TextGenerationEvaluator) -> None:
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
            rows, col_order = build_rows_from_mode_dir(dataset_name, mode_dir)
            if not rows:
                _logger.info("Skip empty mode dir: %s", mode_dir)
                continue
            out_csv = base_out / dataset_name / f"{mode_dir.name}_image_metrics.csv"
            evaluate_rows(
                rows,
                col_order,
                out_csv,
                text_evaluator,
                progress_desc=f"{dataset_name}/{mode_dir.name}",
                incremental=not args.no_incremental,
                workers=args.workers,
            )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Image Precision/Recall/F1 + Image Context BERTScore; "
            "same benchmark/experiment_result layout as evl_generation_T.py."
        )
    )
    p.add_argument(
        "datasets",
        nargs="*",
        metavar="NAME",
        help=(
            "Dataset folder names (e.g. arxiv wukong). "
            "Omit to auto-discover under experiment_result/."
        ),
    )
    p.add_argument(
        "--device",
        type=str,
        default=None,
        help="cuda, cuda:0, or cpu (default: cuda:0 if available else cpu).",
    )
    p.add_argument(
        "--mode_dirs",
        nargs="*",
        default=None,
        help=(
            "Only run specific mode directory names, e.g. "
            "mode_0_qwen2.5-72b-instruct mode_0_deepseek-v3"
        ),
    )
    p.add_argument(
        "--no-incremental",
        action="store_true",
        help="Recompute every row; do not reuse metrics from existing CSV/JSON.",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Thread workers for per-sample image metric evaluation.",
    )
    return p.parse_args(argv)


def _resolve_eval_device(arg_device: Optional[str]) -> Optional[str]:
    if arg_device is None:
        return None
    d = str(arg_device).strip()
    if d.lower() in ("cuda", "gpu"):
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return d


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args(argv)
    if not os.path.exists(LOCAL_MODEL_DIR):
        raise SystemExit(
            f"Local model folder '{LOCAL_MODEL_DIR}' not found (need bert-base-uncased/)."
        )

    device = _resolve_eval_device(args.device)
    text_evaluator = TextGenerationEvaluator(device=device)
    run_experiment_suite(args, text_evaluator)


if __name__ == "__main__":
    main(sys.argv[1:])
