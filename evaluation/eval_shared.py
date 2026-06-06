from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar

from tqdm import tqdm

MODE_PATTERN = re.compile(r"^mode_(\d+)(?:_.+)?$")
REFERENCE_DOCUMENT_BLOCKS_KEYS: Tuple[str, ...] = ("Reference_Documents_chunk",)
INTERLEAVED_ANSWER_FILENAME = "Interleaved_answer.md"
T = TypeVar("T")
R = TypeVar("R")


def as_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def result_question(result_obj: Dict[str, Any]) -> str:
    return as_text(result_obj.get("Question"))


def result_json_generated_answer(result_obj: Dict[str, Any]) -> str:
    return as_text(result_obj.get("Answer"))


def result_ground_truth(result_obj: Dict[str, Any]) -> str:
    return as_text(result_obj.get("ground_true"))


def result_image_difficulty(result_obj: Dict[str, Any]) -> Any:
    return result_obj.get("Image_Difficulty")


def result_doc_difficulty(result_obj: Dict[str, Any]) -> Any:
    return result_obj.get("Doc_Difficulty")


def result_use_images_raw(result_obj: Dict[str, Any]) -> Any:
    return result_obj.get("Use_Images")


def result_reference_images_benchmark_raw(result_obj: Dict[str, Any]) -> Any:
    return result_obj.get("Reference_Images_Benchmark")


def result_retrieved_image_list_for_url_extraction(result_obj: Dict[str, Any]) -> List[Any]:
    for k in ("Retrieved_Images", "Retrieved_Reference_Images", "Fused_Reference_Images"):
        raw = result_obj.get(k)
        if isinstance(raw, list) and raw:
            return raw
    raw = result_obj.get("Reference_Images")
    if isinstance(raw, list) and raw and any(isinstance(x, dict) for x in raw):
        return raw
    return []


def normalize_image_path(path: str) -> str:
    return path.strip().replace("\\", "/")


def collect_result_files(mode_dir: Path) -> Dict[str, Path]:
    """Map sample stem (e.g., ARXIV_0) -> result.json path."""
    out: Dict[str, Path] = {}
    for sample_dir in sorted(mode_dir.iterdir()):
        if not sample_dir.is_dir():
            continue
        result_path = sample_dir / "result.json"
        if result_path.is_file():
            out[sample_dir.name] = result_path
    return out


def sample_stem_sort_key(stem: str) -> Tuple[str, int, str]:
    """
    Natural sort key for sample stems like ARXIV_0, ARXIV_12.
    Falls back to plain string ordering when no numeric suffix exists.
    """
    s = str(stem).strip()
    m = re.match(r"^(.*?)(?:_(\d+))?$", s)
    if not m:
        return (s, 10**18, s)
    prefix = (m.group(1) or s).lower()
    idx_raw = m.group(2)
    if idx_raw is None:
        return (prefix, 10**18, s)
    return (prefix, int(idx_raw), s)


def iter_mode_dirs(experiment_dataset_dir: Path) -> List[Path]:
    out: List[Path] = []
    for child in sorted(experiment_dataset_dir.iterdir()):
        if child.is_dir() and MODE_PATTERN.match(child.name):
            out.append(child)
    return out


def _next_nonspace_char_with_index(text: str, start: int) -> Tuple[str, int]:
    n = len(text)
    i = start
    while i < n and text[i].isspace():
        i += 1
    if i < n:
        return text[i], i
    return "", -1


def _repair_unescaped_quotes_in_json_strings(text: str) -> str:
    """
    Best-effort fix for malformed JSON where a string contains unescaped `"` characters.
    """
    out: List[str] = []
    in_string = False
    escaped = False

    for i, ch in enumerate(text):
        if not in_string:
            out.append(ch)
            if ch == '"':
                in_string = True
                escaped = False
            continue

        if escaped:
            out.append(ch)
            escaped = False
            continue

        if ch == "\\":
            out.append(ch)
            escaped = True
            continue

        if ch == '"':
            nxt, nxt_i = _next_nonspace_char_with_index(text, i + 1)
            end_ok = False
            if nxt in (":", "}", "]", ""):
                end_ok = True
            elif nxt == ",":
                nxt2, _ = _next_nonspace_char_with_index(text, nxt_i + 1)
                if nxt2 in ('"', "{", "[", "}", "]"):
                    end_ok = True
            if end_ok:
                out.append(ch)
                in_string = False
                continue
            out.append('\\"')
            continue

        out.append(ch)

    return "".join(out)


def load_json(path: Path) -> Dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        repaired = _repair_unescaped_quotes_in_json_strings(raw)
        return json.loads(repaired)


def load_cached_samples(out_path: Path) -> Dict[str, Dict[str, Any]]:
    """Load prior per-sample cache from sibling JSON (preferred) or CSV."""
    json_path = out_path.with_suffix(".json")
    if json_path.is_file():
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            samples = data.get("samples")
            if isinstance(samples, list):
                out: Dict[str, Dict[str, Any]] = {}
                for s in samples:
                    if isinstance(s, dict) and s.get("id") is not None:
                        sid = str(s.get("id")).strip()
                        if sid:
                            out[sid] = s
                if out:
                    return out
        except (json.JSONDecodeError, OSError):
            pass

    if out_path.is_file():
        import csv

        try:
            with out_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                out = {}
                for row in reader:
                    sid = str(row.get("id", "")).strip()
                    if sid:
                        out[sid] = dict(row)
                return out
        except OSError:
            pass
    return {}


def parallel_map_ordered(
    items: List[T],
    worker_fn: Callable[[T], R],
    workers: int,
    desc: Optional[str] = None,
) -> List[R]:
    """
    Map with optional thread parallelism; keeps input order and shows tqdm progress.
    """
    if not items:
        return []
    if workers <= 1:
        return [worker_fn(x) for x in tqdm(items, desc=desc or "Items")]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(
            tqdm(
                ex.map(worker_fn, items),
                total=len(items),
                desc=desc or "Items",
            )
        )


def extract_answer_from_interleaved_markdown(text: str) -> str:
    if not text:
        return ""
    lines = str(text).replace("\r\n", "\n").replace("\r", "\n").split("\n")

    def _parse_answer_heading(line: str) -> Tuple[bool, str]:
        s = line.strip()
        if not s:
            return False, ""
        s = re.sub(r"^#{1,6}\s*", "", s).strip()
        m = re.match(
            r"^(?:(?:\*\*|__)\s*)?Answer(?:\s*(?:\*\*|__))?\s*:\s*(.*)$",
            s,
            flags=re.IGNORECASE,
        )
        if not m:
            return False, ""
        inline = m.group(1).strip()
        inline = re.sub(r"(?:\s*(?:\*\*|__))\s*$", "", inline).strip()
        return True, inline

    for idx, line in enumerate(lines):
        ok, inline = _parse_answer_heading(line)
        if ok:
            tail = lines[idx + 1 :]
            if inline:
                return "\n".join([inline] + tail).strip()
            return "\n".join(tail).strip()
    return text.strip()


def load_generated_answer(sample_dir: Path, result_obj: Dict[str, Any]) -> str:
    md_path = sample_dir / INTERLEAVED_ANSWER_FILENAME
    if md_path.is_file():
        raw = md_path.read_text(encoding="utf-8", errors="replace")
        return extract_answer_from_interleaved_markdown(raw)
    return result_json_generated_answer(result_obj)


def resolve_reference_answer(result_obj: Dict[str, Any]) -> str:
    return result_ground_truth(result_obj)


# -----------------------------------------------------------------------------
# Shared generation-eval helpers (evl_generation_T / O / I)
# -----------------------------------------------------------------------------

FAILED_GENERATION_MARKER = "Failed to generate answer."

_MARKDOWN_IMAGE_INLINE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MARKDOWN_IMAGE_REF = re.compile(r"!\[[^\]]*\]\s*\[[^\]]*\]")
_HTML_IMG_TAG = re.compile(r"<img\b[^>]*>", re.IGNORECASE)


def normalize_generation_text(text: Optional[str]) -> str:
    """Collapse whitespace; empty string for None or non-string input."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return re.sub(r"\s+", " ", text).strip()


def is_generation_failure_placeholder(text: Optional[str]) -> bool:
    """True if ``text`` is only the pipeline failure placeholder (whitespace-normalized)."""
    if text is None:
        return False
    return normalize_generation_text(str(text)) == normalize_generation_text(
        FAILED_GENERATION_MARKER
    )


def strip_markdown_images(text: Optional[str]) -> str:
    """Remove Markdown image syntax and HTML ``<img>`` tags."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    s = _MARKDOWN_IMAGE_INLINE.sub("", text)
    s = _MARKDOWN_IMAGE_REF.sub("", s)
    s = _HTML_IMG_TAG.sub("", s)
    return s


def metrics_input_fingerprint(row: Dict[str, Any]) -> Tuple[str, str]:
    """
    (reference, generation) strings for incremental cache comparison.
    Failure placeholder maps to empty generation so caches invalidate when rules change.
    """
    ref_fp = strip_markdown_images(str(row.get("reference_answer", "") or ""))
    gen_raw = str(row.get("generated_answer", "") or "")
    gen_fp = (
        ""
        if is_generation_failure_placeholder(gen_raw)
        else strip_markdown_images(gen_raw)
    )
    return ref_fp, gen_fp
