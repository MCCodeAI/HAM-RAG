"""Shared persistence for HamRAG_answer.md and HamRAG_result.json across HamRAG and MRAG generators."""

from __future__ import annotations

import json
import logging
import os
import re
import math
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_ILLEGAL_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ILLEGAL_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def normalize_metadata(md: Any) -> dict:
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


def build_reference_docs(
    result: Dict[str, Any], use_withoutcontext: bool
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Aggregate filename -> chunk entries with index and content from retrieval results."""
    reference_docs_withoutcontext: List[Dict[str, Any]] = []
    reference_docs_withcontext: List[Dict[str, Any]] = []

    def _append_chunk(metadata: Any, content: Any = "", content_hash: Any = "") -> None:
        metadata = normalize_metadata(metadata)
        if (
            not isinstance(metadata, dict)
            or "source_file" not in metadata
            or "chunk_index" not in metadata
        ):
            return
        filename_ref = metadata["source_file"]
        chunk_index = metadata["chunk_index"]
        if filename_ref is None or chunk_index is None:
            return
        chunk_index = str(chunk_index)
        chunk_content = str(content) if content is not None else ""
        chunk_hash = str(content_hash) if content_hash is not None else ""
        target = (
            reference_docs_withoutcontext
            if use_withoutcontext
            else reference_docs_withcontext
        )
        found = False
        for doc in target:
            if doc["filename"] == filename_ref:
                existing = next(
                    (c for c in doc["chunk"] if c.get("index") == chunk_index), None
                )
                if existing is None:
                    doc["chunk"].append(
                        {"index": chunk_index, "content": chunk_content, "hash": chunk_hash}
                    )
                else:
                    if not existing.get("content") and chunk_content:
                        existing["content"] = chunk_content
                    if not existing.get("hash") and chunk_hash:
                        existing["hash"] = chunk_hash
                found = True
                break
        if not found:
            target.append(
                {
                    "filename": filename_ref,
                    "chunk": [
                        {"index": chunk_index, "content": chunk_content, "hash": chunk_hash}
                    ],
                }
            )

    fused = result.get("fused_text_results")
    if fused:
        for score, metadata, document, bm25_score, dense_score in fused:
            md = normalize_metadata(metadata)
            _append_chunk(md, document, md.get("hash", ""))
    else:
        for doc in result.get("retrieved_docs", []):
            _append_chunk(
                {
                    "source_file": doc.get("source_file"),
                    "chunk_index": doc.get("chunk_index"),
                },
                doc.get("content", ""),
                doc.get("text_id", "") or doc.get("hash", ""),
            )

    return reference_docs_withoutcontext, reference_docs_withcontext


# Backward-compatible alias
_build_reference_docs = build_reference_docs


def collect_all_reference_image_urls(result: Dict[str, Any]) -> List[Dict[str, str]]:
    """All image references from retrieved_docs in retrieval order (no dedup)."""
    refs: List[Dict[str, str]] = []
    for doc in result.get("retrieved_docs") or []:
        for img in doc.get("images") or []:
            u = img.get("img_url")
            if u:
                refs.append(
                    {
                        "url": u,
                        "filename": str(
                            img.get("source_file")
                            or doc.get("source_file")
                            or os.path.basename(str(u))
                        ),
                        "index": str(img.get("chunk_index", "")),
                        "hash": str(
                            img.get("hash")
                            or img.get("id")
                            or img.get("image_id")
                            or ""
                        ),
                        "content": str(
                            img.get("content")
                            or img.get("alt_text")
                            or img.get("context")
                            or ""
                        ),
                    }
                )
    return refs


def collect_selected_reference_image_urls(
    selected_images: List[Dict[str, Any]]
) -> List[Dict[str, str]]:
    """Image references from CLIP-selected images (MLLM)."""
    refs: List[Dict[str, str]] = []
    for img in selected_images or []:
        u = img.get("img_url")
        if u:
            refs.append(
                {
                    "url": u,
                    "filename": str(
                        img.get("source_file") or os.path.basename(str(u))
                    ),
                    "index": str(img.get("chunk_index", "")),
                    "hash": str(
                        img.get("hash") or img.get("id") or img.get("image_id") or ""
                    ),
                    "content": str(
                        img.get("content")
                        or img.get("alt_text")
                        or img.get("context")
                        or ""
                    ),
                }
            )
    return refs


def reference_image_urls_from_fused(result: Dict[str, Any]) -> List[Dict[str, str]]:
    """Reference images (url + content) from HamRAG fused_img_results Milvus hits."""
    refs: List[Dict[str, str]] = []
    for item in result.get("fused_img_results", []):
        if len(item) == 5:
            _, metadata, content, _, _ = item
        elif len(item) == 3:
            _, metadata, content = item
        else:
            continue
        metadata = normalize_metadata(metadata)
        if isinstance(metadata, dict) and metadata.get("img_url"):
            refs.append(
                {
                    "url": metadata["img_url"],
                    "filename": str(
                        metadata.get("source_file")
                        or os.path.basename(str(metadata["img_url"]))
                    ),
                    "index": str(metadata.get("chunk_index", "")),
                    "hash": str(metadata.get("hash", "")),
                    "content": str(
                        content
                        or metadata.get("content")
                        or metadata.get("alt_text")
                        or ""
                    ),
                }
            )
    return refs


def hamrag_parse_use_images(answer: str, *, include_img_placeholders: bool = False) -> List[str]:
    """Image paths/URLs in answer (Markdown order, deduped).

    When ``include_img_placeholders`` is True, unresolved ``![](imgN)`` paths count as used (MRAG).
    """
    use_images: List[str] = []
    if not answer:
        return use_images
    patterns = [
        r"!\[.*?\]\((image/[^\)]+)\)",
        r"!\[.*?\]\((https?://[^\)]+)\)",
        r"!\[.*?\]\(([^\)]+\.(?:jpg|jpeg|png|gif|bmp|webp|svg))\)",
    ]
    if include_img_placeholders:
        patterns.append(r"!\[.*?\]\((img\d+)\)")
    patterns.append(r'(https?://[^\s<>"\[\]{}|\\\^`]+\.(?:jpg|jpeg|png|gif|bmp|webp|svg))')

    pos_urls: List[Tuple[int, str]] = []
    for pat in patterns:
        for m in re.finditer(pat, answer, re.IGNORECASE):
            pos_urls.append((m.start(), m.group(1)))

    pos_urls.sort(key=lambda x: x[0])
    seen: set = set()
    for _, url in pos_urls:
        if url not in seen:
            seen.add(url)
            use_images.append(url)
    return use_images


def rule_parse_use_images(answer: str) -> List[str]:
    """Rule-based output: extract paths from ``![alt](path)`` in order."""
    use_images: List[str] = []
    if not answer:
        return use_images
    clean = re.sub(r"\x1b\[[0-9;]*m", "", answer)
    for m in re.finditer(r"!\[[^\]]*\]\(([^)]+)\)", clean):
        url = m.group(1).strip()
        if url and url not in use_images:
            use_images.append(url)
    return use_images


def _build_benchmark_result_json(
    result: Dict[str, Any],
    *,
    hamrag_mode: Optional[int],
    use_rule_parse_use_images: bool = False,
    reference_images: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Unified eval JSON for HamRAG (``hamrag_mode`` set) and MRAG (``hamrag_mode`` is None)."""
    if hamrag_mode is not None:
        if hamrag_mode in (0, 1):
            reference_chunks, _ = build_reference_docs(result, True)
        else:
            _, reference_chunks = build_reference_docs(result, False)
        images_out = reference_image_urls_from_fused(result)
        use_images = hamrag_parse_use_images(
            result.get("generated_answer", ""), include_img_placeholders=False
        )
    else:
        _, reference_chunks = build_reference_docs(result, False)
        if reference_images is None:
            selected = result.get("selected_images")
            if selected:
                images_out = collect_selected_reference_image_urls(selected)
            else:
                images_out = collect_all_reference_image_urls(result)
        else:
            images_out = reference_images
        if use_rule_parse_use_images:
            use_images = rule_parse_use_images(result.get("generated_answer", ""))
        else:
            use_images = hamrag_parse_use_images(
                result.get("generated_answer", ""), include_img_placeholders=True
            )

    return {
        "Question": result["question"],
        "Answer": result["generated_answer"],
        "ground_true": result.get("ground_true", ""),
        "Image_Difficulty": result.get("Image_Difficulty", ""),
        "Doc_Difficulty": result.get("Doc_Difficulty", ""),
        "Reference_Documents": list(result.get("Reference_Documents", []) or []),
        "Reference_Documents_chunk": reference_chunks,
        "Reference_Images": images_out,
        "Reference_Images_Benchmark": list(
            result.get("Reference_Images_Benchmark", []) or []
        ),
        "Use_Images": use_images,
    }


def save_hamrag_result(
    result: Dict[str, Any],
    output_dir: str,
    *,
    mode: Optional[int] = None,
    use_rule_parse_use_images: bool = False,
    reference_images: Optional[List[Dict[str, str]]] = None,
) -> None:
    """Write answer markdown and benchmark ``result.json`` under ``output_dir/<filename>/``.

    HamRAG and MRAG share the same JSON field names (``Question`` / ``Answer`` / chunk list / …).
    Retrieval details differ: HamRAG uses fused Milvus hits; MRAG uses ``retrieved_docs`` /
    ``selected_images``.

    Parameters
    ----------
    mode
        HamRAG ablation mode when using fused retrieval; ``None`` for MRAG.
    use_rule_parse_use_images
        Only when ``mode is None`` (MRAG): rule-based ``Use_Images`` parsing.
    reference_images
        Optional override for MRAG ``Reference_Images`` in JSON when ``mode is None``.
    """
    if not result.get("generated_answer"):
        return
    filename = result.get("filename", "default")
    file_path = os.path.join(output_dir, filename)
    os.makedirs(file_path, exist_ok=True)

    try:
        answer_filepath = os.path.join(file_path, "Interleaved_answer.md")
        body = (
            f"Question:\n{result['question']}\n\n"
            f"Answer:\n{result['generated_answer']}\n"
        )
        with open(answer_filepath, "w", encoding="utf-8") as f:
            f.write(body)

        result_filepath = os.path.join(file_path, "result.json")
        if mode is not None:
            dataset_data = build_hamrag_dataset_json(mode, result, sanitize_text=True)
        else:
            dataset_data = build_mrag_dataset_json(
                result,
                use_rule_parse_use_images=use_rule_parse_use_images,
                reference_images=reference_images,
                sanitize_text=True,
            )

        save_dataset_json(dataset_data, result_filepath, sanitize_text=True)
        logger.info(f"Dataset JSON saved to: {result_filepath}")
        logger.info(
            f"Saved result for question {result.get('line_num', 'N/A')} to folder {filename}"
        )
    except Exception as e:
        logger.error(
            f"Failed to save result for question {result.get('line_num', 'N/A')}: {e}"
        )


def strip_illegal_control_chars(text: str) -> str:
    """Remove control chars that commonly break JSON/CSV parsing."""
    if not isinstance(text, str):
        return text
    return _ILLEGAL_CONTROL_CHAR_RE.sub("", text)


def strip_illegal_surrogates(text: str) -> str:
    """Remove invalid Unicode surrogate code points that can break JSON readers."""
    if not isinstance(text, str):
        return text
    return _ILLEGAL_SURROGATE_RE.sub("", text)


def sanitize_text_value(text: str) -> str:
    """Apply all text-level sanitizers before persistence."""
    if not isinstance(text, str):
        return text
    return strip_illegal_surrogates(strip_illegal_control_chars(text))


def sanitize_nested_text(value: Any) -> Any:
    """Recursively sanitize values so they can be safely persisted and parsed."""
    if isinstance(value, str):
        return sanitize_text_value(value)
    if isinstance(value, float):
        # JSON supports only finite numbers; normalize invalid floats to null.
        return value if math.isfinite(value) else None
    if isinstance(value, list):
        return [sanitize_nested_text(v) for v in value]
    if isinstance(value, tuple):
        return tuple(sanitize_nested_text(v) for v in value)
    if isinstance(value, dict):
        return {k: sanitize_nested_text(v) for k, v in value.items()}
    return value


def sanitize_for_json(value: Any) -> Any:
    """Recursively convert unsupported values to JSON-safe forms."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, str):
        return sanitize_text_value(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple, set)):
        return [sanitize_for_json(v) for v in value]
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for k, v in value.items():
            key = sanitize_text_value(k) if isinstance(k, str) else str(k)
            out[key] = sanitize_for_json(v)
        return out
    return sanitize_text_value(str(value))


def build_hamrag_dataset_json(
    mode: int,
    result: Dict[str, Any],
    *,
    sanitize_text: bool = True,
) -> Dict[str, Any]:
    """Build unified benchmark JSON from HamRAG fused retrieval."""
    dataset_data = _build_benchmark_result_json(
        result, hamrag_mode=mode, use_rule_parse_use_images=False
    )
    if sanitize_text:
        dataset_data = sanitize_nested_text(dataset_data)
    return dataset_data


def build_mrag_dataset_json(
    result: Dict[str, Any],
    *,
    use_rule_parse_use_images: bool = False,
    reference_images: Optional[List[Dict[str, str]]] = None,
    sanitize_text: bool = True,
) -> Dict[str, Any]:
    """Build the same unified benchmark JSON from MRAG ``retrieved_docs`` / ``selected_images``."""
    dataset_data = _build_benchmark_result_json(
        result,
        hamrag_mode=None,
        use_rule_parse_use_images=use_rule_parse_use_images,
        reference_images=reference_images,
    )
    if sanitize_text:
        dataset_data = sanitize_nested_text(dataset_data)
    return dataset_data


def save_dataset_json(
    dataset_data: Dict[str, Any],
    json_path: str,
    *,
    sanitize_text: bool = True,
) -> None:
    """Persist one benchmark result object to JSON with safe serialization."""
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    payload = sanitize_for_json(dataset_data) if sanitize_text else dataset_data
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
