#!/usr/bin/env python3
"""
Long-form answer generation evaluation: ROUGE-L and AS-BERTScore (Aligned-Segment BERTScore).
English text only (parsers, secondary splits, and default models assume English).

Before any metric, ``reference_answer`` and ``generated_answer`` are stripped of Markdown image
syntax (inline ``![alt](url)``, reference-style ``![alt][ref]``) and HTML ``<img ...>`` tags so
that image placeholders do not affect ROUGE-L or AS-BERTScore.

If ``generated_answer`` is exactly the failure placeholder ``Failed to generate answer.`` (e.g. from
``Interleaved_answer.md`` when the run did not produce an answer), status is ``missing_generation``:
all ROUGE-L and AS-BERTScore fields, segment counts, match counts, and similarity fields are zero.

Bundled benchmark layout (same as evaluation/evl_retrival.py):
  benchmark/<dataset>/<dataset>_mqa.jsonl  +  experiment_result/<dataset>/mode_*_.../<SAMPLE>/

Reference text: ``ground_true`` / ``ground_truth`` in each sample's ``result.json``, else ``Answer_Interleaved`` from the mqa JSONL.
Generation text: ``Interleaved_answer.md`` (after ``Answer:``), else canonical ``Answer`` (legacy ``A`` / ``generated_answer``).

Example CLI usage
=================
  # All datasets that have both benchmark and experiment_result
  cd /data/main/ziyang/HamRAG
  python evaluation/evl_generation_T.py

  # Selected datasets → writes evaluation_result/generation/<dataset>/<mode_dir>_generation_metrics.csv
  python evaluation/evl_generation_T.py arxiv recipe wukong wiki
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
from threading import Lock
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from tqdm import tqdm

_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from evaluation.eval_shared import (
    collect_result_files,
    is_generation_failure_placeholder,
    iter_mode_dirs,
    load_cached_samples,
    load_generated_answer,
    load_json,
    metrics_input_fingerprint,
    normalize_generation_text as normalize_text,
    parallel_map_ordered,
    resolve_reference_answer,
    sample_stem_sort_key,
    result_doc_difficulty,
    result_image_difficulty,
    strip_markdown_images,
)

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

_logger = logging.getLogger(__name__)

_SENTENCE_TOKENIZER_FN = None
DEFAULT_OUTPUT_DIR = "evaluation_result/generation"
DEFAULT_ALIGN_MODEL_TYPE = "bgem3"
DEFAULT_ALIGN_MODEL_PATH = str((_PKG_ROOT / "model" / "model_BGE-M3").resolve())
DEFAULT_BERTSCORE_MODEL_PATH = str((_PKG_ROOT / "model" / "bert-base-uncased").resolve())
DEFAULT_BERTSCORE_LANG = "en"
DEFAULT_MAX_SEGMENT_TOKENS = 496
DEFAULT_SIMILARITY_THRESHOLD = 0.5
DEFAULT_ALIGN_BATCH_SIZE = 32


def build_rows_from_mode_dir(
    dataset_name: str,
    mode_dir: Path,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    One row per sample under ``mode_dir`` with a ``result.json``.
    Columns include dataset / mode / sample for traceability plus metric inputs.
    """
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
        row = {
            "id": f"{dataset_name}/{mode_dir.name}/{stem}",
            "dataset": dataset_name,
            "mode": mode_dir.name,
            "sample": stem,
            "reference_answer": ref,
            "generated_answer": gen,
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
        "Image_Difficulty",
        "Doc_Difficulty",
    ]
    return rows, base_keys


# -----------------------------------------------------------------------------
# Text normalization and sentence / segment splitting
# -----------------------------------------------------------------------------


def normalize_newlines(text: Optional[str]) -> str:
    """Normalize CRLF/CR to LF while preserving markdown line structure."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _sentence_tokenizer_fn():
    """Lazily initialize LlamaIndex sentence tokenizer callable."""
    global _SENTENCE_TOKENIZER_FN
    if _SENTENCE_TOKENIZER_FN is None:
        from llama_index.core.node_parser.text.utils import split_by_sentence_tokenizer

        _SENTENCE_TOKENIZER_FN = split_by_sentence_tokenizer()
    return _SENTENCE_TOKENIZER_FN


def split_markdown_blocks(text: str) -> List[Dict[str, str]]:
    """
    Stage-1 segmentation by Markdown ATX headings only.
    - No heading: whole text is one block.
    - Heading exists: each heading + body is one block.
    - Empty parent heading chains are merged with child heading/content.
    - Text before first heading is a separate prefix block.
    """
    text = normalize_newlines(text)
    if not text:
        return []

    lines = text.split("\n")
    n = len(lines)
    blocks: List[Dict[str, str]] = []
    heading_re = re.compile(r"^\s{0,3}#{1,6}\s+\S")
    heading_idx = [i for i, line in enumerate(lines) if heading_re.match(line)]

    if not heading_idx:
        body = text.strip()
        return [{"type": "section", "text": body}] if body else []

    first_h = heading_idx[0]
    prefix = "\n".join(lines[:first_h]).strip()
    if prefix:
        blocks.append({"type": "prefix", "text": prefix})

    def _range_has_body(start: int, end: int) -> bool:
        for k in range(start, end):
            s = lines[k].strip()
            if s and (not heading_re.match(lines[k])):
                return True
        return False

    p = 0
    m = len(heading_idx)
    while p < m:
        start = heading_idx[p]
        next_start = heading_idx[p + 1] if (p + 1) < m else n
        if _range_has_body(start + 1, next_start):
            end = next_start
            p += 1
        else:
            q = p
            while q < m:
                cur = heading_idx[q]
                nxt = heading_idx[q + 1] if (q + 1) < m else n
                if _range_has_body(cur + 1, nxt) or q == m - 1:
                    end = nxt
                    break
                q += 1
            p = q + 1

        seg = "\n".join(lines[start:end]).strip()
        if seg:
            blocks.append({"type": "section", "text": seg})

    return blocks


def split_paragraph_into_sentences(text: str) -> List[str]:
    """
    Sentence splitting via LlamaIndex tokenizer.
    """
    para = normalize_newlines(text).strip()
    if not para:
        return []
    splitter = _sentence_tokenizer_fn()
    parts = splitter(para)
    out = [p.strip() for p in parts if str(p).strip()]
    if out:
        return out
    return [para]


def _count_tokens(segment: str, tokenizer) -> int:
    return len(tokenizer.encode(segment, add_special_tokens=False))


def _split_by_token_windows(
    text: str, tokenizer, max_segment_tokens: int
) -> List[str]:
    """Fallback hard split by non-overlapping token windows."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        return []
    segments: List[str] = []
    start = 0
    while start < len(ids):
        end = min(start + max_segment_tokens, len(ids))
        chunk_ids = ids[start:end]
        segments.append(tokenizer.decode(chunk_ids, skip_special_tokens=True).strip())
        start = end
    return [s for s in segments if s]


def split_long_sentence_into_segments(
    sentence: str,
    tokenizer,
    max_segment_tokens: int = 496,
) -> List[str]:
    """
    Recursively bisect over sentence units for overlong text.
    Fallback to token-window hard split when sentence tokenizer cannot split.
    """
    text = normalize_newlines(sentence).strip()
    if not text:
        return []
    if _count_tokens(text, tokenizer) <= max_segment_tokens:
        return [text]

    sentences = split_paragraph_into_sentences(text)
    if len(sentences) < 2:
        return _split_by_token_windows(text, tokenizer, max_segment_tokens)

    sent_tokens = [max(1, _count_tokens(s, tokenizer)) for s in sentences]

    def _join(parts: List[str]) -> str:
        return " ".join(p.strip() for p in parts if p and p.strip()).strip()

    def _split_recursive(parts: List[str], part_tokens: List[int]) -> List[str]:
        merged = _join(parts)
        if not merged:
            return []
        if _count_tokens(merged, tokenizer) <= max_segment_tokens:
            return [merged]
        if len(parts) < 2:
            return _split_by_token_windows(merged, tokenizer, max_segment_tokens)

        total = sum(part_tokens)
        left_sum = 0
        split_idx = 1
        best_gap: Optional[int] = None
        for i in range(1, len(parts)):
            left_sum += part_tokens[i - 1]
            gap = abs(2 * left_sum - total)
            if best_gap is None or gap < best_gap:
                best_gap = gap
                split_idx = i

        left = _split_recursive(parts[:split_idx], part_tokens[:split_idx])
        right = _split_recursive(parts[split_idx:], part_tokens[split_idx:])
        return [x for x in (left + right) if x]

    return _split_recursive(sentences, sent_tokens)


def build_segments(
    text: str, tokenizer, max_segment_tokens: int = 496
) -> List[str]:
    """
    Hierarchy-first segmentation:
    1) ATX heading based initial segments (plus optional pre-heading prefix).
    2) Recursive sentence bisect for overlong segments with token-window fallback.
    """
    blocks = split_markdown_blocks(text)
    if not blocks:
        return []

    segments: List[str] = []
    for block in blocks:
        btext = block.get("text", "")
        if not btext.strip():
            continue
        split_parts = split_long_sentence_into_segments(
            btext, tokenizer, max_segment_tokens
        )
        for seg in split_parts:
            cleaned = normalize_newlines(seg).strip()
            if cleaned:
                segments.append(cleaned)
    return segments


# -----------------------------------------------------------------------------
# Alignment encoders
# -----------------------------------------------------------------------------


class AlignmentEncoder:
    """Wraps BGE-M3 or HF mean-pooled transformer for segment embeddings."""

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        raise NotImplementedError


class BGEM3AlignmentEncoder(AlignmentEncoder):
    def __init__(self, model_path: str, device: Optional[str] = None) -> None:
        from FlagEmbedding import BGEM3FlagModel

        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        _logger.info("Loading BGE-M3 alignment model from %s", model_path)
        self._model = BGEM3FlagModel(model_path, use_fp16=False, device=self._device)

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        all_vecs: List[np.ndarray] = []
        texts_list = list(texts)
        for i in range(0, len(texts_list), batch_size):
            batch = texts_list[i : i + batch_size]
            out = self._model.encode(
                batch,
                return_dense=True,
                return_sparse=False,
                return_colbert_vecs=False,
            )
            all_vecs.append(np.asarray(out["dense_vecs"], dtype=np.float32))
        return np.vstack(all_vecs)


def load_alignment_encoder(
    align_model_type: str,
    align_model_path: Optional[str],
    device: Optional[str],
) -> AlignmentEncoder:
    """
    Load BGE-M3 from ``align_model_path`` when type is ``bgem3``.
    """
    if align_model_type == "bgem3":
        if not align_model_path:
            raise ValueError("--align_model_path is required when using bgem3.")
        return BGEM3AlignmentEncoder(align_model_path, device=device)
    raise ValueError(f"Unknown align_model_type: {align_model_type}")


def encode_segments(
    encoder: AlignmentEncoder,
    segments: Sequence[str],
    batch_size: int = 32,
) -> np.ndarray:
    return encoder.encode(segments, batch_size=batch_size)


def cosine_similarity_matrix(
    ref_emb: np.ndarray, gen_emb: np.ndarray
) -> np.ndarray:
    """Pairwise cosine similarity: rows = ref, cols = gen."""
    if ref_emb.size == 0 or gen_emb.size == 0:
        return np.zeros((ref_emb.shape[0], gen_emb.shape[0]), dtype=np.float32)
    ref_n = ref_emb / (np.linalg.norm(ref_emb, axis=1, keepdims=True) + 1e-12)
    gen_n = gen_emb / (np.linalg.norm(gen_emb, axis=1, keepdims=True) + 1e-12)
    return ref_n @ gen_n.T


def best_match_alignment(
    sim: np.ndarray,
    similarity_threshold: float,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """
    Bidirectional soft best-match (per-side argmax, not Hungarian).

    Returns:
        ref_best_j: shape (n_ref,), index of best generated segment per reference segment.
        gen_best_i: shape (n_gen,), index of best reference segment per generated segment.
        matched_ref_segments: count of ref indices whose best match meets the threshold.
        matched_gen_segments: count of gen indices whose best match meets the threshold.
    """
    n_ref, n_gen = sim.shape
    ref_best_j = np.argmax(sim, axis=1) if n_ref and n_gen else np.zeros(0, dtype=np.int64)
    gen_best_i = np.argmax(sim, axis=0) if n_ref and n_gen else np.zeros(0, dtype=np.int64)
    matched_ref = 0
    matched_gen = 0
    for i in range(n_ref):
        j = int(ref_best_j[i])
        if sim[i, j] >= similarity_threshold:
            matched_ref += 1
    for j in range(n_gen):
        i = int(gen_best_i[j])
        if sim[i, j] >= similarity_threshold:
            matched_gen += 1
    return ref_best_j, gen_best_i, matched_ref, matched_gen


def compute_segment_pair_bertscore(
    bert_scorer: Any,
    reference_segments: Sequence[str],
    candidate_segments: Sequence[str],
) -> np.ndarray:
    """
    Standard BERTScore F1 for aligned (ref, cand) segment pairs, batched via bert-score.
    ``reference_segments[i]`` is scored against ``candidate_segments[i]``.
    Empty strings yield 0.0 for that index. Runs in ``torch.no_grad()``.
    """
    from torch import no_grad

    refs = list(reference_segments)
    cands = list(candidate_segments)
    if len(refs) != len(cands):
        raise ValueError("reference_segments and candidate_segments must have the same length.")
    if not refs:
        return np.array([], dtype=np.float64)

    batch_refs: List[str] = []
    batch_cands: List[str] = []
    batch_idx: List[int] = []
    for i, (r, c) in enumerate(zip(refs, cands)):
        if not str(r).strip() or not str(c).strip():
            continue
        batch_idx.append(i)
        batch_refs.append(str(r))
        batch_cands.append(str(c))

    out_f1 = np.zeros(len(refs), dtype=np.float64)
    if batch_refs:
        with no_grad():
            _, _, F1 = bert_scorer.score(batch_cands, batch_refs)
        for k, bi in enumerate(batch_idx):
            out_f1[bi] = float(F1[k].item())
    return out_f1


def _batched_bertscore_f1(
    bert_scorer: Any,
    refs: List[str],
    cands: List[str],
) -> np.ndarray:
    """Backward-compatible alias for parallel pair F1 scoring."""
    return compute_segment_pair_bertscore(bert_scorer, refs, cands)


def compute_as_bertscore_for_sample(
    reference_answer: str,
    generated_answer: str,
    segment_tokenizer,
    alignment_encoder: AlignmentEncoder,
    bert_scorer: Any,
    max_segment_tokens: int,
    similarity_threshold: float,
    align_batch_size: int,
) -> Dict[str, Union[float, int]]:
    """AS-BERTScore for one sample; includes match diagnostics."""
    reference_answer = strip_markdown_images(reference_answer)
    generated_answer = strip_markdown_images(generated_answer)
    ref_segments = build_segments(
        reference_answer, segment_tokenizer, max_segment_tokens
    )
    gen_segments = build_segments(
        generated_answer, segment_tokenizer, max_segment_tokens
    )

    n_ref = len(ref_segments)
    n_gen = len(gen_segments)

    def _tok_w(segs: List[str]) -> List[float]:
        return [
            float(max(1, _count_tokens(s, segment_tokenizer)))
            for s in segs
        ]

    ref_w = _tok_w(ref_segments)
    gen_w = _tok_w(gen_segments)
    max_ref_segment_tokens = int(max(ref_w)) if ref_w else 0
    max_gen_segment_tokens = int(max(gen_w)) if gen_w else 0

    if n_ref == 0 and n_gen == 0:
        return _empty_as_dict()
    if n_ref == 0 or n_gen == 0:
        unmatched_ref_ratio = 1.0 if n_ref > 0 else 0.0
        unmatched_gen_ratio = 1.0 if n_gen > 0 else 0.0
        return {
            "as_bertscore_precision": 0.0,
            "as_bertscore_recall": 0.0,
            "as_bertscore_f1": 0.0,
            "ref_segment_count": n_ref,
            "gen_segment_count": n_gen,
            "matched_ref_segments": 0,
            "matched_gen_segments": 0,
            "mean_ref_best_similarity": 0.0,
            "mean_gen_best_similarity": 0.0,
            "unmatched_ref_ratio": unmatched_ref_ratio,
            "unmatched_gen_ratio": unmatched_gen_ratio,
            "max_ref_segment_tokens": max_ref_segment_tokens,
            "max_gen_segment_tokens": max_gen_segment_tokens,
        }

    ref_emb = encode_segments(alignment_encoder, ref_segments, align_batch_size)
    gen_emb = encode_segments(alignment_encoder, gen_segments, align_batch_size)
    sim = cosine_similarity_matrix(ref_emb, gen_emb)

    ref_best_j, gen_best_i, matched_ref, matched_gen = best_match_alignment(
        sim, similarity_threshold
    )
    ref_best_sim = sim[np.arange(n_ref), ref_best_j]
    gen_best_sim = sim[gen_best_i, np.arange(n_gen)]
    mean_ref_best_similarity = float(np.mean(ref_best_sim)) if n_ref else 0.0
    mean_gen_best_similarity = float(np.mean(gen_best_sim)) if n_gen else 0.0
    unmatched_ref_ratio = (
        float(np.sum(ref_best_sim < similarity_threshold)) / float(n_ref)
        if n_ref
        else 0.0
    )
    unmatched_gen_ratio = (
        float(np.sum(gen_best_sim < similarity_threshold)) / float(n_gen)
        if n_gen
        else 0.0
    )

    # Recall: ref -> best gen
    rec_refs: List[str] = []
    rec_cands: List[str] = []
    rec_above: List[int] = []
    for i in range(n_ref):
        j = int(ref_best_j[i])
        if sim[i, j] >= similarity_threshold:
            rec_above.append(i)
            rec_refs.append(ref_segments[i])
            rec_cands.append(gen_segments[j])

    rec_f1 = np.zeros(n_ref, dtype=np.float64)
    if rec_refs:
        f1_batch = _batched_bertscore_f1(bert_scorer, rec_refs, rec_cands)
        for k, i in enumerate(rec_above):
            rec_f1[i] = f1_batch[k]

    w_ref = np.array(ref_w, dtype=np.float64)
    recall = float((rec_f1 * w_ref).sum() / (w_ref.sum() + 1e-12))

    # Precision: gen -> best ref
    prec_refs: List[str] = []
    prec_cands: List[str] = []
    prec_above: List[int] = []
    for j in range(n_gen):
        i = int(gen_best_i[j])
        if sim[i, j] >= similarity_threshold:
            prec_above.append(j)
            prec_refs.append(ref_segments[i])
            prec_cands.append(gen_segments[j])

    prec_f1 = np.zeros(n_gen, dtype=np.float64)
    if prec_refs:
        f1_batch = _batched_bertscore_f1(bert_scorer, prec_refs, prec_cands)
        for k, j in enumerate(prec_above):
            prec_f1[j] = f1_batch[k]

    w_gen = np.array(gen_w, dtype=np.float64)
    precision = float((prec_f1 * w_gen).sum() / (w_gen.sum() + 1e-12))

    f1 = (
        2.0 * precision * recall / (precision + recall + 1e-12)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "as_bertscore_precision": precision,
        "as_bertscore_recall": recall,
        "as_bertscore_f1": f1,
        "ref_segment_count": n_ref,
        "gen_segment_count": n_gen,
        "matched_ref_segments": matched_ref,
        "matched_gen_segments": matched_gen,
        "mean_ref_best_similarity": mean_ref_best_similarity,
        "mean_gen_best_similarity": mean_gen_best_similarity,
        "unmatched_ref_ratio": unmatched_ref_ratio,
        "unmatched_gen_ratio": unmatched_gen_ratio,
        "max_ref_segment_tokens": max_ref_segment_tokens,
        "max_gen_segment_tokens": max_gen_segment_tokens,
    }


def _empty_as_dict() -> Dict[str, Union[float, int]]:
    return {
        "as_bertscore_precision": 0.0,
        "as_bertscore_recall": 0.0,
        "as_bertscore_f1": 0.0,
        "ref_segment_count": 0,
        "gen_segment_count": 0,
        "matched_ref_segments": 0,
        "matched_gen_segments": 0,
        "mean_ref_best_similarity": 0.0,
        "mean_gen_best_similarity": 0.0,
        "unmatched_ref_ratio": 0.0,
        "unmatched_gen_ratio": 0.0,
        "max_ref_segment_tokens": 0,
        "max_gen_segment_tokens": 0,
    }


def compute_rouge_l_for_sample(
    reference_answer: str, generated_answer: str, rouge_scorer: Any
) -> Dict[str, float]:
    """ROUGE-L precision, recall, f-measure for full strings."""
    ref = normalize_text(strip_markdown_images(reference_answer))
    hyp = normalize_text(strip_markdown_images(generated_answer))
    if not ref and not hyp:
        return {"rouge_l_precision": 0.0, "rouge_l_recall": 0.0, "rouge_l_f1": 0.0}
    if not ref or not hyp:
        return {"rouge_l_precision": 0.0, "rouge_l_recall": 0.0, "rouge_l_f1": 0.0}
    scores = rouge_scorer.score(ref, hyp)
    rl = scores["rougeL"]
    return {
        "rouge_l_precision": float(rl.precision),
        "rouge_l_recall": float(rl.recall),
        "rouge_l_f1": float(rl.fmeasure),
    }



@dataclass
class _EvalModels:
    device: str
    rouge_scorer: Any
    segment_tokenizer: Any
    bert_scorer: Any
    alignment_encoder: AlignmentEncoder


def _build_eval_models(args: argparse.Namespace) -> _EvalModels:
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    _logger.info("Using device: %s", device)
    if not Path(DEFAULT_BERTSCORE_MODEL_PATH).is_dir():
        raise FileNotFoundError(
            f"Missing local BERTScore model dir: {DEFAULT_BERTSCORE_MODEL_PATH}"
        )
    if not Path(DEFAULT_ALIGN_MODEL_PATH).is_dir():
        raise FileNotFoundError(
            f"Missing local BGE-M3 model dir: {DEFAULT_ALIGN_MODEL_PATH}"
        )

    from rouge_score.rouge_scorer import RougeScorer

    rouge_scorer = RougeScorer(["rougeL"], use_stemmer=True)

    from transformers import AutoTokenizer

    bs_path = DEFAULT_BERTSCORE_MODEL_PATH
    segment_tokenizer = AutoTokenizer.from_pretrained(bs_path, local_files_only=True)

    from bert_score import BERTScorer

    bert_scorer = BERTScorer(
        model_type=bs_path,
        lang=DEFAULT_BERTSCORE_LANG,
        device=device,
        num_layers=12,
        rescale_with_baseline=False,
    )

    alignment_encoder = load_alignment_encoder(
        DEFAULT_ALIGN_MODEL_TYPE,
        DEFAULT_ALIGN_MODEL_PATH,
        device,
    )
    return _EvalModels(device, rouge_scorer, segment_tokenizer, bert_scorer, alignment_encoder)


def evaluate_rows(
    rows: List[Dict[str, Any]],
    input_column_order: List[str],
    out_path: Path,
    models: _EvalModels,
    args: argparse.Namespace,
    progress_desc: str = "Samples",
) -> None:
    """Run metrics on rows and write CSV + JSON (supports incremental + workers)."""
    metric_keys = [
        "rouge_l_precision",
        "rouge_l_recall",
        "rouge_l_f1",
        "as_bertscore_precision",
        "as_bertscore_recall",
        "as_bertscore_f1",
        "ref_segment_count",
        "gen_segment_count",
        "matched_ref_segments",
        "matched_gen_segments",
        "mean_ref_best_similarity",
        "mean_gen_best_similarity",
        "unmatched_ref_ratio",
        "unmatched_gen_ratio",
        "max_ref_segment_tokens",
        "max_gen_segment_tokens",
    ]

    cached_by_id = load_cached_samples(out_path) if (not args.no_incremental) else {}
    n_cached = 0
    model_eval_lock = Lock()

    out_rows: List[Optional[Dict[str, Any]]] = [None] * len(rows)
    sum_metrics = {k: 0.0 for k in metric_keys}
    status_counts: Dict[str, int] = {}

    def _sample_status(ref_text: str, gen_text: str) -> str:
        ref_ok = bool(normalize_text(strip_markdown_images(ref_text)))
        gen_raw = str(gen_text or "")
        if is_generation_failure_placeholder(gen_raw):
            gen_ok = False
        else:
            gen_ok = bool(normalize_text(strip_markdown_images(gen_raw)))
        if not ref_ok and not gen_ok:
            return "both_empty"
        if not ref_ok:
            return "missing_reference"
        if not gen_ok:
            return "missing_generation"
        return "ok"

    def _metrics_fingerprint(row: Dict[str, Any]) -> Tuple[str, str]:
        return metrics_input_fingerprint(row)

    def _cached_row_metrics_ok(cached: Dict[str, Any]) -> bool:
        for k in metric_keys:
            if k not in cached:
                return False
            try:
                float(cached[k])
            except (TypeError, ValueError):
                return False
        return True

    pending: List[Tuple[int, Dict[str, Any], str]] = []
    for idx, row in enumerate(tqdm(rows, desc=f"{progress_desc} scan")):
        ref_ans = str(row.get("reference_answer", "") or "")
        gen_ans = str(row.get("generated_answer", "") or "")
        status = _sample_status(ref_ans, gen_ans)
        status_counts[status] = status_counts.get(status, 0) + 1

        sid = str(row.get("id", "")).strip()
        cached = cached_by_id.get(sid) if sid else None
        can_reuse = False
        if cached is not None and _cached_row_metrics_ok(cached):
            can_reuse = _metrics_fingerprint(row) == _metrics_fingerprint(cached)
        if can_reuse:
            merged = {
                **dict(row),
                **{k: float(cached[k]) for k in metric_keys},
                "status": str(cached.get("status", status) or status),
            }
            out_rows[idx] = merged
            n_cached += 1
            continue
        pending.append((idx, row, status))

    def _eval_one(item: Tuple[int, Dict[str, Any], str]) -> Tuple[int, Dict[str, Any]]:
        idx, row, status = item
        ref_ans = str(row.get("reference_answer", "") or "")
        gen_ans = str(row.get("generated_answer", "") or "")
        if status == "ok":
            # BGE/BERT scorer objects are not thread-safe under parallel workers.
            # Guard model computations to avoid shape mismatch / corrupted states.
            with model_eval_lock:
                rouge_d = compute_rouge_l_for_sample(ref_ans, gen_ans, models.rouge_scorer)
                as_d = compute_as_bertscore_for_sample(
                    ref_ans,
                    gen_ans,
                    models.segment_tokenizer,
                    models.alignment_encoder,
                    models.bert_scorer,
                    DEFAULT_MAX_SEGMENT_TOKENS,
                    DEFAULT_SIMILARITY_THRESHOLD,
                    DEFAULT_ALIGN_BATCH_SIZE,
                )
        else:
            rouge_d = {
                "rouge_l_precision": 0.0,
                "rouge_l_recall": 0.0,
                "rouge_l_f1": 0.0,
            }
            as_d = _empty_as_dict()
        return idx, {**row, **rouge_d, **as_d, "status": status}

    computed = parallel_map_ordered(
        pending,
        _eval_one,
        workers=max(1, int(getattr(args, "workers", 1))),
        desc=progress_desc,
    )
    for idx, merged in computed:
        out_rows[idx] = merged

    final_rows: List[Dict[str, Any]] = [r for r in out_rows if isinstance(r, dict)]
    for merged in final_rows:
        for k in metric_keys:
            sum_metrics[k] += float(merged[k])

    n = len(final_rows)
    if n == 0:
        _logger.warning("No rows to write for %s", out_path)
        return

    all_means = {k: sum_metrics[k] / n for k in metric_keys}
    valid_rows = [r for r in final_rows if r.get("status") == "ok"]
    valid_n = len(valid_rows)
    valid_means: Optional[Dict[str, float]] = None
    if valid_n > 0:
        valid_sums = {k: 0.0 for k in metric_keys}
        for r in valid_rows:
            for k in metric_keys:
                valid_sums[k] += float(r[k])
        valid_means = {k: valid_sums[k] / valid_n for k in metric_keys}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    extra_output = [c for c in (["status"] + metric_keys) if c not in input_column_order]
    fieldnames = list(dict.fromkeys(list(input_column_order) + extra_output))

    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in final_rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})

    _logger.info("Wrote per-sample metrics to %s", out_path)
    if not args.no_incremental:
        _logger.info(
            "Incremental: %d rows reused from cache, %d newly evaluated",
            n_cached,
            n - n_cached,
        )

    json_path = out_path.with_suffix(".json")
    payload = {
        "n": n,
        "all_samples_mean": all_means,
        "valid_samples_mean": valid_means,
        "status_counts": status_counts,
        "samples": final_rows,
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    _logger.info("Wrote generation metrics JSON to %s", json_path)

    print("\n%s — aggregate metrics" % out_path.name)
    if not args.no_incremental:
        print(
            "  incremental: %d reused from cache, %d newly computed"
            % (n_cached, n - n_cached)
        )
    print("  all_samples_mean (n=%d):" % n)
    print("    ROUGE-L precision:  %.6f" % all_means["rouge_l_precision"])
    print("    ROUGE-L recall:     %.6f" % all_means["rouge_l_recall"])
    print("    ROUGE-L F1:         %.6f" % all_means["rouge_l_f1"])
    print("    AS-BERTScore P:     %.6f" % all_means["as_bertscore_precision"])
    print("    AS-BERTScore R:     %.6f" % all_means["as_bertscore_recall"])
    print("    AS-BERTScore F1:    %.6f" % all_means["as_bertscore_f1"])
    print("    mean_ref_best_sim:  %.6f" % all_means["mean_ref_best_similarity"])
    print("    mean_gen_best_sim:  %.6f" % all_means["mean_gen_best_similarity"])
    print("    unmatched_ref_ratio %.6f" % all_means["unmatched_ref_ratio"])
    print("    unmatched_gen_ratio %.6f" % all_means["unmatched_gen_ratio"])
    print("    max_ref_seg_tokens: %.2f" % all_means["max_ref_segment_tokens"])
    print("    max_gen_seg_tokens: %.2f" % all_means["max_gen_segment_tokens"])

    if valid_means is None:
        print("  valid_samples_mean:  no valid samples (status == 'ok')")
    else:
        print("  valid_samples_mean (status == 'ok', n=%d):" % valid_n)
        print("    ROUGE-L precision:  %.6f" % valid_means["rouge_l_precision"])
        print("    ROUGE-L recall:     %.6f" % valid_means["rouge_l_recall"])
        print("    ROUGE-L F1:         %.6f" % valid_means["rouge_l_f1"])
        print("    AS-BERTScore P:     %.6f" % valid_means["as_bertscore_precision"])
        print("    AS-BERTScore R:     %.6f" % valid_means["as_bertscore_recall"])
        print("    AS-BERTScore F1:    %.6f" % valid_means["as_bertscore_f1"])
        print("    mean_ref_best_sim:  %.6f" % valid_means["mean_ref_best_similarity"])
        print("    mean_gen_best_sim:  %.6f" % valid_means["mean_gen_best_similarity"])
        print("    unmatched_ref_ratio %.6f" % valid_means["unmatched_ref_ratio"])
        print("    unmatched_gen_ratio %.6f" % valid_means["unmatched_gen_ratio"])
        print("    max_ref_seg_tokens: %.2f" % valid_means["max_ref_segment_tokens"])
        print("    max_gen_seg_tokens: %.2f" % valid_means["max_gen_segment_tokens"])
    print(
        "  status_counts:      "
        + ", ".join(
            f"{k}={status_counts.get(k, 0)}"
            for k in ("ok", "missing_reference", "missing_generation", "both_empty")
        )
    )


def run_experiment_suite(args: argparse.Namespace) -> None:
    """Evaluate every ``mode_*`` run under experiment_result/<dataset>/."""
    models = _build_eval_models(args)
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
            out_csv = base_out / dataset_name / f"{mode_dir.name}_generation_metrics.csv"
            evaluate_rows(
                rows,
                col_order,
                out_csv,
                models,
                args,
                progress_desc=f"{dataset_name}/{mode_dir.name}",
            )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ROUGE-L + AS-BERTScore evaluation for long-form RAG answers."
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
        help="cuda, cuda:0, or cpu (default: auto).",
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
        help="Recompute every row; do not reuse existing CSV/JSON outputs.",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Thread workers for per-sample metric computation. "
            "Set >1 to parallelize BERT/BGE-heavy samples."
        ),
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args(argv)
    run_experiment_suite(args)


if __name__ == "__main__":
    main(sys.argv[1:])
