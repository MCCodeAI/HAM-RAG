"""
Average input text tokens per experiment mode using **real retrieval**:
Milvus hybrid search for HamRAG, MRAGRetriever (+ CLIP for mode 3).

Prompt strings match what each pipeline sends to the LLM:
- HamRAG: HamRAG system prompt + HAMRAG.HamRAG.build_hamrag_user_prompt(question, text_results, img_results)
- MRAG 2: LLMBasedGenerator._construct_prompt
- MRAG 3: MLLMBasedGenerator._construct_prompt (after CLIP rerank) **+ vision tokens** per OpenAI
  tile-based rules for **gpt-4o** with **detail=high** (see below)
- MRAG 4: Rule-based first-stage prompt (SYSTEM_PROMPT + Query + Contexts), same as RuleBasedGenerator._generate_one

Mode 3 total ≈ tiktoken(prompt text) + sum(OpenAI image tokens for each selected image).
Vision math follows OpenAI “Calculating costs” → tile-based tokenization for GPT-4o / 4.1:
https://developers.openai.com/api/docs/guides/images-vision#calculating-costs
- ``detail``: **high** (fixed)
- After resize: fit in 2048×2048, then shortest side = 768px; count 512px tiles.
- **gpt-4o row**: base **85** tokens + **170** tokens per tile.

Does **not** write or overwrite result.json or any experiment outputs.

Output JSON: top-level ``"0"``..``"4"`` = mean tokens per item **pooled across all datasets**;
``"variance"`` = same mode keys, **population variance** (``statistics.pvariance``) of per-item tokens;
``"datasets"`` = per dataset → per mode → ``{"mean": ..., "variance": ...}``.
Variance is ``0`` when fewer than two samples.

Default modes: **0, 2, 3, 4** only. Generation model name is fixed to **gpt-4o** (for generator
constructors; retrieval / prompt text does not depend on it).

Tokenizer: tiktoken.encoding_for_model("gpt-4o") for prompt text (fallback: cl100k_base);
disallowed_special=() for corpus safety.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import CLIP_MODEL_DIR, DATA_DIR, DB_PATH, EMBEDDING_MODEL_DIR, RESULT_DIR
from HAMRAG.HamRAG import HamRAGGenerator, build_hamrag_user_prompt
from MRAG.LLMBasedGenerator import LLMBasedGenerator
from MRAG.MLLMBasedGenerator import MLLMBasedGenerator
from MRAG.MRAGRetriever import MRAGRetriever
from MRAG.RuleBasedGenerator import RuleBasedGenerator

logger = logging.getLogger(__name__)

HAMRAG_EXP_IDS = {0, 5, 6, 7, 8, 9}
MODE_DIR_RE = re.compile(r"^mode_(\d+)_(.+)$")


def load_dataset_items(dataset_name: str) -> Dict[str, Dict[str, Any]]:
    mqa_path = DATA_DIR / dataset_name / f"{dataset_name}_mqa.jsonl"
    if not mqa_path.exists():
        raise SystemExit(f"Dataset file not found: {mqa_path}")

    mapping: Dict[str, Dict[str, Any]] = {}
    with mqa_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(item, dict) or "Question" not in item:
                continue
            doc_name = item.get("Doc_Name", "")
            key = Path(doc_name).stem if doc_name else ""
            if key:
                mapping[key] = item
    if not mapping:
        raise SystemExit(f"No valid items in {mqa_path}")
    return mapping


def discover_datasets(result_root: Path, dataset_names: Optional[List[str]]) -> List[str]:
    if dataset_names:
        return dataset_names
    names: List[str] = []
    for p in sorted(result_root.iterdir()):
        if not p.is_dir():
            continue
        has_mode_dir = any(
            child.is_dir() and MODE_DIR_RE.match(child.name) for child in p.iterdir()
        )
        if has_mode_dir:
            names.append(p.name)
    return names


def _mean_and_pvariance(vals: List[int]) -> Tuple[float, float]:
    """Arithmetic mean and population variance; variance undefined for 0–1 points → 0.0."""
    if not vals:
        return 0.0, 0.0
    m = float(statistics.mean(vals))
    if len(vals) < 2:
        return m, 0.0
    return m, float(statistics.pvariance(vals))

# Only these modes; generation_model label for pipelines (retrieval is unchanged).
DEFAULT_MODES = frozenset({0, 2, 3, 4})
GENERATION_MODEL = "gpt-4o"

# GPT-4o tile-based vision (detail=high). See OpenAI "Calculating costs" / tile-based table.
GPT4O_VISION_BASE_TOKENS = 85
GPT4O_VISION_TILE_TOKENS = 170


def gpt4o_high_detail_image_tokens(width: int, height: int) -> int:
    """Billed image tokens for one image, GPT-4o family, detail=high (tile-based).

    Steps from OpenAI vision guide: scale to fit 2048×2048; scale so shortest side is 768px;
    count 512px squares; base + tiles × tile_cost.
    """
    if width <= 0 or height <= 0:
        return 0
    w, h = float(width), float(height)
    m = max(w, h)
    if m > 2048:
        s = 2048.0 / m
        w, h = w * s, h * s
    m = min(w, h)
    if m <= 0:
        return 0
    s = 768.0 / m
    w, h = w * s, h * s
    tiles_w = math.ceil(w / 512.0)
    tiles_h = math.ceil(h / 512.0)
    n_tiles = tiles_w * tiles_h
    return GPT4O_VISION_BASE_TOKENS + GPT4O_VISION_TILE_TOKENS * n_tiles


def _resolve_mrag_image_path(img_url: str, dataset_name: str) -> str:
    """Same resolution rules as MLLMBasedGenerator._resolve_image_path."""
    if not img_url or not str(img_url).strip():
        return ""
    if os.path.isabs(img_url) and os.path.isfile(img_url):
        return img_url
    resolved = Path(DATA_DIR) / dataset_name / img_url
    if resolved.is_file():
        return str(resolved)
    return str(img_url)


def _image_pixel_size(path: str) -> Optional[Tuple[int, int]]:
    try:
        from PIL import Image

        with Image.open(path) as im:
            w, h = im.size
            if w > 0 and h > 0:
                return (w, h)
    except Exception:
        pass
    return None


def _tiktoken_version() -> str:
    try:
        import tiktoken

        v = getattr(tiktoken, "__version__", None)
        if v:
            return str(v)
        from importlib.metadata import version

        return version("tiktoken")
    except Exception:
        return "unknown"


def _resolve_tiktoken_encoding():
    """Prefer encoding_for_model('gpt-4o') (→ o200k_base on new tiktoken); else cl100k_base."""
    import tiktoken

    try:
        enc = tiktoken.encoding_for_model("gpt-4o")
        return enc, False
    except (KeyError, ValueError):
        enc = tiktoken.get_encoding("cl100k_base")
        return enc, True


def log_tiktoken_startup_info() -> None:
    """One-time reminder: tiktoken version + whether gpt-4o mapping is available (new vs old)."""
    try:
        ver = _tiktoken_version()
        enc, fallback = _resolve_tiktoken_encoding()
        if fallback:
            logger.warning(
                "[tiktoken %s] OLD: encoding_for_model('gpt-4o') failed — using cl100k_base for text. "
                "Install/upgrade: pip install -U 'tiktoken>=0.7' (newer maps gpt-4o → o200k_base).",
                ver,
            )
        else:
            logger.info(
                "[tiktoken %s] OK: text tokens use encoding_for_model('gpt-4o') → %s",
                ver,
                getattr(enc, "name", type(enc).__name__),
            )
    except ImportError:
        logger.warning(
            "[tiktoken] not installed — text tokens use len(text)//4. pip install tiktoken"
        )


def _get_token_counter():
    try:
        enc, _ = _resolve_tiktoken_encoding()

        def _count(t: str) -> int:
            if not t:
                return 0
            return len(enc.encode(t, disallowed_special=()))

        return _count
    except Exception:
        logger.warning(
            "tiktoken not available; using len(text)//4 as rough token estimate."
        )

        def _count(t: str) -> int:
            if not t:
                return 0
            return max(0, len(t) // 4)

        return _count


COUNT_TOKENS = None


def count_tokens(text: str) -> int:
    global COUNT_TOKENS
    if COUNT_TOKENS is None:
        COUNT_TOKENS = _get_token_counter()
    return COUNT_TOKENS(text)


def mode3_prompt_plus_vision_tokens(
    mllm: MLLMBasedGenerator,
    dataset_name: str,
    question: str,
    retrieved_docs: List[Dict[str, Any]],
    selected_images: List[Dict[str, Any]],
) -> int:
    """tiktoken(prompt text) + OpenAI gpt-4o high-detail billed image tokens per selected image."""
    text, _ = mllm._construct_prompt(question, retrieved_docs, selected_images)
    total = count_tokens(text)
    for img in selected_images or []:
        url = img.get("img_url") if isinstance(img, dict) else None
        path = _resolve_mrag_image_path(str(url or ""), dataset_name)
        dims = _image_pixel_size(path) if path else None
        if dims is None:
            if url:
                logger.debug("Could not read image dimensions for vision tokens: %s", url)
            continue
        total += gpt4o_high_detail_image_tokens(dims[0], dims[1])
    return total


def build_rule_mrag_prompt(question: str, retrieved_docs: List[Dict[str, Any]]) -> str:
    """Same string as RuleBasedGenerator._generate_one before generate_text (no NLTK / matching)."""
    context_texts: List[str] = []
    for i, doc in enumerate(retrieved_docs):
        content = doc.get("content", "")
        clean_content = content.replace("<PIC>", "")
        context_texts.append(f"[Context {i+1}]: {clean_content}")
    full_context_str = "\n\n".join(context_texts)
    return (
        f"{RuleBasedGenerator.SYSTEM_PROMPT}\n\n"
        f"Query: {question}\nContexts:\n{full_context_str}"
    )


def hamrag_input_tokens(
    rag: HamRAGGenerator,
    question: str,
    text_results: List[Tuple],
    img_results: List[Tuple],
) -> int:
    """Text input tokens for HamRAG's actual chat request: system + user prompt content."""
    user_prompt = build_hamrag_user_prompt(question, text_results, img_results)
    return count_tokens(rag.system_prompt) + count_tokens(user_prompt)


def dataset_result_root(dataset_name: str, args: argparse.Namespace, base: Path) -> Path:
    if args.result_root and (Path(args.result_root) / dataset_name).exists():
        return Path(args.result_root) / dataset_name
    return base / dataset_name


def collect_tokens_via_retrieval(
    dataset_name: str,
    mode: int,
    model_name: str,
    item_keys: List[str],
    item_map: Dict[str, Dict[str, Any]],
    top_k: int,
    top_n: int,
    dense_weight: float,
    sparse_weight: float,
) -> List[int]:
    counts: List[int] = []
    cache: Dict[str, Any] = {}

    if mode in HAMRAG_EXP_IDS:
        rag = HamRAGGenerator(
            mode=mode,
            top_k=top_k,
            top_n=top_n,
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
            dataset_name=dataset_name,
            generation_model=model_name,
        )
        rag.client_text = rag.init_milvus_client(rag.text_milvus_db_path)
        rag.client_img = rag.init_milvus_client(rag.img_milvus_db_path)
        for key in tqdm(item_keys, desc=f"{dataset_name} m{mode}", leave=False):
            question = item_map[key]["Question"]
            ck = question
            if ck not in cache:
                tr, ir = rag.hybrid_retrieval(question)
                cache[ck] = (tr, ir)
            tr, ir = cache[ck]
            counts.append(hamrag_input_tokens(rag, question, tr, ir))
        return counts

    db_root = str(DB_PATH / dataset_name)
    mrag_retriever = MRAGRetriever(
        embedding_model_path=str(EMBEDDING_MODEL_DIR),
        db_root=db_root,
    )

    if mode == 2:
        llm_based = LLMBasedGenerator(
            retriever=mrag_retriever,
            top_k=top_k,
            dataset_name=dataset_name,
            generation_model=model_name,
        )
        for key in tqdm(item_keys, desc=f"{dataset_name} m2", leave=False):
            question = item_map[key]["Question"]
            ck = question
            if ck not in cache:
                cache[ck] = mrag_retriever.search(question, top_k=top_k)
            retrieved_docs = cache[ck]
            text, _ = llm_based._construct_prompt(question, retrieved_docs)
            counts.append(count_tokens(text))
        return counts

    if mode == 3:
        mllm = MLLMBasedGenerator(
            retriever=mrag_retriever,
            top_k=top_k,
            dataset_name=dataset_name,
            generation_model=model_name,
            clip_model_path=str(CLIP_MODEL_DIR),
            top_n_images=top_n,
        )
        for key in tqdm(item_keys, desc=f"{dataset_name} m3", leave=False):
            question = item_map[key]["Question"]
            ck = question
            if ck not in cache:
                retrieved_docs = mrag_retriever.search(question, top_k=top_k)
                all_candidate_images: List[Dict[str, Any]] = []
                seen_img_paths = set()
                for doc in retrieved_docs:
                    for img in doc.get("images") or []:
                        p = img.get("img_url")
                        if p and p not in seen_img_paths:
                            seen_img_paths.add(p)
                            all_candidate_images.append(img)
                selected_images, _ = mllm._rank_images_with_clip(
                    question, all_candidate_images
                )
                cache[ck] = (retrieved_docs, selected_images or [])
            retrieved_docs, selected_images = cache[ck]
            counts.append(
                mode3_prompt_plus_vision_tokens(
                    mllm,
                    dataset_name,
                    question,
                    retrieved_docs,
                    selected_images or [],
                )
            )
        return counts

    if mode == 4:
        for key in tqdm(item_keys, desc=f"{dataset_name} m4", leave=False):
            question = item_map[key]["Question"]
            ck = question
            if ck not in cache:
                cache[ck] = mrag_retriever.search(question, top_k=top_k)
            retrieved_docs = cache[ck]
            text = build_rule_mrag_prompt(question, retrieved_docs)
            counts.append(count_tokens(text))
        return counts

    return counts


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Mean prompt tokens per mode via real retrieval."
    )
    p.add_argument(
        "--result_root",
        type=str,
        default=None,
        help="Experiment result root (default: config RESULT_DIR). Used only to discover dataset names.",
    )
    p.add_argument(
        "--dataset_name",
        type=str,
        nargs="*",
        default=None,
        help="Datasets to process (default: auto-discover under result_root).",
    )
    p.add_argument(
        "--mode",
        type=int,
        nargs="*",
        default=None,
        help="Subset of {0,2,3,4} (default: 0 2 3 4). Generation model is always gpt-4o.",
    )
    p.add_argument("--top_k", type=int, default=15)
    p.add_argument("--top_n", type=int, default=10)
    p.add_argument("--dense_weight", type=float, default=0.7)
    p.add_argument("--sparse_weight", type=float, default=0.3)
    p.add_argument(
        "--output_json",
        type=str,
        default=str(Path(__file__).with_name("mode_avg_input_tokens.json")),
        help="Output JSON path (mean tokens per mode key).",
    )
    p.add_argument(
        "--limit_items",
        type=int,
        default=None,
        help="Max number of MQA items per dataset (sorted by item key) for debugging.",
    )
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    log_tiktoken_startup_info()
    args = parse_args()
    result_root_base = Path(args.result_root) if args.result_root else RESULT_DIR
    if not result_root_base.exists():
        raise SystemExit(f"Result root not found: {result_root_base}")

    if args.mode:
        mode_filter = set(args.mode)
        if not mode_filter.issubset(DEFAULT_MODES):
            bad = mode_filter - DEFAULT_MODES
            raise SystemExit(f"--mode must be a subset of {sorted(DEFAULT_MODES)}; invalid: {sorted(bad)}")
        modes = sorted(mode_filter & DEFAULT_MODES)
    else:
        modes = sorted(DEFAULT_MODES)
    if not modes:
        raise SystemExit("No modes to process after filter.")

    datasets = discover_datasets(result_root_base, args.dataset_name)
    if not datasets:
        raise SystemExit(f"No dataset folders found under: {result_root_base}")

    pooled: Dict[int, List[int]] = {m: [] for m in modes}
    # Per-dataset token lists (same modes), for dataset-level averages.
    per_dataset: Dict[str, Dict[int, List[int]]] = {}

    for ds in tqdm(datasets, desc="datasets"):
        ds_root = dataset_result_root(ds, args, result_root_base)
        if not ds_root.is_dir():
            logger.warning("Skip missing dataset path: %s", ds_root)
            continue
        try:
            item_map = load_dataset_items(ds)
        except SystemExit as e:
            logger.warning("Skip dataset %s: %s", ds, e)
            continue

        per_dataset[ds] = {m: [] for m in modes}
        keys = sorted(item_map.keys())
        if args.limit_items is not None and args.limit_items > 0:
            keys = keys[: args.limit_items]

        for mode in modes:
            try:
                batch = collect_tokens_via_retrieval(
                    dataset_name=ds,
                    mode=mode,
                    model_name=GENERATION_MODEL,
                    item_keys=keys,
                    item_map=item_map,
                    top_k=args.top_k,
                    top_n=args.top_n,
                    dense_weight=args.dense_weight,
                    sparse_weight=args.sparse_weight,
                )
            except Exception:
                logger.exception("[%s] mode %d retrieval failed", ds, mode)
                continue
            pooled[mode].extend(batch)
            per_dataset[ds][mode].extend(batch)

    out: Dict[str, Any] = {}
    variance_top: Dict[str, float] = {}
    for mode in modes:
        vals = pooled.get(mode) or []
        mean_g, var_g = _mean_and_pvariance(vals)
        out[str(mode)] = mean_g
        variance_top[str(mode)] = var_g
    out["variance"] = variance_top

    out["datasets"] = {}
    for ds in sorted(per_dataset.keys()):
        out["datasets"][ds] = {}
        for mode in modes:
            vals = per_dataset[ds].get(mode) or []
            mean_d, var_d = _mean_and_pvariance(vals)
            out["datasets"][ds][str(mode)] = {"mean": mean_d, "variance": var_d}

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote %s", out_path.resolve())


if __name__ == "__main__":
    main()
