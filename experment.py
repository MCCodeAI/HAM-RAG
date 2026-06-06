import os
import json
import argparse
import random
from typing import Any, Dict, List
from pathlib import Path

from config import DATA_DIR, DB_PATH, EMBEDDING_MODEL_DIR, CLIP_MODEL_DIR, RESULT_DIR
from HAMRAG.HamRAG import HamRAGGenerator
from MRAG.LLMBasedGenerator import LLMBasedGenerator
from MRAG.MLLMBasedGenerator import MLLMBasedGenerator
from MRAG.MRAGRetriever import MRAGRetriever
from MRAG.RuleBasedGenerator import RuleBasedGenerator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified experiment runner for HamRAG and MRAG frameworks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    group_exp = parser.add_argument_group("Experiment Settings")

    group_exp.add_argument(
        "--dataset_name",
        type=str,
        required=True,
        help='Target dataset name under "benchmark", e.g. "arxiv", "recipe", "wukong".',
    )

    group_exp.add_argument(
        "--generation_model",
        type=str,
        nargs="+",
        required=True,
        help='One or more remote model names, e.g. "gpt-4o deepseek-v3".',
    )

    group_exp.add_argument(
        "--exp_id",
        type=int,
        choices=[0, 2, 3, 4, 5, 6, 7, 8, 9],
        required=True,
        help="Experimental setting / mode. HamRAG: 0,5,6,7,8,9; MRAG: 2,3,4.",
    )

    group_retrieval = parser.add_argument_group("Retrieval Settings")

    group_retrieval.add_argument(
        "--top_k",
        type=int,
        default=15,
        help="Number of top text chunks to retrieve.",
    )

    group_retrieval.add_argument(
        "--top_n",
        type=int,
        default=10,
        help="Number of top image candidates to retrieve.",
    )

    group_retrieval.add_argument(
        "--dense_weight",
        type=float,
        default=0.7,
        help="Weight for dense retrieval (semantic) score.",
    )

    group_retrieval.add_argument(
        "--sparse_weight",
        type=float,
        default=0.3,
        help="Weight for sparse retrieval (e.g., BM25) score.",
    )

    group_sample = parser.add_argument_group("Sample Settings")
    group_sample.add_argument(
        "--sample_size",
        type=int,
        default=None,
        help="Randomly sample N questions to run. Default: run all questions.",
    )
    group_sample.add_argument(
        "--sample_seed",
        type=int,
        default=36,
        help="Random seed for --sample_size sampling.",
    )
    group_sample.add_argument(
        "--max_concurrency",
        type=int,
        default=4,
        help="Max concurrent LLM generation workers.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ---------- Load Dataset ----------
    mqa_path = DATA_DIR / args.dataset_name / f"{args.dataset_name}_mqa.jsonl"
    if not mqa_path.exists():
        raise SystemExit(f"Dataset file not found: {mqa_path}")

    dataset_items: List[Dict[str, Any]] = []
    with open(mqa_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    item = json.loads(line)
                    if isinstance(item, dict) and "Question" in item:
                        dataset_items.append(item)
                except json.JSONDecodeError:
                    pass

    if not dataset_items:
        raise SystemExit(f"No valid items with 'Question' found in {mqa_path}")

    # Apply sampling if --sample_size is set
    if args.sample_size is not None and args.sample_size > 0:
        rng = random.Random(args.sample_seed)
        n = min(args.sample_size, len(dataset_items))
        dataset_items = rng.sample(dataset_items, k=n)

    # ---------- Shared helpers ----------
    def get_item_filename(item: Dict[str, Any], idx: int) -> str:
        doc_name = item.get("Doc_Name", "")
        return Path(doc_name).stem if doc_name else f"q_{idx}"

    def has_failed_answer(answer_md_path: str) -> bool:
        if not os.path.isfile(answer_md_path):
            return False
        try:
            with open(answer_md_path, "r", encoding="utf-8") as f:
                lines = f.read().splitlines()
        except OSError:
            return False

        for i, line in enumerate(lines):
            if line.strip() == "Answer:":
                if i + 1 < len(lines):
                    return lines[i + 1].strip() == "Failed to generate answer."
                return False
        return False

    model_list = list(dict.fromkeys(args.generation_model))
    for model_name in model_list:
        print(f"\n===== Running model: {model_name} =====")
        # ---------- Create experiment output directory ----------
        output_dir = os.path.join(
            RESULT_DIR, args.dataset_name, f"mode_{args.exp_id}_{model_name}"
        )
        os.makedirs(output_dir, exist_ok=True)

        # ---------- Skip already finished questions ----------
        pending_items: List[Dict[str, Any]] = []
        skipped_count = 0
        for idx, item in enumerate(dataset_items, start=1):
            filename = get_item_filename(item, idx)
            result_json_path = os.path.join(output_dir, filename, "result.json")
            answer_md_path = os.path.join(output_dir, filename, "Interleaved_answer.md")
            if os.path.isfile(result_json_path) and not has_failed_answer(answer_md_path):
                skipped_count += 1
                continue
            pending_items.append(item)

        print(
            f"Total selected: {len(dataset_items)}, "
            f"already finished: {skipped_count}, "
            f"to run: {len(pending_items)}"
        )

        if not pending_items:
            print(f"All selected questions are already finished in: {output_dir}")
            continue

        # ---------- Run experiments ----------
        if args.exp_id in {0, 5, 6, 7, 8, 9}:
            rag = HamRAGGenerator(
                mode=args.exp_id,
                top_k=args.top_k,
                top_n=args.top_n,
                dense_weight=args.dense_weight,
                sparse_weight=args.sparse_weight,
                dataset_name=args.dataset_name,
                generation_model=model_name,
            )
            rag.run(
                pending_items,
                output_dir=output_dir,
                max_concurrency=args.max_concurrency,
            )
        elif args.exp_id in {2, 3, 4}:
            db_root = os.path.join(str(DB_PATH), args.dataset_name)
            if not os.path.exists(db_root):
                raise SystemExit(f"Vector Database path does not exist: {db_root}")
            retriever = MRAGRetriever(
                embedding_model_path=str(EMBEDDING_MODEL_DIR),
                db_root=db_root,
            )
            if args.exp_id == 2:
                rag = LLMBasedGenerator(
                    retriever=retriever,
                    top_k=args.top_k,
                    dataset_name=args.dataset_name,
                    generation_model=model_name,
                )
            elif args.exp_id == 3:
                rag = MLLMBasedGenerator(
                    retriever=retriever,
                    top_k=args.top_k,
                    dataset_name=args.dataset_name,
                    generation_model=model_name,
                    clip_model_path=str(CLIP_MODEL_DIR),
                    top_n_images=args.top_n,
                )
            else:  # exp_id == 4
                rag = RuleBasedGenerator(
                    retriever=retriever,
                    top_k=args.top_k,
                    dataset_name=args.dataset_name,
                    generation_model=model_name,
                )
            rag.run(
                pending_items,
                output_dir=output_dir,
                max_concurrency=args.max_concurrency,
            )


if __name__ == "__main__":
    main()
