import os
import sys
from typing import List

from config import EMBEDDING_MODEL_DIR, CLIP_MODEL_DIR

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from HAMRAG.ContextText2Vec import ContextText2Vec
from HAMRAG.SectionText2Vec import SectionText2Vec
from HAMRAG.Paragraph2Vec import Paragraph2Vec
from HAMRAG.SingleImg2Vec import SingleImg2Vec
from HAMRAG.SummaryImg2Vec import SummaryImg2Vec
from MRAG.MRAGIndexer import MRAGIndexer


BENCHMARK_ROOT = os.path.join(PROJECT_ROOT, "benchmark")


def _build_for_subclass(
    sub_name: str,
    batch_size: int = 64,
    save_json_backup: bool = True,
    device: str | None = None,
    components: list[str] | None = None,
    force_reset: bool = False,
):
    """
    Build all vector databases for a single subclass (e.g., arxiv / recipe / wiki / wukong).
    - Text with hierarchical context: ContextText2Vec
    - Section-level text: SectionText2Vec
    - Paragraph-level text: Paragraph2Vec
    - Single-image summaries: SingleImg2Vec
    - Image + contextual summaries: SummaryImg2Vec
    - Multimodal text–image blocks: MRAGIndexer (text + image, dual-DB)

    You can control which components to build via `components`:
    - None or empty: build all
    - Otherwise: a list containing any of
        ["ctx", "section", "paragraph", "single_img", "summary_img", "mrag"]

    Vector database (Milvus SQLite URI) paths follow:
        VectorDatabase/<sub_name>/<method>.db
    Each method uses a separate collection_name in its own DB file.
    """
    print(f"=== Building vector indexes for subclass: {sub_name} ===")

    subclass_root = os.path.join(BENCHMARK_ROOT, sub_name)
    source_docs_dir = os.path.join(subclass_root, "source_docs")
    image_root_dir = subclass_root  # markdown image paths look like image/xxx.jpg

    if not os.path.isdir(source_docs_dir):
        print(f"[WARN] source_docs directory not found for {sub_name}: {source_docs_dir}")
        return

    # Use subclass name as the logical DB name; store all method-specific .db files under VectorDatabase/<sub_name>/
    db_root = os.path.join("VectorDatabase", sub_name)
    # Ensure the local Milvus-lite directory exists
    os.makedirs(db_root, exist_ok=True)

    # Normalize component selection
    selected = None
    if components:
        selected = set(c.strip().lower() for c in components if c.strip())

    def _enabled(name: str) -> bool:
        return (selected is None) or (name in selected)

    # 1) Text vectors with H1/H2 context (collection_name has no subclass prefix)
    if _enabled("ctx"):
        ctx_collection = "ContextText2Vec"
        ctx_indexer = ContextText2Vec(
            model_path=str(EMBEDDING_MODEL_DIR),
            input_dir=source_docs_dir,
            db_path=db_root,
            batch_size=batch_size,
            collection_name=ctx_collection,
            save_json_backup=save_json_backup,
        )
        ctx_indexer.run(force_reset=force_reset)
    else:
        print("[Index] Skipping ContextText2Vec (not selected in --components).")

    # 2) Section-level text vectors
    if _enabled("section"):
        section_collection = "SectionText2Vec"
        section_indexer = SectionText2Vec(
            model_path=str(EMBEDDING_MODEL_DIR),
            input_dir=source_docs_dir,
            db_path=db_root,
            batch_size=batch_size,
            collection_name=section_collection,
            save_json_backup=save_json_backup,
        )
        section_indexer.run(force_reset=force_reset)
    else:
        print("[Index] Skipping SectionText2Vec (not selected in --components).")

    # 3) Paragraph-level text vectors
    if _enabled("paragraph"):
        paragraph_collection = "Paragraph2Vec"
        paragraph_indexer = Paragraph2Vec(
            model_path=str(EMBEDDING_MODEL_DIR),
            input_dir=source_docs_dir,
            db_path=db_root,
            batch_size=batch_size,
            collection_name=paragraph_collection,
            save_json_backup=save_json_backup,
        )
        paragraph_indexer.run(force_reset=force_reset)
    else:
        print("[Index] Skipping Paragraph2Vec (not selected in --components).")

    # 4) Single-image summary vectors
    if _enabled("single_img"):
        single_img_collection = "SingleImg2Vec"
        single_img_indexer = SingleImg2Vec(
            model_path=str(EMBEDDING_MODEL_DIR),
            input_dir=source_docs_dir,
            image_root_dir=image_root_dir,
            db_path=db_root,
            batch_size=batch_size,
            collection_name=single_img_collection,
            save_json_backup=save_json_backup,
        )
        single_img_indexer.run(force_reset=force_reset)
    else:
        print("[Index] Skipping SingleImg2Vec (not selected in --components).")

    # 5) Image + contextual summary vectors
    if _enabled("summary_img"):
        summary_img_collection = "SummaryImg2Vec"
        summary_img_indexer = SummaryImg2Vec(
            model_path=str(EMBEDDING_MODEL_DIR),
            input_dir=source_docs_dir,
            image_root_dir=image_root_dir,
            db_path=db_root,
            batch_size=batch_size,
            collection_name=summary_img_collection,
            save_json_backup=save_json_backup,
        )
        summary_img_indexer.run(force_reset=force_reset)
    else:
        print("[Index] Skipping SummaryImg2Vec (not selected in --components).")

    # 6) MRAG multimodal text–image block index (bidirectional text–image indexing)
    if _enabled("mrag"):
        mrag_text_collection = "FixedSizeText2Vec"
        mrag_img_collection = "ClipImg2Vec"
        mrag_indexer = MRAGIndexer(
            clip_model_path=str(CLIP_MODEL_DIR),
            embedding_model_path=str(EMBEDDING_MODEL_DIR),
            input_dir=source_docs_dir,
            db_path=db_root,
            batch_size=batch_size,
            img_collection_name=mrag_img_collection,
            text_collection_name=mrag_text_collection,
            save_json_backup=save_json_backup,
        )
        # Build MRAG index per subclass; force_reset can be toggled per run
        mrag_indexer.run(force_reset=force_reset)
    else:
        print("[Index] Skipping MRAGIndexer (not selected in --components).")

    print(f"=== Done building indexes for subclass: {sub_name} ===")


def build_all_benchmark_indexes(
    subclasses: List[str] = None,
    batch_size: int = 128,
    save_json_backup: bool = True,
    devices: List[str] | None = None,
    components: list[str] | None = None,
    force_reset: bool = False,
):
    """
    Entry point: Build individual vector databases for the five subclasses under the benchmark directory.
    - Logical names for vector databases: arxiv / recipe / wiki / wukong
    - Each subclass corresponds to a db_root: VectorDatabase/<sub_name>/
    - Within the same subclass, different vectorization methods are separated by collection_name.
    - If components is not None, only the selected components are built.
    """
    if subclasses is None:
        subclasses = ["arxiv", "hybrid", "recipe", "wiki", "wukong"]

    for idx, sub in enumerate(subclasses):
        build_for = sub.strip()
        if not build_for:
            continue

        # If multiple devices were provided, assign them round-robin to subclasses.
        device_for_this_sub = None
        if devices:
            device_for_this_sub = devices[idx % len(devices)]

        _build_for_subclass(
            build_for,
            batch_size=batch_size,
            save_json_backup=save_json_backup,
            device=device_for_this_sub,
            components=components,
            force_reset=force_reset,
        )


if __name__ == "__main__":
    
    args = sys.argv[1:]
    save_json_backup = True  # Enable JSON backup by default
    cli_subclasses = []
    devices: List[str] | None = None
    components: list[str] | None = None
    batch_size: int = 32
    force_reset: bool = False

    for arg in args:
        if arg == "--no-json-backup":
            save_json_backup = False
        elif arg == "--json-backup":
            save_json_backup = True
        elif arg == "--force-reset":
            # Drop existing collections for selected components and rebuild from scratch.
            force_reset = True
        elif arg.startswith("--components="):
            # e.g. --components=ctx,section,paragraph,single_img,summary_img,mrag
            raw = arg.split("=", 1)[1].strip()
            if raw:
                components = [c.strip() for c in raw.split(",") if c.strip()]
        elif arg.startswith("--batch-size="):
            # e.g. --batch-size=32
            raw = arg.split("=", 1)[1].strip()
            if raw:
                try:
                    batch_size = int(raw)
                except ValueError:
                    print(f"[WARN] Invalid --batch-size value '{raw}', fallback to default 64.")
                    batch_size = 64
        elif arg.startswith("--device="):
            # e.g. --device=cuda:3 or --device=cuda:0,cuda:1 or --device=cpu
            raw = arg.split("=", 1)[1].strip()
            if raw:
                devices = [d.strip() for d in raw.split(",") if d.strip()]
        else:
            cli_subclasses.append(arg)

    if cli_subclasses:
        build_all_benchmark_indexes(
            subclasses=cli_subclasses,
            batch_size=batch_size,
            save_json_backup=save_json_backup,
            devices=devices,
            components=components,
            force_reset=force_reset,
        )
    else:
        build_all_benchmark_indexes(
            batch_size=batch_size,
            save_json_backup=save_json_backup,
            devices=devices,
            components=components,
            force_reset=force_reset,
        )

