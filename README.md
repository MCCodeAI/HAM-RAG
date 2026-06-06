# HAM-RAG

<p align="center">
  <img src="Image.png" alt="HAM-RAG icon" width="180">
</p>

<p align="center">
  <a href="https://drive.google.com/file/d/1w15T-X3NKN2wLsSzbNDnPrPjSpv4MGX-/view?usp=sharing">
    <img alt="Download HAM-Bench dataset" src="https://img.shields.io/badge/HAM--Bench-Download%20Dataset-4285F4?style=for-the-badge&logo=googledrive&logoColor=white">
  </a>
</p>

Hierarchy-Aware Multimodal Retrieval-Augmented Generation for structure-faithful interleaved text-image answers over structured documents.

HAM-RAG is designed for multimodal documents where images are meaningful only inside their original section, step, caption, and neighboring text. Instead of flattening a document into independent text and image chunks, HAM-RAG indexes hierarchy-aware text evidence and context-aware image evidence, then generates Markdown answers that place selected images near the text they support.

The accompanying paper is available at [`paper/HAM_RAG_paper.pdf`](paper/HAM_RAG_paper.pdf).

## Highlights

- Hierarchy-aware text retrieval with heading and section context.
- Context-aware image retrieval with document position, headings, nearby text, captions or alt text, and generated visual descriptions.
- Dense + sparse hybrid retrieval with BGE-M3 embeddings and Milvus Lite vector stores.
- Interleaved Markdown generation with exact retrieved image paths.
- HAM-Bench benchmark support for `wukong`, `wiki`, `arxiv`, and `recipe`.
- Baseline implementations for LLM-based, MLLM-based, and rule-based multimodal RAG.
- Evaluation scripts for retrieval sufficiency, image selection, image-context alignment, text quality, and overall multimodal quality.

## Repository Layout

```text
.
|-- HAMRAG/                         # HAM-RAG indexers and generator
|   |-- ContextText2Vec.py           # hierarchy-aware text indexing
|   |-- SectionText2Vec.py           # section-level text indexing
|   |-- Paragraph2Vec.py             # paragraph-level text indexing
|   |-- SummaryImg2Vec.py            # context-aware image summary indexing
|   |-- SingleImg2Vec.py             # local/single-image indexing
|   `-- HamRAG.py                    # HAM-RAG retrieval and generation
|-- MRAG/                           # non-hierarchical multimodal RAG baselines
|-- benchmark/                      # HAM-Bench data
|   `-- <dataset>/
|       |-- source_docs/             # structured Markdown source documents
|       |-- image/                   # source images
|       |-- mqa_<dataset>/           # per-sample benchmark assets
|       |-- <dataset>_mqa.jsonl      # multimodal QA samples
|       `-- doc_<dataset>.jsonl      # source document metadata
|-- evaluation/                     # retrieval and generation evaluation scripts
|-- lib/                            # shared embedding, generation, and persistence utilities
|-- model/                          # local BGE-M3, CLIP, and BERTScore models
|-- paper/                          # compiled paper PDF
|   `-- HAM_RAG_paper.pdf
|-- VectorDatabase/                 # Milvus Lite vector databases by dataset
|-- experiment_result/              # generated answers and per-sample JSON outputs
|-- evaluation_result/              # evaluation CSV/JSON outputs
|-- .env.example                    # API configuration template
|-- Index.py                        # index-building entry point
|-- experment.py                    # experiment runner, name kept as in the repository
|-- config.py                       # paths and API configuration
|-- requirements.txt
`-- LICENSE.txt
```

## Method Overview

HAM-RAG has two stages.

1. Offline indexing:
   - Parse each structured Markdown document into hierarchy-aware text and image evidence units.
   - Encode text units with heading and section context.
   - Encode image units with document position, heading context, nearby text, captions or alt text, and context-aware image summaries.
   - Store dense and sparse vectors plus provenance metadata in Milvus Lite.

2. Online retrieval and generation:
   - Retrieve top text and image evidence with hybrid dense/sparse search.
   - Assemble a structured prompt that exposes source files, source positions, image paths, and local image-text context.
   - Generate an interleaved Markdown answer that uses only relevant retrieved images.

## Benchmark

The packaged benchmark directories follow this structure:

| Dataset | Domain | Source documents | Packaged QA samples |
| --- | --- | ---: | ---: |
| `wukong` | Game walkthroughs | 431 | 540 |
| `wiki` | Web pages | 538 | 500 |
| `arxiv` | Academic papers | 101 | 191 |
| `recipe` | Procedural recipes | 1528 | 500 |

The full benchmark archive can be downloaded from [Google Drive](https://drive.google.com/file/d/1w15T-X3NKN2wLsSzbNDnPrPjSpv4MGX-/view?usp=sharing).

To reproduce the paper results, download the benchmark archive first and extract it into the repository root so that the dataset files are available under `benchmark/`:

```text
benchmark/
|-- arxiv/
|-- recipe/
|-- wiki/
`-- wukong/
```

The paper reports the full HAM-Bench construction and statistics. The full benchmark is distributed through the Google Drive archive instead of being stored directly in this repository.

## Requirements

The project expects Python with CUDA-capable PyTorch for the default local embedding setup.

Install Python dependencies if needed:

```bash
pip install -r requirements.txt
```

Required local model directories are configured in `config.py`:

```text
model/model_BGE-M3
model/model_clip
model/bert-base-uncased
```

The repository currently uses:

- `model/model_BGE-M3` for BGE-M3 dense and sparse text embeddings.
- `model/model_clip` for CLIP image retrieval and MLLM image filtering.
- `model/bert-base-uncased` for BERTScore-based evaluation.

## API Configuration

Copy the example environment file and fill in your OpenAI-compatible endpoints:

```bash
cp .env.example .env
```

Required variables:

```text
MLLM_URL=https://api.openai.com/v1
MLLM_API=sk-your-mllm-api-key-here
SUMMARY_URL=https://api.openai.com/v1
SUMMARY_API=sk-your-summary-api-key-here
```

`MLLM_URL` and `MLLM_API` are used for answer generation. `SUMMARY_URL` and `SUMMARY_API` are used for context-aware image summaries and LLM-based evaluation helpers.

## Build Indexes

Build all indexes for all main datasets:

```bash
python Index.py arxiv recipe wiki wukong --batch-size=32
```

Build only the full HAM-RAG indexes:

```bash
python Index.py arxiv --components=ctx,summary_img --batch-size=32
```

Build only the MRAG baseline indexes:

```bash
python Index.py arxiv --components=mrag --batch-size=32
```

Build all HAM-RAG ablation and baseline indexes:

```bash
python Index.py arxiv --components=ctx,section,paragraph,single_img,summary_img,mrag --batch-size=32
```

Useful options:

```bash
python Index.py arxiv --force-reset
python Index.py arxiv --no-json-backup
python Index.py arxiv --device=cuda:0 --batch-size=16
```

Index files are written to:

```text
VectorDatabase/<dataset>/
```

## Run Experiments

The main experiment runner is `experment.py`.

Run full HAM-RAG on a small sample:

```bash
python experment.py \
  --dataset_name arxiv \
  --generation_model gpt-4o \
  --exp_id 0 \
  --sample_size 5 \
  --top_k 15 \
  --top_n 10
```

Run multiple generation models:

```bash
python experment.py \
  --dataset_name wukong \
  --generation_model gpt-4o deepseek-v3 gemini-2.5-flash \
  --exp_id 0
```

Run an MRAG baseline:

```bash
python experment.py \
  --dataset_name wiki \
  --generation_model gpt-4o \
  --exp_id 2
```

Outputs are saved under:

```text
experiment_result/<dataset>/mode_<exp_id>_<model>/<sample>/
|-- Interleaved_answer.md
`-- result.json
```

The runner skips samples that already have a valid `result.json`, so interrupted runs can be resumed.

## Experiment Modes

| Mode | Framework | Text representation | Image representation |
| ---: | --- | --- | --- |
| `0` | HAM-RAG | `ContextText2Vec` | `SummaryImg2Vec` |
| `5` | HAM-RAG ablation | `SectionText2Vec` | `SummaryImg2Vec` |
| `6` | HAM-RAG ablation | `Paragraph2Vec` | `SummaryImg2Vec` |
| `7` | HAM-RAG ablation | `ContextText2Vec` | `SingleImg2Vec` |
| `8` | HAM-RAG ablation | `SectionText2Vec` | `SingleImg2Vec` |
| `9` | HAM-RAG ablation | `Paragraph2Vec` | `SingleImg2Vec` |
| `2` | LLM-Based baseline | fixed-size text-image blocks | image captions/text proxies |
| `3` | MLLM-Based baseline | fixed-size text-image blocks | CLIP-filtered image inputs |
| `4` | Rule-Based baseline | fixed-size text-image blocks | post-hoc image insertion |

The full HAM-RAG setting in the paper corresponds to mode `0`.

## Evaluation

Run all four evaluation groups for one dataset:

```bash
python evaluation/evl_retrival.py arxiv
python evaluation/evl_generation_T.py arxiv
python evaluation/evl_generation_I.py arxiv
python evaluation/evl_generation_O.py arxiv
```

Run evaluation for all discovered datasets:

```bash
python evaluation/evl_retrival.py
python evaluation/evl_generation_T.py
python evaluation/evl_generation_I.py
python evaluation/evl_generation_O.py
```

Evaluation outputs are written to:

```text
evaluation_result/retrieval/<dataset>/
evaluation_result/generation/<dataset>/
```

Main metrics:

- `TCR@15`: LLM-based text context sufficiency for top-15 retrieved text chunks.
- `IR`: image recall over required reference images.
- `Image F1`: correctness of selected images in the generated answer.
- `Img-CBS`: Image Context BERTScore, measuring whether selected images are placed near semantically aligned local text.
- `ROUGE-L` and `AS-BERTScore`: auxiliary text-quality metrics.
- `Overall Quality`: LLM-based holistic multimodal answer quality.

For the full metric definitions and evaluation protocol, see the appendix of [`paper/HAM_RAG_paper.pdf`](paper/HAM_RAG_paper.pdf).

## Reproduce the Paper-Style Pipeline

A typical end-to-end run is:

```bash
# 1. Build indexes
python Index.py arxiv recipe wiki wukong --components=ctx,section,paragraph,single_img,summary_img,mrag --batch-size=32

# 2. Generate HAM-RAG answers
python experment.py --dataset_name arxiv --generation_model gpt-4o --exp_id 0
python experment.py --dataset_name wiki --generation_model gpt-4o --exp_id 0
python experment.py --dataset_name wukong --generation_model gpt-4o --exp_id 0
python experment.py --dataset_name recipe --generation_model gpt-4o --exp_id 0

# 3. Generate baseline answers
python experment.py --dataset_name arxiv --generation_model gpt-4o --exp_id 2
python experment.py --dataset_name arxiv --generation_model gpt-4o --exp_id 3
python experment.py --dataset_name arxiv --generation_model gpt-4o --exp_id 4

# 4. Evaluate
python evaluation/evl_retrival.py arxiv recipe wiki wukong
python evaluation/evl_generation_T.py arxiv recipe wiki wukong
python evaluation/evl_generation_I.py arxiv recipe wiki wukong
python evaluation/evl_generation_O.py arxiv recipe wiki wukong
```

## Paper Results at a Glance

Across Wukong, Wiki, Arxiv, and Recipe, HAM-RAG achieves the strongest multimodal average in the paper experiments. The best reported HAM-RAG configuration reaches an MM Avg. of `70.66`, compared with `65.50` for the strongest non-hierarchical LLM-based baseline, `57.77` for the strongest MLLM-based baseline, and `39.68` for the strongest rule-based baseline.

The main takeaway is not only higher retrieval or answer similarity. HAM-RAG improves local image-text faithfulness: it selects more appropriate visual evidence and places images in contexts that better match their original role in the source document.

## Troubleshooting

### Vector database not found

If you see an error such as `Vector database does not exist`, build the required indexes first:

```bash
python Index.py <dataset> --components=ctx,summary_img,mrag
```

### Missing local model path

If BGE-M3 or CLIP loading fails, verify that these directories exist:

```text
model/model_BGE-M3
model/model_clip
model/bert-base-uncased
```

### API errors during generation or image summaries

Check `.env` and confirm that `MLLM_URL`, `MLLM_API`, `SUMMARY_URL`, and `SUMMARY_API` point to valid OpenAI-compatible services.

### Long or expensive runs

Use sampling and lower concurrency for quick checks:

```bash
python experment.py --dataset_name arxiv --generation_model gpt-4o --exp_id 0 --sample_size 5 --max_concurrency 1
```

## License

This repository is released under the GNU Affero General Public License v3.0. See [`LICENSE.txt`](LICENSE.txt).
