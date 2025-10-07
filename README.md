![HamRAG](./Image.png)

# HAM-RAG: Hierarchy-Aware Multimodal Retrieval-Augmented Generation

## Introduction

Multimodal Retrieval-Augmented Generation (RAG) has emerged as a promising paradigm for generating multimodal responses that integrate both text and images from multimodal knowledge bases, with broad applications such as the generation of enterprise-level documents and game walkthroughs. 

However, prevailing multimodal RAG frameworks suffer from a critical limitation: they typically embed textual and visual components as isolated, independent chunks. This approach overlooks the intrinsic hierarchy of source documents, thereby severing contextual and logical connections between modalities, leading to inaccurate retrieval and incoherent generation. 

To overcome this deficiency, we introduce **HAM-RAG**, a novel Hierarchy-Aware Multimodal Retrieval-Augmented Generation framework. HAM-RAG enhances knowledge representation by creating hierarchy-aware embeddings for both textual and visual elements, systematically encoding multi-level contextual information derived from the document's hierarchical structure. This fosters a more holistic and logically coherent knowledge representation, which in turn elevates the relevance and quality of the generated responses. 

We validate our approach through comprehensive experiments on a newly constructed benchmark for generating text-image game walkthroughs of Black Myth: Wukong. Our results demonstrate that incorporating hierarchy yields significant improvements by approximately 40-60% in both retrieval performance and the quality of the generated multimodal answers, thus providing the first systematic validation of the critical importance of hierarchy awareness in advanced multimodal RAG systems.

## Dataset

The **MM-Wukong** dataset used in our experiments is available on GitHub:

**Dataset Repository**: [https://github.com/MCCodeAI/MM-Wukong.git](https://github.com/MCCodeAI/MM-Wukong.git)

This dataset contains 540 entries of multimodal question-answer pairs specifically designed for Black Myth: Wukong game walkthroughs, including text content, reference documents, and associated images. The dataset serves as a comprehensive benchmark for evaluating multimodal RAG systems in the gaming domain.

## Installation and Configuration

### 1. Requirements
- Python 3.10

### 2. Install Dependencies
```bash
# Clone the repository
git clone https://github.com/MCCodeAI/HAM-RAG.git
cd HamRAG

# Install Python dependencies
pip install -r requirements.txt
```

### 3. Environment Configuration
Copy the environment variables example file and configure API keys:
```bash
cp .env.example .env
```

Edit the `.env` file and configure the following API information:
```env
# Embedding model API configuration
EMBEDDING_URL=your_embedding_api_url
EMBEDDING_API=your_embedding_api_key

# Multimodal large language model API configuration
MLLM_URL=your_mllm_api_url
MLLM_API=your_mllm_api_key

# Summary model API configuration
SUMMARY_URL=your_summary_api_url
SUMMARY_API=your_summary_api_key

```

## Usage

### 1. Data Preprocessing (Must be executed in order)

Before running experiments, you need to execute three preprocessing scripts in the following order to build retrieval indices:

#### Step 1: CLIP Image Processing
```bash
python userlib/processor/img_clip.py
```
- **Function**: Process image data using CLIP model
- **Output**: Generate vector representations and metadata for images
- **Storage Location**: `store/Vectorstore/img/` and related CLIP storage directories

#### Step 2: Image Processor
```bash
python userlib/processor/img_processor.py
```
- **Function**: Process image data, build image vector database and BM25 index
- **Output**:
  - Image vector database: `store/Vectorstore/img/`
  - Image BM25 index: `store/BM25store/img/`
- **Dependencies**: Requires completion of Step 1

#### Step 3: Text Processor
```bash
python userlib/processor/text_processor.py
```
- **Function**: Process text data, build text vector database and BM25 index
- **Output**:
  - Text vector database: `store/Vectorstore/text/`
  - Text BM25 index: `store/BM25store/text/`
- **Processing Content**: Document chunking, vectorization, index building

### 2. Running Experiments

After completing data preprocessing, you can run the experiment pipeline:

#### Basic Execution
```bash
python experiment_pipeline.py
```

#### Custom Parameter Execution
```bash
python experiment_pipeline.py \
    --mode 3 \
    --mmllm gemini-2.5-flash \
    --top-k 20 \
    --top-n 20 \
    --dense-weight 0.7 \
    --bm25-weight 0.3 \
    --start-line 1 \
    --dataset dataset.jsonl \
    --output-dir ./experiment
```

#### Parameter Description

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--mode` | int | 3 | Experiment mode (0-4), controls retrieval strategy |
| `--mmllm` | str | gemini-2.5-flash | Multimodal large language model selection |
| `--top-k` | int | 20 | Number of text retrievals |
| `--top-n` | int | 20 | Number of image retrievals |
| `--dense-weight` | float | 0.7 | Dense retrieval weight |
| `--bm25-weight` | float | 0.3 | BM25 retrieval weight |
| `--start-line` | int | 1 | Dataset starting line number |
| `--dataset` | str | dataset.jsonl | Dataset filename |
| `--output-dir` | str | ./experiment | Output directory |

#### Experiment Mode Description

- **Mode 0**: Text without context + Image without context
- **Mode 1**: Text without context + Image with context  
- **Mode 2**: Text with context + Image without context
- **Mode 3**: Text with context + Image with context
- **Mode 4**: Text with context only (using CLIP image processing)

#### Supported Multimodal Models

- `deepseek-v3`
- `gemini-2.5-flash` 
- `gemini-2.5-pro`
- `gpt-4o`
- `gpt-5`
- `Qwen2.5-72B-Instruct`
- `Qwen2.5-7b-instruct`
- `Llama-3.1-8b-instruct`
- `Llama-3.1-70B-Instruct`

## Important Notes

1. **API Configuration**: Ensure all required API keys are correctly configured in the `.env` file
2. **Data Preprocessing**: Must execute the three preprocessing scripts in order
3. **Storage Space**: Vector databases and index files may occupy significant storage space
4. **Model Selection**: Different models have varying API costs and performance differences
5. **Weight Adjustment**: The sum of `dense_weight` and `bm25_weight` should be 1.0