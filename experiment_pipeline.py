import os
import sys
import json
import re
import argparse
from typing import Dict, Any, List, Tuple
import chromadb
from openai import OpenAI
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import pickle
import torch
import torch.nn.functional as F
import numpy as np
from functools import lru_cache
import hashlib
import clip

# Add parent directory to path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from userlib.log.log_config import setup_logging

# Initialize logging
logger = setup_logging(os.path.splitext(os.path.basename(__file__))[0])

from config import ExperimentConfig, MLLMConfig
from hamrag import HamRAGHybridTextHybridImg
from rag_clip import HamRAGHybridTextClipImg

class Experiment: 
    def __init__(self,dataset_path: str, output_path: str, start_line: int, mode: int, system_prompt: str, top_k: int, top_n: int, dense_weight: float, bm25_weight: float, mmllm: str = None):
        self.dataset_path = dataset_path
        self.output_path = output_path
        self.start_line = start_line
        self.mode = mode
        self.system_prompt = system_prompt
        self.top_k = top_k
        self.top_n = top_n
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self.mmllm = mmllm

        if self.mode in [0, 1, 2, 3]:
            self.hamrag = HamRAGHybridTextHybridImg(
                mode=self.mode,
                top_k = self.top_k,
                top_n = self.top_n,
                dense_weight = self.dense_weight,
                bm25_weight = self.bm25_weight,
                system_prompt = self.system_prompt
            )
        elif self.mode == 4:
            self.hamrag = HamRAGHybridTextClipImg(
                mode=self.mode,
                top_k=self.top_k,
                top_n=self.top_n,  
                dense_weight=self.dense_weight,
                bm25_weight=self.bm25_weight,
                system_prompt = self.system_prompt
            )  

    def _load_dataset(self) -> List[Dict[str, Any]]:
        datasets = []
        with open(self.dataset_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                if line_num < self.start_line:
                    continue
                line = line.strip()
                data = json.loads(line)
                datasets.append({
                    'line_num': line_num,
                    'question': data.get('Q', ''),
                    'ground_true': data.get('A', ''),
                    'filename': data.get('filename', ''),
                    'difficulty': data.get('Difficulty', ''),
                    'doc_difficulty': data.get('Doc Difficulty', ''),                                
                    'reference_docs_withcontext': data.get('Reference Documents_withcontext', []),
                    'reference_docs_nocontext': data.get('Reference Documents_nocontext', []),
                    'reference_images': data.get('Reference Images', [])
                })
        return datasets

    def _save_result(self,result: Dict[str, Any]):

        filename = result['filename']
        file_path = os.path.join(self.output_path, filename)
        os.makedirs(file_path, exist_ok=True)

        try:
            # 1. Save answer as markdown
            if result.get('generated_answer'):
                answer_filename = f'hamrag_answer.md'
                answer_filepath = os.path.join(file_path, answer_filename)
                
                with open(answer_filepath, 'w', encoding='utf-8') as f:
                    f.write(f"Q:\n{result['question']}\n\n")
                    f.write(f"A:\n{result['generated_answer']}\n")

            # 2. Save retrieval results as JSON
            retrieval_filename = f'retrieval_results.json'
            retrieval_filepath = os.path.join(file_path, retrieval_filename)
            
            if self.mode == 4:
                json_data = {
                    'question': result['question'],
                    'generation_stats': {
                        'top_k': result.get('top_k', ''),
                        'top_n': result.get('top_n', ''),
                        'dense_weight': result.get('dense_weight', ''),
                        'bm25_weight': result.get('bm25_weight', ''),
                        'generation_model': result.get('generation_model', '')
                    },
                    'filename': result['filename'],
                    'difficulty': result['difficulty'],
                    'doc_difficulty': result['doc_difficulty'], 
                    'text_results': [
                        {
                            'fused_score': score,
                            'bm25_score': bm25_score,
                            'dense_score': dense_score,
                            'metadata': metadata,
                            'document': document
                        } for score, metadata, document, bm25_score, dense_score in result.get('fused_text_results', [])
                    ],
                    'img_results': [
                        {
                            'clip_score': score,
                            'metadata': metadata,
                            'document': document
                        } for score, metadata, document in result.get('fused_img_results', [])
                    ],
                }
            else:
                json_data = {
                    'question': result['question'],
                    'generation_stats': {
                        'top_k': result.get('top_k', ''),
                        'top_n': result.get('top_n', ''),
                        'dense_weight': result.get('dense_weight', ''),
                        'bm25_weight': result.get('bm25_weight', ''),
                        'generation_model': result.get('generation_model', '')
                    },
                    'filename': result['filename'],
                    'difficulty': result['difficulty'],
                    'doc_difficulty': result['doc_difficulty'], 
                    'text_results': [
                        {
                            'fused_score': score,
                            'bm25_score': bm25_score,
                            'dense_score': dense_score,
                            'metadata': metadata,
                            'document': document
                        } for score, metadata, document, bm25_score, dense_score in result.get('fused_text_results', [])
                    ],
                    'img_results': [
                        {
                            'fused_score': score,
                            'bm25_score': bm25_score,
                            'dense_score': dense_score,
                            'metadata': metadata,
                            'document': document
                        } for score, metadata, document, bm25_score, dense_score in result.get('fused_img_results', [])
                    ],
                }
            
            with open(retrieval_filepath, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, ensure_ascii=False, indent=2)
            
            logger.info(f"Retrieval results saved to: {retrieval_filepath}")
            
            # 3.Save dataset format JSON
            if result.get('generated_answer'):
                result_filename = f'hamrag_result.json'
                result_filepath = os.path.join(file_path, result_filename)
                
                if self.mode in [0, 1]:  
                    reference_docs_nocontext = []
                    use_nocontext = True
                else:  
                    reference_docs_withcontext = []
                    use_nocontext = False

                for score, metadata, document, bm25_score, dense_score in result.get('fused_text_results', []):
                    if isinstance(metadata, dict) and 'source_file' in metadata and 'chunk_index' in metadata:
                        filename_ref = metadata['source_file']
                        chunk_index = str(metadata['chunk_index'])
                        
                        # found is used to check if the document already exists to avoid duplicates
                        if use_nocontext:
                            found = False
                            for doc in reference_docs_nocontext:
                                if doc['filename'] == filename_ref:
                                    if chunk_index not in doc['chunk']:
                                        doc['chunk'].append(chunk_index)
                                    found = True
                                    break
                            if not found:
                                reference_docs_nocontext.append({
                                    'filename': filename_ref,
                                    'chunk': [chunk_index]
                                })
                        else:
                            found = False
                            for doc in reference_docs_withcontext:
                                if doc['filename'] == filename_ref:
                                    if chunk_index not in doc['chunk']:
                                        doc['chunk'].append(chunk_index)
                                    found = True
                                    break
                            if not found:
                                reference_docs_withcontext.append({
                                    'filename': filename_ref,
                                    'chunk': [chunk_index]
                                })
                
                # Extract reference images from retrieval results
                reference_images = []
                if self.mode == 4:
                    # CLIP mode
                    for score, metadata, document in result.get('fused_img_results', []):
                        if isinstance(metadata, dict) and 'img_url' in metadata:
                            image_url = metadata['img_url']
                            if image_url:
                                reference_images.append(image_url)
                else:
                    # HamRAG mode
                    for score, metadata, document, bm25_score, dense_score in result.get('fused_img_results', []):
                        if isinstance(metadata, dict) and 'img_url' in metadata:
                            image_url = metadata['img_url']
                            if image_url:
                                reference_images.append(image_url)

                # Extract used images from answer text using regex
                use_images = []
                if result.get('generated_answer'):
                    markdown_pattern = r'!\[.*?\]\((https?://[^\)]+)\)'
                    url_pattern = r'(https?://[^\s<>"\[\]{}|\\\^`]+\.(?:jpg|jpeg|png|gif|bmp|webp|svg))'
                    
                    markdown_matches = re.findall(markdown_pattern, result['generated_answer'])
                    url_matches = re.findall(url_pattern, result['generated_answer'], re.IGNORECASE)
                    
                    # Combine both patterns and remove duplicates
                    all_urls = list(set(markdown_matches + url_matches))
                    use_images.extend(all_urls)
                                
                # Create dataset data based on context type
                if use_nocontext:
                    dataset_data = {
                        'Q': result['question'],
                        'A': result['generated_answer'],
                        'ground_true': result['ground_true'],
                        'difficulty': result['difficulty'],
                        'doc_difficulty': result['doc_difficulty'], 
                        'Reference Documents_nocontext': reference_docs_nocontext,
                        'Reference Images': reference_images,
                        'Use Images': use_images,
                    }
                else:
                    dataset_data = {
                        'Q': result['question'],
                        'A': result['generated_answer'],
                        'ground_true': result['ground_true'],
                        'difficulty': result['difficulty'],
                        'doc_difficulty': result['doc_difficulty'], 
                        'Reference Documents_withcontext': reference_docs_withcontext,
                        'Reference Images': reference_images,
                        'Use Images': use_images,
                    }
                
                with open(result_filepath, 'w', encoding='utf-8') as f:
                    json.dump(dataset_data, f, ensure_ascii=False, indent=2)
                
                logger.info(f"Dataset JSON saved to: {result_filepath}")
            
            logger.info(f"Saved result for question {result['line_num']} to folder {filename}")
            
        except Exception as e:
            logger.error(f"Failed to save result for question {result['line_num']}: {e}")   

    def run(self):

        datasets= self._load_dataset()
        for dataset in datasets:
            question = dataset['question']
            text_results, img_results = self.hamrag.hybrid_retrieval(question)
        
            dataset['fused_text_results'] = text_results 
            dataset['fused_img_results'] = img_results 
            dataset['top_k'] = self.top_k
            dataset['top_n'] = self.top_n
            dataset['dense_weight'] = self.dense_weight
            dataset['bm25_weight'] = self.bm25_weight
            dataset['generation_model'] = self.mmllm or MLLMConfig.MMLLM
            dataset['generated_answer'] = self.hamrag.generation(dataset)

            self._save_result(dataset)

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='HamRAG Experiment Pipeline - Command Line Parameter Control')
    
    # Model related parameters
    parser.add_argument('--mmllm', type=str, 
                       choices=['deepseek-v3', 'gemini-2.5-flash', 'gemini-2.5-pro', 'gpt-4o', 'gpt-5', 'Qwen2.5-72B-Instruct', 'Qwen2.5-7b-instruct', 'Llama-3.1-8b-instruct', 'Llama-3.1-70B-Instruct'],
                       help='Multimodal Large Language Model selection')
    
    # Experiment configuration parameters
    parser.add_argument('--mode', type=int, choices=[0, 1, 2, 3, 4],
                       help='Experiment mode (0-4)')
    parser.add_argument('--top-k', type=int,
                       help='Number of text retrievals')
    parser.add_argument('--top-n', type=int, 
                       help='Number of image retrievals')
    
    # Weight parameters
    parser.add_argument('--dense-weight', type=float,
                       help='Dense retrieval weight')
    parser.add_argument('--bm25-weight', type=float,
                       help='BM25 retrieval weight')
    
    # Other parameters
    parser.add_argument('--start-line', type=int,
                       help='Dataset starting line number')
    parser.add_argument('--dataset', type=str,
                       help='Dataset filename')
    parser.add_argument('--output-dir', type=str, default='./experiment',
                       help='Output directory')
    
    return parser.parse_args()

def main():
    # Parse command line arguments
    args = parse_args()
    
    # Load default configuration
    experimentconfig = ExperimentConfig()  
    
    # Override default configuration with command line arguments
    mode = args.mode if args.mode is not None else experimentconfig.MODE
    top_k = args.top_k if args.top_k is not None else experimentconfig.TOP_K
    top_n = args.top_n if args.top_n is not None else experimentconfig.TOP_N
    dense_weight = args.dense_weight if args.dense_weight is not None else experimentconfig.DENSE_WEIGHT
    bm25_weight = args.bm25_weight if args.bm25_weight is not None else experimentconfig.BM25_WEIGHT
    start_line = args.start_line if args.start_line is not None else experimentconfig.START_LINE
    dataset_name = args.dataset if args.dataset is not None else experimentconfig.DATASET
    mmllm = args.mmllm if args.mmllm is not None else MLLMConfig.MMLLM
    
    # Temporarily override MLLMConfig.MMLLM for consistency
    if args.mmllm:
        MLLMConfig.MMLLM = args.mmllm
    
    # Set paths
    output_dir = args.output_dir
    dataset_path = os.path.join(output_dir, dataset_name)
    
    output_filename = f'./experiment{mode}_{mmllm}'
    output_path = os.path.join(output_dir, output_filename)
    
    os.makedirs(output_path, exist_ok=True)
    
    experiment = Experiment(       
        dataset_path=dataset_path, 
        output_path=output_path,
        start_line=start_line,
        mode=mode,
        system_prompt=experimentconfig.SYSTEM_PROMPT,
        top_k=top_k,
        top_n=top_n,
        dense_weight=dense_weight,
        bm25_weight=bm25_weight,
        mmllm=mmllm
    )
    experiment.run()  

if __name__ == "__main__":
    main()
