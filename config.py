import imp
import os
from pathlib import Path
import sys

# Restrict visible GPUs globally unless CUDA_VISIBLE_DEVICES is already set.
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,3,4"

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "benchmark"
EMBEDDING_MODEL_DIR = PROJECT_ROOT / "model" / "model_BGE-M3"
CLIP_MODEL_DIR = PROJECT_ROOT / "model" / "model_clip"
RERANKER_MODEL_DIR = PROJECT_ROOT / "model" / "model_bge-reranker-v2-m3"
LOG_DIR = PROJECT_ROOT / "logs"
PROMPT_DIR = PROJECT_ROOT / "prompt_bank"
DB_PATH = PROJECT_ROOT / "VectorDatabase"
LIB_DIR = PROJECT_ROOT / "lib"
RESULT_DIR = PROJECT_ROOT / "experiment_result"

from dotenv import load_dotenv
load_dotenv()  

class MLLMConfig():
    MLLM_URL = os.getenv('MLLM_URL')
    MLLM_API = os.getenv('MLLM_API')

    MAX_TOKEN = 4000
    TEMPERATURE = 0.2
    TIMEOUT = 300

class SUMMARYConfig():
    SUMMARY_URL = os.getenv('SUMMARY_URL')
    SUMMARY_API = os.getenv('SUMMARY_API')

    SUMMARY_MODEL = "gemini-2.5-pro"  
    MAX_TOKEN = 3000
    TEMPERATURE = 0.2
    TIMEOUT = 60



class ModelManager:
    """
    Model manager class for quickly switching and retrieving model configurations
    """
    # Model name constants
    LLAMA_3_1_8B = "llama-3.1-8b"
    LLAMA_3_1_70B = "llama-3.1-70b"
    QWEN_2_5_7B = "qwen-2.5-7b"
    QWEN_2_5_72B = "qwen-2.5-72b"
    QWEN_2_5_VL_7B = "qwen-2.5-vl-7b"
    QWEN_2_5_VL_72B = "qwen-2.5-vl-72b"
    GPT_4o = "gpt-4o"
    GEMINI_2_5_FLASH = "gemini-2.5-flash"
    GEMINI_2_5_PRO = "gemini-2.5-pro"
    DEEPSEEK_V3 = "deepseek-v3"
    GPT_5 = "gpt-5"


