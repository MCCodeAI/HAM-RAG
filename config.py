import os
from dotenv import load_dotenv

load_dotenv()  

class BaseConfig():
    """Base configuration shared by all models"""
    LOGGING_LEVEL = 'INFO'  
    LOG_DIR = "logs"

    CHROME_DRIVER_PATH = os.getenv('CHROME_DRIVER_PATH')

    EMBEDDING_URL = os.getenv('EMBEDDING_URL')
    EMBEDDING_API = os.getenv('EMBEDDING_API')

    MLLM_URL = os.getenv('MLLM_URL')
    MLLM_API = os.getenv('MLLM_API')

    SUMMARY_URL = os.getenv('SUMMARY_URL')
    SUMMARY_API = os.getenv('SUMMARY_API')

class TextEmbedding(BaseConfig):
    EMBEDDING_MODEL = "text-embedding-3-large"
    EMBEDDING_DIM = 3072
    EMBEDDING_MAX_TOKENS = 8192

class MLLMConfig(BaseConfig):
    MMLLM = "gemini-2.5-flash"  
    MAX_TOKEN = 10000  
    TEMPERATURE = 0.2
    TIMEOUT = 300

class SUMMARYConfig(BaseConfig):
    SUMMARY_MODEL = "gemini-2.5-pro"  
    MAX_TOKEN = 3000
    TEMPERATURE = 0.2
    TIMEOUT = 300

class BM25RetrievalConfig:
    def __init__(self, mode: int):
        self.mode = mode
        
        # Define context types for each mode
        mode_configs = {
            0: {'text': 'withoutcontext', 'img': 'withoutcontext'},
            1: {'text': 'withoutcontext', 'img': 'withcontext'},
            2: {'text': 'withcontext', 'img': 'withoutcontext'},
            3: {'text': 'withcontext', 'img': 'withcontext'},
            4: {'text': 'withcontext'}
        }
        
        config = mode_configs.get(mode, mode_configs[3])  
        
        # Generate paths dynamically
        project_root = os.path.dirname(__file__)
        base_path = os.path.join(project_root, "store", "BM25store")
        if 'img' in config:
            for data_type in ['text', 'img']:
                context = config[data_type]
                prefix = f"{base_path}/{data_type}/{context}/bm25_{data_type}"
                
                setattr(self, f"{data_type}_index_path", f"{prefix}_index_{context}.pkl")
                setattr(self, f"{data_type}_metadata_path", f"{prefix}_metadata_{context}.pkl")
                setattr(self, f"{data_type}_documents_path", f"{prefix}_documents_{context}.pkl")
        else:
            for data_type in ['text']:
                context = config[data_type]
                prefix = f"{base_path}/{data_type}/{context}/bm25_{data_type}"
                
                setattr(self, f"{data_type}_index_path", f"{prefix}_index_{context}.pkl")
                setattr(self, f"{data_type}_metadata_path", f"{prefix}_metadata_{context}.pkl")
                setattr(self, f"{data_type}_documents_path", f"{prefix}_documents_{context}.pkl")

class DenseRetrievalConfig:
    def __init__(self, mode: int):
        self.mode = mode
        
        # Define context types for each mode
        mode_configs = {
            0: {'text': 'withoutcontext', 'img': 'withoutcontext'},
            1: {'text': 'withoutcontext', 'img': 'withcontext'},
            2: {'text': 'withcontext', 'img': 'withoutcontext'},
            3: {'text': 'withcontext', 'img': 'withcontext'},
            4: {'text': 'withcontext'}             
        }
        
        config = mode_configs.get(mode)  
        
        # Generate paths and collection names dynamically
        project_root = os.path.dirname(__file__)
        base_path = os.path.join(project_root, "store", "Vectorstore")
        
        if 'img' in config:
            for data_type in ['text', 'img']:
                context = config[data_type]
                vectorstore_path = f"{base_path}/{data_type}/{context}"
                collection_name = f"{data_type}_embeddings_{context}"
                
                setattr(self, f"{data_type}_vectorstore_path", vectorstore_path)
                setattr(self, f"{data_type}_collection_name", collection_name)
        else:
            for data_type in ['text']:
                context = config[data_type]
                vectorstore_path = f"{base_path}/{data_type}/{context}"
                collection_name = f"{data_type}_embeddings_{context}"
                
                setattr(self, f"{data_type}_vectorstore_path", vectorstore_path)
                setattr(self, f"{data_type}_collection_name", collection_name)

class ClipRetrievalConfig:
    def __init__(self):
        # Fixed CLIP vectorstore configuration
        project_root = os.path.dirname(__file__)
        self.img_vectorstore_path = os.path.join(project_root,"store", "Vectorstore", "img", "clip")
        self.img_collection_name = "img_clip"

class ExperimentConfig:
    """Test configuration parameters"""
    START_LINE = 1
    MODE = 3  # Set to any value between 0-4
    DATASET = 'dataset.jsonl'  # Dataset filename
    TOP_K = 20  # Number of text retrievals
    TOP_N = 20  # Number of image retrievals 
    DENSE_WEIGHT = 0.7
    BM25_WEIGHT = 0.3
    SYSTEM_PROMPT = """Based on the retrieved text segments, image content, and their associated metadata sparse relevant to the user's question, generate content that conforms to the following Markdown format specification, while preserving the global logical sequence and contextual relationships.

            The format is as follows:
            # title

            Text Paragraph 1 

            ![Image 1 Description]

            Text Paragraph 2 
            
            ![Image 2 Description]
            ... 

            Requirements:
                1. The output format should adapt to the content; the example format provided is for reference only.
                2. Include only content directly relevant to the question. Exclude unrelated explanations, background information, or context.
                3. Integrate text and image information seamlessly to maintain narrative flow.
                4. Use image URLs exactly as retrieved, and include only relevant images.
                5. Place images in positions that logically match the surrounding text, either before or after the related paragraph.
                6. Preserve the source context and relationships within the retrieved information.
                7. Prioritize higher-ranked content based on hybrid relevance scores; omit any low-scoring or marginally related content.
                8. Depending on the nature of the response, there can be multiple levels of subheadings.
        """






