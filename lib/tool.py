import os
import warnings
from pathlib import Path
import sys
import requests
import base64
import numpy as np
from typing import Union, List, Dict, Any
import torch
import transformers
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from FlagEmbedding import BGEM3FlagModel
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import EMBEDDING_MODEL_DIR, CLIP_MODEL_DIR, MLLMConfig

transformers.logging.set_verbosity_error() # Set logging verbosity to ERROR to keep the output clean
os.environ["TOKENIZERS_PARALLELISM"] = "false" # Disable tokenizers' internal parallelism to avoid deadlocks when using multiprocessing


class TextEmbedder:
    """
    A class to convert text to vectors using BGE-M3 or compatible models.
    """
    def __init__(self, use_fp16: bool = False):
        """
        Initialize the TextEmbedder.

        Args:
            use_fp16 (bool): Whether to use fp16 for inference. Default is False for stability.
        """
        self.model_path = EMBEDDING_MODEL_DIR
        self.device = "cuda:0"

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model path does not exist: {self.model_path}")
            
        print(f"Loading model from {self.model_path}...")
        
        self.model = BGEM3FlagModel(self.model_path, use_fp16=use_fp16, device=self.device)
        print(f"Model loaded successfully on {self.device} (use_fp16={use_fp16}).")

    def get_vector(self, text: Union[str, List[str]], return_sparse: bool = False) -> Union[np.ndarray, Dict[str, Any]]:
        """
        Convert input text(s) to vector(s).

        Args:
            text (Union[str, List[str]]): Input text or list of texts.
            return_sparse (bool): Whether to return sparse vectors (lexical weights) as well.

        Returns:
            np.ndarray: The dense vector(s) if return_sparse is False.
            Dict[str, Any]: A dictionary containing 'dense_vecs' and 'lexical_weights' if return_sparse is True.
        """
        output = self.model.encode(
            text, 
            return_dense=True, 
            return_sparse=return_sparse, 
            return_colbert_vecs=False
        )
        if return_sparse:
            return output
        return output['dense_vecs']


class ClipEmbedder:
    """
    A class to convert text and images to vectors using CLIP models.
    """
    def __init__(self, model_path: Union[str, Path, None] = None, use_fp16: bool = False):
        """
        Initialize the ClipEmbedder.

        Args:
            model_path: Path to CLIP model. If None, falls back to config.CLIP_MODEL_DIR.
            use_fp16 (bool): Whether to use fp16 for inference. Default is False.
        """
        self.model_path = str(model_path) if model_path else str(CLIP_MODEL_DIR)
        self.use_fp16 = use_fp16
        self.device="cuda:0"

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model path does not exist: {self.model_path}")
            
        print(f"Loading CLIP model from {self.model_path}...")
        
        try:
            self.model = CLIPModel.from_pretrained(self.model_path).to(self.device)
            self.processor = CLIPProcessor.from_pretrained(self.model_path)
        except Exception as e:
            print(f"Error loading CLIP model: {e}")
            sys.exit(1)


        if self.use_fp16 and self.device.startswith("cuda"):
            self.model = self.model.half()
        
        self.model.eval()
        print(f"CLIP Model loaded successfully on {self.device} (use_fp16={use_fp16}).")

    def get_text_vector(self, text: Union[str, List[str]]) -> np.ndarray:
        """
        Convert input text(s) to vector(s).

        Args:
            text (Union[str, List[str]]): Input text or list of texts.

        Returns:
            np.ndarray: The normalized text embedding vector(s).
        """
        inputs = self.processor(text=text, return_tensors="pt", padding=True, truncation=True).to(self.device)
        
        with torch.no_grad():
            text_features = self.model.get_text_features(**inputs)
            # CLIP embeddings usually require normalization for cosine similarity
            # L2-normalize vectors to unit length.
            # This allows computing Cosine Similarity using the faster Inner Product (IP) metric in vector DBs.
            text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)

        return text_features.float().cpu().numpy()

    def get_image_vector(self, image: Union[str, Image.Image, List[Union[str, Image.Image]]]) -> np.ndarray:
        """
        Convert input image(s) to vector(s).

        Args:
            image (Union[str, Image.Image, List[...]]): Image path, PIL Image object, or list of them.

        Returns:
            np.ndarray: The normalized image embedding vector(s).
        """
        # Handle single input vs list
        if not isinstance(image, list):
            images = [image]
        else:
            images = image

        # Load images if paths are provided
        # Relax PIL decompression limit (benchmarks may include very large images); palette/alpha warnings after convert("RGB") are acceptable to ignore.
        old_max = getattr(Image, "MAX_IMAGE_PIXELS", None)
        try:
            Image.MAX_IMAGE_PIXELS = 200_000_000
            loaded_images = []
            for img in images:
                if isinstance(img, str):
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                            warnings.simplefilter("ignore", UserWarning)
                            pil_img = Image.open(img).convert("RGB")
                        # Downscale if huge to reduce OOM risk (CLIP ultimately uses 224×224).
                        w, h = pil_img.size
                        if w * h > 50_000_000:
                            r = (50_000_000 / (w * h)) ** 0.5
                            pil_img = pil_img.resize((int(w * r), int(h * r)), Image.Resampling.LANCZOS)
                        loaded_images.append(pil_img)
                    except Exception as e:
                        print(f"Error loading image path {img}: {e}")
                elif isinstance(img, Image.Image):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        loaded_images.append(img.convert("RGB"))
                else:
                    print(f"Warning: Skipping unsupported image type: {type(img)}")
        finally:
            if old_max is not None:
                Image.MAX_IMAGE_PIXELS = old_max

        if not loaded_images:
            return np.array([])

        inputs = self.processor(images=loaded_images, return_tensors="pt").to(self.device)
        
        # Handle FP16 type conversion for pixel values
        if self.use_fp16 and self.device.startswith("cuda"):
            inputs['pixel_values'] = inputs['pixel_values'].half()

        with torch.no_grad():
            image_features = self.model.get_image_features(**inputs)
            # Normalize
            image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
            
        return image_features.float().cpu().numpy()


class LLMGenerator:
    """
    Remote-only text generator using an OpenAI-compatible API.
    """

    def __init__(self, model_name: str):
        """
        Initialize the remote LLM generator.

        Args:
            model_name (str): Target model name to call.
        """
        self.base_url = MLLMConfig.MLLM_URL
        self.api_key = MLLMConfig.MLLM_API
        self.model_name = model_name

        self.client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key
        )
        print(f"Initialized remote model {model_name}")

    @staticmethod
    def encode_image(image_path):
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')

    def generate_text(self, system_prompt: str, user_prompt: str, img_paths: List[str] = None) -> str:
        """
        Generate a response based on system and user prompts, optionally with multiple images.
        """
        # Fallback to config values if not provided
        max_tokens = MLLMConfig.MAX_TOKEN
        temperature = MLLMConfig.TEMPERATURE
        timeout = MLLMConfig.TIMEOUT

        if img_paths:
            # Convert images to base64
            base64_images = [self.encode_image(path) for path in img_paths]

            # Prepare messages content
            user_content = [{"type": "text", "text": user_prompt}]
            for base64_image in base64_images:
                user_content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{base64_image}",
                    },
                })
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ]
        else:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=False
        )
        
        return response.choices[0].message.content


