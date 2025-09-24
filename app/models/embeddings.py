"""Embedding model management and generation."""

import logging
import torch
import torch.nn.functional as F
import numpy as np
from threading import Lock
from typing import List
from transformers import AutoTokenizer, AutoModel

logger = logging.getLogger(__name__)

class EmbeddingModel:
    """Thread-safe embedding model wrapper with caching and optimization"""
    
    def __init__(self, model_name: str, embedding_dim: int):
        self.model_name = model_name
        self.embedding_dim = embedding_dim
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._tokenizer = None
        self._lock = Lock()
        
    def _load_model(self):
        """Lazy load model and tokenizer"""
        if self._model is None:
            with self._lock:
                if self._model is None:  # Double-check locking
                    logger.info(f"Loading embedding model: {self.model_name}")
                    self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                    self._model = AutoModel.from_pretrained(self.model_name).to(self.device)
                    self._model.eval()  # Set to evaluation mode
                    logger.info("Embedding model loaded successfully")
    
    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Generate embeddings with batching and optimization"""
        if not texts:
            return np.array([])
            
        self._load_model()
        
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = self._encode_batch(batch)
            embeddings.extend(batch_embeddings)
            
        return np.array(embeddings, dtype=np.float32)
    
    def _encode_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Encode a batch of texts"""
        try:
            inputs = self._tokenizer(
                texts, 
                return_tensors="pt", 
                padding=True, 
                truncation=True, 
                max_length=512
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self._model(**inputs)
                # Use mean pooling for better representations
                embeddings = self._mean_pooling(outputs, inputs['attention_mask'])
                # Normalize embeddings
                embeddings = F.normalize(embeddings, p=2, dim=1)
                
            return embeddings.cpu().numpy()
            
        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            # Return zero embeddings as fallback
            return [np.zeros(self.embedding_dim, dtype=np.float32) for _ in texts]
    
    def _mean_pooling(self, model_output, attention_mask):
        """Mean pooling with attention mask"""
        token_embeddings = model_output.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    
    def is_loaded(self):
        """Check if embedding model is loaded"""
        return self._model is not None