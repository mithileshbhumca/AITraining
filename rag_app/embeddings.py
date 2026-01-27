"""Embedding generation module for RAG pipeline."""

from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer

# https://huggingface.co/sentence-transformers
class EmbeddingModel:
    """Handles encoding text to embeddings."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Initialize embedding model.
        
        Args:
            model_name: Name of the SentenceTransformer model.
        """
        self.model_name = model_name
        print(f"[EmbeddingModel] Loading model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        print(f"[EmbeddingModel] Model loaded")

    def encode(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """Encode a list of texts to embeddings.
        
        Args:
            texts: List of text strings to encode.
            show_progress: Whether to show progress bar.
            
        Returns:
            NumPy array of shape (len(texts), embedding_dim) as float32.
        """
        print(f"[EmbeddingModel] Encoding {len(texts)} texts...")
        embeddings = self.model.encode(texts, show_progress_bar=show_progress)
        embeddings = np.ascontiguousarray(np.array(embeddings).astype("float32"))
        print(f"[EmbeddingModel] Encoded embeddings shape: {embeddings.shape}")
        return embeddings
