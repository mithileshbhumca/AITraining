"""Vector store management module for RAG pipeline."""

import pickle
from typing import List, Optional, Any
import numpy as np
import faiss


class FaissVectorStore:
    """Manages FAISS vector index and search operations."""

    def __init__(self):
        """Initialize vector store."""
        self.index: Optional[faiss.Index] = None
        self.chunks: List[Any] = []

    def build(self, embeddings: np.ndarray, chunks: List[Any]) -> None:
        """Build FAISS index from embeddings.
        
        Args:
            embeddings: NumPy array of embeddings (float32, contiguous).
            chunks: List of document chunks corresponding to embeddings.
        """
        if len(embeddings) != len(chunks):
            raise ValueError(f"Embeddings count ({len(embeddings)}) != chunks count ({len(chunks)})")

        print(f"[FaissVectorStore] Building index for {len(embeddings)} vectors...")
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)
        self.chunks = chunks
        print(f"[FaissVectorStore] Index built with {self.index.ntotal} vectors")

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> List[dict]:
        """Search the index for nearest neighbors.
        
        Args:
            query_embedding: Query embedding as NumPy array (1, embedding_dim).
            top_k: Number of top results to return.
            
        Returns:
            List of dicts with keys: 'chunk', 'index', 'distance'.
        """
        if self.index is None:
            raise RuntimeError("Index not built. Call build() first.")

        if not self.chunks:
            return []

        top_k = max(1, min(top_k, len(self.chunks)))

        distances, indices = self.index.search(query_embedding, top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            results.append({
                "chunk": self.chunks[idx],
                "index": int(idx),
                "distance": float(dist),
            })

        return results

    def clear(self) -> None:
        """Clear index and chunks from memory."""
        self.index = None
        self.chunks = []
        print("[FaissVectorStore] Cleared index and chunks")

    def save(self, index_path: str, chunks_path: str) -> None:
        """Persist index and chunks to disk."""
        if self.index is None:
            raise RuntimeError("No index to save")
        faiss.write_index(self.index, index_path)
        with open(chunks_path, "wb") as f:
            pickle.dump(self.chunks, f)
        print(f"[FaissVectorStore] Saved to {index_path} and {chunks_path}")

    def load(self, index_path: str, chunks_path: str) -> None:
        """Load index and chunks from disk."""
        self.index = faiss.read_index(index_path)
        with open(chunks_path, "rb") as f:
            self.chunks = pickle.load(f)
        print(f"[FaissVectorStore] Loaded {self.index.ntotal} vectors")
