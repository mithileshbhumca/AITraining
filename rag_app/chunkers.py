"""Text chunking/splitting module for RAG pipeline."""

from typing import List, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter


class TextChunker:
    """Handles splitting documents into chunks."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """Initialize chunker with configuration.
        
        Args:
            chunk_size: Number of characters per chunk.
            chunk_overlap: Overlap between chunks for context preservation.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
        )

    def split_documents(self, docs: List[Any]) -> List[Any]:
        """Split documents into chunks.
        
        Args:
            docs: List of documents with `.page_content` attribute.
            
        Returns:
            List of document chunks.
        """
        print(f"[TextChunker] Splitting {len(docs)} documents into chunks...")
        chunks = self.splitter.split_documents(docs)
        print(f"[TextChunker] Created {len(chunks)} chunks (size={self.chunk_size}, overlap={self.chunk_overlap})")
        return chunks
