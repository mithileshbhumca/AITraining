"""Document loading module for RAG pipeline."""

from typing import List, Any
from langchain_community.document_loaders import PyPDFLoader


class DocumentLoader:
    """Handles loading documents from various sources."""

    def load_from_pdf_url(self, url: str) -> List[Any]:
        """Load documents from a PDF URL.
        
        Args:
            url: URL to the PDF file.
            
        Returns:
            List of document objects with `.page_content` attribute.
        """
        print(f"[DocumentLoader] Loading PDF from {url}...")
        loader = PyPDFLoader(url)
        docs = loader.load()
        print(f"[DocumentLoader] Loaded {len(docs)} pages")
        return docs

    def load_from_local_pdf(self, file_path: str) -> List[Any]:
        """Load documents from a local PDF file."""
        print(f"[DocumentLoader] Loading PDF from {file_path}...")
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        print(f"[DocumentLoader] Loaded {len(docs)} pages")
        return docs
