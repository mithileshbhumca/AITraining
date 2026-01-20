"""RAG pipeline orchestration module."""

from typing import List

from .loaders import DocumentLoader
from .chunkers import TextChunker
from .embeddings import EmbeddingModel
from .vector_store import FaissVectorStore

class RAGPipeline:
    """Orchestrates the entire RAG pipeline by coordinating all components."""

    def __init__(
        self,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        """Initialize RAG pipeline with components.
        
        Args:
            embedding_model_name: Name of the embedding model.
            chunk_size: Size of text chunks.
            chunk_overlap: Overlap between chunks.
        """
        self.doc_loader = DocumentLoader()
        self.chunker = TextChunker(chunk_size, chunk_overlap)
        self.embedder = EmbeddingModel(embedding_model_name)
        self.vector_store = FaissVectorStore()

    def build_from_pdf_url(self, pdf_url: str) -> None:
        """Build RAG pipeline from a PDF URL."""
        print("\n" + "=" * 70)
        print("RAG Pipeline: Building from PDF URL")
        print("=" * 70)

        # Step 1: Load documents
        docs = self.doc_loader.load_from_pdf_url(pdf_url)

        # Step 2: Split into chunks
        chunks = self.chunker.split_documents(docs)

        # Step 3: Generate embeddings
        texts = [chunk.page_content for chunk in chunks]
        embeddings = self.embedder.encode(texts)

        # Step 4: Build vector store
        self.vector_store.build(embeddings, chunks)

        print("=" * 70)
        print("RAG Pipeline: Build complete")
        print("=" * 70)

    def build_from_local_pdf(self, file_path: str) -> None:
        """Build RAG pipeline from a local PDF file."""
        print("\n" + "=" * 70)
        print("RAG Pipeline: Building from local PDF")
        print("=" * 70)

        # Step 1: Load documents
        docs = self.doc_loader.load_from_local_pdf(file_path)

        # Step 2: Split into chunks
        chunks = self.chunker.split_documents(docs)

        # Step 3: Generate embeddings
        texts = [chunk.page_content for chunk in chunks]
        embeddings = self.embedder.encode(texts)

        # Step 4: Build vector store
        self.vector_store.build(embeddings, chunks)

        print("=" * 70)
        print("RAG Pipeline: Build complete")
        print("=" * 70)

    def build_from_multiple_pdf_urls(self, pdf_urls: List[str]) -> None:
        """Build RAG pipeline from multiple PDF URLs.
        
        Args:
            pdf_urls: List of PDF URLs to load and index.
        """
        print("\n" + "=" * 70)
        print(f"RAG Pipeline: Building from {len(pdf_urls)} PDF URLs")
        print("=" * 70)

        all_chunks = []
        all_embeddings = []

        # Process each PDF
        for i, url in enumerate(pdf_urls, 1):
            print(f"\n[{i}/{len(pdf_urls)}] Processing: {url}")
            
            # Step 1: Load documents
            docs = self.doc_loader.load_from_pdf_url(url)
            
            # Step 2: Split into chunks
            chunks = self.chunker.split_documents(docs)
            all_chunks.extend(chunks)
            
            # Step 3: Generate embeddings
            texts = [chunk.page_content for chunk in chunks]
            embeddings = self.embedder.encode(texts, show_progress=True)
            all_embeddings.append(embeddings)

        # Combine all embeddings
        import numpy as np
        combined_embeddings = np.vstack(all_embeddings) if all_embeddings else np.array([])

        # Step 4: Build vector store with all chunks
        if combined_embeddings.size > 0:
            self.vector_store.build(combined_embeddings, all_chunks)
            print("\n" + "=" * 70)
            print(f"RAG Pipeline: Build complete ({len(all_chunks)} total chunks)")
            print("=" * 70)
        else:
            raise ValueError("No embeddings generated from PDFs")

    def build_from_multiple_local_pdfs(self, file_paths: List[str]) -> None:
        """Build RAG pipeline from multiple local PDF files.
        
        Args:
            file_paths: List of local PDF file paths to load and index.
        """
        print("\n" + "=" * 70)
        print(f"RAG Pipeline: Building from {len(file_paths)} local PDF files")
        print("=" * 70)

        all_chunks = []
        all_embeddings = []

        # Process each PDF
        for i, file_path in enumerate(file_paths, 1):
            print(f"\n[{i}/{len(file_paths)}] Processing: {file_path}")
            
            # Step 1: Load documents
            docs = self.doc_loader.load_from_local_pdf(file_path)
            
            # Step 2: Split into chunks
            chunks = self.chunker.split_documents(docs)
            all_chunks.extend(chunks)
            
            # Step 3: Generate embeddings
            texts = [chunk.page_content for chunk in chunks]
            embeddings = self.embedder.encode(texts, show_progress=True)
            all_embeddings.append(embeddings)

        # Combine all embeddings
        import numpy as np
        combined_embeddings = np.vstack(all_embeddings) if all_embeddings else np.array([])

        # Step 4: Build vector store with all chunks
        if combined_embeddings.size > 0:
            self.vector_store.build(combined_embeddings, all_chunks)
            print("\n" + "=" * 70)
            print(f"RAG Pipeline: Build complete ({len(all_chunks)} total chunks)")
            print("=" * 70)
        else:
            raise ValueError("No embeddings generated from PDFs")

    def search(self, query: str, top_k: int = 3) -> List[dict]:
        """Search for relevant chunks using a query.
        
        Args:
            query: The search query string.
            top_k: Number of top results to return.
            
        Returns:
            List of relevant chunks with distances.
        """
        # Encode query
        query_embedding = self.embedder.encode([query], show_progress=False)

        # Search
        results = self.vector_store.search(query_embedding, top_k)

        return results

    def append_pdf_urls(self, pdf_urls: List[str]) -> None:
        """Append additional PDF URLs to the existing index (merge with current chunks).
        
        Args:
            pdf_urls: List of PDF URLs to add to the index.
        """
        if self.vector_store.index is None:
            print("[WARNING] No existing index found. Building new index from PDFs.")
            self.build_from_multiple_pdf_urls(pdf_urls)
            return

        print("\n" + "=" * 70)
        print(f"RAG Pipeline: Appending {len(pdf_urls)} PDF URLs to existing index")
        print("=" * 70)

        import numpy as np
        new_embeddings = []
        new_chunks = []

        # Process each new PDF
        for i, url in enumerate(pdf_urls, 1):
            print(f"\n[{i}/{len(pdf_urls)}] Processing: {url}")
            
            docs = self.doc_loader.load_from_pdf_url(url)
            chunks = self.chunker.split_documents(docs)
            new_chunks.extend(chunks)
            
            texts = [chunk.page_content for chunk in chunks]
            embeddings = self.embedder.encode(texts, show_progress=True)
            new_embeddings.append(embeddings)

        # Combine new embeddings and add to existing index
        combined_new = np.vstack(new_embeddings) if new_embeddings else np.array([])
        
        if combined_new.size > 0:
            # Add to existing vector store
            self.vector_store.index.add(combined_new)
            self.vector_store.chunks.extend(new_chunks)
            
            print("\n" + "=" * 70)
            print(f"RAG Pipeline: Appended {len(new_chunks)} new chunks")
            print(f"Total chunks in index: {len(self.vector_store.chunks)}")
            print("=" * 70)

    def append_local_pdfs(self, file_paths: List[str]) -> None:
        """Append additional local PDFs to the existing index.
        
        Args:
            file_paths: List of local PDF file paths to add to the index.
        """
        if self.vector_store.index is None:
            print("[WARNING] No existing index found. Building new index from PDFs.")
            self.build_from_multiple_local_pdfs(file_paths)
            return

        print("\n" + "=" * 70)
        print(f"RAG Pipeline: Appending {len(file_paths)} local PDFs to existing index")
        print("=" * 70)

        import numpy as np
        new_embeddings = []
        new_chunks = []

        # Process each new PDF
        for i, file_path in enumerate(file_paths, 1):
            print(f"\n[{i}/{len(file_paths)}] Processing: {file_path}")
            
            docs = self.doc_loader.load_from_local_pdf(file_path)
            chunks = self.chunker.split_documents(docs)
            new_chunks.extend(chunks)
            
            texts = [chunk.page_content for chunk in chunks]
            embeddings = self.embedder.encode(texts, show_progress=True)
            new_embeddings.append(embeddings)

        # Combine new embeddings and add to existing index
        combined_new = np.vstack(new_embeddings) if new_embeddings else np.array([])
        
        if combined_new.size > 0:
            # Add to existing vector store
            self.vector_store.index.add(combined_new)
            self.vector_store.chunks.extend(new_chunks)
            
            print("\n" + "=" * 70)
            print(f"RAG Pipeline: Appended {len(new_chunks)} new chunks")
            print(f"Total chunks in index: {len(self.vector_store.chunks)}")
            print("=" * 70)

    def save(self, index_path: str, chunks_path: str) -> None:
        """Save the pipeline state to disk."""
        self.vector_store.save(index_path, chunks_path)

    def load(self, index_path: str, chunks_path: str) -> None:
        """Load the pipeline state from disk."""
        self.vector_store.load(index_path, chunks_path)

    def clear(self) -> None:
        """Clear the pipeline state."""
        self.vector_store.clear()
