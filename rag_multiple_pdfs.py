"""Example: Working with multiple PDFs in RAG pipeline."""

from rag_app import RAGPipeline


def example_multiple_pdf_urls():
    """Example: Build RAG from multiple PDF URLs."""
    
    print("\n" + "=" * 70)
    print("EXAMPLE 1: Multiple PDF URLs")
    print("=" * 70)
    
    # Initialize pipeline
    pipeline = RAGPipeline(
        embedding_model_name="all-MiniLM-L6-v2",
        chunk_size=1000,
        chunk_overlap=200,
    )

    # Build from multiple PDF URLs
    pdf_urls = [
        "https://arxiv.org/pdf/1706.03762.pdf",  # Attention Is All You Need (Transformer)
        "https://arxiv.org/pdf/1810.04805.pdf",  # BERT paper
    ]
    
    pipeline.build_from_multiple_pdf_urls(pdf_urls)

    # Search
    query = "explain transformer architecture"
    results = pipeline.search(query, top_k=3)

    print(f"\n🔍 Query: '{query}'")
    print(f"📊 Retrieved {len(results)} chunks:\n")
    
    for i, result in enumerate(results, 1):
        chunk = result["chunk"]
        distance = result["distance"]
        content = getattr(chunk, "page_content", str(chunk))
        print(f"  [{i}] Distance: {distance:.4f}")
        print(f"      {content[:200]}...\n")


def example_append_pdfs():
    """Example: Start with one PDF, then append more."""
    
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Append PDFs to Existing Index")
    print("=" * 70)
    
    # Initialize pipeline
    pipeline = RAGPipeline()

    # Build from first PDF
    print("\n[STEP 1] Building from first PDF...")
    pipeline.build_from_pdf_url("https://arxiv.org/pdf/1706.03762.pdf")

    # Append more PDFs to the same index
    print("\n[STEP 2] Appending additional PDFs...")
    additional_pdfs = [
        "https://arxiv.org/pdf/1810.04805.pdf",  # BERT
    ]
    pipeline.append_pdf_urls(additional_pdfs)

    # Search across all PDFs
    query = "what is attention mechanism"
    results = pipeline.search(query, top_k=3)

    print(f"\n🔍 Query: '{query}'")
    print(f"📊 Retrieved {len(results)} chunks from combined index:\n")
    
    for i, result in enumerate(results, 1):
        chunk = result["chunk"]
        distance = result["distance"]
        content = getattr(chunk, "page_content", str(chunk))
        print(f"  [{i}] Distance: {distance:.4f}")
        print(f"      {content[:200]}...\n")


if __name__ == "__main__":
    # Run examples
    example_multiple_pdf_urls()
    # example_append_pdfs()  # Uncomment to run second example
