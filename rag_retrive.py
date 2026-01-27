"""Main RAG application entry point."""

from rag_app import RAGPipeline


def main():
    """Example: Load PDF, build RAG pipeline, and search."""

    # Initialize pipeline
    pipeline = RAGPipeline(
        embedding_model_name="all-MiniLM-L6-v2",
        chunk_size=1000,
        chunk_overlap=200,
    )

    # Option 1:Build from single PDF URL
    # pdf_url = "https://arxiv.org/pdf/1706.03762.pdf"
    # pipeline.build_from_pdf_url(pdf_url)

    # Option 2: Build from multiple URLs
    pdf_urls = [
        "https://arxiv.org/pdf/1706.03762.pdf",   
        "https://arxiv.org/pdf/1810.04805.pdf", 
        "https://arxiv.org/pdf/2005.14165.pdf"
       ]
    pipeline.build_from_multiple_pdf_urls(pdf_urls)
 

    # Search
    print("\n" + "=" * 70)
    print("RAG Pipeline: Searching")
    print("=" * 70)
    # query = "explain transformer architecture"
    query = "what is encoder-decoder attention layer?"
    results = pipeline.search(query, top_k=3)

    print(f"\n🔍 Query: '{query}'")
    print(f"📊 Retrieved {len(results)} chunks:\n")
    
    for i, result in enumerate(results, 1):
        chunk = result["chunk"]
        distance = result["distance"]
        content = getattr(chunk, "page_content", str(chunk))
        print(f"  [{i}] Distance: {distance:.4f}")
        print(f"      {content[:500]}...\n")


if __name__ == "__main__":
    main()
