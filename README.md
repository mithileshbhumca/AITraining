# RAG (Retrieval-Augmented Generation) Pipeline

A Python application that builds a Retrieval-Augmented Generation (RAG) pipeline for searching and retrieving relevant content from PDF documents using embeddings and vector similarity search.

## Overview

This RAG pipeline orchestrates multiple components to:
1. Load PDF documents from URLs or local files
2. Split documents into manageable chunks
3. Generate embeddings for semantic search
4. Store and search embeddings using FAISS vector index
5. Retrieve relevant chunks based on user queries

## Project Structure

```
.
├── rag_retrive.py              # Main entry point for single/multiple PDF search
├── rag_multiple_pdfs.py        # Examples for multiple PDF handling
├── requirements.txt            # Python dependencies
├── .env (optional)             # Environment variables
└── rag_app/                    # Core RAG package
    ├── __init__.py             # Package exports
    ├── loaders.py              # PDF document loading
    ├── chunkers.py             # Text splitting/chunking
    ├── embeddings.py           # Embedding generation
    ├── vector_store.py         # FAISS vector index management
    └── pipeline.py             # RAG pipeline orchestration
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Step 1: Clone or Setup the Project

```bash
cd path/to/your/project
```

### Step 2: Create a Virtual Environment (Recommended)

```bash
# On macOS/Linux
python3 -m venv venv
source venv/bin/activate

# On Windows
python -m venv venv
venv\Scripts\activate
or
.\.venv\Scripts\Activate.ps1

```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

## Dependencies

Create a `requirements.txt` file with the following packages:

```txt
langchain==0.1.0
langchain-community==0.0.10
langchain-text-splitters==0.0.1
sentence-transformers==2.2.2
faiss-cpu==1.7.4
PyPDF2==3.0.1
numpy==1.24.3
```

**Note:** If you have a GPU and want to use FAISS with GPU support, replace `faiss-cpu` with `faiss-gpu`.

### Install with pip

```bash
pip install langchain langchain-community langchain-text-splitters sentence-transformers faiss-cpu PyPDF2 numpy
```

## Configuration

### Optional: Environment Variables

Create a `.env` file (optional) for any configuration:

```env
# Embedding model configuration
EMBEDDING_MODEL=all-MiniLM-L6-v2

# Vector store settings
CHUNK_SIZE=1000
CHUNK_OVERLAP=200

# Index paths for persistence
INDEX_PATH=./data/faiss_index.bin
CHUNKS_PATH=./data/chunks.pkl
```

Load environment variables in your code (requires `python-dotenv`):

```bash
pip install python-dotenv
```

## Usage

### Quick Start: Single PDF Search

Run the main entry point:

```bash
python rag_retrive.py or  python .\rag_retrive.py
```

This will:
1. Load 3 PDF documents from arXiv
2. Build a RAG pipeline with embeddings
3. Search for "what is encoder-decoder attention layer?"
4. Display top 3 relevant chunks

### Multiple PDFs Example

Run the examples script:

```bash
python rag_multiple_pdfs.py
```

This demonstrates:
- **Example 1:** Building RAG from multiple PDF URLs
- **Example 2:** Starting with one PDF, then appending more PDFs

### Custom Usage

```python
from rag_app import RAGPipeline

# Initialize pipeline
pipeline = RAGPipeline(
    embedding_model_name="all-MiniLM-L6-v2",
    chunk_size=1000,
    chunk_overlap=200,
)

# Build from PDF URL
pipeline.build_from_pdf_url("https://arxiv.org/pdf/1706.03762.pdf")

# Or build from multiple URLs
pdf_urls = [
    "https://arxiv.org/pdf/1706.03762.pdf",
    "https://arxiv.org/pdf/1810.04805.pdf",
]
pipeline.build_from_multiple_pdf_urls(pdf_urls)

# Search
results = pipeline.search("your query here", top_k=3)

for result in results:
    print(f"Distance: {result['distance']:.4f}")
    print(f"Content: {result['chunk'].page_content}")
```

### Working with Local PDFs

```python
from rag_app import RAGPipeline

pipeline = RAGPipeline()

# Load from local file
pipeline.build_from_local_pdf("path/to/document.pdf")

# Or from multiple local files
file_paths = ["doc1.pdf", "doc2.pdf", "doc3.pdf"]
pipeline.build_from_multiple_local_pdfs(file_paths)

# Search
results = pipeline.search("your query", top_k=5)
```

### Persisting and Loading Indexes

```python
# Save index to disk
pipeline.save("index.faiss", "chunks.pkl")

# Load from disk
pipeline.load("index.faiss", "chunks.pkl")

# Clear index
pipeline.clear()
```

### Appending Additional Documents

```python
# Start with initial PDFs
pipeline.build_from_pdf_url("https://arxiv.org/pdf/1706.03762.pdf")

# Append more PDFs to existing index
additional_urls = ["https://arxiv.org/pdf/1810.04805.pdf"]
pipeline.append_pdf_urls(additional_urls)

# Append local PDFs
pipeline.append_local_pdfs(["new_doc.pdf"])
```

## Component Details

### [`DocumentLoader`](rag_app/loaders.py)
Loads PDF documents from URLs or local files using LangChain's `PyPDFLoader`.

### [`TextChunker`](rag_app/chunkers.py)
Splits documents into overlapping chunks using `RecursiveCharacterTextSplitter` for better context preservation.

### [`EmbeddingModel`](rag_app/embeddings.py)
Generates semantic embeddings using SentenceTransformer's `all-MiniLM-L6-v2` model (configurable).

### [`FaissVectorStore`](rag_app/vector_store.py)
Manages FAISS IndexFlatL2 for efficient similarity search with L2 distance metric.

### [`RAGPipeline`](rag_app/pipeline.py)
Orchestrates all components for end-to-end RAG workflow.

## Output Example

```
======================================================================
RAG Pipeline: Searching
======================================================================

🔍 Query: 'what is encoder-decoder attention layer?'
📊 Retrieved 3 chunks:

  [1] Distance: 0.2541
      The encoder-decoder attention mechanism allows the decoder to focus on 
      relevant parts of the input sequence. Each decoder layer has a separate 
      multi-head attention sublayer that attends over the encoder's output...

  [2] Distance: 0.3156
      In the attention mechanism, we compute three transformations of the input: 
      query (Q), key (K), and value (V). The attention output is computed as...

  [3] Distance: 0.4023
      Multi-head attention allows the model to attend to information from 
      different representation subspaces at different positions...
```

## Performance Notes

- **First Run:** Model download and embedding generation may take several minutes
- **Memory:** FAISS with GPU (`faiss-gpu`) is faster but requires CUDA installation
- **Chunk Size:** Larger chunks = fewer vectors but less granular retrieval; adjust based on your use case
- **Top K:** Retrieving more results (higher `top_k`) increases search time

## Troubleshooting

### Issue: "No module named 'sentence_transformers'"
**Solution:** Install sentence-transformers
```bash
pip install sentence-transformers
```

### Issue: "Failed to download model"
**Solution:** Check internet connection. Models are cached in `~/.cache/huggingface/`

### Issue: FAISS import error
**Solution:** Reinstall FAISS
```bash
pip uninstall faiss-cpu
pip install faiss-cpu
```

### Issue: Out of memory with large PDFs
**Solution:** Reduce `chunk_size` or process PDFs individually

## Required Libraries Summary

| Library | Purpose | Installation |
|---------|---------|--------------|
| `langchain` | Document loading and processing | `pip install langchain` |
| `langchain-community` | PDF loader integration | `pip install langchain-community` |
| `langchain-text-splitters` | Text chunking utilities | `pip install langchain-text-splitters` |
| `sentence-transformers` | Embedding generation | `pip install sentence-transformers` |
| `faiss-cpu` | Vector similarity search | `pip install faiss-cpu` |
| `PyPDF2` | PDF parsing | Included via langchain-community |
| `numpy` | Numerical operations | `pip install numpy` |

## License

MIT License

## Notes

- This implementation uses L2 distance for similarity. Consider `IndexFlatIP` for cosine similarity if needed.
- Default embedding model is lightweight (`all-MiniLM-L6-v2`). For better quality, try `all-mpnet-base-v2` (larger model).
- FAISS `IndexFlatL2` performs exact search. For large-scale indexing (1M+ vectors), consider `IVFFlat` or `HNSW`.
