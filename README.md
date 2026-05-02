# Legal Document RAG System

Ask questions about legal documents and get accurate, cited answers.

## Features

- **Hybrid Search**: Dense embeddings (BGE) + BM25 keyword matching
- **Anti-Hallucination**: Rejects questions not in documents
- **Source Citations**: Every answer includes document + page number
- **100% Local**: No API costs, runs on Ollama

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Install Ollama
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2

# 3. Add PDFs to data/raw/

# 4. Index documents
python3 ingest.py

# 5. Ask questions
python3 query.py
```

## Example
Q:  How do you amend the constitution?
A: Congress proposes with 2/3 vote, states ratify with 3/4 approval.
[SOURCE: constitution.pdf, page 6]
## Tech Stack

- Embeddings: `BAAI/bge-base-en-v1.5`
- Vector DB: Qdrant (local)
- LLM: Llama 3.2 (Ollama)
- Retrieval: RRF (Reciprocal Rank Fusion)

## Structure

legal-rag/
├── data/raw/          # Drop PDFs here
├── src/
│   ├── ingestion/     # PDF parsing & chunking
│   ├── retrieval/     # Hybrid search
│   └── generation/    # LLM answers
├── ingest.py          # Index documents
└── query.py           # Interactive Q&A

## Production Fixes Applied

✅ Anti-hallucination prompts (rejects unanswerable questions)  
✅ Larger chunks (800 words) to preserve context  
✅ Temperature tuning (0.1) to reduce invented answers  

## Next Steps

- [ ] Add reranker for better precision
- [ ] Build eval suite (20 test questions)
- [ ] Add more documents (100+ PDFs)
- [ ] Citation validator
