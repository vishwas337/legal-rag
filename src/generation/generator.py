import requests
from typing import List
from src.retrieval.retriever import RetrievedChunk

SYSTEM_PROMPT = """You are a legal document analyst.
CRITICAL RULES:
1. Answer ONLY using the provided context chunks.
2. If the answer is not explicitly in the context, respond EXACTLY: "Not found in the provided documents."
3. Do NOT infer, guess, or use knowledge outside the documents.
4. Always cite sources as [SOURCE: filename, page X].
5. If you cannot answer from the provided text, say so immediately.
Never break these rules under any circumstances."""

def generate_answer(query: str, chunks: List[RetrievedChunk]) -> dict:
    # Confidence gate 1: retrieval quality
    if not chunks or chunks[0].score < 0.01:
        return {
            "answer": "Not found in the provided documents.",
            "sources": [],
            "confidence": "low"
        }

    context = ""
    for i, chunk in enumerate(chunks[:5]):
        context += f"\n[{i+1}] SOURCE: {chunk.source}, page {chunk.page}\n"
        context += chunk.window_text + "\n"
        context += "-" * 60 + "\n"

    prompt = f"{SYSTEM_PROMPT}\n\nContext:\n{context}\n\nQuestion: {query}\n\nRespond ONLY if the answer is explicitly in the context. Otherwise say: 'Not found in the provided documents.'"

    response = requests.post("http://localhost:11434/api/generate", json={
        "model": "llama3.2",
        "prompt": prompt,
        "stream": False,
        "temperature": 0.1  # Lower temp = less hallucination
    })

    answer = response.json()["response"].strip()
    sources = [{"source": c.source, "page": c.page} for c in chunks[:5]]

    # Confidence gate 2: if answer is "not found", mark as low confidence
    if "not found" in answer.lower() or "not in" in answer.lower():
        return {
            "answer": answer,
            "sources": [],
            "confidence": "low"
        }

    return {
        "answer": answer,
        "sources": sources,
        "confidence": "high" if chunks[0].score > 0.02 else "medium"
    }
