from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
from dataclasses import dataclass
from typing import List
import numpy as np

COLLECTION = "legal_docs"

@dataclass
class RetrievedChunk:
    chunk_id: str
    source: str
    page: int
    text: str
    window_text: str
    score: float

class HybridRetriever:
    def __init__(self):
        self.model  = SentenceTransformer("BAAI/bge-base-en-v1.5")
        self.client = QdrantClient(path="./qdrant_local")
        self._bm25  = None
        self._bm25_chunks = []

    def build_bm25_index(self, chunks: List[dict]):
        self._bm25_chunks = chunks
        tokenized = [c["text"].lower().split() for c in chunks]
        self._bm25 = BM25Okapi(tokenized)
        print(f"BM25 index built over {len(chunks)} chunks.")

    def retrieve(self, query: str, top_k: int = 10) -> List[RetrievedChunk]:
        query_embedding = self.model.encode(query).tolist()
        
        dense_results = self.client.query_points(
            collection_name=COLLECTION,
            query=query_embedding,
            limit=top_k * 2
        ).points

        dense_ids = {r.payload["chunk_id"]: r.score for r in dense_results}

        bm25_scores = []
        if self._bm25:
            tokens = query.lower().split()
            bm25_scores = self._bm25.get_scores(tokens)

        merged = _rrf_merge(dense_ids, bm25_scores, self._bm25_chunks)
        top_chunks = merged[:top_k]

        return [
            RetrievedChunk(
                chunk_id=c["chunk_id"],
                source=c["source"],
                page=c["page"],
                text=c["text"],
                window_text=c["window_text"],
                score=score
            )
            for c, score in top_chunks
        ]


def _rrf_merge(dense_ids, bm25_scores, bm25_chunks, k=60):
    scores = {}

    for rank, (chunk_id, _) in enumerate(
        sorted(dense_ids.items(), key=lambda x: -x[1])
    ):
        scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank + 1)

    if len(bm25_scores) > 0:
        ranked_bm25 = np.argsort(bm25_scores)[::-1]
        for rank, idx in enumerate(ranked_bm25[:60]):
            cid = bm25_chunks[idx]["chunk_id"]
            scores[cid] = scores.get(cid, 0) + 1 / (k + rank + 1)

    id_to_chunk = {c["chunk_id"]: c for c in bm25_chunks}
    result = [
        (id_to_chunk[cid], score)
        for cid, score in sorted(scores.items(), key=lambda x: -x[1])
        if cid in id_to_chunk
    ]
    return result
