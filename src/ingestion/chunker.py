from dataclasses import dataclass
from typing import List
import re

@dataclass
class Chunk:
    chunk_id: str
    source: str
    page: int
    text: str
    window_text: str
    char_start: int
    char_end: int

def chunk_document(doc: dict, chunk_size: int = 800, overlap: int = 150) -> List[Chunk]:
    """Sliding window with larger chunks to preserve article boundaries."""
    chunks = []
    full_text = doc["full_text"]
    words = full_text.split()
    
    step = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk_words = words[i : i + chunk_size]
        if len(chunk_words) < 100:
            continue
        
        chunk_text = " ".join(chunk_words)
        window_start = max(0, i - chunk_size // 2)
        window_end = min(len(words), i + chunk_size + chunk_size // 2)
        window_text = " ".join(words[window_start:window_end])
        
        chunk_id = f"{doc['source']}_chunk_{i}"
        
        chunks.append(Chunk(
            chunk_id=chunk_id,
            source=doc["source"],
            page=_estimate_page(i, len(words), doc["total_pages"]),
            text=chunk_text,
            window_text=window_text,
            char_start=i,
            char_end=i + chunk_size
        ))
    
    return chunks

def _estimate_page(word_idx, total_words, total_pages):
    if total_words == 0:
        return 1
    return max(1, int((word_idx / total_words) * total_pages) + 1)
