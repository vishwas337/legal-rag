from dataclasses import dataclass
from typing import List

@dataclass
class Chunk:
    chunk_id: str
    source: str
    page: int
    text: str
    window_text: str
    char_start: int
    char_end: int

def chunk_document(doc: dict, chunk_size: int = 400, overlap: int = 80) -> List[Chunk]:
    chunks = []
    words = doc["full_text"].split()
    
    for i in range(0, len(words), chunk_size - overlap):
        chunk_words = words[i : i + chunk_size]
        if len(chunk_words) < 50: continue
        
        # This creates the "Parent Window" for better AI context
        window_start = max(0, i - 100)
        window_end = min(len(words), i + chunk_size + 100)
        
        chunks.append(Chunk(
            chunk_id=f"{doc['source']}_{i}",
            source=doc["source"],
            page=1, # Simplified for now
            text=" ".join(chunk_words),
            window_text=" ".join(words[window_start:window_end]),
            char_start=i,
            char_end=i + chunk_size
        ))
    return chunks
