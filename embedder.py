from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct
)
from tqdm import tqdm
import uuid

COLLECTION = "legal_docs"
MODEL_NAME  = "BAAI/bge-base-en-v1.5"   # strong, free, local

model = SentenceTransformer(MODEL_NAME)
client = QdrantClient(path="./qdrant_local")   # local disk, no server needed

def init_collection():
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION not in existing:
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=768, distance=Distance.COSINE)
        )
        print(f"Created collection: {COLLECTION}")

def embed_and_store(chunks):
    init_collection()
    texts = [c.text for c in chunks]
    
    print(f"Embedding {len(texts)} chunks...")
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=True)
    
    points = []
    for chunk, embedding in zip(chunks, embeddings):
        points.append(PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding.tolist(),
            payload={
                "chunk_id":    chunk.chunk_id,
                "source":      chunk.source,
                "page":        chunk.page,
                "text":        chunk.text,
                "window_text": chunk.window_text,
            }
        ))
    
    client.upsert(collection_name=COLLECTION, points=points)
    print(f"Stored {len(points)} chunks in Qdrant.")
