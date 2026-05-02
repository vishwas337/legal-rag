import os
from pathlib import Path
from src.ingestion.parser import parse_pdf, clean_text
from src.ingestion.chunker import chunk_document
from src.ingestion.embedder import embed_and_store

DATA_DIR = "./data/raw"

def run():
    all_chunks = []
    pdfs = list(Path(DATA_DIR).glob("*.pdf"))
    if not pdfs:
        print("No PDFs found in ./data/raw — drop your documents there first.")
        return
    for pdf_path in pdfs:
        print(f"Processing: {pdf_path.name}")
        doc = parse_pdf(str(pdf_path))
        doc["full_text"] = clean_text(doc["full_text"])
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
        print(f"  → {len(chunks)} chunks")
    embed_and_store(all_chunks)
    print(f"\nIngestion complete. Total chunks: {len(all_chunks)}")

if __name__ == "__main__":
    run()
