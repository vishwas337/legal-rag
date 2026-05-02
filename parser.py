from pathlib import Path
from pypdf import PdfReader
import re

def parse_pdf(path: str) -> dict:
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append({"page": i + 1, "text": text.strip()})
    
    full_text = "\n".join(p["text"] for p in pages)
    return {
        "source": Path(path).name,
        "total_pages": len(pages),
        "pages": pages,
        "full_text": full_text
    }

def clean_text(text: str) -> str:
    text = re.sub(r'\s+', ' ', text)  # collapse whitespace
    text = re.sub(r'\.{3,}', '...', text)  # clean ellipsis
    text = re.sub(r'\x00', '', text)  # remove null bytes
    return text.strip()
