import pdfplumber
import PyPDF2
from pathlib import Path
from typing import List, Dict


def extract_text_from_pdf(file_path: str) -> List[Dict]:
    """
    Extract text from a PDF and return a list of chunks with metadata.
    Each chunk is a dict: { "text": str, "page": int, "source": str }
    """
    chunks = []
    source = Path(file_path).name

    # Try pdfplumber first (better for complex layouts)
    try:
        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                text = page.extract_text()
                if text and text.strip():
                    page_chunks = _split_text(text.strip(), source, page_num)
                    chunks.extend(page_chunks)
        if chunks:
            return chunks
    except Exception:
        pass

    # Fallback to PyPDF2
    try:
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text()
                if text and text.strip():
                    page_chunks = _split_text(text.strip(), source, page_num)
                    chunks.extend(page_chunks)
    except Exception as e:
        raise ValueError(f"Could not extract text from PDF: {e}")

    return chunks


def _split_text(text: str, source: str, page: int, chunk_size: int = 300, overlap: int = 50) -> List[Dict]:
    """Split text into overlapping chunks."""
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words)
        if chunk_text.strip():
            chunks.append({
                "text": chunk_text,
                "page": page,
                "source": source,
            })
        start += chunk_size - overlap

    return chunks
