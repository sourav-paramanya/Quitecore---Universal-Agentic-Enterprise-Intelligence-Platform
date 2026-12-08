"""Turn documents into page-anchored chunks."""

from pathlib import Path

from pydantic import BaseModel
from pypdf import PdfReader


class Chunk(BaseModel):
    chunk_id: str
    filename: str
    page: int
    text: str


def extract_pages(pdf: Path) -> list[str]:
    reader = PdfReader(str(pdf))
    return [page.extract_text() or "" for page in reader.pages]


def chunk_pages(pages: list[str], filename: str, *, size: int, overlap: int) -> list[Chunk]:
    """Fixed-size character windows with overlap; a chunk never spans two pages."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    chunks: list[Chunk] = []
    for page_no, raw in enumerate(pages, start=1):
        text = " ".join(raw.split())
        start, n = 0, 0
        while start < len(text):
            end = min(start + size, len(text))
            n += 1
            chunks.append(Chunk(chunk_id=f"p{page_no:03d}_c{n:02d}", filename=filename, page=page_no, text=text[start:end]))
            if end == len(text):
                break
            start = end - overlap
    return chunks
