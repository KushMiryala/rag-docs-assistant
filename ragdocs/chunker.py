"""Split documents into overlapping word chunks that remember where they came from."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    source: str
    index: int
    text: str


def chunk_text(source: str, text: str, size: int = 120, overlap: int = 30) -> list[Chunk]:
    if size <= overlap:
        raise ValueError("size must be larger than overlap")
    words = text.split()
    chunks, start, i = [], 0, 0
    while start < len(words):
        chunks.append(Chunk(source, i, " ".join(words[start:start + size])))
        i += 1
        if start + size >= len(words):
            break
        start += size - overlap
    return chunks


def load_folder(folder: str, size: int = 120, overlap: int = 30) -> list[Chunk]:
    out = []
    for p in sorted(Path(folder).rglob("*")):
        if p.suffix.lower() in {".md", ".txt"} and p.is_file():
            out += chunk_text(str(p.relative_to(folder)), p.read_text(errors="ignore"), size, overlap)
    return out
