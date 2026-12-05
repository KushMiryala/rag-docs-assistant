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


def chunk_markdown(source: str, text: str, size: int = 120, overlap: int = 30) -> list[Chunk]:
    """Split on headings first so a chunk never straddles sections; prefix each chunk with its heading."""
    sections, title, buf = [], "", []
    for line in text.splitlines():
        if line.startswith("#"):
            if buf:
                sections.append((title, " ".join(buf)))
            title, buf = line.lstrip("# ").strip(), []
        elif line.strip():
            buf.append(line.strip())
    if buf:
        sections.append((title, " ".join(buf)))
    out = []
    for title, body in sections:
        for c in chunk_text(source, body, size, overlap):
            out.append(Chunk(source, len(out), (title + ": " if title else "") + c.text))
    return out


def load_folder(folder: str, size: int = 120, overlap: int = 30) -> list[Chunk]:
    out = []
    for p in sorted(Path(folder).rglob("*")):
        if p.suffix.lower() in {".md", ".txt"} and p.is_file():
            text = p.read_text(errors="ignore")
            fn = chunk_markdown if p.suffix.lower() == ".md" else chunk_text
            out += fn(str(p.relative_to(folder)), text, size, overlap)
    return out
