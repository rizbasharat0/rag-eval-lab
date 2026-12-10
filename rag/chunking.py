"""Split documents into overlapping chunks that respect paragraph and sentence boundaries."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Chunk:
    id: str
    source: str
    text: str
    heading: str = ""
    meta: dict = field(default_factory=dict)


_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def _split_units(text: str) -> list[str]:
    """Paragraphs first; paragraphs that are too long are broken into sentences."""
    units: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if para:
            units.append(para)
    return units


def chunk_text(text: str, source: str, chunk_size: int = 600, overlap: int = 100) -> list[Chunk]:
    """Greedy packing of paragraphs/sentences into chunks of ~chunk_size characters.

    The last `overlap` characters of the previous chunk (whole sentences) are carried over
    so an answer that straddles a boundary is still retrievable.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    heading = ""
    pieces: list[tuple[str, str]] = []  # (heading, sentence-or-paragraph)
    for unit in _split_units(text):
        if unit.startswith("#"):
            heading = unit.lstrip("#").strip()
            continue
        if len(unit) <= chunk_size:
            pieces.append((heading, unit))
        else:
            pieces.extend((heading, s) for s in _SENTENCE_RE.split(unit) if s)

    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_heading = ""

    def flush() -> None:
        if buf:
            idx = len(chunks)
            chunks.append(Chunk(id=f"{source}#{idx}", source=source, text=" ".join(buf), heading=buf_heading))

    for head, piece in pieces:
        current = len(" ".join(buf))
        if buf and (current + len(piece) + 1 > chunk_size or head != buf_heading):
            flush()
            # carry over trailing sentences for overlap (only within the same section)
            carry: list[str] = []
            if head == buf_heading:
                for sent in reversed(_SENTENCE_RE.split(" ".join(buf))):
                    if len(" ".join(carry)) + len(sent) > overlap:
                        break
                    carry.insert(0, sent)
            buf = carry
        buf_heading = head
        buf.append(piece)
    flush()
    return chunks


def load_corpus(directory: str | Path, chunk_size: int = 600, overlap: int = 100) -> list[Chunk]:
    directory = Path(directory)
    chunks: list[Chunk] = []
    for path in sorted(directory.glob("**/*")):
        if path.suffix.lower() in {".md", ".txt"} and path.is_file():
            chunks.extend(chunk_text(path.read_text(encoding="utf-8"), path.name, chunk_size, overlap))
    return chunks
