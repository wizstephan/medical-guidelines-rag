"""Split page text into overlapping chunks.

Chunks never cross a page boundary, so every chunk has exactly one page number
and every citation can point to one page.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .documents import Page

_SENT_END = re.compile(r"(?<=[.!?;:])\s+|\n+")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    page: int
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def _split_units(text: str) -> list[str]:
    """Break text into sentence-like units (sentences or lines)."""
    return [u.strip() for u in _SENT_END.split(text) if u and u.strip()]


def chunk_page(page: Page, chunk_size: int = 1200, overlap: int = 200) -> list[Chunk]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    units: list[str] = []
    for u in _split_units(page.text):
        # a single very long unit (a table row dump, for example) is cut by characters
        while len(u) > chunk_size:
            units.append(u[:chunk_size])
            u = u[chunk_size - overlap :]
        units.append(u)

    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for u in units:
        if current and length + len(u) + 1 > chunk_size:
            chunks.append(" ".join(current))
            # keep the last units (up to `overlap` characters) as the start of the next chunk
            tail: list[str] = []
            tail_len = 0
            for prev in reversed(current):
                if tail_len + len(prev) + 1 > overlap:
                    break
                tail.insert(0, prev)
                tail_len += len(prev) + 1
            current, length = tail, tail_len
        current.append(u)
        length += len(u) + 1
    if current:
        chunks.append(" ".join(current))

    return [
        Chunk(
            chunk_id=f"{page.doc_id}:p{page.page}:c{i}", doc_id=page.doc_id, page=page.page, text=t
        )
        for i, t in enumerate(chunks)
    ]


def chunk_pages(pages: list[Page], chunk_size: int = 1200, overlap: int = 200) -> list[Chunk]:
    out: list[Chunk] = []
    for p in pages:
        out.extend(chunk_page(p, chunk_size, overlap))
    return out
