"""Read the document list, download the PDFs and turn each PDF page into text."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import httpx
import yaml


@dataclass(frozen=True)
class DocumentSpec:
    id: str
    title: str
    language: str
    url: str
    landing_page: str = ""
    license: str = ""
    isbn: str = ""


@dataclass(frozen=True)
class Page:
    doc_id: str
    page: int  # 1-based page number as printed by the PDF viewer
    text: str


def load_specs(path: Path) -> list[DocumentSpec]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [DocumentSpec(**d) for d in data["documents"]]


def download(spec: DocumentSpec, out_dir: Path, timeout: float = 120.0) -> Path:
    """Download one PDF (skips it if already there) and check it really is a PDF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{spec.id}.pdf"
    if target.exists() and target.stat().st_size > 0:
        return target
    headers = {"User-Agent": "medrag-research-downloader/0.1"}
    with httpx.Client(follow_redirects=True, timeout=timeout, headers=headers) as client:
        resp = client.get(spec.url)
        resp.raise_for_status()
        content = resp.content
    if not content.startswith(b"%PDF"):
        raise ValueError(f"{spec.id}: the URL did not return a PDF ({spec.url})")
    target.write_bytes(content)
    return target


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


_WS = re.compile(r"[ \t\u00a0]+")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")


def clean_text(text: str) -> str:
    """Light cleaning: normalise unicode, re-join words split by a hyphen at a line end."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00ad", "")  # soft hyphen
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _WS.sub(" ", text)
    lines = [ln.strip() for ln in text.splitlines()]
    text = "\n".join(ln for ln in lines if ln)
    return text.strip()


def read_pdf_pages(path: Path, doc_id: str) -> list[Page]:
    import pymupdf  # imported here so the rest of the package works without it

    pages: list[Page] = []
    with pymupdf.open(path) as pdf:
        for i, page in enumerate(pdf, start=1):
            text = clean_text(page.get_text("text"))
            if text:
                pages.append(Page(doc_id=doc_id, page=i, text=text))
    return pages
