"""Module 4a: Secure Document Validation, Text Extraction, and Chunking."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from docx import Document as DocxDocument
from pypdf import PdfReader

from src.config import get_settings


class DocumentValidationError(ValueError):
    """Raised when an uploaded document fails security or format validation."""


@dataclass
class DocumentChunk:
    """Represents a single text chunk extracted from a knowledge document."""

    chunk_id: str
    source: str
    chunk_index: int
    text: str
    char_count: int


@dataclass
class LoadedDocument:
    """Represents a validated and extracted knowledge base document."""

    filename: str
    file_type: str
    file_size_bytes: int
    content_hash: str
    raw_text: str
    chunks: List[DocumentChunk]


def sanitize_filename(filename: str) -> str:
    """Prevent path traversal and normalize uploaded filenames."""
    base = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._\-]", "_", base).strip("._")
    if not cleaned:
        raise DocumentValidationError("Invalid filename provided.")
    return cleaned


def validate_file_bytes(filename: str, data: bytes) -> tuple[str, str]:
    """Validate file extension, size, and basic magic bytes."""
    settings = get_settings()
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()

    if ext not in settings.allowed_extensions:
        allowed = ", ".join(settings.allowed_extensions)
        raise DocumentValidationError(
            f"Unsupported file type '{ext}'. Allowed types: {allowed}."
        )

    if not data or len(data) == 0:
        raise DocumentValidationError("Uploaded file is empty.")

    if len(data) > settings.max_upload_bytes:
        raise DocumentValidationError(
            f"File exceeds maximum allowed size of {settings.max_upload_size_mb} MB."
        )

    if ext == ".pdf" and not data.lstrip().startswith(b"%PDF"):
        raise DocumentValidationError("Invalid PDF file signature.")
    if ext == ".docx" and not data.startswith(b"PK"):
        raise DocumentValidationError("Invalid DOCX archive signature.")
    if ext == ".txt" and b"\x00" in data[:4096]:
        raise DocumentValidationError("TXT file appears to contain binary content.")

    return safe_name, ext


def extract_text_from_bytes(ext: str, data: bytes) -> str:
    """Extract plain text from validated PDF, DOCX, or TXT bytes."""
    if ext == ".txt":
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            return data.decode("latin-1", errors="replace")

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        pages: List[str] = []
        for idx, page in enumerate(reader.pages):
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages.append(f"[Page {idx + 1}]\n{page_text.strip()}")
        return "\n\n".join(pages)

    if ext == ".docx":
        doc = DocxDocument(io.BytesIO(data))
        parts: List[str] = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)
        return "\n\n".join(parts)

    raise DocumentValidationError(f"Unsupported extension: {ext}")


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 550,
    chunk_overlap: int = 100,
) -> List[DocumentChunk]:
    """Split document text into overlapping paragraph-aware chunks."""
    normalized = re.sub(r"\r\n?", "\n", text).strip()
    if not normalized:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", normalized) if p.strip()]
    chunks_text: List[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            # Flush current buffer first
            if current:
                chunks_text.append(current.strip())
                current = ""
            # Split long paragraph by sentences or sliding window
            start = 0
            step = max(1, chunk_size - chunk_overlap)
            while start < len(para):
                piece = para[start : start + chunk_size].strip()
                if piece:
                    chunks_text.append(piece)
                start += step
            continue

        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks_text.append(current.strip())
                overlap_tail = current[-chunk_overlap:].strip() if chunk_overlap > 0 else ""
                current = f"{overlap_tail}\n{para}".strip() if overlap_tail else para
            else:
                current = para

    if current.strip():
        chunks_text.append(current.strip())

    result: List[DocumentChunk] = []
    for idx, chunk_str in enumerate(chunks_text):
        chunk_id = hashlib.sha256(f"{source}:{idx}:{chunk_str[:64]}".encode("utf-8")).hexdigest()[:16]
        result.append(
            DocumentChunk(
                chunk_id=chunk_id,
                source=source,
                chunk_index=idx,
                text=chunk_str,
                char_count=len(chunk_str),
            )
        )
    return result


def load_document_from_bytes(
    filename: str,
    data: bytes,
    chunk_size: int = 550,
    chunk_overlap: int = 100,
) -> LoadedDocument:
    """Validate, extract text, and chunk an uploaded document."""
    safe_name, ext = validate_file_bytes(filename, data)
    raw_text = extract_text_from_bytes(ext, data)
    if not raw_text.strip():
        raise DocumentValidationError(
            f"No readable text could be extracted from '{safe_name}'."
        )
    content_hash = hashlib.sha256(data).hexdigest()
    chunks = chunk_text(
        raw_text, source=safe_name, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return LoadedDocument(
        filename=safe_name,
        file_type=ext.lstrip("."),
        file_size_bytes=len(data),
        content_hash=content_hash,
        raw_text=raw_text,
        chunks=chunks,
    )


def load_directory_documents(
    directory: Optional[Path] = None,
    chunk_size: int = 550,
    chunk_overlap: int = 100,
) -> List[LoadedDocument]:
    """Load all valid documents from the knowledge base directory."""
    settings = get_settings()
    target_dir = directory or settings.knowledge_base_dir
    loaded: List[LoadedDocument] = []
    if not target_dir.exists():
        return loaded

    for path in sorted(target_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in settings.allowed_extensions:
            data = path.read_bytes()
            doc = load_document_from_bytes(
                path.name, data, chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
            loaded.append(doc)
    return loaded
