"""Multimodal document ingestion: PDF, DOCX, and scanned image OCR via Gemini."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

from docx import Document
from google.genai import types
from PIL import Image
from pypdf import PdfReader

from core.llm import generate_with_fallback

MIN_TEXT_CHARS_PER_PAGE = 40

IMAGE_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


def compute_file_hash(data: bytes) -> str:
    """Return the SHA-256 hex digest for deduplication."""
    return hashlib.sha256(data).hexdigest()


def _ocr_bytes_with_gemini(
    data: bytes,
    mime_type: str,
    client: Any,
    prompt: str,
) -> str:
    """Run Gemini multimodal OCR on image or PDF bytes."""
    response = generate_with_fallback(
        client=client,
        contents=[
            types.Part.from_bytes(data=data, mime_type=mime_type),
            prompt,
        ],
    )
    return (response.text or "").strip()


def _extract_pdf(data: bytes, filename: str, client: Any) -> list[dict[str, Any]]:
    """Extract text per page from a PDF, falling back to Gemini OCR for scanned PDFs."""
    reader = PdfReader(io.BytesIO(data))
    pages: list[dict[str, Any]] = []
    total_chars = 0

    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        total_chars += len(text)
        pages.append({"source_file": filename, "page_number": idx, "text": text})

    num_pages = max(len(reader.pages), 1)
    avg_chars = total_chars / num_pages

    # If the PDF has almost no selectable text, treat it as a scanned PDF and run Gemini OCR.
    if avg_chars < MIN_TEXT_CHARS_PER_PAGE:
        ocr_text = _ocr_bytes_with_gemini(
            data=data,
            mime_type="application/pdf",
            client=client,
            prompt=(
                "Transcribe all readable text from this PDF document accurately, "
                "preserving headings, tables, dates, numbers, and key-value pairs. "
                "If multiple pages exist, separate them clearly with '--- PAGE X ---'."
            ),
        )
        if ocr_text:
            return [{"source_file": filename, "page_number": 1, "text": ocr_text}]

    return [p for p in pages if p["text"]] or [
        {"source_file": filename, "page_number": 1, "text": ""}
    ]


def _extract_docx(data: bytes, filename: str) -> list[dict[str, Any]]:
    """Extract paragraphs and tables from a DOCX file."""
    doc = Document(io.BytesIO(data))
    parts: list[str] = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)

    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    full_text = "\n".join(parts)
    return [{"source_file": filename, "page_number": 1, "text": full_text}]


def _extract_image(data: bytes, filename: str, ext: str, client: Any) -> list[dict[str, Any]]:
    """Validate image with Pillow and extract text using Gemini Vision OCR."""
    with Image.open(io.BytesIO(data)) as img:
        img.verify()

    mime_type = IMAGE_MIME_TYPES[ext]
    ocr_text = _ocr_bytes_with_gemini(
        data=data,
        mime_type=mime_type,
        client=client,
        prompt=(
            "Perform high-accuracy OCR on this document image. "
            "Extract all visible text, numbers, dates, tables, and labels faithfully. "
            "Return only the extracted text."
        ),
    )
    return [{"source_file": filename, "page_number": 1, "text": ocr_text}]


def extract_text_from_file(uploaded_file: Any, client: Any) -> list[dict[str, Any]]:
    """Extract page-level text dictionaries from an uploaded PDF, DOCX, or image file."""
    filename = getattr(uploaded_file, "name", "uploaded_document")
    ext = Path(filename).suffix.lower()
    data = uploaded_file.getvalue()

    if ext == ".pdf":
        return _extract_pdf(data, filename, client)
    if ext == ".docx":
        return _extract_docx(data, filename)
    if ext in IMAGE_MIME_TYPES:
        return _extract_image(data, filename, ext, client)

    raise ValueError(f"Unsupported file format '{ext}' for '{filename}'.")
