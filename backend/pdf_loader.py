"""
pdf_loader.py — PDF Text Extraction & Chunking
================================================
Two responsibilities:
  1. extract_text_from_pdf() — read a PDF and return its full raw text.
  2. chunk_text()            — split long text into overlapping windows.

WHY CHUNKING?
─────────────
LLMs have context-window limits (e.g. 128k tokens for GPT-4o).
More importantly, embedding models like text-embedding-3-small work best on
short passages (~256–512 tokens). If we store one giant blob, the similarity
search becomes noisy — a big chunk matches many questions weakly rather than
one chunk matching perfectly.

Overlapping chunks (controlled by CHUNK_OVERLAP) ensure that sentences
near chunk boundaries aren't split mid-thought and lost.
"""

import re
from pathlib import Path

import pdfplumber    # pip install pdfplumber  — good at text-layer PDFs


# ── Configuration ─────────────────────────────────────────────────────────────

CHUNK_SIZE    = 800   # Target characters per chunk (≈ 150–200 tokens)
CHUNK_OVERLAP = 150   # Characters of overlap between adjacent chunks


# ── Text Extraction ───────────────────────────────────────────────────────────

def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Open a PDF and return all its text as a single string.

    pdfplumber is reliable for standard text-layer PDFs.
    For scanned / image-only PDFs you'd need OCR (e.g. pytesseract).

    Args:
        pdf_path: Absolute or relative path to the .pdf file.

    Returns:
        Concatenated text from all pages, separated by newlines.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages_text = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if text:
                # Prepend a page marker — useful for debugging, doesn't affect RAG
                pages_text.append(f"[Page {page_num}]\n{text}")

    return "\n\n".join(pages_text)


# ── Text Cleaning ─────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Light normalisation:
      - Collapse 3+ blank lines → 2 blank lines (preserve paragraph breaks)
      - Strip leading/trailing whitespace per line
      - Remove non-printable control chars (except newlines/tabs)
    """
    # Remove control characters except \n and \t
    text = re.sub(r"[^\S\n\t ]+", " ", text)
    # Collapse excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ── Chunking ──────────────────────────────────────────────────────────────────

def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """
    Split `text` into overlapping windows of ~`chunk_size` characters.

    Strategy (simple character-based sliding window):
      - Prefer to split at sentence boundaries (. ! ?) so chunks are coherent.
      - Fall back to word boundaries if no sentence boundary is nearby.
      - Never produce a chunk smaller than 50 characters.

    Args:
        text:       The full document text.
        chunk_size: Target maximum characters per chunk.
        overlap:    Characters to repeat at the start of the next chunk.

    Returns:
        List of text strings, each ≤ chunk_size characters (approximately).

    Example:
        text = "ABCDE...long string..."
        chunk_size = 10, overlap = 3
        → chunks = ["ABCDEFGHIJ", "HIJKLMNOPQ", "OPQRSTUVWX", ...]
    """
    text = clean_text(text)

    if len(text) <= chunk_size:
        # Short document — just return as a single chunk
        return [text] if text.strip() else []

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        if end >= len(text):
            # Last chunk — take the remainder
            chunk = text[start:]
        else:
            # Try to snap to the nearest sentence boundary before `end`
            boundary = _find_sentence_boundary(text, end)
            chunk = text[start:boundary]
            end = boundary

        chunk = chunk.strip()
        if len(chunk) >= 50:   # Ignore tiny trailing fragments
            chunks.append(chunk)

        # Move forward by (chunk_size - overlap) to create the sliding window
        start = end - overlap
        if start <= 0:
            start = end   # Safety: prevent infinite loop on edge cases

    return chunks


def _find_sentence_boundary(text: str, pos: int, search_back: int = 200) -> int:
    """
    Search backwards from `pos` for a sentence-ending punctuation mark.
    Returns the position just after that punctuation (good split point).
    Falls back to nearest space if no sentence boundary is found.
    """
    # Look in the window [pos - search_back, pos]
    window_start = max(0, pos - search_back)
    window = text[window_start:pos]

    # Find last occurrence of . ! or ?
    for i in range(len(window) - 1, -1, -1):
        if window[i] in ".!?":
            return window_start + i + 1   # Position after the punctuation

    # Fall back: nearest space
    for i in range(len(window) - 1, -1, -1):
        if window[i] == " ":
            return window_start + i + 1

    return pos   # No boundary found — hard cut at pos
