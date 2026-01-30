"""PDF text extraction and sentence-based chunking."""

import re
from pathlib import Path

import pymupdf
import tiktoken

from src.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    PageContent,
    TextChunk,
)

_TOKENIZER = tiktoken.get_encoding("cl100k_base")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def count_tokens(text: str) -> int:
    """Return the token count for a string using cl100k_base encoding."""
    return len(_TOKENIZER.encode(text))


def clean_text(text: str) -> str:
    """Normalize whitespace and remove common PDF artifacts."""
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(pdf_path: Path) -> list[PageContent]:
    """Extract text from each page of a PDF file."""
    pdf_path = Path(pdf_path)
    pages: list[PageContent] = []

    with pymupdf.open(pdf_path) as doc:
        for page_num, page in enumerate(doc, start=1):
            raw_text = page.get_text()
            text = clean_text(raw_text)
            if not text:
                continue
            pages.append(
                PageContent(
                    text=text,
                    page_number=page_num,
                    source_pdf=pdf_path.name,
                )
            )

    return pages


def extract_pages_from_directory(directory: Path) -> list[PageContent]:
    """Extract pages from all PDF files in a directory."""
    directory = Path(directory)
    all_pages: list[PageContent] = []

    pdf_files = sorted(directory.glob("*.pdf"))
    for pdf_path in pdf_files:
        all_pages.extend(extract_pages(pdf_path))

    return all_pages


def chunk_pages(
    pages: list[PageContent],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[TextChunk]:
    """Split page contents into token-bounded chunks using sentence-based accumulation."""
    chunks: list[TextChunk] = []
    chunk_index = 0

    for page in pages:
        sentences = _SENTENCE_SPLIT_RE.split(page.text)
        sentences = [s.strip() for s in sentences if s.strip()]

        buffer: list[str] = []
        buffer_tokens = 0

        for sentence in sentences:
            sentence_tokens = count_tokens(sentence)

            if buffer and (buffer_tokens + sentence_tokens) > chunk_size:
                chunk_text = " ".join(buffer)
                chunks.append(
                    TextChunk(
                        text=chunk_text,
                        chunk_index=chunk_index,
                        page_number=page.page_number,
                        source_pdf=page.source_pdf,
                        token_count=count_tokens(chunk_text),
                    )
                )
                chunk_index += 1

                # Build overlap: keep trailing sentences within overlap budget
                overlap_buffer: list[str] = []
                overlap_tokens = 0
                for s in reversed(buffer):
                    s_tokens = count_tokens(s)
                    if overlap_tokens + s_tokens > chunk_overlap:
                        break
                    overlap_buffer.insert(0, s)
                    overlap_tokens += s_tokens

                buffer = overlap_buffer
                buffer_tokens = overlap_tokens

            buffer.append(sentence)
            buffer_tokens += sentence_tokens

        # Flush remaining buffer for this page
        if buffer:
            chunk_text = " ".join(buffer)
            chunks.append(
                TextChunk(
                    text=chunk_text,
                    chunk_index=chunk_index,
                    page_number=page.page_number,
                    source_pdf=page.source_pdf,
                    token_count=count_tokens(chunk_text),
                )
            )
            chunk_index += 1

    return chunks
