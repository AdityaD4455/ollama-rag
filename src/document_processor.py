"""
Document Processor — handles loading, parsing, and chunking of multiple document formats.
Supports: PDF, TXT, Markdown, DOCX
"""

import os
import hashlib
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Any
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class DocumentChunk:
    """A single chunk of text with rich metadata."""
    content: str
    doc_name: str
    doc_id: str
    chunk_index: int
    total_chunks: int
    page_number: int | None = None
    char_start: int = 0
    char_end: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_langchain_doc(self):
        from langchain_core.documents import Document
        return Document(
            page_content=self.content,
            metadata={
                "doc_name": self.doc_name,
                "doc_id": self.doc_id,
                "chunk_index": self.chunk_index,
                "total_chunks": self.total_chunks,
                "page_number": self.page_number,
                "char_start": self.char_start,
                "char_end": self.char_end,
                **self.metadata,
            }
        )


class DocumentProcessor:
    """
    Loads documents, extracts text, and splits into overlapping chunks
    with metadata preservation.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, min_chunk_size: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    # ── Public API ─────────────────────────────────────────────────────────────

    def process_file(self, file_path: str | Path) -> List[DocumentChunk]:
        """Load a file and return a list of DocumentChunks."""
        path = Path(file_path)
        ext = path.suffix.lower()

        loaders = {
            ".pdf": self._load_pdf,
            ".txt": self._load_text,
            ".md":  self._load_text,
            ".docx": self._load_docx,
        }

        loader = loaders.get(ext)
        if loader is None:
            raise ValueError(f"Unsupported file format: {ext}")

        raw_pages = loader(path)
        doc_id = self._file_hash(path)
        chunks = self._chunk_pages(raw_pages, doc_name=path.name, doc_id=doc_id)
        logger.info(f"Processed '{path.name}' → {len(chunks)} chunks")
        return chunks

    def process_uploaded_bytes(self, content: bytes, filename: str) -> List[DocumentChunk]:
        """Process file content from Streamlit file uploader."""
        import tempfile
        suffix = Path(filename).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = tmp.name
        try:
            return self.process_file(tmp_path)
        finally:
            os.unlink(tmp_path)

    # ── Loaders ────────────────────────────────────────────────────────────────

    def _load_pdf(self, path: Path) -> List[Tuple[str, int]]:
        """Returns list of (text, page_number)."""
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = self._clean_text(text)
            if text.strip():
                pages.append((text, i))
        return pages

    def _load_text(self, path: Path) -> List[Tuple[str, int]]:
        """Plain text / Markdown — treated as a single page."""
        text = path.read_text(encoding="utf-8", errors="replace")
        return [(self._clean_text(text), 1)]

    def _load_docx(self, path: Path) -> List[Tuple[str, int]]:
        """DOCX — paragraphs concatenated, section breaks become page markers."""
        try:
            from docx import Document
            doc = Document(str(path))
            text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
            return [(self._clean_text(text), 1)]
        except ImportError:
            raise ImportError("python-docx is required for .docx files: pip install python-docx")

    # ── Chunking ───────────────────────────────────────────────────────────────

    def _chunk_pages(
        self,
        pages: List[Tuple[str, int]],
        doc_name: str,
        doc_id: str,
    ) -> List[DocumentChunk]:
        """
        Sentence-aware chunking with overlap across page boundaries.
        Splits on paragraph / sentence boundaries to avoid mid-sentence cuts.
        """
        # Combine all pages into one stream, tracking page numbers per char
        combined = ""
        char_to_page: Dict[int, int] = {}
        for text, page_num in pages:
            start = len(combined)
            combined += text + "\n\n"
            for i in range(start, len(combined)):
                char_to_page[i] = page_num

        # Split text into chunks respecting sentence boundaries
        raw_chunks = self._sentence_aware_split(combined)

        chunks = []
        for idx, (chunk_text, char_start, char_end) in enumerate(raw_chunks):
            if len(chunk_text.strip()) < self.min_chunk_size:
                continue
            page_num = char_to_page.get(char_start, 1)
            chunks.append(DocumentChunk(
                content=chunk_text.strip(),
                doc_name=doc_name,
                doc_id=doc_id,
                chunk_index=idx,
                total_chunks=len(raw_chunks),
                page_number=page_num,
                char_start=char_start,
                char_end=char_end,
            ))

        # Fix total_chunks after filtering
        for c in chunks:
            c.total_chunks = len(chunks)

        return chunks

    def _sentence_aware_split(self, text: str) -> List[Tuple[str, int, int]]:
        """
        Split text into (chunk, start_char, end_char) tuples.
        Tries to break at paragraph → sentence → word boundaries.
        """
        results = []
        start = 0
        length = len(text)

        while start < length:
            end = min(start + self.chunk_size, length)

            if end < length:
                # Try to find a good break point
                break_pos = self._find_break(text, end, start)
                end = break_pos

            chunk = text[start:end]
            results.append((chunk, start, end))

            # Advance with overlap
            next_start = end - self.chunk_overlap
            start = max(next_start, start + 1)  # Always advance at least 1

        return results

    def _find_break(self, text: str, pos: int, min_pos: int) -> int:
        """Find the nearest sentence/paragraph break before pos."""
        search_window = min(300, pos - min_pos)
        window = text[pos - search_window:pos]

        # Priority: double newline > single newline > period/? /! > space
        for sep in ["\n\n", "\n", ". ", "? ", "! ", " "]:
            idx = window.rfind(sep)
            if idx != -1:
                return pos - search_window + idx + len(sep)

        return pos  # No good break found, cut hard

    # ── Utilities ──────────────────────────────────────────────────────────────

    @staticmethod
    def _clean_text(text: str) -> str:
        """Remove excessive whitespace, fix common PDF artifacts."""
        import re
        text = re.sub(r'\s*\n\s*\n\s*', '\n\n', text)   # Normalize paragraph breaks
        text = re.sub(r'[ \t]+', ' ', text)               # Collapse spaces
        text = re.sub(r'\x00', '', text)                   # Remove null bytes
        return text.strip()

    @staticmethod
    def _file_hash(path: Path) -> str:
        """Stable doc_id from file content hash."""
        h = hashlib.md5()
        h.update(path.read_bytes())
        return h.hexdigest()[:12]
