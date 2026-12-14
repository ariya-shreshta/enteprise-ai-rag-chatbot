"""
Document ingestion script.

Reads PDFs from docs/, extracts text (with OCR for scanned PDFs),
chunks text, generates embeddings, and stores in vector DB with RBAC metadata.

Usage:
    python ingest.py
"""

import logging
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import List, Dict, Any

import fitz
from rapidocr_onnxruntime import RapidOCR
from sentence_transformers import SentenceTransformer
import chromadb

from app.exceptions import IngestionError
from app.rbac import get_file_metadata

logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION
# =============================================================================
DOCS_DIR = Path("docs")
CHUNK_SIZE = 500  # characters per chunk
CHUNK_OVERLAP = 50  # characters overlap between chunks
CHROMA_COLLECTION = "policy_docs"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")


# =============================================================================
# PDF TEXT EXTRACTION
# =============================================================================
@lru_cache(maxsize=1)
def _get_ocr_engine():
    return RapidOCR()


def extract_text_from_pdf(pdf_path: Path) -> List[str]:
    """
    Extract text from each page, using OCR when the page has no selectable text.
    """
    pages_text = []

    try:
        with fitz.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()
                if len(text) >= 30:
                    pages_text.append(text)
                    continue

                logger.info(
                    "Page %s in %s has little selectable text; using OCR",
                    page_num,
                    pdf_path,
                )
                pixmap = page.get_pixmap(dpi=200)
                ocr_result, _ = _get_ocr_engine()(pixmap.tobytes("png"))
                page_text = "\n".join(line[1] for line in (ocr_result or []))
                pages_text.append(page_text)
    except Exception as exc:
        logger.exception("Could not extract text from PDF %s", pdf_path)
        raise IngestionError(f"Could not extract text from PDF {pdf_path}: {exc}") from exc

    if not any(text.strip() for text in pages_text):
        detail = f"No text could be extracted from {pdf_path}."
        logger.error(detail)
        raise IngestionError(detail)

    return pages_text


# =============================================================================
# TEXT CHUNKING
# =============================================================================
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """
    Split text into overlapping chunks.

    Strategy: Fixed-size chunks with overlap to preserve context
    across chunk boundaries. Simple but effective for policy docs.
    """
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap

    return chunks


# =============================================================================
# EMBEDDINGS
# =============================================================================
def get_embedding_model():
    """Load sentence-transformers model (downloads once, cached locally)."""
    return SentenceTransformer(EMBEDDING_MODEL)


# =============================================================================
# VECTOR DB (Chroma)
# =============================================================================
def init_chroma():
    """Initialize Chroma client and get/create collection."""
    try:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        collection = client.get_or_create_collection(
            name=CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
    except (chromadb.errors.ChromaError, OSError) as exc:
        logger.exception("Could not initialize Chroma for ingestion")
        raise IngestionError(f"Could not initialize Chroma: {exc}") from exc

    print(f"Chroma collection ready: {CHROMA_COLLECTION}")
    return collection


# =============================================================================
# MAIN INGESTION PIPELINE
# =============================================================================
def ingest():
    """Main ingestion function."""
    print("Starting ingestion...")

    if not DOCS_DIR.is_dir():
        raise IngestionError(f"Documents directory not found: {DOCS_DIR}")

    # Load embedding model
    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    try:
        model = get_embedding_model()
    except Exception as exc:
        logger.exception("Could not load the embedding model")
        raise IngestionError(f"Could not load embedding model {EMBEDDING_MODEL}: {exc}") from exc

    # Initialize Chroma
    chroma = init_chroma()

    # Walk through docs directory
    all_ids = []
    all_embeddings = []
    all_documents = []
    all_metadatas = []

    doc_id = 0

    try:
        department_dirs = list(DOCS_DIR.iterdir())
    except OSError as exc:
        logger.exception("Could not list documents directory %s", DOCS_DIR)
        raise IngestionError(f"Could not read documents directory {DOCS_DIR}: {exc}") from exc

    for dept_dir in department_dirs:
        if not dept_dir.is_dir():
            continue

        department = dept_dir.name
        print(f"\nProcessing department: {department}")

        for pdf_file in dept_dir.glob("*.pdf"):
            print(f"  - {pdf_file.name}")

            # Get RBAC metadata from central config
            metadata = get_file_metadata(pdf_file.name)
            metadata["source_file"] = pdf_file.name
            metadata["department"] = department  # override with actual folder

            # Extract text from PDF
            pages = extract_text_from_pdf(pdf_file)

            # Chunk each page
            for page_num, page_text in enumerate(pages, start=1):
                chunks = chunk_text(page_text)

                for chunk_idx, chunk in enumerate(chunks):
                    # Generate embedding
                    try:
                        embedding = model.encode(chunk).tolist()
                    except Exception as exc:
                        logger.exception(
                            "Could not create embedding for %s page %s chunk %s",
                            pdf_file,
                            page_num,
                            chunk_idx,
                        )
                        raise IngestionError(
                            f"Could not create embedding for {pdf_file}, "
                            f"page {page_num}, chunk {chunk_idx}: {exc}"
                        ) from exc

                    # Build Chroma record
                    all_ids.append(str(doc_id))
                    all_embeddings.append(embedding)
                    all_documents.append(chunk)
                    all_metadatas.append({
                        "department": str(metadata["department"]),
                        "access_level": int(metadata["access_level"]),
                        "source_file": str(metadata["source_file"]),
                        "page": int(page_num),
                        "chunk_index": int(chunk_idx),
                    })
                    doc_id += 1

    if not all_documents:
        raise IngestionError(f"No PDF text was indexed from {DOCS_DIR}.")

    print(f"\nAdding {len(all_documents)} chunks to Chroma...")
    try:
        chroma.add(
            ids=all_ids,
            embeddings=all_embeddings,
            documents=all_documents,
            metadatas=all_metadatas,
        )
    except Exception as exc:
        logger.exception("Could not write document chunks to Chroma")
        raise IngestionError(f"Could not write document chunks to Chroma: {exc}") from exc

    print("Ingestion complete!")


if __name__ == "__main__":
    try:
        ingest()
    except IngestionError as err:
        print(f"Ingestion failed: {err.detail}", file=sys.stderr)
        sys.exit(1)
