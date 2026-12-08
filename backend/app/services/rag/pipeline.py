
"""PDF ingestion and multilingual retrieval using Supabase pgvector."""

import os
import time
import hashlib
import logging
from pathlib import Path
from typing import Dict, List, Any

from pypdf import PdfReader

from app.database.chromadb_client import (
    upsert_documents,
    search_documents,
)

logger = logging.getLogger(__name__)

# ============================================================
# CONFIGURATION
# ============================================================

COLLECTION_ROUTING = {
    "default": "banking_knowledge",
    "English": "stock_market_english",
    "Hindi": "stock_market_hindi",
    "Bengali": "stock_market_bengali",
    "schemes": "government_schemes",
    "loans": "loan_information",
}

DEFAULT_CHUNK_SIZE = 80
DEFAULT_CHUNK_OVERLAP = 15
SIMILARITY_THRESHOLD = 0.30
MAX_CONTEXT_CHUNKS = 4
MAX_CONTEXT_CHAR_LIMIT = 8000


# ============================================================
# TEXT CHUNKING
# ============================================================

def split_text_into_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[str]:

    if not text or not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk overlap.")

    words = text.split()

    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):

        chunk_words = words[start:start + chunk_size]

        if chunk_words:
            chunks.append(" ".join(chunk_words))

        if start + chunk_size >= len(words):
            break

    return chunks


# ============================================================
# CONTENT HASHING
# ============================================================

def generate_content_hash(text: str) -> str:

    return hashlib.sha256(
        text.strip().encode("utf-8")
    ).hexdigest()


# ============================================================
# PDF TEXT EXTRACTION
# ============================================================

def extract_pdf_pages(
    pdf_path: str,
) -> List[Dict[str, Any]]:

    pages_data = []

    try:

        reader = PdfReader(pdf_path)

        for idx, page in enumerate(reader.pages):

            try:

                text = page.extract_text()

                if text and text.strip():

                    pages_data.append({
                        "page_number": idx + 1,
                        "text": text,
                    })

            except Exception as exc:

                logger.warning(
                    "PDF page %s extraction failed: %s",
                    idx + 1,
                    type(exc).__name__,
                )

    except Exception as exc:

        logger.error(
            "PDF extraction failed: %s",
            type(exc).__name__,
        )

    return pages_data


# ============================================================
# MANUAL PDF INGESTION
# NEVER RUN AUTOMATICALLY DURING API STARTUP
# ============================================================

def ingest_all_pdfs_from_folder(
    folder_path: str = "pdfs",
    language: str = "English",
    category: str = "banking",
    topic: str = "general",
    version: str = "1.0.0",
) -> str:

    folder = Path(folder_path)

    if not folder.is_dir():

        raise FileNotFoundError(
            f"PDF folder not found: {folder}"
        )

    pdf_files = sorted(
        file
        for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() == ".pdf"
    )

    if not pdf_files:
        return "No PDF files found."

    collection = COLLECTION_ROUTING.get(
        category,
        COLLECTION_ROUTING.get(
            language,
            COLLECTION_ROUTING["default"],
        ),
    )

    total_chunks = 0
    total_files = 0

    for pdf in pdf_files:

        logger.info("Processing PDF: %s", pdf.name)

        pages = extract_pdf_pages(str(pdf))

        if not pages:

            raise ValueError(
                f"No extractable text in {pdf.name}. "
                "OCR may be required."
            )

        rows = []

        for page in pages:

            page_number = page["page_number"]

            chunks = split_text_into_chunks(
                page["text"]
            )

            for idx, content in enumerate(chunks):

                digest = generate_content_hash(content)

                chunk_id = generate_content_hash(
                    f"{collection}:{pdf.name}:"
                    f"{page_number}:{idx}:{digest}"
                )

                rows.append({
                    "chunk_id": chunk_id,
                    "content": content,
                    "source": pdf.name,
                    "page_number": page_number,

                    "metadata": {
                        "source": pdf.name,
                        "source_type": "pdf",
                        "language": language,
                        "category": category,
                        "topic": topic,
                        "document_version": version,
                        "page_number": page_number,
                        "chunk_number": idx,
                        "hash": digest,
                        "file_size_kb": round(
                            pdf.stat().st_size / 1024,
                            2,
                        ),
                        "timestamp": str(time.time()),
                        "collection": collection,
                    },
                })

        if not rows:

            raise ValueError(
                f"No chunks generated for {pdf.name}"
            )

        upsert_documents(rows)

        total_chunks += len(rows)
        total_files += 1

        logger.info(
            "Stored %s chunks from %s",
            len(rows),
            pdf.name,
        )

    return (
        f"Ingested {total_files} files into "
        f"{total_chunks} chunks inside "
        f"collection [{collection}]."
    )


# ============================================================
# NEIGHBORING CHUNK MERGING
# ============================================================

def _preserve_neighboring_chunks(
    chunks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:

    if len(chunks) <= 1:
        return chunks

    merged_chunks = []
    used_indices = set()

    for i, chunk in enumerate(chunks):

        if i in used_indices:
            continue

        current = dict(chunk)
        current_meta = current.get("metadata") or {}

        current_number = current_meta.get(
            "chunk_number"
        )

        used_indices.add(i)

        if (
            not isinstance(current_number, int)
            or not current_meta.get("source")
            or current_meta.get("page_number") is None
        ):

            merged_chunks.append(current)
            continue

        for j in range(i + 1, len(chunks)):

            if j in used_indices:
                continue

            neighbor = chunks[j]
            neighbor_meta = neighbor.get("metadata") or {}

            neighbor_number = neighbor_meta.get(
                "chunk_number"
            )

            if not isinstance(neighbor_number, int):
                continue

            same_source = (
                current_meta.get("source")
                == neighbor_meta.get("source")
            )

            same_page = (
                current_meta.get("page_number")
                == neighbor_meta.get("page_number")
            )

            same_collection = (
                current_meta.get("collection")
                == neighbor_meta.get("collection")
            )

            same_version = (
                current_meta.get("document_version")
                == neighbor_meta.get("document_version")
            )

            is_neighbor = (
                abs(current_number - neighbor_number) == 1
            )

            if (
                same_source
                and same_page
                and same_collection
                and same_version
                and is_neighbor
            ):

                if current_number < neighbor_number:

                    current["text"] = (
                        current["text"]
                        + "\n\n"
                        + neighbor["text"]
                    )

                else:

                    current["text"] = (
                        neighbor["text"]
                        + "\n\n"
                        + current["text"]
                    )

                current["score"] = max(
                    current["score"],
                    neighbor["score"],
                )

                used_indices.add(j)

                # Merge only one neighbor per result.
                break

        merged_chunks.append(current)

    return merged_chunks


# ============================================================
# TAVILY WEB SEARCH FALLBACK
# ============================================================

def _execute_tavily_web_search(query: str) -> str:

    api_key = os.getenv(
        "TAVILY_API_KEY", ""
    ).strip()

    if not api_key or not query.strip():
        return ""

    try:

        from tavily import TavilyClient

        tavily = TavilyClient(api_key=api_key)

        response = tavily.search(
            query=query,
            search_depth="basic",
            max_results=2,
        )

        web_context_blocks = []

        for result in response.get("results", []):

            content = result.get("content") or ""
            url = result.get("url") or ""

            if not content.strip():
                continue

            web_context_blocks.append(
                f"[Web Source: {url}] {content}"
            )

        return "\n\n".join(
            web_context_blocks
        )[:MAX_CONTEXT_CHAR_LIMIT]

    except Exception as exc:

        logger.warning(
            "Tavily fallback failed: %s",
            type(exc).__name__,
        )

        return ""


# ============================================================
# MULTILINGUAL VECTOR SEARCH
# ============================================================

def search_bookshelf(
    query: str,
    detected_language: str = "English",
    n_results: int = MAX_CONTEXT_CHUNKS,
) -> Dict[str, Any]:

    start = time.monotonic()

    chunks = []
    seen = set()

    query = query.strip() if isinstance(query, str) else ""

    try:

        result_limit = min(
            MAX_CONTEXT_CHUNKS,
            max(1, int(n_results)),
        )

    except (TypeError, ValueError):

        result_limit = MAX_CONTEXT_CHUNKS

    # Search across all supported languages.

    if query:

        try:

            rows = search_documents(
                query,
                match_count=min(
                    100,
                    result_limit * 3,
                ),
                match_threshold=SIMILARITY_THRESHOLD,
            )

            valid_rows = []

            for row in rows or []:

                if not isinstance(row, dict):
                    continue

                content = row.get("content")

                if (
                    not isinstance(content, str)
                    or not content.strip()
                ):
                    continue

                try:

                    score = float(
                        row.get("similarity", 0.0)
                    )

                except (TypeError, ValueError):

                    continue

                if not (
                    SIMILARITY_THRESHOLD <= score <= 1.0
                ):
                    continue

                valid_rows.append((score, row))

            valid_rows.sort(
                key=lambda item: item[0],
                reverse=True,
            )

            for score, row in valid_rows:

                content = row["content"].strip()

                normalized = "".join(
                    content.casefold().split()
                )

                if normalized in seen:
                    continue

                seen.add(normalized)

                raw_metadata = row.get("metadata")

                metadata = (
                    dict(raw_metadata)
                    if isinstance(raw_metadata, dict)
                    else {}
                )

                if row.get("source") is not None:

                    metadata["source"] = row["source"]

                if row.get("page_number") is not None:

                    metadata["page_number"] = row["page_number"]

                chunks.append({
                    "text": content,
                    "metadata": metadata,
                    "score": score,
                    "collection": metadata.get(
                        "collection",
                        "banking_knowledge",
                    ),
                })

        except Exception as exc:

            logger.warning(
                "pgvector retrieval failed: %s",
                type(exc).__name__,
            )

    top_score = (
        chunks[0]["score"]
        if chunks else 0.0
    )

    collection = (
        chunks[0]["collection"]
        if chunks else "None"
    )

    merged = _preserve_neighboring_chunks(chunks)

    selected_chunks = merged[:result_limit]

    context = "\n\n".join(
        chunk["text"].strip()
        for chunk in selected_chunks
    )

    context = context[:MAX_CONTEXT_CHAR_LIMIT]

    source = (
        f"Supabase pgvector: {collection}"
        if context
        else "No knowledge base match"
    )

    # Use Tavily only when local knowledge retrieval
    # does not provide useful context.

    if not context and query:

        context = _execute_tavily_web_search(query)

        if context:

            source = "Tavily Web Search"

            # Do not assign artificial similarity
            # confidence to web search results.

            top_score = 0.0
            collection = "None"

    return {
        "found": bool(context.strip()),
        "context": context,
        "source": source,
        "collection_name": collection,
        "similarity_score": top_score,
        "retrieved_chunk_count": len(selected_chunks),
        "search_time": round(
            time.monotonic() - start,
            3,
        ),
    }
