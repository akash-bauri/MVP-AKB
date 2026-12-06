"""PDF ingestion and multilingual retrieval using Supabase pgvector."""
import os
import time
import hashlib
import logging
from pathlib import Path
from typing import Dict, List, Any
from pypdf import PdfReader
from app.database.chromadb_client import upsert_documents, search_documents

logger = logging.getLogger(__name__)
COLLECTION_ROUTING = {
    "default": "banking_knowledge", "English": "stock_market_english",
    "Hindi": "stock_market_hindi", "Bengali": "stock_market_bengali",
    "schemes": "government_schemes", "loans": "loan_information",
}
# Smaller word windows reduce truncation by the multilingual model.
DEFAULT_CHUNK_SIZE = 80
DEFAULT_CHUNK_OVERLAP = 15
SIMILARITY_THRESHOLD = 0.3
MAX_CONTEXT_CHUNKS = 4
MAX_CONTEXT_CHAR_LIMIT = 8000

def split_text_into_chunks(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_CHUNK_OVERLAP) -> List[str]:
    """Splits text content into granular overlapping chunk windows while normalizing spaces."""
    if not text or not text.strip():
        return []
    
    cleaned_text = " ".join(text.split())
    words = cleaned_text.split()
    
    if not words:
        return []
        
    chunks = []
    step = max(chunk_size - overlap, 1)
    
    for start in range(0, len(words), step):
        chunk_words = words[start:start + chunk_size]
        if chunk_words:
            chunks.append(" ".join(chunk_words))
            
    return chunks


def generate_content_hash(text: str) -> str:
    """Generates deterministic hashes to eliminate block collision duplication issues."""
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def extract_pdf_pages(pdf_path: str) -> List[Dict[str, Any]]:
    """Extracts raw text map strings paired with corresponding source pages."""
    pages_data = []
    try:
        reader = PdfReader(pdf_path)
        for idx, page in enumerate(reader.pages):
            try:
                text = page.extract_text()
                if text and text.strip():
                    pages_data.append({
                        "page_number": idx + 1,
                        "text": text
                    })
            except Exception as page_err:
                logger.error(f"Error parsing page {idx + 1} within file {pdf_path}: {str(page_err)}")
    except Exception as e:
        logger.error(f"Failed handling parsing pipeline sequence on file {pdf_path}: {str(e)}")
    return pages_data


def ingest_all_pdfs_from_folder(folder_path: str = "pdfs", language: str = "English", category: str = "banking", topic: str = "general", version: str = "1.0.0") -> str:
    """Run explicitly from an ingestion script, never during API startup."""
    folder = Path(folder_path)
    if not folder.is_dir():
        raise FileNotFoundError(f"PDF folder not found: {folder}")
    pdf_files = sorted(f for f in folder.iterdir() if f.is_file() and f.suffix.lower() == ".pdf")
    if not pdf_files:
        return "No PDF files found."
    collection = COLLECTION_ROUTING.get(category, COLLECTION_ROUTING.get(language, COLLECTION_ROUTING["default"]))
    total_chunks = 0
    total_files = 0
    for pdf in pdf_files:
        pages = extract_pdf_pages(str(pdf))
        if not pages:
            raise ValueError(f"No extractable text in {pdf.name}; check whether OCR is required.")
        rows = []
        for page in pages:
            for idx, content in enumerate(split_text_into_chunks(page["text"])):
                digest = generate_content_hash(content)
                page_number = page["page_number"]
                chunk_id = generate_content_hash(f"{collection}:{pdf.name}:{page_number}:{idx}:{digest}")
                rows.append({
                    "chunk_id": chunk_id, "content": content, "source": pdf.name,
                    "page_number": page_number,
                    "metadata": {"source": pdf.name, "source_type": "pdf", "language": language,
                        "category": category, "topic": topic, "document_version": version,
                        "page_number": page_number, "chunk_number": idx, "hash": digest,
                        "file_size_kb": round(pdf.stat().st_size / 1024, 2),
                        "timestamp": str(time.time()), "collection": collection},
                })
        if not rows:
            raise ValueError(f"No chunks generated for {pdf.name}")
        upsert_documents(rows)
        total_chunks += len(rows)
        total_files += 1
    return f"Ingested {total_files} files into {total_chunks} blocks inside target partition context [{collection}]."


def _preserve_neighboring_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Checks matching criteria signatures page and sequence identifiers
    to combine contiguous content nodes before LLM passing pipelines.
    """
    if len(chunks) <= 1:
        return chunks
        
    merged_chunks = []
    skip_indices = set()
    
    for i in range(len(chunks)):
        if i in skip_indices:
            continue
            
        current_chunk = chunks[i]
        curr_meta = current_chunk.get("metadata", {})
        
        if curr_meta and "source" in curr_meta and "page_number" in curr_meta and "chunk_number" in curr_meta:
            for j in range(i + 1, len(chunks)):
                if j in skip_indices:
                    continue
                    
                next_chunk = chunks[j]
                next_meta = next_chunk.get("metadata", {})
                
                if (curr_meta["source"] == next_meta.get("source") and 
                    curr_meta["page_number"] == next_meta.get("page_number") and 
                    abs(curr_meta["chunk_number"] - next_meta.get("chunk_number")) == 1):
                    
                    if curr_meta["chunk_number"] < next_meta["chunk_number"]:
                        current_chunk["text"] = f"{current_chunk['text']}\n\n{next_chunk['text']}"
                    else:
                        current_chunk["text"] = f"{next_chunk['text']}\n\n{current_chunk['text']}"
                        
                    current_chunk["score"] = max(current_chunk["score"], next_chunk["score"])
                    skip_indices.add(j)
                    
        merged_chunks.append(current_chunk)
    return merged_chunks


def _execute_tavily_web_search(query: str) -> str:
    """Executes search updates using Tavily API layer when vector hits miss thresholds limits."""
    # Fix Tavily API Key Validation
    tavily_api_key = os.getenv("TAVILY_API_KEY", "")
    if not tavily_api_key or not tavily_api_key.strip():
        return ""
    try:
        from tavily import TavilyClient
        tavily = TavilyClient(api_key=tavily_api_key)
        response = tavily.search(query=query, search_depth="basic", max_results=2)
        
        web_context_blocks = []
        for result in response.get("results", []):
            web_context_blocks.append(f"[Web Source: {result.get('url')}] {result.get('content')}")
        return "\n\n".join(web_context_blocks)
    except Exception as e:
        logger.error(f"Fallback internet search routing encountered an exception: {str(e)}")
        return ""


def search_bookshelf(query: str, detected_language: str = "English", n_results: int = MAX_CONTEXT_CHUNKS) -> Dict[str, Any]:
    """Search all language partitions with one multilingual vector query."""
    start = time.monotonic()
    chunks = []
    seen = set()
    if query and query.strip():
        try:
            rows = search_documents(query.strip(), match_count=min(100, max(1, int(n_results)) * 3), match_threshold=SIMILARITY_THRESHOLD)
            for row in sorted(rows, key=lambda r: float(r["similarity"]), reverse=True):
                content = row["content"]
                normalized = "".join(content.lower().split())
                if normalized in seen:
                    continue
                seen.add(normalized)
                metadata = dict(row.get("metadata") or {})
                metadata.update(source=row.get("source"), page_number=row.get("page_number"))
                chunks.append({"text": content, "metadata": metadata, "score": float(row["similarity"]), "collection": metadata.get("collection", "banking_knowledge")})
        except Exception as exc:
            logger.error("pgvector retrieval failed: %s", type(exc).__name__)
    top_score = chunks[0]["score"] if chunks else 0.0
    collection = chunks[0]["collection"] if chunks else "None"
    merged = _preserve_neighboring_chunks(chunks)
    context = "\n\n".join(c["text"].strip() for c in merged[:min(MAX_CONTEXT_CHUNKS, max(1, int(n_results)))])
    source = f"Supabase pgvector: {collection}" if context else "No knowledge base match"
    if not context and query and query.strip():
        context = _execute_tavily_web_search(query)
        if context:
            source = "Tavily Web Search"
    return {"found": bool(context.strip()), "context": context[:MAX_CONTEXT_CHAR_LIMIT],
            "source": source, "collection_name": collection, "similarity_score": top_score,
            "retrieved_chunk_count": len(merged), "search_time": round(time.monotonic()-start, 3)}
