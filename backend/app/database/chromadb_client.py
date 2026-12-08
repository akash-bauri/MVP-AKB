"""Supabase pgvector backend for RAG (legacy module name)."""
import os
import logging
import threading
import time
from typing import Any, Dict, List

logger = logging.getLogger(__name__)
EMBEDDING_MODEL_NAME = os.getenv('EMBEDDING_MODEL_NAME', 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
EMBEDDING_DIMENSION = 384
_client_lock = threading.RLock()
_model_lock = threading.RLock()
_client = None
_model = None


def initialize_database() -> None:
    """Defer external client and model initialization until needed."""
    logger.info('RAG backend configured: Supabase pgvector; local embeddings loaded on demand.')


def get_vector_client():
    global _client
    with _client_lock:
        if _client is None:
            from supabase import create_client
            url = os.getenv('VECTOR_SUPABASE_URL', '').strip()
            key = os.getenv('VECTOR_SUPABASE_SECRET_KEY', '').strip()
            if not url or not key:
                raise RuntimeError('Vector Supabase credentials are missing.')
            _client = create_client(url, key)
        return _client


def generate_embeddings(texts: List[str]) -> List[List[float]]:
    global _model
    if isinstance(texts, str):
        texts = [texts]
    if not texts:
        return []
    if any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError('Embedding input must contain nonempty strings.')
    with _model_lock:
        if _model is None:
            from sentence_transformers import SentenceTransformer
            logger.info('Loading local embedding model: %s', EMBEDDING_MODEL_NAME)
            model = SentenceTransformer(EMBEDDING_MODEL_NAME, device='cpu')
            if model.get_sentence_embedding_dimension() != EMBEDDING_DIMENSION:
                raise RuntimeError('Embedding model must produce 384 dimensions.')
            _model = model
        return _model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False).tolist()


def upsert_documents(documents: List[Dict[str, Any]]) -> None:
    if not documents:
        return
    client = get_vector_client()
    for start in range(0, len(documents), 32):
        batch = documents[start:start + 32]
        vectors = generate_embeddings([doc['content'] for doc in batch])
        rows = [dict(chunk_id=doc['chunk_id'], content=doc['content'], source=doc['source'], page_number=doc.get('page_number'), metadata=doc.get('metadata') or {}, embedding=vector) for doc, vector in zip(batch, vectors)]
        client.table('rag_documents').upsert(rows, on_conflict='chunk_id').execute()


def search_documents(question: str, match_count: int = 5, match_threshold: float = 0.3) -> List[Dict[str, Any]]:
    client = get_vector_client()
    vector = generate_embeddings([question])[0]
    response = client.rpc('match_rag_documents', {'query_embedding': vector, 'match_count': match_count, 'match_threshold': match_threshold}).execute()
    return response.data or []


def check_database() -> Dict[str, Any]:
    start = time.monotonic()
    healthy = False
    message = 'Vector database is unavailable.'
    try:
        get_vector_client().table('rag_documents').select('id').limit(1).execute()
        healthy = True
        message = 'Vector table reachable; embedding model and search not tested.'
    except Exception as exc:
        logger.warning('Vector health check failed: %s', type(exc).__name__)
    return {'status': 'healthy' if healthy else 'unhealthy', 'database_reachable': healthy, 'database_path': 'Supabase pgvector', 'embedding_provider': 'Local Sentence Transformers', 'embedding_model': EMBEDDING_MODEL_NAME, 'cached_collections_count': 0, 'latency_ms': round((time.monotonic()-start)*1000, 2), 'message': message}


def close_database() -> None:
    global _client, _model
    with _client_lock:
        _client = None
    with _model_lock:
        _model = None
