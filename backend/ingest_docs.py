"""Run manually from backend: python ingest_docs.py"""
import logging
import os
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / '.env')

from app.database.chromadb_client import get_vector_client, close_database, EMBEDDING_MODEL_NAME
from app.services.rag.pipeline import ingest_all_pdfs_from_folder

BUCKET = 'knowledge-base'
MODEL = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
logger = logging.getLogger(__name__)


def list_pdfs(bucket, prefix=''):
    offset = 0
    while True:
        entries = bucket.list(path=prefix, options={'limit': 100, 'offset': offset, 'sortBy': {'column': 'name', 'order': 'asc'}})
        for entry in entries:
            name = entry['name']
            path = f'{prefix}/{name}' if prefix else name
            if entry.get('id') is None and entry.get('metadata') is None:
                yield from list_pdfs(bucket, path)
            elif name.lower().endswith('.pdf'):
                yield path
        if len(entries) < 100:
            break
        offset += len(entries)


def document_language(name):
    name = name.casefold()
    if 'hindi' in name or 'हिंदी' in name or 'हिन्दी' in name:
        return 'Hindi'
    if 'bengali' in name or 'bangla' in name or 'বাংলা' in name:
        return 'Bengali'
    return 'English'


def run_knowledge_ingestion():
    if EMBEDDING_MODEL_NAME != MODEL:
        raise RuntimeError('Set EMBEDDING_MODEL_NAME to the agreed MiniLM model before ingestion.')
    bucket = get_vector_client().storage.from_(BUCKET)
    paths = sorted(set(list_pdfs(bucket)))
    if not paths:
        raise RuntimeError('No PDFs found in knowledge-base bucket.')
    # The existing pipeline uses basenames in chunk IDs. Reject collisions.
    names = [PurePosixPath(p).name for p in paths]
    if len(set(n.casefold() for n in names)) != len(names):
        raise RuntimeError('Duplicate PDF filenames in bucket; rename them before ingestion.')
    failures = []
    for path, name in zip(paths, names):
        try:
            with TemporaryDirectory(prefix='akb_pdf_') as folder:
                if name in ('.', '..') or '\\' in name or ':' in name:
                    raise ValueError('Unsupported PDF filename.')
                payload = bucket.download(path)
                if not payload:
                    raise ValueError('Downloaded PDF is empty.')
                (Path(folder) / name).write_bytes(payload)
                result = ingest_all_pdfs_from_folder(folder_path=folder, language=document_language(name))
                logger.info('%s: %s', path, result)
        except Exception as exc:
            failures.append(path)
            logger.error('Failed to ingest %s (%s)', path, type(exc).__name__)
    if failures:
        raise RuntimeError(f'{len(failures)} of {len(paths)} PDFs failed: {failures}')
    logger.info('Ingestion completed for %s PDFs.', len(paths))


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    try:
        run_knowledge_ingestion()
    finally:
        close_database()
