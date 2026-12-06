import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from app.api.endpoints import router
from app.services import redis_cache
from app.database import chromadb_client

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info('Starting 40 AKB Private Limited AI Backend...')
    try:
        # Redis is optional: continue if caching is unavailable.
        try:
            await run_in_threadpool(redis_cache.connect)
            redis_status = await run_in_threadpool(redis_cache.health_check)
            if redis_status.get('redis_connected'):
                logger.info('Redis connected successfully.')
            else:
                logger.warning('Redis unavailable. Continuing without caching.')
        except Exception:
            logger.exception('Redis initialization failed. Continuing without caching.')

        # Configure the second Supabase project. No model loading or PDF ingestion.
        await run_in_threadpool(chromadb_client.initialize_database)
        logger.info('Supabase pgvector client initialized.')

        # Connectivity is checked on demand, not during startup.
        logger.info('40 AKB AI startup completed.')
        yield
    finally:
        logger.info('Shutting down 40 AKB Private Limited AI Backend...')
        try:
            await run_in_threadpool(redis_cache.close)
            logger.info('Redis connection closed.')
        except Exception:
            logger.exception('Redis shutdown failed.')
        try:
            await run_in_threadpool(chromadb_client.close_database)
            logger.info('Vector database references released.')
        except Exception:
            logger.exception('Vector database shutdown failed.')
        logger.info('40 AKB AI shutdown completed.')


app = FastAPI(
    title='40 AKB Private Limited - AI Backend',
    description='Multilingual AI-powered financial education and learning platform.',
    version='1.0.0',
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=False,
    allow_methods=['*'],
    allow_headers=['*'],
)

app.include_router(router)


@app.get('/')
def root():
    return {
        'company': '40 AKB Private Limited',
        'product': '40 AKB AI',
        'message': '40 AKB Private Limited AI Backend is running.',
        'version': '1.0.0',
        'status': 'healthy',
    }


@app.get('/health/vector', include_in_schema=False)
def vector_health():
    from fastapi.responses import JSONResponse
    result = chromadb_client.check_database()
    healthy = result.get('database_reachable', False)
    return JSONResponse(
        status_code=200 if healthy else 503,
        content={'status': 'healthy' if healthy else 'unhealthy',
                 'database_reachable': healthy},
    )
