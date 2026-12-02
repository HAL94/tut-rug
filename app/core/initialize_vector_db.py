import logging

from sqlalchemy import text

from app.core.database import session_manager

logger = logging.getLogger(__name__)


async def init_vector_db():
    async with session_manager.session() as session:
        await session.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        await session.execute(text("CREATE EXTENSION IF NOT EXISTS pg_search;"))
        result_cursor = await session.execute(
            text("SELECT extname, extversion FROM pg_extension WHERE extname = 'vector' LIMIT 100")
        )
        result = result_cursor.fetchone()
        logger.info(f"[VectorDb]: extension name: '{result.extname or None}'")
