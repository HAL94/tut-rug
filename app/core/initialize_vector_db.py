import logging

from pgvector import Vector
from sqlalchemy import insert, text

from app.core.database import session_manager
from app.models import Item

logger = logging.getLogger(__name__)


async def init_vector_db():
    async with session_manager.session() as session:
        await session.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        result_cursor = await session.execute(
            text("SELECT extname, extversion FROM pg_extension WHERE extname = 'vector' LIMIT 100")
        )
        result = result_cursor.fetchone()
        logger.info(f"[VectorDb]: extension name: '{result.extname or None}'")
