import asyncio
import hashlib
import logging
import sys
import unicodedata
from collections.abc import Iterable
from uuid import UUID

from pgvector import Vector
from sentence_transformers import SentenceTransformer
from sqlalchemy import insert
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.core.database import session_manager
from app.core.logging import configure_logging
from app.models import Chunk, Item

configure_logging()

ITEM_ID = "70e37d66-3779-495b-80a0-1ecadd382c9d"

logger = logging.getLogger(__name__)

sentences = [
    "You can work from home on any day as long as you keep your core hours between nine and three.",
    "The company provides full health insurance for you and your immediate family members.",
    "If you need to take time off due to illness, please notify HR at least twenty-four hours before your shift.",
    "We offer paid parental leave of up to twelve weeks with full salary coverage throughout the period.",
    "You can submit travel expenses after a business trip and get reimbursed within ten working days.",
    "All employees must sign an annual acknowledgment of our code of conduct to continue working here.",
    "Flexible scheduling is available for team members who have completed their first year of employment.",
    "You may request up to fifteen days of PTO each calendar year without approval once the quota is met.",
    "Remote workers should ensure they have a reliable internet connection and a quiet workspace to maintain\
          productivity.",
    "We cover dental and vision insurance with no copays for in-network providers.",
    "All communications about salary or performance must go through your direct manager, not HR directly.",
    "If you need to take an unpaid leave to care for a sick parent, please submit Form B7 within five days.",
    "The company provides stipends for home office equipment and ergonomic chairs up to two thousand dollars.",
    "Employees must report any work-related injuries immediately to maintain workers compensation coverage.",
    "You can exchange your unused vacation days for a one percent bonus at the end of each fiscal quarter.",
    "Our remote work policy applies only to employees who have been with us for six months or more.",
    "Please remember that all financial documents must be submitted digitally to avoid processing delays.",
    "We prohibit any form of harassment, discrimination, or retaliation against colleagues at any time.",
    "You can bank up to sixty unused vacation days per year if you don't use them by December thirty-first.",
    "The wellness program includes free gym memberships and monthly mental health counseling sessions for active \
        staff.",
]


def generate_content_hash(sentences: Iterable[str]) -> str:
    normalized = [" ".join(unicodedata.normalize("NFC", sentence).split()) for sentence in sentences]

    content = "\n".join(normalized)

    return hashlib.sha256(content.encode("utf-8")).hexdigest()


async def run_ingestion():
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    embedding_vectors = model.encode(inputs=sentences)

    async with session_manager.session() as session:
        logger.info("[Ingestion]: ingesting...")
        logger.info("[Ingestion]: creating HR document for remote work policy..")
        insert_item_stmt = pg_insert(Item).values(
            id=UUID(ITEM_ID), title="Work from home policy", content_hash=generate_content_hash(sentences)
        )
        insert_item_stmt = insert_item_stmt.on_conflict_do_update(
            index_elements=["id"],
            set_={
                "title": insert_item_stmt.excluded.title,
                "content_hash": insert_item_stmt.excluded.content_hash,
            },
        )
        insert_item_stmt = insert_item_stmt.returning(Item)
        item = await session.scalar(insert_item_stmt)

        if not item:
            logger.info("[Ingestion]: failed to create item")
            sys.exit(-1)
            return
        payload: dict[str, list[Vector]] = []
        for actual_sentence, sentence_emb in zip(sentences, embedding_vectors):
            payload.append({"item_id": item.id, "embedding": Vector(sentence_emb), "content": actual_sentence})
        await session.execute(insert(Chunk), payload)
        await session.commit()
        logger.info("[Ingestion]: success..")


if __name__ == "__main__":
    asyncio.run(run_ingestion())
