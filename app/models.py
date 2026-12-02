import uuid

from pgvector.sqlalchemy import Vector
from sqlalchemy import UUID, Computed, ForeignKey, Index, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database.base import Base


class Item(Base):
    __tablename__ = "items"

    id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    title: Mapped[str] = mapped_column()
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    source: Mapped[str] = mapped_column(String(128), nullable=True)
    chunk_strategy: Mapped[str] = mapped_column(nullable=True)
    chunks: Mapped[list["Chunk"]] = relationship(back_populates="item", cascade="all, delete-orphan")
    department: Mapped[str] = mapped_column(String(128), nullable=True)
    category: Mapped[str] = mapped_column(String(128), nullable=True)

    __table_args__ = (UniqueConstraint("content_hash", "chunk_strategy", name="uq_content_hash_chunk_strategy"),)


class Chunk(Base):
    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    item_id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("items.id"), nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(768))
    content: Mapped[str] = mapped_column(String)
    heading: Mapped[str] = mapped_column(String, nullable=True)
    page: Mapped[int] = mapped_column(nullable=True)
    chunk_strategy: Mapped[str] = mapped_column(nullable=True)
    tsv: Mapped[str] = mapped_column(
        TSVECTOR,
        Computed(
            """
                setweight(to_tsvector('english', coalesce(heading, '')), 'A') ||
                setweight(to_tsvector('english', coalesce(content, '')), 'B')
            """,
            persisted=True,
        ),
        nullable=True,
    )

    item: Mapped[Item] = relationship(back_populates="chunks")

    __table_args__ = (
        Index("ix_documents_search_vector", tsv, postgresql_using="gin"),
        Index(
            "chunks_bm25_idx",
            "id",
            "content",
            postgresql_using="paradedb",
            postgresql_with={"key_field": "id"},
        ),
        Index(
            "ix_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={
                "embedding": "vector_cosine_ops",
            },
            postgresql_with={
                "m": 16,
                "ef_construction": 64,
            },
        ),
    )
