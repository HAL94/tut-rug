import asyncio
import hashlib
import logging
import statistics
from enum import StrEnum
from pathlib import Path
from typing import Iterator

from docling.chunking import BaseChunk, HybridChunker
from docling.document_converter import DocumentConverter
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
from pgvector import Vector
from sentence_transformers import SentenceTransformer
from sqlalchemy import delete, insert

from app.core.database import session_manager
from app.core.logging import configure_logging
from app.models import Chunk, Item

# from app.models import Item

configure_logging()

logger = logging.getLogger("Parser")


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME)


class ChunkStrategy(StrEnum):
    HYBRID = "hybrid"
    RECURSIVE = "recursive"


def _compute_file_hash(file_path: Path) -> str:
    """Computes SHA-256 content hash for idempotency (Exercise 4)."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def _file_path(filename: str):
    repo_root = Path(__file__).resolve().parents[3]
    pdf_path = repo_root / "data" / f"{filename}"

    if not pdf_path.is_file() or not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    return pdf_path


def chunk_stats(chunks: list[dict], limit: int = 256) -> dict:
    tok = model.tokenizer
    tokens = [len(tok.encode(c["content"], add_special_tokens=False)) for c in chunks]
    return {
        "chunks": len(tokens),
        "min": min(tokens),
        "median": statistics.median(tokens),
        "max": max(tokens),
        f"over_{limit}": sum(t > limit for t in tokens),  # silently truncated by MiniLM
        "under_30": sum(t < 30 for t in tokens),  # probably too small to be useful
    }


def _process_list_text(chunks_text: list[str]):
    embeddings = model.encode(
        chunks_text,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return [{"content": text, "embedding": emb.tolist()} for text, emb in zip(chunks_text, embeddings)]


def _process_list_base_chunk(chunks: Iterator[BaseChunk], chunker: HybridChunker):
    chunks = list(chunks)

    chunks_to_encode = [chunker.contextualize(chunk) for chunk in chunks]

    embeddings = model.encode(chunks_to_encode, normalize_embeddings=True, batch_size=32)

    parsed_chunks = []
    for chunk, emb in zip(chunks, embeddings):
        # Extract heading path context if available from Docling
        heading_path = " > ".join(chunk.meta.headings) if chunk.meta and chunk.meta.headings else None

        page_no = None
        if chunk.meta and chunk.meta.doc_items:
            if len(chunk.meta.doc_items) > 0 and len(chunk.meta.doc_items[0].prov) > 0:
                page_no = chunk.meta.doc_items[0].prov[0].page_no or None

        parsed_chunks.append(
            {
                "content": chunk.text,
                "heading_path": heading_path,
                "embedding": emb.tolist(),
                "page": page_no,
            }
        )

    return parsed_chunks


def document_process(
    file_path: Path,
    settings: dict | None = None,
    strategy: ChunkStrategy = ChunkStrategy.HYBRID,
):
    converter = DocumentConverter()
    result = converter.convert(str(file_path))
    parsed_doc = result.document

    if strategy == ChunkStrategy.HYBRID:
        # tokenizer=MODEL_NAME, max_tokens=max_tokens
        chunker = HybridChunker(**(settings or {}))
        chunk_iter = chunker.chunk(parsed_doc)
        parsed_chunks = _process_list_base_chunk(chunk_iter, chunker)
    elif strategy == ChunkStrategy.RECURSIVE:
        splitter = RecursiveCharacterTextSplitter.from_language(Language.MARKDOWN, **(settings or {}))
        splitted_text = splitter.split_text(parsed_doc.export_to_markdown(image_placeholder=""))
        parsed_chunks = _process_list_text(splitted_text)
    else:
        raise ValueError(f"Unknown strategy {strategy}")

    return parsed_chunks


async def parser():
    strategy = ChunkStrategy.RECURSIVE
    pdf_path = _file_path("ama_data.pdf")
    file_hash = _compute_file_hash(pdf_path)
    logger.info(f"File: {pdf_path.name} | Hash: {file_hash}")

    async with session_manager.session() as session:
        await session.execute(delete(Chunk))
        await session.execute(delete(Item))
        await session.commit()
        # item_stmt = select(Item).where(Item.content_hash == file_hash, Item.chunk_strategy == strategy)
        # result = await session.execute(item_stmt)
        # item = result.scalar_one_or_none()
        # if item:
        #     logger.info(f"[Hashing]: file hash exists {file_hash}.. no changes. skipping")
        #     return

    # max_tokens = 100
    # settings = {"tokenizer": MODEL_NAME, "max_tokens": max_tokens}
    settings = {"chunk_size": 1000, "chunk_overlap": 100}
    chunks = document_process(pdf_path, settings=settings, strategy=strategy)
    stats = chunk_stats(chunks)

    settings_desc = ", ".join([f"{k}: {v}" for k, v in settings.items()])

    logger.info(f"STATS: strategy {strategy}. Settings: {settings_desc}")
    for key, value in stats.items():
        logger.info(f"{key}: {value}")

    async with session_manager.session() as session:
        item = Item(title="Ask Me Anything", content_hash=file_hash, source="Gitlab", chunk_strategy=strategy.value)
        session.add(item)
        await session.flush()
        item_chunks = []
        for chunk in chunks:
            item_chunks.append(
                dict(
                    item_id=item.id,
                    embedding=Vector(chunk.get("embedding", [])),
                    content=chunk.get("content"),
                    page=chunk.get("page"),
                    chunk_strategy=strategy.value,
                    heading=chunk.get("heading_path"),
                ),
            )
        await session.execute(insert(Chunk), item_chunks)
        await session.commit()


if __name__ == "__main__":
    asyncio.run(parser())
