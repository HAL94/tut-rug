import asyncio
import logging
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    HeadingHierarchyOptions,
    PdfPipelineOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from pgvector import Vector
from sqlalchemy import insert

from app.constants.chunk_strategies import ChunkStrategy
from app.core.database import session_manager
from app.core.logging import configure_logging
from app.models import Chunk, Item
from app.rag.domain.models import EmbeddingModel
from app.rag.domain.source import DataSource
from app.rag.evaluation.set import DOCUMENTS
from app.rag.parsing import hybrid_parser, recursive_parser
from app.rag.parsing.helpers import (
    compute_file_hash,
    get_file_path,
    reset_db,
)

configure_logging()

logger = logging.getLogger("Parser")

MAX_TOKENS = 1000
STRATEGY = ChunkStrategy.HYBRID
MODEL = EmbeddingModel.TEXT_EMBEDDING_GEMMA_300M_QAT


async def document_process(
    file_path: Path,
    model: EmbeddingModel,
    strategy: ChunkStrategy = ChunkStrategy.HYBRID,
):
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = False
    pipeline_options.do_table_structure = False
    pipeline_options.heading_hierarchy_options = HeadingHierarchyOptions(enabled=True)

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )
    result = converter.convert(str(file_path))
    parsed_doc = result.document
    model_kwargs = {}
    if strategy == ChunkStrategy.HYBRID:
        parsed_chunks = await hybrid_parser.process_docling_document(
            parsed_doc, model, max_tokens=MAX_TOKENS, model_kwargs=model_kwargs
        )
    elif strategy == ChunkStrategy.RECURSIVE:
        parsed_chunks = await recursive_parser.process_docling_document(parsed_doc, model, model_kwargs=model_kwargs)
    else:
        raise ValueError(f"Unknown strategy {strategy}")

    return parsed_chunks


async def parser(file_ls: list[DataSource], model: EmbeddingModel, strategy: ChunkStrategy = ChunkStrategy.HYBRID):
    await reset_db()
    logger.info(f"Parsing Settings; Model: {MODEL}, Strategy: {STRATEGY}, Max Tokens (chunking): {MAX_TOKENS}")

    for source in file_ls:
        pdf_path = get_file_path(source.file_name)
        file_hash = compute_file_hash(pdf_path)
        logger.info(f"File: {pdf_path.name} | Hash: {file_hash}")

        chunks = await document_process(pdf_path, model=model, strategy=strategy)
        async with session_manager.session() as session:
            item = Item(
                title=pdf_path.name,
                content_hash=file_hash,
                source=source.source_url,
                chunk_strategy=strategy.value,
                department=source.department,
                category=source.category,
            )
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
    asyncio.run(parser(DOCUMENTS, model=MODEL, strategy=STRATEGY))
