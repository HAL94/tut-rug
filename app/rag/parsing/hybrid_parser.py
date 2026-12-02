import logging

from docling_core.types.doc import DoclingDocument

from app.constants.chunk_strategies import ChunkStrategy
from app.rag.domain.models import EmbeddingModel
from app.rag.parsing.helpers import (
    process_embedding_chunks,
    resolve_model_caller,
    resolve_model_kwargs,
    resolve_parser,
)

logger = logging.getLogger("HybridParser")
logger.setLevel(logging.INFO)


async def process_docling_document(
    parsed_doc: DoclingDocument, model: EmbeddingModel, max_tokens: int = 100, model_kwargs: dict = {}
):
    parser = resolve_parser(model, ChunkStrategy.HYBRID, max_tokens=max_tokens)
    model_caller = resolve_model_caller(model)
    model_config = resolve_model_kwargs(model, **model_kwargs)
    chunks = parser.chunk(parsed_doc)
    chunks = list(chunks)

    chunks_to_encode = [parser.contextualize(chunk) for chunk in chunks]

    logger.info(f"Embedding model: {model}, call config: {model_config}, parser config: max_tokens={max_tokens}")

    embeddings = await model_caller(chunks_to_encode, **model_config)

    parsed_chunks = process_embedding_chunks(chunks, embeddings)
    return parsed_chunks
