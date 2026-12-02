import hashlib
from pathlib import Path

from sentence_transformers import SentenceTransformer
from sqlalchemy import delete

from app.constants.chunk_strategies import ChunkStrategy
from app.core.database import session_manager
from app.models import Chunk, Item
from app.rag.domain.models import EmbeddingModel, HybridChunkerTokenizer
from app.rag.embedding_client.openai import embed_texts_async
from app.rag.tokenizer.hf import create_gemma_tokenizer_300m, create_hybrid_chunker, create_nomic_tokenizer


def compute_file_hash(file_path: Path) -> str:
    """Compute a SHA-256 content hash for idempotency."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as file:
        for byte_block in iter(lambda: file.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


async def reset_db() -> None:
    """Delete all chunks and items from the database."""
    async with session_manager.session() as session:
        await session.execute(delete(Chunk))
        await session.execute(delete(Item))
        await session.commit()


def get_file_path(filename: str) -> Path:
    """Resolve a file in the project's data directory."""
    repo_root = Path(__file__).resolve().parents[3]
    file_path = repo_root / "data" / filename

    if not file_path.is_file():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    return file_path


def resolve_model_caller(chosen_model: EmbeddingModel):
    async def model_embedder(chunks: list[str], *args, **kwargs):
        if chosen_model == EmbeddingModel.MINI_L6_V2:
            model = SentenceTransformer(chosen_model.value)
            return model.encode(chunks, *args, **kwargs)
        elif chosen_model == EmbeddingModel.TEXT_EMBEDDING_GEMMA_300M_QAT:
            return await embed_texts_async(chunks, chosen_model.value, *args, **kwargs)
        elif chosen_model == EmbeddingModel.TEXT_EMBEDDING_NOMIC:
            return await embed_texts_async(chunks, chosen_model.value, *args, **kwargs)

    return model_embedder


def resolve_model_kwargs(model: EmbeddingModel, **kwargs):
    if model == EmbeddingModel.TEXT_EMBEDDING_GEMMA_300M_QAT:
        return resolve_gemma_300m(**kwargs)
    elif model == EmbeddingModel.MINI_L6_V2:
        return resolve_mini_l6_v2_kwargs(**kwargs)
    elif model == EmbeddingModel.TEXT_EMBEDDING_NOMIC:
        return resolve_nomic(**kwargs)


def resolve_mini_l6_v2_kwargs(batch_size: int = 32, normalized_embeddings: bool = True):
    return {"batch_size": batch_size, "normalize_embeddings": normalized_embeddings}


def resolve_gemma_300m(batch_size: int = 32):
    return {"batch_size": batch_size}


def resolve_nomic(batch_size: int = 32):
    return {"batch_size": batch_size}


def create_text_splitter(chunk_size: int = 1000, chunk_overlap: int = 100):
    pass


def resolve_parser(chosen_model: EmbeddingModel, strategy: ChunkStrategy, **kwargs):
    if strategy == ChunkStrategy.HYBRID:
        return create_hybrid_chunker(**resolve_parser_settings(chosen_model, **kwargs))
    elif strategy == ChunkStrategy.RECURSIVE:
        return create_text_splitter()


def resolve_parser_settings(chosen_model: EmbeddingModel, max_tokens: int):
    if chosen_model == EmbeddingModel.MINI_L6_V2:
        return {"tokenizer": HybridChunkerTokenizer.MINI_L6_V2.value, "max_tokens": max_tokens}
    elif chosen_model == EmbeddingModel.TEXT_EMBEDDING_GEMMA_300M_QAT:
        return {"tokenizer": create_gemma_tokenizer_300m(max_tokens=max_tokens), "max_tokens": max_tokens}
    elif chosen_model == EmbeddingModel.TEXT_EMBEDDING_NOMIC:
        return {"tokenizer": create_nomic_tokenizer(max_tokens=max_tokens), "max_tokens": max_tokens}


def process_embedding_chunks(chunks: list[dict], embeddings: list[list[float]]):
    parsed_chunks = []
    for chunk, emb in zip(chunks, embeddings):
        heading_path = " > ".join(chunk.meta.headings) if chunk.meta and chunk.meta.headings else None
        page_no = None
        if chunk.meta and chunk.meta.doc_items:
            if len(chunk.meta.doc_items) > 0 and len(chunk.meta.doc_items[0].prov) > 0:
                page_no = chunk.meta.doc_items[0].prov[0].page_no or None

        flattened_emb = emb.tolist() if hasattr(emb, "tolist") else emb
        parsed_chunks.append(
            {
                "content": chunk.text,
                "heading_path": heading_path,
                "embedding": flattened_emb,
                "page": page_no,
            }
        )

    return parsed_chunks
