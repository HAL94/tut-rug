from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import (
    HuggingFaceTokenizer,
)
from transformers import AutoTokenizer

from app.rag.domain.models import HfTokenizer, HybridChunkerTokenizer


def create_gemma_tokenizer_300m(*, max_tokens: int = 1800):
    hf_tokenizer = AutoTokenizer.from_pretrained(HfTokenizer.EMBEDDING_GEMMA_300M)
    return HuggingFaceTokenizer(tokenizer=hf_tokenizer, max_tokens=max_tokens)

def create_nomic_tokenizer(*, max_tokens: int = 1800):
    hf_tokenizer = AutoTokenizer.from_pretrained(HfTokenizer.TEXT_EMBEDDING_NOMIC)
    return HuggingFaceTokenizer(tokenizer=hf_tokenizer, max_tokens=max_tokens)

def create_hybrid_chunker(*, tokenizer: HybridChunkerTokenizer, max_tokens: int):
    return HybridChunker(tokenizer=tokenizer, max_tokens=max_tokens)
