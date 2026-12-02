from enum import StrEnum

MINIM_L6_V2 = "sentence-transformers/all-MiniLM-L6-v2"
TEXT_EMBEDDING_GEMMA_300M_QAT = "text-embedding-embeddinggemma-300m-qat"


class EmbeddingModel(StrEnum):
    MINI_L6_V2 = "sentence-transformers/all-MiniLM-L6-v2"
    TEXT_EMBEDDING_GEMMA_300M_QAT = "text-embedding-embeddinggemma-300m-qat"
    TEXT_EMBEDDING_NOMIC = "text-embedding-nomic-embed-text-v1.5"


class HybridChunkerTokenizer(StrEnum):
    MINI_L6_V2 = "sentence-transformers/all-MiniLM-L6-v2"


class HfTokenizer(StrEnum):
    EMBEDDING_GEMMA_300M = "google/embeddinggemma-300m"
    TEXT_EMBEDDING_NOMIC = "nomic-ai/nomic-embed-text-v1.5"
