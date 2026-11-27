from enum import StrEnum

MINIM_L6_V2 = "sentence-transformers/all-MiniLM-L6-v2"
TEXT_EMBEDDING_GEMMA_300M_QAT = "text-embedding-embeddinggemma-300m-qat"


class EmbeddingModel(StrEnum):
    MINI_L6_V2 = "sentence-transformers/all-MiniLM-L6-v2"
    TEXT_EMBEDDING_GEMMA_300M_QAT = "text-embedding-embeddinggemma-300m-qat"


class HybridChunkerTokenizer(StrEnum):
    MINI_L6_V2 = "sentence-transformers/all-MiniLM-L6-v2"


class HfTokenizer(StrEnum):
    EMBEDDING_GEMMA_300M = "google/embeddinggemma-300m"

