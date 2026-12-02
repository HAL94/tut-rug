import logging

from docling_core.types.doc import DoclingDocument
from langchain_text_splitters import Language, MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from app.rag.domain.models import EmbeddingModel
from app.rag.parsing.helpers import resolve_model_caller, resolve_model_kwargs

logger = logging.getLogger("RecursiveParser")
logger.setLevel(logging.INFO)


def create_recursive_md_parser(chunk_size: int = 1000, chunk_overlap: int = 100):
    settings = {"chunk_size": chunk_size, "chunk_overlap": chunk_overlap}
    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
        ("####", "Header 4"),
    ]
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=True,
    )
    text_splitter = RecursiveCharacterTextSplitter.from_language(Language.MARKDOWN, **settings)

    return md_splitter, text_splitter


async def process_docling_document(parsed_doc: DoclingDocument, model: EmbeddingModel, model_kwargs: dict = {}):
    md_splitter, text_splitter = create_recursive_md_parser()
    md_header_splits = md_splitter.split_text(parsed_doc.export_to_markdown(image_placeholder=""))
    splitted_text = text_splitter.split_text("\n".join([section.page_content for section in md_header_splits]))

    model_caller = resolve_model_caller(model)
    model_kwargs = resolve_model_kwargs(model, **model_kwargs)

    embeddings = await model_caller(splitted_text, **model_kwargs)
    parsed_chunks = []
    for text, doc, emb in zip(splitted_text, md_header_splits, embeddings):
        heading_path = [
            doc.metadata[key] for key in ["Header 1", "Header 2", "Header 3", "Header 4"] if key in doc.metadata
        ]
        parsed_chunks.append({"content": text, "embedding": emb, "heading_path": " > ".join(heading_path)})

    return parsed_chunks


# def process_docling_document(docling_document: DoclingDocument, model: SentenceTransformer, batch_size: int = 32):
#     settings = {"chunk_size": 1000, "chunk_overlap": 100}
#     # splitter = RecursiveCharacterTextSplitter.from_language(Language.MARKDOWN, **settings)
#     headers_to_split_on = [
#         ("#", "Header 1"),
#         ("##", "Header 2"),
#         ("###", "Header 3"),
#         ("####", "Header 4"),
#     ]
#     md_splitter = MarkdownHeaderTextSplitter(
#         headers_to_split_on=headers_to_split_on,
#         strip_headers=True,
#     )
#     md_header_splits = md_splitter.split_text(docling_document.export_to_markdown(image_placeholder=""))
#     text_splitter = RecursiveCharacterTextSplitter.from_language(Language.MARKDOWN, **settings)
#     splitted_text = text_splitter.split_text("\n".join([section.page_content for section in md_header_splits]))

#     embeddings = model.encode(
#         splitted_text,
#         batch_size=batch_size,
#         normalize_embeddings=True,
#         show_progress_bar=False,
#     )
#     parsed_chunks = []

#     for text, doc, emb in zip(splitted_text, md_header_splits, embeddings):
#         heading_path = [
#             doc.metadata[key] for key in ["Header 1", "Header 2", "Header 3", "Header 4"] if key in doc.metadata
#         ]
#         parsed_chunks.append({"content": text, "embedding": emb.tolist(), "heading_path": " > ".join(heading_path)})

#     return parsed_chunks, settings
