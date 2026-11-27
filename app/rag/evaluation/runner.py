import inspect
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Awaitable, Callable

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.constants.sim_methods import SimMethod
from app.core.database import session_manager
from app.rag.evaluation.set import evaluation_set

# Adjust these imports to your project structure
# from app.models import Chunk, Item

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────

TOP_K = 5
SIMILARITY_THRESHOLD = 0.80
EXPERIMENT_NAME = "baseline_v1"

EmbedQuery = Callable[[str], list[float] | Awaitable[list[float]]]


async def _embed_query(embed_query: EmbedQuery, question: str) -> list[float]:
    """Support sync/async embedding callables and return one flat vector."""
    result = embed_query([question])
    if inspect.isawaitable(result):
        result = await result

    if result and isinstance(result[0], list):
        result = result[0]

    if not result:
        raise ValueError("Embedding service returned an empty vector")

    if not all(isinstance(value, (int, float)) for value in result):
        raise TypeError("Embedding result must be a flat list of numbers")

    return [float(value) for value in result]


# ──────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────


def calculate_retrieval_metrics(
    retrieved_ids: list[int],
    relevant_ids: list[int],
    k: int,
) -> dict:
    """
    Calculates retrieval metrics against manually labeled relevant chunk IDs.

    Precision@K = relevant retrieved / K
    Recall@K    = relevant retrieved / total relevant
    MRR         = 1 / rank of first relevant chunk
    """

    retrieved_at_k = retrieved_ids[:k]
    relevant_set = set(relevant_ids)

    hits = [chunk_id for chunk_id in retrieved_at_k if chunk_id in relevant_set]

    precision = len(hits) / k if k else 0.0

    recall = len(set(hits)) / len(relevant_set) if relevant_set else None

    first_relevant_rank = next(
        (rank for rank, chunk_id in enumerate(retrieved_at_k, start=1) if chunk_id in relevant_set),
        None,
    )

    mrr = 1 / first_relevant_rank if first_relevant_rank is not None else 0.0

    return {
        "precision_at_k": round(precision, 4),
        "recall_at_k": round(recall, 4) if recall is not None else None,
        "first_relevant_rank": first_relevant_rank,
        "reciprocal_rank": round(mrr, 4),
        "hits": len(hits)
    }


# ──────────────────────────────────────────────
# Retrieval
# ──────────────────────────────────────────────


async def retrieve_chunks(
    session: AsyncSession,
    question: str,
    embed_query: EmbedQuery,
    k: int = TOP_K,
) -> list[dict]:
    """Retrieves top-k chunks from a single document."""
    query_embedding = await _embed_query(embed_query, question)

    stmt = text(f"""
        SELECT
            chunks.id,
            chunks.content,
            chunks.heading,
            items.title AS document_title,
            items.source,
            1 - (chunks.embedding {SimMethod.COSINE.value} :query_embedding) AS similarity
        FROM chunks
        JOIN items ON chunks.item_id = items.id
        ORDER BY chunks.embedding {SimMethod.COSINE.value} :query_embedding
        LIMIT :top_k
    """)

    result = await session.execute(stmt, {"query_embedding": json.dumps(query_embedding), "top_k": k})
    rows = result.all()

    return [
        {
            "chunk_id": row.id,
            "content": row.content,
            "heading": row.heading,
            "document_title": row.document_title,
            "source": row.source,
            "similarity": round(float(row.similarity), 4),
        }
        for row in rows
    ]


# ──────────────────────────────────────────────
# Evaluate one question
# ──────────────────────────────────────────────


async def evaluate_question(
    session: AsyncSession,
    test_case: dict,
    embed_query: EmbedQuery,
    k: int = TOP_K,
    threshold: float = SIMILARITY_THRESHOLD,
) -> dict:

    retrieved = await retrieve_chunks(
        session=session,
        question=test_case["question"],
        embed_query=embed_query,
        k=k,
    )

    retrieved_ids = [result["chunk_id"] for result in retrieved]

    scores = [result["similarity"] for result in retrieved]

    top_similarity = scores[0] if scores else None

    result = {
        "id": test_case["id"],
        "question": test_case["question"],
        "category": test_case["category"],
        "answerable": test_case["answerable"],
        "relevant_chunk_ids": test_case["relevant_chunk_ids"],
        "retrieved_chunks": retrieved,
        "top_similarity": top_similarity,
        "passed_threshold": (top_similarity >= threshold if top_similarity is not None else False),
    }
    # Answerable tests require verified relevant chunk labels
    if test_case["answerable"]:
        if not test_case["relevant_chunk_ids"]:
            result["label_status"] = "missing_ground_truth"
            result["metrics"] = None
        else:
            result["label_status"] = "verified"
            result["metrics"] = calculate_retrieval_metrics(
                retrieved_ids=retrieved_ids,
                relevant_ids=test_case["relevant_chunk_ids"],
                k=k,
            )

    # Unanswerable tests are evaluated against threshold-based retrieval
    else:
        result["label_status"] = "unanswerable_test"
        result["metrics"] = {
            "false_positive": result["passed_threshold"],
            "abstained": not result["passed_threshold"],
        }

    return result


# ──────────────────────────────────────────────
# Evaluate dataset
# ──────────────────────────────────────────────


async def run_evaluation(
    session: AsyncSession,
    dataset: list[dict],
    embed_query: EmbedQuery,
    k: int = TOP_K,
    threshold: float = SIMILARITY_THRESHOLD,
) -> list[dict]:

    results = []

    for test_case in dataset:
        result = await evaluate_question(
            session=session,
            test_case=test_case,
            embed_query=embed_query,
            k=k,
            threshold=threshold,
        )

        results.append(result)

        metrics = result["metrics"]

        if result["answerable"] and metrics:
            print(
                f"{result['id']} | "
                f"Recall@{k}: {metrics['recall_at_k']} | "
                f"MRR: {metrics['reciprocal_rank']} | "
                f"First relevant rank: {metrics['first_relevant_rank']}"
            )
        elif not result["answerable"]:
            print(f"{result['id']} | Unanswerable | False positive: {metrics['false_positive']}")
        else:
            print(f"{result['id']} | Ground-truth chunk IDs are missing")

    return results


# ──────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────


def summarize_results(
    results: list[dict],
    k: int = TOP_K,
) -> dict:

    answerable_results = [r for r in results if r["answerable"] and r["metrics"] is not None]

    unanswerable_results = [r for r in results if not r["answerable"]]

    recalls = [r["metrics"]["recall_at_k"] for r in answerable_results]

    mrr_values = [r["metrics"]["reciprocal_rank"] for r in answerable_results]

    precisions = [r["metrics"]["precision_at_k"] for r in answerable_results]

    false_positives = [r["metrics"]["false_positive"] for r in unanswerable_results]

    def mean(values):
        return round(sum(values) / len(values), 4) if values else None

    return {
        "experiment": EXPERIMENT_NAME,
        "top_k": k,
        "answerable_count": len(answerable_results),
        "unanswerable_count": len(unanswerable_results),
        f"mean_recall_at_{k}": mean(recalls),
        f"mean_precision_at_{k}": mean(precisions),
        "mean_mrr": mean(mrr_values),
        "unanswerable_false_positive_rate": mean([int(value) for value in false_positives]),
    }


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────


async def eval_documents(embed_query: EmbedQuery):
    async with session_manager.session() as session:
        results = await run_evaluation(
            session=session,
            dataset=evaluation_set,
            embed_query=embed_query,
            k=TOP_K,
            threshold=SIMILARITY_THRESHOLD,
        )

    summary = summarize_results(results, k=TOP_K)

    report = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "experiment": EXPERIMENT_NAME,
        "config": {
            "top_k": TOP_K,
            "similarity_threshold": SIMILARITY_THRESHOLD,
            "metric": "cosine_similarity",
        },
        "summary": summary,
        "results": results,
    }

    output_dir = Path(__file__).parent / Path("evaluation_results")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{EXPERIMENT_NAME}.json"

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n── Summary ──")
    print(json.dumps(summary, indent=2))

    print(f"\nReport saved to: {output_file}")
