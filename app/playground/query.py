import asyncio
import json
import logging
from enum import StrEnum
from pathlib import Path

from sentence_transformers import SentenceTransformer
from sqlalchemy import text

from app.core.database import session_manager
from app.core.logging import configure_logging

configure_logging(logging.INFO)

logger = logging.getLogger("Query")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TOKENS = None  # 100
CHUNK_SIZE = 800


class SimMethod(StrEnum):
    COSINE = "<=>"
    L2 = "<->"
    INNER = "<#>"


questions = [
    {"q": "How often is the CEO AMA held? ", "must_contain": ["Monthly"], "answerable": True},
    {"q": "Who moderates AMAs?", "must_contain": ["EBA Team", "moderate"], "answerable": True},
    {"q": "Can my family attend an AMA?", "must_contain": ["family and friends"], "answerable": True},
    {"q": "Who is the DRI for the CEO AMA?", "must_contain": ["EBA to CEO"], "answerable": True},
    {"q": "What's the best pizza in town?", "must_contain": None, "answerable": False},
]


def evaluate(must_contain: list[str] | None, top_chunks: list[tuple]) -> dict:
    top_score = top_chunks[0][1]
    if must_contain is None:
        return {"rank": None, "top_score": top_score, "content": top_chunks[0][0], "hit_score": None}
    for rank, (chunk_text, score) in enumerate(top_chunks, 1):
        if all(s.lower() in chunk_text.lower() for s in must_contain):
            return {"rank": rank, "top_score": top_score, "hit_score": score, "content": chunk_text[:150]}
    return {"rank": None, "top_score": top_score, "hit_score": None, "content": top_chunks[0][0]}


def mrr(ranks: list[int | None]) -> float:
    return sum(1 / r for r in ranks if r) / len(ranks)


def hit_at_k(ranks: list[int | None], k: int = 3) -> float:
    return sum(1 for r in ranks if r and r <= k) / len(ranks)


def _markdown_cell(value: str | int | float | None) -> str:
    if value is None:
        return "None"
    return str(value).replace("|", r"\|").replace("\n", "<br>")


def write_eval_report(
    results: list[dict[str, str | int | float | None]],
    ranks,
    strategy: str,
    distance_method: SimMethod,
) -> Path:
    report_path = Path(__file__).resolve().parents[1] / "eval.md"
    # report_path = Path(os.environ.get("EVAL_REPORT_PATH", str(default_report_path)))
    lines = [
        "# Evaluation 1",
        "",
        f"Strategy: {strategy} chunker from docling",
        f"Max tokens: {MAX_TOKENS}",
        f"Chunk Size: {CHUNK_SIZE}",
        f'Model Name: "{MODEL_NAME}"',
        "",
    ]

    for index, result in enumerate(results, 1):
        lines.extend(
            [
                f"## Query {index}",
                str(result["query"]),
                "| Property | Value |",
                "| :--- | :--- |",
                f"| rank: | {_markdown_cell(result['rank'])} |",
                f"| top_score: | {_markdown_cell(result['top_score'])} |",
                f"| hit_score: | {_markdown_cell(result['hit_score'])} |",
                f"| content: | {_markdown_cell(result['content'])} |",
                f"| distance_method: | {distance_method.value} |",
                "",
            ]
        )

    ranking_lines = [
        "# Query Rankings",
        "",
        "| Query | Rank | Reciprocal rank (1/rank) |",
        "| :--- | :--- | :--- |",
    ]
    for result, rank in zip(results, ranks):
        ranking_lines.extend(
            [
                f"| {_markdown_cell(str(result['query']))} "
                f"| {_markdown_cell(rank)} "
                f"| {_markdown_cell(1 / rank if rank else 0)} |",
            ]
        )

    k = 3
    ranks_filtered = [rank for rank, result in zip(ranks, results) if result.get("answerable")]
    got_hit, got_mrr = (
        hit_at_k(ranks_filtered, k),
        mrr(ranks_filtered),
    )
    ranking_lines.extend([f"MRR: {got_mrr}. Top {k} MRR: {got_hit}"])

    ranking_txt = "\n".join(ranking_lines)
    eval_text = "\n".join(lines)
    report_text = eval_text + "\n\n" + ranking_txt

    report_path.write_text(report_text, encoding="utf-8")
    logger.info("Evaluation report written to %s", report_path)
    return report_path


async def run_input_check(strategy="hybrid"):
    model = SentenceTransformer(MODEL_NAME)
    queries = [item.get("q", "") for item in questions]

    embedding_vector = model.encode(inputs=queries)

    sim_method = SimMethod.COSINE
    evaluation_results: list[dict[str, str | int | float | None]] = []
    ranks = []
    async with session_manager.session() as session:
        for question, embeddings in zip(questions, embedding_vector):
            result_cursor = await session.execute(
                text(f"""
                    SELECT
                        id,
                        content,
                        1 - (embedding {sim_method.value} :user_query_emb) AS similarity_score
                    FROM chunks
                    WHERE chunk_strategy = :strategy
                    ORDER BY embedding {sim_method.value} :user_query_emb
                    LIMIT 5;
                """),
                {"user_query_emb": json.dumps(embeddings.flatten().tolist()), "strategy": strategy},
            )
            result = result_cursor.all()
            logger.info(f"[Distance Method]: {sim_method}")
            logger.info("[Query]: %s", question.get("q"))
            for item_result in result:
                logger.info(f"[Item]: {item_result}")
            result_set = [(item[1], item[2]) for item in result]
            evaluation_res = evaluate(question.get("must_contain"), result_set)
            ranks.append(evaluation_res.get("rank"))
            evaluation_results.append(
                {
                    "query": question.get("q", "").strip(),
                    "answerable": question.get("answerable", True),
                    **evaluation_res,
                }
            )
            for k, v in evaluation_res.items():
                logger.info(f"[Evaluation]: {k}, {v}")

    write_eval_report(evaluation_results, ranks, strategy, sim_method)


if __name__ == "__main__":
    strategy = "recursive"
    asyncio.run(run_input_check(strategy))
