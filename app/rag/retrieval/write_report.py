import logging
import os
from pathlib import Path

from app.constants.sim_methods import SimMethod
from app.core.logging import configure_logging
from app.rag.reporting.md_report import heading_1, markdown_cell, table_columns, table_divider
from app.rag.reporting.statistics import hit_at_k, mrr

configure_logging(logging.INFO)

logger = logging.getLogger("QueryReport")


def evaluate_query_answer(must_contain: list[str] | None, top_chunks: list[tuple], answerable: bool) -> dict:
    if not top_chunks or not answerable:
        return {"rank": None, "top_score": None, "content": None, "hit_score": None}
    top_score = top_chunks[0][1]
    if must_contain is None:
        return {"rank": None, "top_score": top_score, "content": top_chunks[0][0], "hit_score": None}
    for rank, (chunk_text, score) in enumerate(top_chunks, 1):
        if all(s.lower() in chunk_text.lower() for s in must_contain):
            return {"rank": rank, "top_score": top_score, "hit_score": score, "content": chunk_text[:150]}
    return {"rank": None, "top_score": top_score, "hit_score": None, "content": top_chunks[0][0]}


def write_eval_report(
    results: list[dict[str, str | int | float | None]],
    ranks,
    strategy: str,
    distance_method: SimMethod,
    model_name: str | None = None,
) -> Path:
    base_dir = Path(__file__).resolve().parents[2] / "eval"
    os.makedirs(base_dir, exist_ok=True)
    report_path = base_dir / "retrieval_eval.md"
    lines = [
        f"{heading_1('Evaluation 1')}",
        "",
        f"- Strategy: {strategy}.",
        f'- Model Name: "{model_name}."',
        "",
    ]

    for index, result in enumerate(results, 1):
        lines.extend(
            [
                f"## Query {index}",
                str(result["query"]),
                f"{table_columns('Property', 'Value')}",
                f"{table_divider(2)}",
                f"| rank: | {markdown_cell(result['rank'])} |",
                f"| top_score: | {markdown_cell(result['top_score'])} |",
                f"| hit_score: | {markdown_cell(result['hit_score'])} |",
                f"| content: | {markdown_cell(result['content'])} |",
                f"| distance_method: | {distance_method.value} |",
                "",
            ]
        )

    ranking_lines = [
        f"{heading_1('Query Rankings')}",
        "",
        f"{table_columns('Query', 'Rank', 'Reciprocal rank (1/rank)')}",
        f"{table_divider(3)}",
    ]
    for result, rank in zip(results, ranks):
        ranking_lines.extend(
            [
                f"| {markdown_cell(str(result['query']))} "
                f"| {markdown_cell(rank)} "
                f"| {markdown_cell(1 / rank if rank else 0)} |",
            ]
        )

    k = 3
    ranks_filtered = [rank for rank, result in zip(ranks, results) if result.get("answerable")]
    logger.info(f"[Evaluation]: number of answeable {len(ranks_filtered)}")
    got_hit, got_mrr = (
        hit_at_k(ranks_filtered, k),
        mrr(ranks_filtered),
    )
    ranking_lines.extend([f"MRR: {got_mrr}. Hit@{k}: {got_hit}"])

    ranking_txt = "\n".join(ranking_lines)
    eval_text = "\n".join(lines)
    report_text = eval_text + "\n\n" + ranking_txt

    report_path.write_text(report_text, encoding="utf-8")
    logger.info("Evaluation report written to %s", report_path)
    return report_path
