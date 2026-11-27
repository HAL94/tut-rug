def mrr(ranks: list[int | None]) -> float:
    return sum(1 / r for r in ranks if r) / len(ranks)


def hit_at_k(ranks: list[int | None], k: int = 3) -> float:
    return sum(1 for r in ranks if r and r <= k) / len(ranks)
