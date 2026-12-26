"""Full-gallery metrics for one labeled image per query."""
from statistics import mean


def evaluate(ranks: list[int], gallery_size: int) -> dict[str, float]:
    if not ranks or any(type(r) is not int or not 1 <= r <= gallery_size for r in ranks):
        raise ValueError("Expected one-based ranks within the gallery")
    scores = {f"recall@{k}": mean(int(r <= k) for r in ranks) for k in (1, 5, 10)}
    scores["mrr"] = mean(1 / r for r in ranks)
    return scores
