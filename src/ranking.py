"""Full-gallery metrics for one labeled image per query."""
from statistics import mean


def evaluate(ranks: list[int], gallery_size: int) -> dict[str, float]:
    if not ranks or any(type(r) is not int or not 1 <= r <= gallery_size for r in ranks):
        raise ValueError("Expected one-based ranks within the gallery")
    scores = {f"recall@{k}": mean(int(r <= k) for r in ranks) for k in (1, 5, 10)}
    scores["mrr"] = mean(1 / r for r in ranks)
    return scores


def evaluate_gallery(queries, catalog, search):
    """Evaluate eligible queries against one fixed gallery, breaking ties by name."""
    if not catalog:
        raise ValueError("Empty gallery")
    ranked, blocked = [], 0
    seen = set()
    for query_id, text, target in queries:
        if not query_id or query_id in seen or not text.strip():
            raise ValueError("Expected unique query IDs and nonempty text")
        seen.add(query_id)
        hit, scores = search(text, catalog)
        if hit.blocked:
            blocked += 1
            continue
        if target not in catalog or scores.keys() != catalog.keys():
            raise ValueError("Incomplete gallery or missing target")
        order = sorted(scores, key=lambda key: (-scores[key], key))
        ranked.append(order.index(target) + 1)
    return {"eligible": len(ranked), "blocked": blocked, "gallery": len(catalog),
            **evaluate(ranked, len(catalog))}
