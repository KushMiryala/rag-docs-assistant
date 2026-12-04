"""Retrieval eval: for each (question, expected_source) pair, is the source in the top k?"""


def hit_rate(retriever, cases, k: int = 3) -> dict:
    hits, mrr = 0, 0.0
    for q, expected in cases:
        ranked = [c.source for _, c in retriever.search(q, k)]
        if expected in ranked:
            hits += 1
            mrr += 1 / (ranked.index(expected) + 1)
    n = max(len(cases), 1)
    return {"cases": len(cases), f"hit@{k}": round(hits / n, 3), "mrr": round(mrr / n, 3)}
