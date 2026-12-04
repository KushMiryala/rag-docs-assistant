"""TF-IDF retriever with cosine similarity. No dependencies."""
import math
import re
from collections import Counter

STOP = {"the", "a", "an", "of", "to", "and", "in", "is", "for", "on", "with", "it", "this", "that", "are", "be", "as", "at", "by", "or"}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


class Retriever:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        docs = [Counter(tokenize(c.text)) for c in self.chunks]
        df = Counter(t for d in docs for t in d)
        n = max(len(docs), 1)
        self.idf = {t: math.log((1 + n) / (1 + f)) + 1 for t, f in df.items()}
        self.vecs = [self._weigh(d) for d in docs]

    def _weigh(self, counts):
        v = {t: (1 + math.log(c)) * self.idf.get(t, 0.0) for t, c in counts.items() if t in self.idf}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def search(self, query: str, k: int = 3):
        q = self._weigh(Counter(tokenize(query)))
        scored = []
        for chunk, vec in zip(self.chunks, self.vecs):
            s = sum(w * vec.get(t, 0.0) for t, w in q.items())
            if s > 0:
                scored.append((s, chunk))
        scored.sort(key=lambda x: -x[0])
        return scored[:k]
