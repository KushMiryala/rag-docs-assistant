"""Dense retriever over embedded chunks with cosine similarity.

Same interface as the TF-IDF Retriever (init with chunks, search(query, k)),
so the CLI and the eval can swap retrievers and compare hit@k directly.
"""
from .embeddings import HashingEmbedder, cosine


class EmbeddingRetriever:
    def __init__(self, chunks, embedder=None):
        self.embedder = embedder or HashingEmbedder()
        self.chunks = list(chunks)
        self.vecs = [self.embedder(c.text) for c in self.chunks]

    def search(self, query: str, k: int = 3):
        q = self.embedder(query)
        scored = [(cosine(q, v), chunk) for chunk, v in zip(self.chunks, self.vecs)]
        scored = [(s, c) for s, c in scored if s > 0]
        scored.sort(key=lambda x: -x[0])
        return scored[:k]
