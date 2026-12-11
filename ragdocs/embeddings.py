"""Embedding providers. An embedder is any callable str -> list[float].

HashingEmbedder runs fully offline (deterministic token hashing, no
dependencies); openai_compatible_embedder uses any OpenAI-compatible
embeddings endpoint for semantic vectors.
"""
import hashlib
import json
import math
import os
import urllib.request
from collections import Counter

from .retriever import tokenize


def normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


class HashingEmbedder:
    """Bag-of-words embedding into a fixed-dim space via token hashing.

    Not semantic, but shared tokens always add positive weight, so it captures
    exact-token overlap without an API and the retriever interface and eval
    can be exercised fully offline.
    """

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def __call__(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token, count in Counter(tokenize(text)).items():
            h = int(hashlib.sha256(token.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1 + math.log(count)
        return normalize(vec)


def openai_compatible_embedder(model: str = "text-embedding-3-small",
                               base_url: str = "https://api.openai.com/v1",
                               api_key_env: str = "OPENAI_API_KEY"):
    """Any OpenAI-compatible embeddings endpoint."""
    def embed(text: str) -> list[float]:
        body = json.dumps({"model": model, "input": text}).encode()
        req = urllib.request.Request(
            base_url.rstrip("/") + "/embeddings", data=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ[api_key_env]},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            return normalize(json.load(resp)["data"][0]["embedding"])
    return embed


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))
