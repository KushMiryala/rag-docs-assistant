import argparse
import json

from .answer import answer
from .chunker import load_folder
from .embedding_retriever import EmbeddingRetriever
from .embeddings import openai_compatible_embedder
from .retriever import Retriever


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ragdocs")
    ap.add_argument("folder")
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=3)
    ap.add_argument("--retriever", choices=["tfidf", "embedding"], default="tfidf")
    ap.add_argument("--embedding-model", help="use an OpenAI-compatible embeddings endpoint instead of the offline hashing embedder")
    a = ap.parse_args(argv)
    chunks = load_folder(a.folder)
    if a.retriever == "embedding":
        embedder = openai_compatible_embedder(a.embedding_model) if a.embedding_model else None
        r = EmbeddingRetriever(chunks, embedder)
    else:
        r = Retriever(chunks)
    print(json.dumps(answer(a.question, r, k=a.k), indent=2))


if __name__ == "__main__":
    main()
