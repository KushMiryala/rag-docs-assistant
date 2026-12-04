import argparse
import json

from .answer import answer
from .chunker import load_folder
from .retriever import Retriever


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ragdocs")
    ap.add_argument("folder")
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=3)
    a = ap.parse_args(argv)
    r = Retriever(load_folder(a.folder))
    print(json.dumps(answer(a.question, r, k=a.k), indent=2))


if __name__ == "__main__":
    main()
