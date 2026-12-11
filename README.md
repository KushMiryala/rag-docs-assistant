# rag-docs-assistant

Ask questions over a folder of Markdown/text docs and get an answer with cited sources. Pure Python (TF-IDF retrieval, no dependencies), with a pluggable LLM and a built-in retrieval eval.

## Why
Support and product teams want "answers from our docs" without hallucination. Two things make that trustworthy: every answer carries citations, and retrieval quality is measured (hit@k, MRR) instead of assumed.

## Usage
```bash
python -m ragdocs.cli docs_sample "How long are audit logs kept?"
```
In code:
```python
from ragdocs.chunker import load_folder
from ragdocs.retriever import Retriever
from ragdocs.answer import answer
r = Retriever(load_folder("docs_sample"))
answer("When are refunds issued?", r, llm=my_llm_callable)  # llm: str -> str
```
Markdown files are split by heading so chunks stay within one section.

Without an `llm`, the top passage is returned. With one, the prompt restricts it to the sources and asks for [n] citations, and "I don't know" when nothing relevant is found.

## Measure retrieval
```python
from ragdocs.evaluate import hit_rate
hit_rate(r, [("Is my data encrypted?", "security.md")], k=3)  # {'hit@3': 1.0, 'mrr': 1.0, ...}
```

## Tests
`python -m unittest discover -s tests`

## Retrievers
TF-IDF is the default. `--retriever embedding` swaps in a dense retriever with the same interface, so the hit@k/MRR eval compares them head to head. Embeddings come from an offline deterministic hashing embedder by default, or from any OpenAI-compatible embeddings endpoint with `--embedding-model`:
```bash
export OPENAI_API_KEY=...
python -m ragdocs.cli docs_sample "how do I get a refund" --retriever embedding --embedding-model text-embedding-3-small
```

## Roadmap
- Answer-faithfulness check (does each claim map to a cited chunk)
