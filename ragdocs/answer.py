"""Answer with citations. Uses an LLM callable if given, otherwise returns the top passages."""


def build_prompt(question: str, hits) -> str:
    ctx = "\n\n".join(f"[{i + 1}] ({c.source}) {c.text}" for i, (_, c) in enumerate(hits))
    return ("Answer using only the sources below. Cite them like [1]. "
            "If the sources do not contain the answer, say you don't know.\n\n"
            f"Sources:\n{ctx}\n\nQuestion: {question}\nAnswer:")


def answer(question: str, retriever, llm=None, k: int = 3) -> dict:
    hits = retriever.search(question, k)
    citations = [{"n": i + 1, "source": c.source, "chunk": c.index, "score": round(s, 3)} for i, (s, c) in enumerate(hits)]
    if not hits:
        return {"answer": "I don't know. No relevant passages found.", "citations": []}
    text = llm(build_prompt(question, hits)) if llm else hits[0][1].text
    return {"answer": text, "citations": citations}
