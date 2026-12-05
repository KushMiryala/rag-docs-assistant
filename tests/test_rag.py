import unittest

from ragdocs.answer import answer
from ragdocs.chunker import chunk_text, load_folder
from ragdocs.evaluate import hit_rate
from ragdocs.retriever import Retriever

CASES = [
    ("How long do I have to ask for a refund?", "refunds.md"),
    ("Is my data encrypted?", "security.md"),
    ("How do I invite teammates?", "onboarding.md"),
    ("How long are audit logs kept?", "security.md"),
]


class ChunkTests(unittest.TestCase):
    def test_overlap_and_coverage(self):
        words = " ".join(str(i) for i in range(100))
        ch = chunk_text("f", words, size=40, overlap=10)
        self.assertEqual(ch[0].text.split()[-10:], ch[1].text.split()[:10])
        self.assertIn("99", ch[-1].text.split())

    def test_bad_params(self):
        with self.assertRaises(ValueError):
            chunk_text("f", "a b", size=5, overlap=5)


class RagTests(unittest.TestCase):
    def setUp(self):
        self.r = Retriever(load_folder("docs_sample"))

    def test_eval_hit_rate(self):
        m = hit_rate(self.r, CASES, k=1)
        self.assertEqual(m["hit@1"], 1.0)

    def test_answer_has_citation(self):
        out = answer("When are refunds issued?", self.r)
        self.assertEqual(out["citations"][0]["source"], "refunds.md")

    def test_unknown_question(self):
        out = answer("zzzz qqqq", self.r)
        self.assertEqual(out["citations"], [])

    def test_llm_gets_sources_in_prompt(self):
        seen = {}
        answer("Is data encrypted?", self.r, llm=lambda p: seen.setdefault("p", p) and "ok")
        self.assertIn("(security.md)", seen["p"])


if __name__ == "__main__":
    unittest.main()


class MarkdownChunkTests(unittest.TestCase):
    def test_sections_do_not_mix(self):
        from ragdocs.chunker import chunk_markdown
        md = "# A\nalpha one two\n\n# B\nbeta three four\n"
        ch = chunk_markdown("f.md", md)
        self.assertEqual(len(ch), 2)
        self.assertTrue(ch[0].text.startswith("A: "))
        self.assertNotIn("beta", ch[0].text)
        self.assertEqual([c.index for c in ch], [0, 1])
