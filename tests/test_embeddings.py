import unittest

from ragdocs.chunker import Chunk, chunk_text
from ragdocs.embedding_retriever import EmbeddingRetriever
from ragdocs.embeddings import HashingEmbedder, cosine, normalize
from ragdocs.evaluate import hit_rate
from ragdocs.retriever import Retriever


class EmbedderTests(unittest.TestCase):
    def test_deterministic_and_normalized(self):
        e = HashingEmbedder()
        v1, v2 = e("refund policy takes five days"), e("refund policy takes five days")
        self.assertEqual(v1, v2)
        self.assertAlmostEqual(sum(x * x for x in v1), 1.0, places=6)
        self.assertEqual(len(v1), 1024)

    def test_similar_texts_score_higher(self):
        e = HashingEmbedder()
        sim_related = cosine(e("refund policy window"), e("refund policy days"))
        sim_unrelated = cosine(e("refund policy window"), e("kubernetes pod scheduling"))
        self.assertGreater(sim_related, sim_unrelated)

    def test_normalize_zero_vector(self):
        self.assertEqual(normalize([0.0, 0.0]), [0.0, 0.0])


class EmbeddingRetrieverTests(unittest.TestCase):
    CHUNKS = [
        Chunk("refunds.md", 0, "Refunds are issued within five business days to the original payment method."),
        Chunk("shipping.md", 0, "Standard shipping takes three to five days and tracking is emailed."),
        Chunk("account.md", 0, "Reset your password from the account settings page."),
    ]

    def test_finds_relevant_chunk(self):
        r = EmbeddingRetriever(self.CHUNKS)
        top = r.search("refunds issued business days", k=1)
        self.assertEqual(top[0][1].source, "refunds.md")

    def test_interface_matches_tfidf(self):
        for cls in (Retriever, EmbeddingRetriever):
            r = cls(self.CHUNKS)
            scored = r.search("refunds payment", k=2)
            self.assertEqual(scored[0][1].source, "refunds.md")

    def test_eval_compares_both_retrievers(self):
        cases = [("refunds payment method days", "refunds.md"), ("shipping tracking emailed", "shipping.md")]
        for cls in (Retriever, EmbeddingRetriever):
            result = hit_rate(cls(self.CHUNKS), cases, k=2)
            self.assertEqual(result["hit@2"], 1.0)

    def test_empty_corpus(self):
        r = EmbeddingRetriever([])
        self.assertEqual(r.search("anything"), [])


if __name__ == "__main__":
    unittest.main()
