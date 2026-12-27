import numpy as np
import pytest

from hf_nlp.rag import NO_ANSWER, RagPipeline, retrieval_metrics

VECTORS = {
    "doc a": [1, 0, 0],
    "doc b": [0, 1, 0],
    "about a": [0.9, 0.436, 0],
    "off topic": [0, 0, 1],
}


class FakeEmbedder:
    def encode(self, texts, normalize_embeddings=True):
        return np.array([VECTORS[t] for t in texts], dtype=float)


class FakeLLM:
    def __init__(self):
        self.calls = []

    def __call__(self, messages, **kwargs):
        self.calls.append(messages)
        return [{"generated_text": messages + [{"role": "assistant", "content": " réponse "}]}]


@pytest.fixture
def rag():
    return RagPipeline(["doc a", "doc b"], FakeEmbedder(), FakeLLM())


def test_retrieve_sorts_by_score(rag):
    assert [doc for _, doc in rag.retrieve("about a")] == ["doc a", "doc b"]


def test_retrieve_respects_top_k_and_min_score(rag):
    assert len(rag.retrieve("about a", top_k=1)) == 1
    rag.min_score = 0.5
    assert [doc for _, doc in rag.retrieve("about a")] == ["doc a"]


def test_answer_sends_sources_to_llm(rag):
    answer, docs = rag.answer("about a")
    assert answer == "réponse"
    assert len(docs) == 2
    prompt = rag.llm.calls[0][-1]["content"]
    assert "doc a" in prompt and "about a" in prompt


def test_off_topic_question_skips_llm(rag):
    assert rag.answer("off topic") == (NO_ANSWER, [])
    assert rag.llm.calls == []


def test_retrieval_metrics():
    scores = np.array([[0.9, 0.1], [0.8, 0.3]])
    metrics = retrieval_metrics(scores, [0, 1])
    assert list(metrics["ranks"]) == [1, 2]
    assert metrics["hit@1"] == 0.5
    assert metrics["hit@3"] == 1.0
    assert metrics["mrr"] == 0.75
