"""Pipeline RAG minimal : retrieval, augmentation, génération."""

import numpy as np

NO_ANSWER = "I don't know."

SYSTEM_PROMPT = (
    "Answer the question in one short sentence, using only facts stated in the sources. "
    "Do not add anything that is not in the sources. "
    f"If the sources do not answer the question, reply exactly: {NO_ANSWER}"
)


class RagPipeline:
    """RAG sur une liste de documents gardée en mémoire.

    embed_model : objet avec encode(textes, normalize_embeddings=True)
    llm         : pipeline Transformers « text-generation » avec un modèle de chat
    min_score   : similarité minimale pour qu'un document soit retenu
    """

    def __init__(self, documents: list[str], embed_model, llm, min_score: float = 0.2):
        self.documents = documents
        self.embed_model = embed_model
        self.llm = llm
        self.min_score = min_score
        self.doc_embeddings = self._embed(documents)

    def _embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.embed_model.encode(texts, normalize_embeddings=True))

    def scores(self, queries: list[str]) -> np.ndarray:
        """Similarités cosine, de forme (questions, documents)."""
        return self._embed(queries) @ self.doc_embeddings.T

    def retrieve(self, query: str, top_k: int = 3) -> list[tuple[float, str]]:
        """Les top_k documents les plus proches, au-dessus de min_score."""
        scores = self.scores([query])[0]
        best = np.argsort(scores)[::-1][:top_k]
        return [(float(scores[i]), self.documents[i]) for i in best if scores[i] >= self.min_score]

    @staticmethod
    def build_messages(query: str, docs: list[tuple[float, str]]) -> list[dict]:
        """Insère les documents récupérés dans le prompt."""
        sources = "\n".join(f"- {doc}" for _, doc in docs)
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Sources:\n{sources}\n\nQuestion: {query}"},
        ]

    def answer(self, query: str, top_k: int = 3) -> tuple[str, list[tuple[float, str]]]:
        """Renvoie la réponse et les sources utilisées."""
        docs = self.retrieve(query, top_k)
        if not docs:
            return NO_ANSWER, []
        output = self.llm(self.build_messages(query, docs), max_new_tokens=80, do_sample=False)
        return output[0]["generated_text"][-1]["content"].strip(), docs


def retrieval_metrics(scores: np.ndarray, expected: list[int]) -> dict:
    """Hit@1, Hit@3 et MRR ; expected[i] est l'index du bon document pour la question i."""
    expected_scores = scores[np.arange(len(expected)), expected]
    ranks = (scores > expected_scores[:, None]).sum(axis=1) + 1
    return {
        "ranks": ranks,
        "expected_scores": expected_scores,
        "hit@1": float((ranks == 1).mean()),
        "hit@3": float((ranks <= 3).mean()),
        "mrr": float((1 / ranks).mean()),
    }
