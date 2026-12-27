"""Question answering extractif, sans le pipeline retiré de Transformers 5."""

import numpy as np
import torch


def best_span(p_start: np.ndarray, p_end: np.ndarray, max_tokens: int = 30) -> tuple[int, int, float]:
    """Couple (début, fin) le plus probable, avec début <= fin et longueur limitée."""
    scores = np.triu(np.outer(p_start, p_end))
    scores = np.tril(scores, k=max_tokens - 1)
    start, end = np.unravel_index(scores.argmax(), scores.shape)
    return int(start), int(end), float(scores[start, end])


def extract_answer(question: str, context: str, tokenizer, model, max_tokens: int = 30) -> tuple[str, float]:
    """Renvoie le passage du contexte le plus probable et son score."""
    inputs = tokenizer(question, context, return_tensors="pt",
                       truncation="only_second", return_offsets_mapping=True)
    offsets = inputs.pop("offset_mapping")[0]
    # On n'autorise que les tokens du contexte (sequence_id == 1)
    in_context = np.array([s == 1 for s in inputs.sequence_ids(0)])

    with torch.no_grad():
        out = model(**inputs)
    p_start = out.start_logits[0].softmax(-1).numpy() * in_context
    p_end = out.end_logits[0].softmax(-1).numpy() * in_context

    start, end, score = best_span(p_start, p_end, max_tokens)
    return context[offsets[start][0]:offsets[end][1]].strip(), score
