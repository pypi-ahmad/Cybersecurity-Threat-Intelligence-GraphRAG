from __future__ import annotations

from src.evaluator import (
    bleu_score,
    exact_match,
    f1_at_k,
    mean_reciprocal_rank,
    meteor,
    ndcg_at_k,
    precision_at_k,
    rouge_scores,
    recall_at_k,
)


def test_precision_recall_f1_at_k() -> None:
    retrieved = ["a", "b", "c", "d"]
    relevant = {"b", "d", "x"}

    p = precision_at_k(retrieved, relevant, k=2)
    r = recall_at_k(retrieved, relevant, k=2)
    f = f1_at_k(retrieved, relevant, k=2)

    assert p == 0.5
    assert r == (1 / 3)
    assert round(f, 4) == round(2 * p * r / (p + r), 4)


def test_mrr_and_ndcg() -> None:
    results = [["a", "b", "c"], ["x", "y", "z"]]
    relevant_sets = [{"b"}, {"z"}]

    mrr = mean_reciprocal_rank(results, relevant_sets)
    assert round(mrr, 4) == round((1 / 2 + 1 / 3) / 2, 4)

    ndcg = ndcg_at_k(["a", "b", "c", "d"], {"c"}, k=4)
    assert 0.0 <= ndcg <= 1.0


def test_generation_metric_helpers() -> None:
    reference = "Threat actor uses phishing technique to access systems."
    prediction = "Threat actor uses phishing technique to access systems."

    assert exact_match(prediction, reference) == 1.0
    assert bleu_score(prediction, reference) > 0.0
    assert meteor(prediction, reference) > 0.0

    rouge = rouge_scores(prediction, reference)
    assert rouge["rouge1"] > 0.0
    assert rouge["rouge2"] > 0.0
    assert rouge["rougeL"] > 0.0
