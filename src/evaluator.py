"""Comprehensive evaluation for Threat Intelligence GraphRAG pipelines."""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import ndcg_score

from .embeddings import OllamaEmbedder
from .llm import GraniteLLMJudge
from .schemas import JudgeScores
from .settings import SETTINGS
from .utils import EVALUATIONS_DIR

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9_.:-]+", (text or "").lower())


def _normalize_answer(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------
def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of top-k retrieved items that are relevant."""
    if k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in relevant_ids)
    return hits / k


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of relevant items found in top-k."""
    if not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for item in top_k if item in relevant_ids)
    return hits / len(relevant_ids)


def f1_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Harmonic mean of precision@k and recall@k."""
    p_at_k = precision_at_k(retrieved_ids, relevant_ids, k)
    r_at_k = recall_at_k(retrieved_ids, relevant_ids, k)
    if (p_at_k + r_at_k) == 0:
        return 0.0
    return 2 * p_at_k * r_at_k / (p_at_k + r_at_k)


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """Reciprocal rank for one query."""
    for rank, identifier in enumerate(retrieved_ids, start=1):
        if identifier in relevant_ids:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(results: list[list[str]], relevant_sets: list[set[str]]) -> float:
    """Mean reciprocal rank across multiple queries."""
    if not results:
        return 0.0
    scores = [
        reciprocal_rank(retrieved_ids=retrieved, relevant_ids=relevant)
        for retrieved, relevant in zip(results, relevant_sets, strict=False)
    ]
    return float(np.mean(scores)) if scores else 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain for binary relevance."""
    if k <= 0:
        return 0.0
    if not retrieved_ids:
        return 0.0

    y_true = np.zeros((1, k), dtype=float)
    y_pred = np.zeros((1, k), dtype=float)

    for index in range(k):
        if index < len(retrieved_ids):
            identifier = retrieved_ids[index]
            y_true[0, index] = 1.0 if identifier in relevant_ids else 0.0
            # Descending rank scores.
            y_pred[0, index] = float(k - index)

    if float(np.sum(y_true)) == 0.0:
        return 0.0
    return float(ndcg_score(y_true, y_pred, k=k))


# ---------------------------------------------------------------------------
# Generation metrics
# ---------------------------------------------------------------------------
def exact_match(prediction: str, reference: str) -> float:
    """Exact string match after normalization."""
    return 1.0 if _normalize_answer(prediction) == _normalize_answer(reference) else 0.0


def bleu_score(prediction: str, reference: str) -> float:
    """Sentence-level BLEU with smoothing."""
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0

    smoother = SmoothingFunction().method1
    return float(sentence_bleu([ref_tokens], pred_tokens, smoothing_function=smoother))


def rouge_scores(prediction: str, reference: str) -> dict[str, float]:
    """ROUGE-1/2/L F1 scores."""
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = scorer.score(reference or "", prediction or "")
    return {
        "rouge1": float(scores["rouge1"].fmeasure),
        "rouge2": float(scores["rouge2"].fmeasure),
        "rougeL": float(scores["rougeL"].fmeasure),
    }


def meteor(prediction: str, reference: str) -> float:
    """METEOR score with robust fallback if WordNet resources are unavailable."""
    from nltk.translate.meteor_score import meteor_score

    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0

    try:
        return float(meteor_score([ref_tokens], pred_tokens))
    except LookupError:
        # Offline fallback: unigram F1 approximation.
        pred_set = set(pred_tokens)
        ref_set = set(ref_tokens)
        overlap = len(pred_set & ref_set)
        if overlap == 0:
            return 0.0
        precision = overlap / len(pred_set)
        recall = overlap / len(ref_set)
        if precision + recall == 0:
            return 0.0
        return float((10.0 * precision * recall) / (recall + 9.0 * precision))


def bertscore_f1(prediction: str, reference: str) -> float:
    """BERTScore F1 with embedding-based fallback for offline environments."""
    try:
        from bert_score import score as bert_score

        _, _, f1 = bert_score(
            cands=[prediction or ""],
            refs=[reference or ""],
            lang="en",
            model_type="distilbert-base-uncased",
            rescale_with_baseline=True,
            verbose=False,
        )
        return float(f1.mean().item())
    except Exception as error:  # noqa: BLE001
        logger.warning("BERTScore failed (%s). Falling back to embedding cosine similarity.", error)

        with OllamaEmbedder() as embedder:
            pred_embedding = np.array(embedder.embed_query(prediction or ""), dtype=np.float32)
            ref_embedding = np.array(embedder.embed_query(reference or ""), dtype=np.float32)

        denominator = float(np.linalg.norm(pred_embedding) * np.linalg.norm(ref_embedding))
        if denominator == 0:
            return 0.0
        similarity = float(np.dot(pred_embedding, ref_embedding) / denominator)
        return max(0.0, min(1.0, (similarity + 1.0) / 2.0))


# ---------------------------------------------------------------------------
# RAG-specific metrics
# ---------------------------------------------------------------------------
def context_precision(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """Context precision over the full retrieved set."""
    if not retrieved_ids:
        return 0.0
    hits = sum(1 for item in retrieved_ids if item in relevant_ids)
    return hits / len(retrieved_ids)


def context_recall(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """Context recall over relevant IDs."""
    if not relevant_ids:
        return 0.0
    hits = sum(1 for item in retrieved_ids if item in relevant_ids)
    return hits / len(relevant_ids)


def answer_relevancy(question: str, answer: str) -> float:
    """Semantic relevancy between question and answer via embeddings."""
    if not question.strip() or not answer.strip():
        return 0.0

    with OllamaEmbedder() as embedder:
        question_embedding = np.array(embedder.embed_query(question), dtype=np.float32)
        answer_embedding = np.array(embedder.embed_query(answer), dtype=np.float32)

    denominator = float(np.linalg.norm(question_embedding) * np.linalg.norm(answer_embedding))
    if denominator == 0:
        return 0.0
    similarity = float(np.dot(question_embedding, answer_embedding) / denominator)
    return max(0.0, min(1.0, (similarity + 1.0) / 2.0))


def faithfulness_from_judge(scores: JudgeScores | None) -> float:
    """Faithfulness proxy derived from the groundedness judge criterion."""
    if scores is None:
        return 0.0
    return float(scores.groundedness)


# ---------------------------------------------------------------------------
# Evaluator class
# ---------------------------------------------------------------------------
class PipelineEvaluator:
    """Evaluate retrieval, generation, RAG quality, and LLM-judge criteria."""

    def __init__(self, judge_model_enabled: bool = True) -> None:
        self.judge_model_enabled = judge_model_enabled
        self._judge = GraniteLLMJudge() if judge_model_enabled else None

    def close(self) -> None:
        if self._judge is not None:
            self._judge.close()

    def evaluate(
        self,
        query: str,
        answer: str,
        reference_answer: str,
        retrieved_ids: list[str],
        relevant_ids: list[str],
        context_text: str,
        k: int = SETTINGS.retrieval_k,
        judge_scores_override: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        """Compute full metric suite for a single query-answer pair."""
        relevant_set = set(relevant_ids)

        retrieval = {
            f"precision@{k}": precision_at_k(retrieved_ids, relevant_set, k),
            f"recall@{k}": recall_at_k(retrieved_ids, relevant_set, k),
            f"f1@{k}": f1_at_k(retrieved_ids, relevant_set, k),
            "mrr": reciprocal_rank(retrieved_ids, relevant_set),
            "ndcg": ndcg_at_k(retrieved_ids, relevant_set, k),
        }

        rouge = rouge_scores(answer, reference_answer)
        generation = {
            "exact_match": exact_match(answer, reference_answer),
            "bleu": bleu_score(answer, reference_answer),
            "meteor": meteor(answer, reference_answer),
            "bertscore_f1": bertscore_f1(answer, reference_answer),
            **rouge,
        }

        judge_scores: JudgeScores | None = None
        if judge_scores_override is not None:
            judge_scores = JudgeScores(
                groundedness=float(judge_scores_override.get("groundedness", 0.0)),
                relevance=float(judge_scores_override.get("relevance", 0.0)),
                completeness=float(judge_scores_override.get("completeness", 0.0)),
                hallucination_risk=float(judge_scores_override.get("hallucination_risk", 1.0)),
                overall_quality=float(judge_scores_override.get("overall_quality", 0.0)),
                rationale=str(judge_scores_override.get("rationale", "")),
            )
        elif self._judge is not None:
            judge_scores = self._judge.score(question=query, answer=answer, context=context_text)

        rag_quality = {
            "faithfulness": faithfulness_from_judge(judge_scores),
            "context_precision": context_precision(retrieved_ids, relevant_set),
            "context_recall": context_recall(retrieved_ids, relevant_set),
            "answer_relevancy": answer_relevancy(query, answer),
        }

        judge = {
            "judge_groundedness": float(judge_scores.groundedness) if judge_scores else 0.0,
            "judge_relevance": float(judge_scores.relevance) if judge_scores else 0.0,
            "judge_completeness": float(judge_scores.completeness) if judge_scores else 0.0,
            "judge_hallucination_risk": float(judge_scores.hallucination_risk) if judge_scores else 1.0,
            "judge_overall_quality": float(judge_scores.overall_quality) if judge_scores else 0.0,
        }

        result = {**retrieval, **generation, **rag_quality, **judge}
        return {key: float(value) for key, value in result.items()}

    def evaluate_dataset(
        self,
        rows: list[dict[str, Any]],
        k: int = SETTINGS.retrieval_k,
    ) -> dict[str, Any]:
        """Evaluate a list of rows and return per-query + aggregate outputs.

        Expected keys per row:
            query, answer, reference_answer, retrieved_ids, relevant_ids, context_text
        """
        per_query: list[dict[str, Any]] = []
        all_retrieved: list[list[str]] = []
        all_relevant_sets: list[set[str]] = []

        for row in rows:
            metrics = self.evaluate(
                query=row["query"],
                answer=row["answer"],
                reference_answer=row["reference_answer"],
                retrieved_ids=row.get("retrieved_ids", []),
                relevant_ids=row.get("relevant_ids", []),
                context_text=row.get("context_text", ""),
                k=k,
                judge_scores_override=row.get("judge_scores_runtime"),
            )
            merged = {
                "query_id": row.get("query_id", ""),
                "query": row["query"],
                **metrics,
            }
            per_query.append(merged)
            all_retrieved.append(row.get("retrieved_ids", []))
            all_relevant_sets.append(set(row.get("relevant_ids", [])))

        aggregate: dict[str, Any] = {}
        if per_query:
            metric_keys = [key for key in per_query[0].keys() if key not in {"query_id", "query"}]
            for key in metric_keys:
                values = [float(row[key]) for row in per_query]
                aggregate[key] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values)),
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                    "n": len(values),
                }

            aggregate["mrr"] = {
                "mean": mean_reciprocal_rank(all_retrieved, all_relevant_sets),
                "std": 0.0,
                "min": 0.0,
                "max": 1.0,
                "n": len(per_query),
            }

        return {"per_query": per_query, "aggregate": aggregate}


# ---------------------------------------------------------------------------
# Backward-compatible benchmark helper
# ---------------------------------------------------------------------------
DEFAULT_QUESTIONS: list[dict[str, Any]] = [
    {
        "query": "Which techniques are linked to APT29 for initial access?",
        "reference_answer": "APT29 is associated with initial-access techniques such as spearphishing attachments and exploitation of public-facing applications.",
        "relevant_ids": ["intrusion-set--899ce53f-13a0-479b-a0e4-67d46e241542"],
    },
    {
        "query": "How are CVEs linked to malware and campaigns in ATT&CK context?",
        "reference_answer": "CVEs are linked through ATT&CK references where malware or campaigns cite specific vulnerabilities as part of exploit chains.",
        "relevant_ids": [],
    },
]


def run_benchmark(
    rag_fn: Any,
    questions: list[dict[str, Any]] | None = None,
    k: int = SETTINGS.retrieval_k,
) -> dict[str, Any]:
    """Execute a benchmark with a callable returning answer and retrieval IDs."""
    questions = questions or DEFAULT_QUESTIONS

    evaluator = PipelineEvaluator(judge_model_enabled=True)
    rows: list[dict[str, Any]] = []

    for index, item in enumerate(questions):
        started = time.time()
        output = rag_fn(item["query"])
        latency = time.time() - started

        retrieved_ids = output.get("retrieved_ids", [])
        context_text = output.get("context_text", "")
        answer = output.get("answer", "")

        rows.append(
            {
                "query_id": item.get("query_id", f"q{index+1:03d}"),
                "query": item["query"],
                "answer": answer,
                "reference_answer": item.get("reference_answer", ""),
                "retrieved_ids": retrieved_ids,
                "relevant_ids": item.get("relevant_ids", []),
                "context_text": context_text,
                "latency_seconds": latency,
            }
        )

    evaluation = evaluator.evaluate_dataset(rows, k=k)

    for row, metrics in zip(rows, evaluation["per_query"], strict=False):
        metrics["latency_seconds"] = row["latency_seconds"]

    evaluator.close()
    return evaluation


def save_evaluation(results: dict[str, Any], name: str = "benchmark") -> Path:
    """Persist evaluation results to JSON."""
    EVALUATIONS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = EVALUATIONS_DIR / f"{name}.json"
    with open(output_path, "w", encoding="utf-8") as file_handle:
        json.dump(results, file_handle, indent=2)
    return output_path
