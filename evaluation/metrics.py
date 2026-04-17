from typing import Dict, List, Sequence
from statistics import mean


def token_overlap_f1(prediction: str, reference: str) -> float:
    pred_tokens = set(prediction.lower().split())
    ref_tokens = set(reference.lower().split())
    if not pred_tokens or not ref_tokens:
        return 0.0
    intersection = len(pred_tokens.intersection(ref_tokens))
    precision = intersection / len(pred_tokens) if pred_tokens else 0.0
    recall = intersection / len(ref_tokens) if ref_tokens else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def relevance_proxy(prediction: str, reference: str) -> float:
    return token_overlap_f1(prediction, reference)


def faithfulness_proxy(prediction: str, sources: List[Dict]) -> float:
    if not prediction or not sources:
        return 0.0
    source_text = " ".join(
        [src.get("content", "") or src.get("summary", "") or src.get("title", "") for src in sources]
    ).lower()
    pred_tokens = set(prediction.lower().split())
    if not pred_tokens:
        return 0.0
    grounded = [token for token in pred_tokens if token in source_text]
    return len(grounded) / len(pred_tokens)


def summarize_records(records: List[Dict]) -> Dict:
    if not records:
        return {}

    relevance_scores = [record["relevance"] for record in records]
    faithfulness_scores = [record["faithfulness"] for record in records]
    judge_relevance_scores = [record.get("judge_relevance", 0.0) for record in records]
    judge_faithfulness_scores = [record.get("judge_faithfulness", 0.0) for record in records]
    latencies = [record["latency_sec"] for record in records]
    retrieval_latencies = [record.get("retrieval_latency_sec", 0.0) for record in records]
    judge_latencies = [record.get("judge_latency_sec", 0.0) for record in records]
    clarification_turns = [record["clarification_turns"] for record in records]
    abstentions = [record["abstained"] for record in records]
    precision_scores = [record.get("precision_at_k", 0.0) for record in records]
    recall_scores = [record.get("recall_at_k", 0.0) for record in records]

    return {
        "avg_relevance": round(mean(relevance_scores), 6),
        "avg_faithfulness": round(mean(faithfulness_scores), 6),
        "avg_judge_relevance": round(mean(judge_relevance_scores), 6),
        "avg_judge_faithfulness": round(mean(judge_faithfulness_scores), 6),
        "avg_precision_at_k": round(mean(precision_scores), 6),
        "avg_recall_at_k": round(mean(recall_scores), 6),
        "avg_latency_sec": round(mean(latencies), 6),
        "avg_retrieval_latency_sec": round(mean(retrieval_latencies), 6),
        "avg_judge_latency_sec": round(mean(judge_latencies), 6),
        "avg_clarification_turns": round(mean(clarification_turns), 6),
        "abstention_rate": round(sum(abstentions) / len(abstentions), 6),
        "n_samples": len(records),
    }


def precision_at_k(predicted_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top_k = list(predicted_ids[:k])
    if not top_k:
        return 0.0
    relevant = set(relevant_ids)
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(top_k)


def recall_at_k(predicted_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> float:
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    top_k = set(predicted_ids[:k])
    hits = len(top_k.intersection(relevant))
    return hits / len(relevant)
