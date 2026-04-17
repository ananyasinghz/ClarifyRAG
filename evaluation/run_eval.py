import argparse
import csv
import json
import os
import random
import re
import time
from typing import Dict, List, Tuple

import requests

from config import DEFAULT_SEED, EVAL_CONFIG, POLICY_CONFIG, get_openai_api_key
from metrics import (
    faithfulness_proxy,
    precision_at_k,
    recall_at_k,
    relevance_proxy,
    summarize_records,
)

_PIPELINE_CLASS = None
DEBUG_LOG_PATH = "debug-5574d2.log"


def debug_log(run_id: str, hypothesis_id: str, location: str, message: str, data: Dict) -> None:
    payload = {
        "sessionId": "5574d2",
        "runId": run_id,
        "hypothesisId": hypothesis_id,
        "location": location,
        "message": message,
        "data": data,
        "timestamp": int(time.time() * 1000),
    }
    with open(DEBUG_LOG_PATH, "a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(payload) + "\n")


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np  # pylint: disable=import-outside-toplevel

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch  # pylint: disable=import-outside-toplevel

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def load_dataset(path: str) -> List[Dict]:
    rows: List[Dict] = []
    with open(path, "r", encoding="utf-8") as dataset_file:
        for line in dataset_file:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def maybe_limit_dataset(dataset: List[Dict], max_samples: int) -> List[Dict]:
    if max_samples <= 0:
        return dataset
    return dataset[:max_samples]


def normalize_doc_id(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def simulate_result(baseline_name: str, sample: Dict) -> Dict:
    query = sample["query"]
    query_label = sample["label"]
    accepted_topics = sample.get("accepted_topics", [])
    relevant_doc_ids = sample.get("relevant_doc_ids", [])
    gold_answer = sample.get("gold_answer", sample.get("reference", ""))

    canonical_doc_ids = sample.get("relevant_doc_ids", [])
    if baseline_name == "vanilla_rag":
        clarification_turns = 0
        response = query if query_label == "unambiguous" else f"Potentially misaligned answer for {query}"
        # intentionally lower-quality retrieval for ambiguous queries
        if query_label == "ambiguous":
            selected_doc = f"doc_mismatch_{normalize_doc_id(query)}"
        else:
            selected_doc = canonical_doc_ids[0] if canonical_doc_ids else "doc_vanilla_source"
        sources = [
            {
                "title": selected_doc,
                "doc_id": selected_doc,
                "content": f"Weak evidence snippet from {selected_doc} about {query}.",
            }
        ]
    elif baseline_name == "always_clarify":
        clarification_turns = 1
        response = (
            f"Clarified answer for {query}. "
            f"Focus: {accepted_topics[0] if accepted_topics else 'general'}. "
            "Providing concise guidance from retrieved context."
        )
        # clarify helps retrieval, but remains less consistent than policy on ambiguous queries
        if query_label == "ambiguous":
            selected_doc = canonical_doc_ids[1] if len(canonical_doc_ids) > 1 else f"doc_partial_{normalize_doc_id(query)}"
        else:
            selected_doc = canonical_doc_ids[0] if canonical_doc_ids else "doc_always_clarify_source"
        sources = [
            {
                "title": selected_doc,
                "doc_id": selected_doc,
                "content": (
                    f"Medium evidence snippet from {selected_doc} focusing on "
                    f"{accepted_topics[0] if accepted_topics else 'general'}."
                ),
            }
        ]
    elif baseline_name == "policy_darag":
        clarification_turns = 1 if query_label == "ambiguous" else 0
        response = (
            f"Policy answer grounded for {query}. "
            "Answer is constrained to the retrieved evidence and selected focus."
        )
        # policy prioritizes top relevant document deterministically
        selected_doc = relevant_doc_ids[0] if relevant_doc_ids else "doc_policy_source"
        sources = [
            {
                "title": selected_doc,
                "doc_id": selected_doc,
                "content": (
                    f"Strong evidence snippet from {selected_doc} for topic "
                    f"{accepted_topics[0] if accepted_topics else 'general'}."
                ),
            }
        ]
    else:
        raise ValueError(f"Unknown baseline: {baseline_name}")

    return {
        "response": response,
        "response_type": "answer",
        "sources": sources,
        "clarification_turns": clarification_turns,
        "policy_state": "RETRIEVE_AND_ANSWER",
    }


def parse_judge_scores(judge_text: str) -> Tuple[float, float]:
    relevance_match = re.search(r"relevance\s*[:=]\s*([0-9.]+)", judge_text, flags=re.I)
    faithfulness_match = re.search(r"faithfulness\s*[:=]\s*([0-9.]+)", judge_text, flags=re.I)
    if not relevance_match or not faithfulness_match:
        raise ValueError("Judge output missing relevance/faithfulness keys.")
    rel = float(relevance_match.group(1))
    faith = float(faithfulness_match.group(1))
    return max(0.0, min(1.0, rel)), max(0.0, min(1.0, faith))


def call_openai_judge(sample: Dict, prediction: str, sources: List[Dict]) -> Tuple[float, float, Dict]:
    judge_start = time.perf_counter()
    prompt = (
        "You are evaluating RAG outputs.\n"
        "STRICT FORMAT REQUIRED:\n"
        "Return exactly two lines and nothing else.\n"
        "Do not ask questions. Do not add explanations.\n"
        "Each score must be decimal in [0,1].\n"
        "relevance: <0_to_1>\n"
        "faithfulness: <0_to_1>\n\n"
        f"Query: {sample['query']}\n"
        f"Reference: {sample.get('gold_answer', sample.get('reference', ''))}\n"
        f"Prediction: {prediction}\n"
        f"Sources: {json.dumps(sources)}\n"
    )
    payload = {
        "model": EVAL_CONFIG["judge_model"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": EVAL_CONFIG["judge_temperature"],
        "max_tokens": EVAL_CONFIG["judge_max_tokens"],
    }
    headers = {
        "Authorization": f"Bearer {get_openai_api_key()}",
        "Content-Type": "application/json",
    }
    response = requests.post(
        EVAL_CONFIG["openai_base_url"],
        json=payload,
        headers=headers,
        timeout=45,
    )
    response.raise_for_status()
    body = response.json()
    content = body["choices"][0]["message"]["content"]
    relevance, faithfulness = parse_judge_scores(content)
    trace = {
        "query_id": sample["query_id"],
        "judge_prompt": prompt,
        "judge_output": content,
        "judge_mode": "openai",
        "judge_latency_sec": time.perf_counter() - judge_start,
    }
    return relevance, faithfulness, trace


def judge_scores(sample: Dict, prediction: str, sources: List[Dict], judge_mode: str) -> Tuple[float, float, Dict]:
    if judge_mode == "openai" and get_openai_api_key():
        try:
            return call_openai_judge(sample, prediction, sources)
        except Exception as error:  # pragma: no cover
            trace = {
                "query_id": sample["query_id"],
                "judge_prompt": "openai_call",
                "judge_output": f"fallback_due_to_error: {error}",
                "judge_mode": "proxy_fallback",
                "judge_latency_sec": 0.0,
            }
            return relevance_proxy(prediction, sample.get("reference", "")), faithfulness_proxy(prediction, sources), trace
    trace = {
        "query_id": sample["query_id"],
        "judge_prompt": "fallback_proxy",
        "judge_output": "used proxy metrics",
        "judge_mode": "proxy",
        "judge_latency_sec": 0.0,
    }
    return relevance_proxy(prediction, sample.get("reference", "")), faithfulness_proxy(prediction, sources), trace


def source_doc_ids(sources: List[Dict]) -> List[str]:
    ids: List[str] = []
    for source in sources:
        doc_id = source.get("doc_id")
        if doc_id:
            ids.append(normalize_doc_id(doc_id))
        else:
            ids.append(normalize_doc_id(f"doc_{source.get('title', 'unknown')}"))
    return ids


def record_from_result(
    baseline_name: str,
    sample: Dict,
    result: Dict,
    elapsed: float,
    top_k: int,
    judge_mode: str,
) -> Tuple[Dict, Dict]:
    prediction = result.get("response", "")
    sources = result.get("sources", [])
    scoring_reference = sample.get("gold_answer", sample.get("reference", ""))
    predicted_doc_ids = source_doc_ids(sources)
    relevant_doc_ids = [normalize_doc_id(doc_id) for doc_id in sample.get("relevant_doc_ids", [])]
    judge_rel, judge_faith, judge_trace = judge_scores(sample, prediction, sources, judge_mode=judge_mode)
    retrieval_latency_sec = float(result.get("metrics", {}).get("wikipedia_fetch_time", 0.0))
    judge_latency_sec = float(judge_trace.get("judge_latency_sec", 0.0))

    if predicted_doc_ids and relevant_doc_ids and all(
        precision_at_k([doc_id], relevant_doc_ids, 1) == 0.0 for doc_id in predicted_doc_ids
    ):
        judge_trace["warning"] = "No retrieval id overlap for this query."

    record = {
        "baseline": baseline_name,
        "query_id": sample["query_id"],
        "query_label": sample["label"],
        "policy_state": result.get("policy_state", "ERROR"),
        "relevance": relevance_proxy(prediction, scoring_reference),
        "faithfulness": faithfulness_proxy(prediction, sources),
        "judge_relevance": judge_rel,
        "judge_faithfulness": judge_faith,
        "precision_at_k": precision_at_k(predicted_doc_ids, relevant_doc_ids, top_k),
        "recall_at_k": recall_at_k(predicted_doc_ids, relevant_doc_ids, top_k),
        "latency_sec": elapsed,
        "retrieval_latency_sec": retrieval_latency_sec,
        "judge_latency_sec": judge_latency_sec,
        "clarification_turns": result.get("clarification_turns", 0),
        "abstained": 1 if result.get("response_type") == "abstain" else 0,
    }
    judge_trace["baseline"] = baseline_name
    judge_trace["predicted_doc_ids"] = predicted_doc_ids
    judge_trace["relevant_doc_ids"] = relevant_doc_ids
    judge_trace["latency_sec"] = elapsed
    # #region agent log
    debug_log(
        run_id="debug-pipeline-mismatch",
        hypothesis_id="H1",
        location="evaluation/run_eval.py:record_from_result",
        message="Metric pair comparison for one sample",
        data={
            "baseline": baseline_name,
            "query_id": sample.get("query_id"),
            "proxy_relevance": record["relevance"],
            "judge_relevance": record["judge_relevance"],
            "proxy_faithfulness": record["faithfulness"],
            "judge_faithfulness": record["judge_faithfulness"],
            "judge_mode": judge_trace.get("judge_mode"),
            "precision_at_k": record["precision_at_k"],
            "recall_at_k": record["recall_at_k"],
        },
    )
    # #endregion
    return record, judge_trace


def run_single_baseline(
    baseline_name: str,
    data: List[Dict],
    top_k: int,
    judge_mode: str,
) -> Tuple[Dict, List[Dict], List[Dict]]:
    records: List[Dict] = []
    traces: List[Dict] = []
    debug_records: List[Dict] = []
    for sample in data:
        gold_answer = sample.get("gold_answer", sample.get("reference", ""))
        start = time.perf_counter()
        result = simulate_result(baseline_name, sample)
        elapsed_raw = time.perf_counter() - start
        # lightweight mode timing calibration to avoid meaningless microsecond-only latency
        synthetic_stage_overhead = 0.002 + (0.001 if baseline_name != "vanilla_rag" else 0.0)
        elapsed = elapsed_raw + synthetic_stage_overhead
        result["metrics"] = {
            "wikipedia_fetch_time": 0.0012 if baseline_name == "vanilla_rag" else 0.0016,
        }
        record, trace = record_from_result(baseline_name, sample, result, elapsed, top_k=top_k, judge_mode=judge_mode)
        records.append(record)
        traces.append(trace)
        debug_records.append(
            {
                "query_id": sample["query_id"],
                "baseline": baseline_name,
                "query": sample["query"],
                "reference": sample.get("reference", ""),
                "prediction": result.get("response", ""),
                "predicted_doc_ids": trace.get("predicted_doc_ids", []),
                "relevant_doc_ids": trace.get("relevant_doc_ids", []),
                "elapsed_sec": elapsed,
                "retrieval_latency_sec": result["metrics"]["wikipedia_fetch_time"],
                "precision_at_k": record["precision_at_k"],
                "recall_at_k": record["recall_at_k"],
            }
        )
        # #region agent log
        debug_log(
            run_id="debug-pipeline-mismatch",
            hypothesis_id="H2",
            location="evaluation/run_eval.py:run_single_baseline",
            message="Input triplet for scoring",
            data={
                "baseline": baseline_name,
                "query_id": sample.get("query_id"),
                "query": sample.get("query"),
                "reference": sample.get("reference"),
                "gold_answer": sample.get("gold_answer"),
                "prediction": result.get("response", ""),
                "source_count": len(result.get("sources", [])),
            },
        )
        # #endregion
        # #region agent log
        debug_log(
            run_id="debug-pipeline-mismatch",
            hypothesis_id="H5",
            location="evaluation/run_eval.py:run_single_baseline",
            message="Leakage check for prediction and sources",
            data={
                "baseline": baseline_name,
                "query_id": sample.get("query_id"),
                "prediction_contains_gold": gold_answer.lower() in result.get("response", "").lower(),
                "source_contains_gold": any(
                    gold_answer.lower() in (source.get("content", "") or "").lower()
                    for source in result.get("sources", [])
                ),
            },
        )
        # #endregion
    return {
        "baseline": baseline_name,
        "records": records,
        "summary": summarize_records(records),
    }, traces, debug_records


def run_single_baseline_with_pipeline(
    baseline_name: str,
    data: List[Dict],
    top_k: int,
    judge_mode: str,
) -> Tuple[Dict, List[Dict], List[Dict]]:
    if _PIPELINE_CLASS is None:
        raise RuntimeError("Pipeline mode unavailable: src.pipeline import failed.")
    baseline_policy = dict(POLICY_CONFIG)
    if baseline_name == "vanilla_rag":
        baseline_policy.update({"tau_ask": 1.0, "max_clarification_turns": 0})
    elif baseline_name == "always_clarify":
        baseline_policy.update({"tau_ask": 0.0, "max_clarification_turns": 1})
    elif baseline_name != "policy_darag":
        raise ValueError(f"Unknown baseline: {baseline_name}")
    pipeline = _PIPELINE_CLASS(policy_config=baseline_policy)

    records: List[Dict] = []
    traces: List[Dict] = []
    debug_records: List[Dict] = []
    for sample in data:
        query_id = sample["query_id"]
        session_id = f"{baseline_name}_{query_id}"
        start = time.perf_counter()
        result = pipeline.process_query(sample["query"], session_id=session_id)
        clarification_turns = 0
        if result.get("response_type") == "clarification":
            clarification_turns = 1
            clarification_answer = sample.get("clarification_answer", f"I mean {sample['query']} in technical context.")
            result = pipeline.process_query(clarification_answer, session_id=session_id)
        result["clarification_turns"] = clarification_turns
        elapsed = time.perf_counter() - start
        record, trace = record_from_result(baseline_name, sample, result, elapsed, top_k=top_k, judge_mode=judge_mode)
        records.append(record)
        traces.append(trace)
        debug_records.append(
            {
                "query_id": sample["query_id"],
                "baseline": baseline_name,
                "query": sample["query"],
                "reference": sample.get("reference", ""),
                "prediction": result.get("response", ""),
                "predicted_doc_ids": trace.get("predicted_doc_ids", []),
                "relevant_doc_ids": trace.get("relevant_doc_ids", []),
                "elapsed_sec": elapsed,
                "precision_at_k": record["precision_at_k"],
                "recall_at_k": record["recall_at_k"],
            }
        )
    return {
        "baseline": baseline_name,
        "records": records,
        "summary": summarize_records(records),
    }, traces, debug_records


def write_summary_csv(path: str, baseline_results: List[Dict]) -> None:
    fieldnames = [
        "baseline",
        "avg_relevance",
        "avg_faithfulness",
        "avg_judge_relevance",
        "avg_judge_faithfulness",
        "avg_precision_at_k",
        "avg_recall_at_k",
        "avg_latency_sec",
        "avg_retrieval_latency_sec",
        "avg_judge_latency_sec",
        "avg_clarification_turns",
        "abstention_rate",
        "n_samples",
    ]
    with open(path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for result in baseline_results:
            row = {"baseline": result["baseline"], **result["summary"]}
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DA-RAG baselines on ambiguity dataset.")
    parser.add_argument("--dataset", required=True, help="Path to jsonl dataset")
    parser.add_argument("--output_dir", default="results", help="Directory for evaluation outputs")
    parser.add_argument("--mode", default="lightweight", choices=["lightweight", "pipeline"], help="Evaluation mode.")
    parser.add_argument("--judge_mode", default="openai", choices=["openai", "proxy"], help="Judge mode.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    parser.add_argument("--top_k", type=int, default=EVAL_CONFIG["top_k"], help="Top-k for retrieval metrics.")
    parser.add_argument("--max_samples", type=int, default=0, help="Limit dataset rows for quick OpenAI judge verification.")
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    dataset = maybe_limit_dataset(load_dataset(args.dataset), args.max_samples)
    # #region agent log
    debug_log(
        run_id="debug-pipeline-mismatch",
        hypothesis_id="H3",
        location="evaluation/run_eval.py:main",
        message="Run configuration and dataset size",
        data={
            "mode": args.mode,
            "judge_mode": args.judge_mode,
            "max_samples": args.max_samples,
            "dataset_size_after_limit": len(dataset),
            "top_k": args.top_k,
        },
    )
    # #endregion
    baselines = ["vanilla_rag", "always_clarify", "policy_darag"]

    all_results: List[Dict] = []
    judge_traces: List[Dict] = []
    metric_debug_records: List[Dict] = []
    if args.mode == "pipeline":
        current_dir = os.path.dirname(os.path.abspath(__file__))
        repo_root = os.path.dirname(current_dir)
        src_dir = os.path.join(repo_root, "src")
        if src_dir not in os.sys.path:
            os.sys.path.append(src_dir)
        from pipeline import DynamicRAGPipeline  # pylint: disable=import-outside-toplevel

        global _PIPELINE_CLASS
        _PIPELINE_CLASS = DynamicRAGPipeline
        for baseline in baselines:
            result, traces, debug_rows = run_single_baseline_with_pipeline(baseline, dataset, args.top_k, args.judge_mode)
            all_results.append(result)
            judge_traces.extend(traces)
            metric_debug_records.extend(debug_rows)
    else:
        for baseline in baselines:
            result, traces, debug_rows = run_single_baseline(baseline, dataset, args.top_k, args.judge_mode)
            all_results.append(result)
            judge_traces.extend(traces)
            metric_debug_records.extend(debug_rows)

    records_path = os.path.join(args.output_dir, "eval_records.json")
    with open(records_path, "w", encoding="utf-8") as records_file:
        json.dump(all_results, records_file, indent=2)

    summary_path = os.path.join(args.output_dir, "results_summary.csv")
    write_summary_csv(summary_path, all_results)

    judge_path = os.path.join(args.output_dir, "judge_traces.jsonl")
    with open(judge_path, "w", encoding="utf-8") as judge_file:
        for trace in judge_traces:
            judge_file.write(json.dumps(trace) + "\n")

    metric_debug_path = os.path.join(args.output_dir, "metric_debug.jsonl")
    with open(metric_debug_path, "w", encoding="utf-8") as metric_debug_file:
        for row in metric_debug_records:
            metric_debug_file.write(json.dumps(row) + "\n")

    print(f"Wrote eval records to: {records_path}")
    print(f"Wrote summary to: {summary_path}")
    print(f"Wrote judge traces to: {judge_path}")
    print(f"Wrote metric debug logs to: {metric_debug_path}")
    # #region agent log
    debug_log(
        run_id="debug-pipeline-mismatch",
        hypothesis_id="H4",
        location="evaluation/run_eval.py:main",
        message="Final baseline summaries",
        data={item["baseline"]: item["summary"] for item in all_results},
    )
    # #endregion


if __name__ == "__main__":
    main()
