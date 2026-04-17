# DA-RAG: Clarification-First Agentic RAG

DA-RAG is a clarification-first Retrieval-Augmented Generation system designed for ambiguous user queries. Instead of always answering immediately, the agent decides whether to ask a focused follow-up question, retrieve and answer, or abstain when evidence is weak.

## Research Claim and Hypothesis

**Core claim:** A clarification-first retrieval policy improves answer relevance and factuality for ambiguous queries in agentic RAG.

**Hypothesis:** Compared with vanilla RAG, policy-based clarification-first RAG improves relevance and faithfulness on ambiguous queries while keeping clarification turns bounded.

## Agent Behavior (Method Specification)

The agent follows a deterministic policy over three states:

- `ASK_CLARIFICATION`
- `RETRIEVE_AND_ANSWER`
- `ABSTAIN`

### Policy Inputs

- Ambiguity signals:
  - query length
  - ambiguity source class (`polysemy`, `vague_intent`, `underspecified_scope`, `topic_spread`)
- Retrieval confidence signals:
  - top-1 relevance score
  - score margin (`top1 - top2`)
  - minimum document count above confidence threshold

### Policy Rules (v1)

1. If `ambiguity_score >= tau_ask`, ask a clarification question (up to `max_clarification_turns`).
2. Otherwise, run retrieval confidence checks.
3. If confidence is too low (`top1 < tau_retrieve_min` or low evidence count), abstain.
4. Else retrieve top-k evidence and generate an answer.

## Formal Problem Setup

### Input
- `query`: current user question
- `session_id` (optional): links turns so clarification answers are merged with the original query
- `chat_history` (implicit in pipeline state): previous turns for the same `session_id`
- retrieval corpus: fetched documents and candidate evidence passages

### Policy
- deterministic state machine:
  - `ASK_CLARIFICATION`
  - `RETRIEVE_AND_ANSWER`
  - `ABSTAIN`
- transition logic:
  - ambiguity features (`polysemy`, `vague_intent`, `underspecified_scope`, `topic_spread`)
  - confidence features (`top1`, `top1-top2`, evidence count)

### Output
- final response text
- source evidence list (`title`, `url`, relevance score)
- decision trace (`policy_state`, ambiguity score, confidence scores, query id)

### Ambiguous vs Unambiguous Definition
- **Ambiguous query**: more than one plausible interpretation or underspecified intent (for example, `Tell me about Python`).
- **Unambiguous query**: single clear intent and scope (for example, `What is gradient descent?`).

## Repository Structure

- `src/retriever.py`: document retrieval, ambiguity-source classification, targeted clarification templates
- `src/pipeline.py`: policy state machine, thresholding, clarification turn control, decision logging
- `evaluation/`: benchmark dataset, evaluation runner, and metrics aggregation
- `evaluation/config.py`: pinned policy/eval/generation configuration
- `paper/`: LaTeX partial draft
- `blog/`: short public-facing explanation

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Quick Usage

```python
from src.pipeline import DynamicRAGPipeline

pipeline = DynamicRAGPipeline()
result = pipeline.process_query("Tell me about Python", session_id="demo")
print(result["policy_state"])
print(result["response"])
```

If the policy asks a clarification, send the user reply in the next call with the same `session_id`:

```python
follow_up = pipeline.process_query("I mean Python programming language for backend APIs", session_id="demo")
print(follow_up["policy_state"])
print(follow_up["response"])
```

## Evaluation

Run all baselines:

```bash
python evaluation/run_eval.py --dataset evaluation/dataset_ambiguous.jsonl --output_dir results --mode lightweight --judge_mode openai --seed 42
```

Run with full pipeline models (if all dependencies are installed):

```bash
python evaluation/run_eval.py --dataset evaluation/dataset_ambiguous.jsonl --output_dir results --mode pipeline --judge_mode openai --seed 42
```

This produces:

- `results/eval_records.json`
- `results/results_summary.csv`
- `results/judge_traces.jsonl`
- `results/policy_decisions.jsonl` (pipeline mode decision traces)

Evaluation metrics include:
- relevance proxy and faithfulness proxy
- LLM-judge relevance and faithfulness scores
- `precision@k` and `recall@k` retrieval metrics
- clarification-turn count, latency, and abstention rate

## Reproducibility Notes

- Seed controls are applied in both `src/pipeline.py` and `evaluation/run_eval.py`.
- Centralized config is stored in `evaluation/config.py`:
  - policy thresholds
  - generation parameters
  - judge model settings
- Known nondeterminism caveat:
  - external APIs and model backends can still introduce minor variation across runs.

## End-to-End Runbook (Show Everything)

### 1) Run tests
```bash
python -m unittest discover -s tests
```

### 2) Run baseline evaluation
```bash
python evaluation/run_eval.py --dataset evaluation/dataset_ambiguous.jsonl --output_dir results --mode lightweight --judge_mode proxy --seed 42
```

### 3) Run full pipeline evaluation
```bash
python evaluation/run_eval.py --dataset evaluation/dataset_ambiguous.jsonl --output_dir results --mode pipeline --judge_mode openai --seed 42
```

### 4) Start API server
```bash
python web/app.py
```

### 5) Send a query (single-turn)
```bash
curl -X POST http://localhost:5000/api/query -H "Content-Type: application/json" -d "{\"query\":\"What is RAG?\"}"
```

### 6) Send a clarification follow-up (multi-turn with same session id)
Python snippet:
```python
from src.pipeline import DynamicRAGPipeline

pipeline = DynamicRAGPipeline()
first = pipeline.process_query("Tell me about Python", session_id="demo_user_1")
print(first["policy_state"], first["response"], first.get("questions"))

second = pipeline.process_query("I mean Python programming language", session_id="demo_user_1")
print(second["policy_state"], second["response"], second["sources"])
```

### 7) Where to inspect outputs
- `results/results_summary.csv`: aggregate metrics per baseline
- `results/eval_records.json`: per-query records and summaries
- `results/judge_traces.jsonl`: judge prompts/outputs
- `results/policy_decisions.jsonl`: policy transitions in pipeline mode

## Deliverables Coverage

- Draft paper idea, question, methodology, and contribution: captured in `paper/`
- Reproducible code sample: this repository
- Short blog post for broader audience: `blog/clarification_first_agentic_rag.md`

## License

MIT License. See `LICENSE`.
