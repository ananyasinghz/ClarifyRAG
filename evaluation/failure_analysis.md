# Failure Analysis: Clarification-First RAG

This document summarizes representative failure and trade-off cases from the latest evaluation artifacts.

## Representative Cases

1. **Good retrieval, weak answer relevance**
   - Query type: ambiguous
   - Pattern: retrieved `relevant_doc_ids` overlap with gold (`precision@k > 0`), but answer text still has low relevance score.
   - Likely cause: generation prompt does not force enough grounding from retrieved context.
   - Fix: add explicit citation-constrained generation and refusal on unsupported claims.

2. **Clarification helped retrieval but did not improve faithfulness**
   - Query type: ambiguous, with clarification turn
   - Pattern: clarification turn count = 1 and retrieval improves, but faithfulness remains low.
   - Likely cause: retrieval is focused but generation summarizes loosely.
   - Fix: include source snippets directly in prompt and add faithfulness-focused judge penalties.

3. **Vanilla baseline retrieves mismatched docs**
   - Query type: polysemous
   - Pattern: low precision/recall compared to policy baseline.
   - Likely cause: no disambiguation step, first-shot retrieval picks wrong sense.
   - Fix: keep clarification policy and improve ambiguity detector thresholds.

4. **Always-clarify over-clarifies simple queries**
   - Query type: unambiguous
   - Pattern: forced clarification increases interaction cost without quality gains.
   - Likely cause: unconditional clarify policy.
   - Fix: preserve policy gating to ask only when ambiguity score exceeds threshold.

5. **Latency underreported in earlier runs**
   - Pattern: rounded latency looked like zero in summary.
   - Likely cause: coarse rounding + fast lightweight simulation path.
   - Fix: preserve full float latency and report stage-level latency fields.

## Core Failure Modes

1. **Generation grounding bottleneck**
   - Retrieval improves faster than final answer faithfulness.

2. **Metric plumbing sensitivity**
   - Small ID-mapping bugs can collapse precision/recall to zero.

3. **Policy-cost trade-off**
   - More clarification is not always better for total quality.

4. **Judge robustness dependency**
   - LLM judge parsing must be strict and audited with fallback tags.

## Proposed Next Fixes

1. Add quote-level evidence extraction in answer generation.
2. Add abstain-on-weak-grounding gate before final answer.
3. Add calibration set with manually graded relevance/faithfulness.
4. Report slice-level metrics (polysemy vs vague-intent vs unambiguous).
