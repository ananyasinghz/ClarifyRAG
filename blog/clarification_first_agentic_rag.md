# Why AI Assistants Need to Ask Better Questions First

Most AI assistants are trained to respond quickly. But speed can become a problem when the question is ambiguous.

If someone asks, "Tell me about Python," do they mean the programming language or the snake? A standard RAG system may retrieve the wrong context first, then confidently generate a wrong answer. Once that happens, the conversation is already off track.

## The Idea: Clarification-First Agentic RAG

In this project, I built a clarification-first RAG policy. Instead of always answering immediately, the agent chooses one of three actions:

1. Ask one targeted clarification question
2. Retrieve evidence and answer directly
3. Abstain when evidence confidence is too low

This makes the system behave more like a careful assistant than a guessing machine.

## How It Works

The policy checks two kinds of signals:

- **Ambiguity signals**: query length, vague intent patterns, and polysemous terms
- **Confidence signals**: top retrieval score, score margin, and number of strong evidence documents

If ambiguity is high, the assistant asks a focused follow-up question. After clarification, it retrieves documents with the narrowed query and generates a grounded answer.

## Why This Matters

In real products, many user prompts are underspecified. Clarification-first behavior can:

- reduce irrelevant or hallucinated answers,
- improve factual alignment with retrieved sources,
- and make agent decisions auditable by logging why each action was chosen.

## What I Evaluate

I compare three settings:

- Vanilla RAG (never clarify)
- Always Clarify
- Policy-based DA-RAG (clarify only when needed)

The evaluation tracks relevance, faithfulness, clarification cost, latency, and abstention rate.

## What We Learned From Debugging

Our first metric table looked contradictory: one system showed strong retrieval precision but weak relevance. Instead of hiding this, we investigated the evaluation pipeline and found practical issues that often appear in real AI projects:

- document-id mapping mismatches can collapse retrieval metrics,
- judge output parsing needs strict formatting rules,
- and aggressive rounding can hide real latency differences.

After fixing these, the story became clearer:

- adaptive clarification improves retrieval reliability for ambiguous queries,
- but generation faithfulness remains the main bottleneck.

## Takeaway

For ambiguous questions, better retrieval starts with better disambiguation. But better retrieval alone is not enough: the generation stage must stay tightly grounded in evidence. That trade-off is the real research contribution of this project.
