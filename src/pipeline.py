from typing import Dict, List, Optional
import logging
import time
import json
import os
import uuid
import random
from retriever import DynamicRetriever
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import torch

logger = logging.getLogger(__name__)

class DynamicRAGPipeline:
    def __init__(self, policy_config: Optional[Dict] = None):
        logger.info("Initializing DynamicRAGPipeline")
        seed = 42 if not policy_config else policy_config.get("seed", 42)
        self._set_seed(seed)
        self.retriever = DynamicRetriever()
        model_name = "facebook/bart-large-cnn"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.generator = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.generator.to(self.device)
        self.conversation_history = []
        self.pending_clarifications: Dict[str, Dict] = {}
        self.policy_config = {
            "tau_ask": 0.55,
            "tau_retrieve_min": 0.42,
            "min_docs": 1,
            "max_clarification_turns": 2,
            "max_docs_for_answer": 3,
            "seed": seed,
            "generation": {
                "max_length": 150,
                "min_length": 50,
                "num_beams": 4,
                "length_penalty": 2.0,
                "early_stopping": True,
            },
        }
        if policy_config:
            self.policy_config.update(policy_config)

        self.logs_dir = os.path.join(os.path.dirname(__file__), "..", "results")
        os.makedirs(self.logs_dir, exist_ok=True)
        self.decision_log_path = os.path.join(self.logs_dir, "policy_decisions.jsonl")
        self.metrics = {
            'total_queries': 0,
            'successful_queries': 0,
            'failed_queries': 0,
            'average_response_time': 0,
            'wikipedia_fetch_times': [],
            'generation_times': [],
            'clarification_turns': [],
            'abstentions': 0
        }
        logger.info(f"DynamicRAGPipeline initialized successfully on {self.device}")

    def process_query(self, query: str, session_id: Optional[str] = None) -> Dict:
        start_time = time.time()
        self.metrics['total_queries'] += 1
        active_session = session_id or "default"

        try:
            query = query.strip()
            if not query:
                raise ValueError("Query cannot be empty.")

            query_id = str(uuid.uuid4())
            if active_session in self.pending_clarifications:
                query = self._merge_clarification(active_session, query)

            documents = self.retriever.retrieve_top_documents(query)
            if not documents:
                raise ValueError("No relevant documents found")

            policy_info = self._decide_policy_state(query, documents, active_session)
            state = policy_info["state"]
            topics = documents[0].get("topics", [])
            primary_topic = topics[0] if topics else "general topic"

            if state == "ASK_CLARIFICATION":
                ambiguity_source = self.retriever.classify_ambiguity_source(query, topics)
                clarification_questions = self.retriever.generate_clarification_questions(
                    broad_topic=primary_topic,
                    query=query,
                    ambiguity_source=ambiguity_source,
                )
                turn_count = self.pending_clarifications.get(active_session, {}).get("turn_count", 0) + 1
                self.pending_clarifications[active_session] = {
                    "original_query": self.pending_clarifications.get(active_session, {}).get("original_query", query),
                    "turn_count": turn_count,
                }
                self.metrics["clarification_turns"].append(turn_count)
                response_time = time.time() - start_time
                self._log_decision(
                    query_id=query_id,
                    query=query,
                    state=state,
                    policy_info=policy_info,
                    latency_ms=int(response_time * 1000),
                    final_outcome="clarification_requested",
                )
                return {
                    "response_type": "clarification",
                    'response': f"Before I answer, I need one clarification about {primary_topic}.",
                    'clarification_needed': True,
                    'topics': topics,
                    'questions': clarification_questions,
                    "policy_state": state,
                    "query_id": query_id,
                    "metrics": {
                        "response_time": response_time,
                        "ambiguity_score": policy_info["ambiguity_score"],
                        "top1_score": policy_info["top1"],
                        "score_margin": policy_info["score_margin"],
                    },
                }

            if state == "ABSTAIN":
                response_time = time.time() - start_time
                self.metrics["abstentions"] += 1
                self._log_decision(
                    query_id=query_id,
                    query=query,
                    state=state,
                    policy_info=policy_info,
                    latency_ms=int(response_time * 1000),
                    final_outcome="abstained_low_confidence",
                )
                return {
                    "response_type": "abstain",
                    "response": "I do not have enough reliable evidence to answer confidently. Please refine your question with more detail.",
                    "clarification_needed": False,
                    "policy_state": state,
                    "query_id": query_id,
                    "sources": [],
                    "metrics": {
                        "response_time": response_time,
                        "ambiguity_score": policy_info["ambiguity_score"],
                        "top1_score": policy_info["top1"],
                        "score_margin": policy_info["score_margin"],
                    },
                }

            generation_start = time.time()
            selected_docs = documents[: self.policy_config["max_docs_for_answer"]]
            context = "\n".join([doc.get('summary', '') or doc.get('content', '') for doc in selected_docs])
            response = self._generate_response(query, context)
            generation_time = time.time() - generation_start
            self.metrics['generation_times'].append(generation_time)

            sources = [{
                'title': doc.get('title', ''),
                'url': doc.get('url', ''),
                'relevance_score': doc.get('relevance_score', 0.0)
            } for doc in selected_docs]

            self.conversation_history.append({
                "query_id": query_id,
                'query': query,
                'response': response,
                'sources': sources,
                "policy_state": state,
                'timestamp': time.time(),
            })
            if active_session in self.pending_clarifications:
                del self.pending_clarifications[active_session]

            self.metrics['successful_queries'] += 1
            total_time = time.time() - start_time
            self.metrics['average_response_time'] = (
                (self.metrics['average_response_time'] * (self.metrics['successful_queries'] - 1) + total_time)
                / self.metrics['successful_queries']
            )
            self._log_decision(
                query_id=query_id,
                query=query,
                state=state,
                policy_info=policy_info,
                latency_ms=int(total_time * 1000),
                final_outcome="answered",
            )

            return {
                "response_type": "answer",
                'response': response,
                "policy_state": state,
                "query_id": query_id,
                'sources': sources,
                'metrics': {
                    'response_time': total_time,
                    'generation_time': generation_time,
                    'wikipedia_fetch_time': self.retriever.metrics['wikipedia_fetch_time'][-1] if self.retriever.metrics['wikipedia_fetch_time'] else 0.0,
                    "ambiguity_score": policy_info["ambiguity_score"],
                    "top1_score": policy_info["top1"],
                    "score_margin": policy_info["score_margin"],
                }
            }

        except Exception as e:
            self.metrics['failed_queries'] += 1
            logger.error(f"Error processing query: {str(e)}")
            return {
                'error': str(e),
                'response': "I apologize, but I encountered an error processing your query. Please try rephrasing it or ask about a different topic.",
                'sources': [],
                'metrics': {
                    'response_time': time.time() - start_time,
                    'error_type': type(e).__name__
                }
            }

    def _decide_policy_state(self, query: str, documents: List[Dict], session_id: str) -> Dict:
        ambiguity_source = self.retriever.classify_ambiguity_source(
            query,
            documents[0].get("topics", []) if documents else [],
        )
        ambiguity_score_map = {
            "polysemy": 0.9,
            "vague_intent": 0.75,
            "underspecified_scope": 0.65,
            "topic_spread": 0.6,
            "specific_enough": 0.25,
        }
        ambiguity_score = ambiguity_score_map.get(ambiguity_source, 0.5)
        top1 = documents[0].get("relevance_score", 0.0) if documents else 0.0
        top2 = documents[1].get("relevance_score", 0.0) if len(documents) > 1 else 0.0
        score_margin = top1 - top2
        evidence_count = sum(
            1 for doc in documents if doc.get("relevance_score", 0.0) >= self.policy_config["tau_retrieve_min"]
        )
        turn_count = self.pending_clarifications.get(session_id, {}).get("turn_count", 0)
        can_ask_more = turn_count < self.policy_config["max_clarification_turns"]

        if ambiguity_score >= self.policy_config["tau_ask"] and can_ask_more:
            state = "ASK_CLARIFICATION"
        elif top1 < self.policy_config["tau_retrieve_min"] or evidence_count < self.policy_config["min_docs"]:
            state = "ABSTAIN"
        else:
            state = "RETRIEVE_AND_ANSWER"

        return {
            "state": state,
            "ambiguity_score": ambiguity_score,
            "ambiguity_source": ambiguity_source,
            "top1": top1,
            "top2": top2,
            "score_margin": score_margin,
            "evidence_count": evidence_count,
        }

    def _merge_clarification(self, session_id: str, clarification_response: str) -> str:
        original = self.pending_clarifications[session_id].get("original_query", "")
        return f"{original}. Clarification: {clarification_response}".strip()

    def _generate_response(self, query: str, context: str) -> str:
        input_text = f"question: {query} context: {context}"
        inputs = self.tokenizer(input_text, max_length=1024, truncation=True, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        generation_cfg = self.policy_config.get("generation", {})
        outputs = self.generator.generate(
            **inputs,
            max_length=generation_cfg.get("max_length", 150),
            min_length=generation_cfg.get("min_length", 50),
            num_beams=generation_cfg.get("num_beams", 4),
            length_penalty=generation_cfg.get("length_penalty", 2.0),
            early_stopping=generation_cfg.get("early_stopping", True),
        )
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        return response + "\n\nThis information is from Wikipedia."

    def _set_seed(self, seed: int) -> None:
        random.seed(seed)
        try:
            import numpy as np  # pylint: disable=import-outside-toplevel

            np.random.seed(seed)
        except Exception:
            pass
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _log_decision(self, query_id: str, query: str, state: str, policy_info: Dict, latency_ms: int, final_outcome: str) -> None:
        record = {
            "query_id": query_id,
            "query": query,
            "state": state,
            "ambiguity_score": policy_info.get("ambiguity_score", 0.0),
            "ambiguity_source": policy_info.get("ambiguity_source", "unknown"),
            "top1": policy_info.get("top1", 0.0),
            "margin": policy_info.get("score_margin", 0.0),
            "k_docs": policy_info.get("evidence_count", 0),
            "latency_ms": latency_ms,
            "final_outcome": final_outcome,
            "timestamp": time.time(),
        }
        with open(self.decision_log_path, "a", encoding="utf-8") as decision_log:
            decision_log.write(json.dumps(record) + "\n")

    def get_conversation_history(self, limit: Optional[int] = None) -> List[Dict]:
        if limit is None:
            return self.conversation_history
        return self.conversation_history[-limit:]

    def get_metrics(self) -> Dict:
        clarification_avg = (
            sum(self.metrics["clarification_turns"]) / len(self.metrics["clarification_turns"])
            if self.metrics["clarification_turns"]
            else 0.0
        )
        return {
            **self.metrics,
            "policy_config": self.policy_config,
            "avg_clarification_turns": clarification_avg,
            "decision_log_path": self.decision_log_path,
        }
