import re
from typing import Dict, List, Tuple
from sentence_transformers import SentenceTransformer
import logging
import time
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import os
from datetime import timedelta

logger = logging.getLogger(__name__)
try:
    import wikipedia
except ImportError:
    wikipedia = None

class DynamicRetriever:
    def __init__(self, model_name: str = "facebook-dpr-ctx_encoder-single-nq-base"):
        logger.info(f"Initializing DynamicRetriever with model: {model_name}")

        self.embedding_model = SentenceTransformer(model_name)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        self.topic_hierarchy = {}

        self.metrics = {
            'retrieval_time': [],
            'narrowing_time': [],
            'topic_accuracy': [],
            'wikipedia_fetch_time': []
        }

        self.wiki_session = requests.Session()
        retries = Retry(total=3, backoff_factor=0.5, status_forcelist=[500, 502, 503, 504])
        self.wiki_session.mount('https://', HTTPAdapter(max_retries=retries))

        if wikipedia is not None:
            wikipedia.set_lang("en")
            wikipedia.set_rate_limiting(True, min_wait=timedelta(seconds=0.5))

        self.cache_dir = os.path.join(os.path.dirname(__file__), '..', 'cache')
        os.makedirs(self.cache_dir, exist_ok=True)

        logger.info("DynamicRetriever initialized successfully")

    def fetch_wikipedia_data(self, query: str, max_pages: int = 3) -> List[Dict]:
        start_time = time.time()
        results = []

        try:
            if wikipedia is None:
                return self._fallback_documents(query, max_pages=max_pages)
            search_results = wikipedia.search(query, results=max_pages)
            if not search_results:
                logger.warning(f"No Wikipedia pages found for query: {query}")
                return results

            for title in search_results:
                try:
                    page = wikipedia.page(title, auto_suggest=False)
                    relevance_score = self.estimate_relevance_score(query, page.summary)
                    page_data = {
                        'title': page.title,
                        'url': page.url,
                        'summary': page.summary,
                        'content': page.content,
                        'topics': self._extract_topics(page.content),
                        'relevance_score': relevance_score
                    }
                    results.append(page_data)
                except Exception as e:
                    logger.warning(f"Error fetching page {title}: {str(e)}")

        except Exception as e:
            logger.error(f"Error fetching Wikipedia data: {str(e)}")

        finally:
            fetch_time = time.time() - start_time
            self.metrics['wikipedia_fetch_time'].append(fetch_time)
            logger.info(f"Wikipedia fetch completed in {fetch_time:.2f}s")

        return results

    def _fallback_documents(self, query: str, max_pages: int = 3) -> List[Dict]:
        """Local fallback documents when wikipedia package is unavailable."""
        synthetic_docs: List[Dict] = []
        for index in range(max_pages):
            summary = f"Synthetic evidence {index + 1} for query '{query}'."
            synthetic_docs.append(
                {
                    "title": f"FallbackDoc{index + 1}",
                    "url": "",
                    "summary": summary,
                    "content": summary,
                    "topics": self._extract_topics(summary),
                    "relevance_score": self.estimate_relevance_score(query, summary),
                }
            )
        return synthetic_docs

    def _extract_topics(self, content: str) -> List[str]:
        if not content:
            return []
        headings = re.findall(r'==+\s*(.*?)\s*==+', content)
        clean_headings = [h.strip() for h in headings if len(h.strip()) > 2]
        return clean_headings if clean_headings else ["Overview", "Introduction"]

    def estimate_relevance_score(self, query: str, text: str) -> float:
        """Estimate dense relevance between query and text for policy confidence checks."""
        if not query or not text:
            return 0.0
        query_vector = self.embedding_model.encode(query, convert_to_numpy=True, normalize_embeddings=True)
        text_vector = self.embedding_model.encode(text[:1024], convert_to_numpy=True, normalize_embeddings=True)
        similarity = float((query_vector * text_vector).sum())
        # clamp to [0, 1] for easier thresholding in policy
        return max(0.0, min(1.0, (similarity + 1.0) / 2.0))

    def classify_ambiguity_source(self, query: str, topics: List[str]) -> str:
        """Classify ambiguity source to generate deterministic clarification prompts."""
        cleaned_query = query.strip().lower()
        token_count = len(cleaned_query.split())

        polysemous_terms = {"python", "apple", "jaguar", "java", "go", "mercury", "rust"}
        vague_patterns = (
            "tell me about",
            "explain",
            "help with",
            "i need info on",
            "what about"
        )

        if any(term in cleaned_query.split() for term in polysemous_terms):
            return "polysemy"
        if any(cleaned_query.startswith(pattern) for pattern in vague_patterns):
            return "vague_intent"
        if token_count <= 4:
            return "underspecified_scope"
        if len(topics) >= 4:
            return "topic_spread"
        return "specific_enough"

    def generate_clarification_questions(
        self,
        broad_topic: str,
        query: str = "",
        ambiguity_source: str = "vague_intent"
    ) -> List[str]:
        """Generate targeted, deterministic clarification prompts by ambiguity source."""
        topic = broad_topic or "this topic"
        source = ambiguity_source or self.classify_ambiguity_source(query, [topic])

        templates = {
            "polysemy": [
                f"Do you mean {topic} in the programming/technology context or a different domain?",
                f"What exact domain should I focus on for '{query or topic}'?"
            ],
            "vague_intent": [
                f"Should I give an overview of {topic}, compare options, or answer a specific question?",
                f"Do you want practical steps, conceptual explanation, or recent developments about {topic}?"
            ],
            "underspecified_scope": [
                f"Which part of {topic} should I focus on first?",
                f"What level do you want: beginner, intermediate, or advanced details on {topic}?"
            ],
            "topic_spread": [
                f"I found multiple subtopics under {topic}. Which one matters most to you?",
                f"Should I focus on fundamentals, applications, or limitations of {topic}?"
            ],
            "specific_enough": [
                f"I can answer directly on {topic}. Do you still want me to narrow to a subtopic first?"
            ]
        }
        return templates.get(source, templates["vague_intent"])

    def retrieve_top_documents(self, query: str, max_pages: int = 5) -> List[Dict]:
        """Retrieve and sort documents by relevance for the policy and answering stages."""
        documents = self.fetch_wikipedia_data(query, max_pages=max_pages)
        sorted_docs = sorted(documents, key=lambda doc: doc.get("relevance_score", 0.0), reverse=True)
        return sorted_docs
