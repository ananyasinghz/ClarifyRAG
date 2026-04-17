import os
from dotenv import load_dotenv

load_dotenv()

DEFAULT_SEED = 42

POLICY_CONFIG = {
    "tau_ask": 0.55,
    "tau_retrieve_min": 0.42,
    "min_docs": 1,
    "max_clarification_turns": 2,
    "max_docs_for_answer": 3,
}

GENERATION_CONFIG = {
    "max_length": 150,
    "min_length": 50,
    "num_beams": 4,
    "length_penalty": 2.0,
    "early_stopping": True,
}

EVAL_CONFIG = {
    "top_k": 3,
    "judge_model": "gpt-4o-mini",
    "judge_temperature": 0.0,
    "judge_max_tokens": 250,
    "openai_base_url": "https://api.openai.com/v1/chat/completions",
    "openai_api_key_env": "OPENAI_API_KEY",
}


def get_openai_api_key() -> str:
    return os.getenv(EVAL_CONFIG["openai_api_key_env"], "")
