"""
Configuration for API keys, default models, pricing, and runtime flags.
Environment variables (recommended: create a .env at project root):
- OPENAI_API_KEY
- GEMINI_API_KEY
- MISTRAL_API_KEY
"""

import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
OPENAI_API_KEY  = os.getenv("OPENAI_API_KEY", "")
GEMINI_API_KEY  = os.getenv("GEMINI_API_KEY", "")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")

DEFAULT_PROVIDER = os.getenv("DEFAULT_PROVIDER", "gemini") 
DEFAULT_MODELS = {
    "gemini":  os.getenv("GEMINI_MODEL", "gemini-1.5-pro"),
    "openai":  os.getenv("OPENAI_MODEL", "gpt-4o"),
    "mistral": os.getenv("MISTRAL_MODEL", "mistral-medium-latest"),
}


PRICING = {
    
    "gemini":  {"input": 0.00035, "output": 0.00053},  
    "openai":  {"input": 0.00015, "output": 0.00060},  
    "mistral": {"input": 0.00020, "output": 0.00060},  
}


REQUEST_TIMEOUT_S = int(os.getenv("REQUEST_TIMEOUT_S", "60"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
RATE_LIMIT_RPS = float(os.getenv("RATE_LIMIT_RPS", "2"))  
DATA_DIR = os.getenv("DATA_DIR", "data")
RESULTS_DIR = os.path.join(DATA_DIR, "results")
SAMPLES_DIR = os.path.join(DATA_DIR, "sample_texts")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(SAMPLES_DIR, exist_ok=True)
