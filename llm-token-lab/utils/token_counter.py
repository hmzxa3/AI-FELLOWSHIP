# utils/token_counter.py
from typing import Dict, Optional
import tiktoken
from .tokenizer_helpers import tokenize_text

def count_tokens(text: str, model: str = "tiktoken") -> int:
    """
    Count tokens using different tokenization methods.
    
    Args:
        text: Input text to tokenize
        model: Tokenization model ('tiktoken', 'gpt2', 'bert', 'gemini')
    
    Returns:
        Number of tokens
    """
    if not text or not text.strip():
        return 0
    
    try:
        if model == "tiktoken":
            enc = tiktoken.get_encoding("cl100k_base")
            return len(enc.encode(text))
        elif model in ["gpt2", "bert", "gemini"]:
            result = tokenize_text(text, model)
            return result.n_tokens
        else:
          
            return len(text.split())
    except Exception:
        # Fallback to word count if tokenization fails
        return len(text.split())

def get_token_stats(text: str, model: str = "tiktoken") -> Dict:
    """
    Get comprehensive token statistics.
    
    Args:
        text: Input text
        model: Tokenization model
    
    Returns:
        Dictionary with token statistics
    """
    if not text or not text.strip():
        return {
            "total_tokens": 0,
            "avg_token_length": 0,
            "max_token_length": 0,
            "min_token_length": 0,
            "unique_tokens": 0,
            "char_to_token_ratio": 0,
            "empty_input": True
        }
    
    try:
        result = tokenize_text(text, model)
        return {
            "total_tokens": result.n_tokens,
            "avg_token_length": result.stats["avg_token_len"],
            "max_token_length": result.stats["max_token_len"],
            "min_token_length": result.stats["min_token_len"],
            "unique_tokens": result.stats["unique_tokens"],
            "char_to_token_ratio": result.stats["char_to_token_ratio"],
            "empty_input": result.stats["empty_input"],
            "most_common_token": result.stats["most_common_token"],
            "most_common_count": result.stats["most_common_count"]
        }
    except Exception as e:
        return {
            "total_tokens": len(text.split()),
            "error": str(e),
            "fallback_used": True
        }
