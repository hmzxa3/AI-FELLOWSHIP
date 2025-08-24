from __future__ import annotations
import time
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from .tokenizer_helpers import estimate_tokens_for_provider
from config import (
    OPENAI_API_KEY, GEMINI_API_KEY, MISTRAL_API_KEY,
    DEFAULT_MODELS, REQUEST_TIMEOUT_S, PRICING
)


try:
    import google.generativeai as genai
except Exception:  
    genai = None

try:
    from openai import OpenAI
except Exception: 
    OpenAI = None

try:
    from mistralai import Mistral
except Exception: 
    Mistral = None


@dataclass
class LLMResult:
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    output_text: str


class ProviderNotAvailable(RuntimeError):
    pass


def _estimate_cost(provider: str, prompt_toks: int, completion_toks: int) -> float:
    p = PRICING.get(provider, {"input": 0.0, "output": 0.0})
    return (prompt_toks/1000.0)*p["input"] + (completion_toks/1000.0)*p["output"]


def _safe_len(s: Optional[str]) -> int:
    return len(s or "")


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10),
       retry=retry_if_exception_type((TimeoutError,)))
def gemini_summary(text: str, model: Optional[str]=None, system: Optional[str]=None) -> LLMResult:
    if genai is None:
        raise ProviderNotAvailable("google-generativeai is not installed.")
    if not GEMINI_API_KEY:
        raise ProviderNotAvailable("GEMINI_API_KEY not set.")
    genai.configure(api_key=GEMINI_API_KEY)
    model = model or DEFAULT_MODELS["gemini"]
    prompt = f"Summarize the following text in 3-5 bullet points:\n\n{text}"

    gmodel = genai.GenerativeModel(model)
    resp = gmodel.generate_content(prompt, request_options={"timeout": REQUEST_TIMEOUT_S})
    out = resp.text or ""

    prompt_toks = estimate_tokens_for_provider("gemini", prompt)
    completion_toks = estimate_tokens_for_provider("gemini", out)
    return LLMResult(
        provider="gemini",
        model=model,
        prompt_tokens=prompt_toks,
        completion_tokens=completion_toks,
        total_tokens=prompt_toks+completion_toks,
        cost_usd=_estimate_cost("gemini", prompt_toks, completion_toks),
        output_text=out.strip()
    )


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10),
       retry=retry_if_exception_type((TimeoutError,)))
def openai_summary(text: str, model: Optional[str]=None, system: Optional[str]=None) -> LLMResult:
    if OpenAI is None:
        raise ProviderNotAvailable("openai SDK is not installed.")
    from config import OPENAI_API_KEY
    if not OPENAI_API_KEY:
        raise ProviderNotAvailable("OPENAI_API_KEY not set.")
    model = model or DEFAULT_MODELS["openai"]
    client = OpenAI(api_key=OPENAI_API_KEY)
    messages = []
    if system:
        messages.append({"role":"system","content":system})
    messages.append({"role":"user","content":f"Summarize the following text in 3-5 bullet points:\n\n{text}"})
    resp = client.chat.completions.create(model=model, messages=messages, temperature=0.2, timeout=REQUEST_TIMEOUT_S)
    out = resp.choices[0].message.content or ""

    prompt_toks = estimate_tokens_for_provider("openai", "\n".join([m["content"] for m in messages]))
    completion_toks = estimate_tokens_for_provider("openai", out)
    return LLMResult(
        provider="openai",
        model=model,
        prompt_tokens=prompt_toks,
        completion_tokens=completion_toks,
        total_tokens=prompt_toks+completion_toks,
        cost_usd=_estimate_cost("openai", prompt_toks, completion_toks),
        output_text=out.strip()
    )


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10),
       retry=retry_if_exception_type((TimeoutError,)))
def mistral_summary(text: str, model: Optional[str]=None, system: Optional[str]=None) -> LLMResult:
    if Mistral is None:
        raise ProviderNotAvailable("mistralai SDK is not installed.")
    if not MISTRAL_API_KEY:
        raise ProviderNotAvailable("MISTRAL_API_KEY not set.")
    model = model or DEFAULT_MODELS["mistral"]
    client = Mistral(api_key=MISTRAL_API_KEY)
    messages = []
    if system:
        messages.append({"role":"system","content":system})
    messages.append({"role":"user","content":f"Summarize the following text in 3-5 bullet points:\n\n{text}"})
    resp = client.chat.complete(model=model, messages=messages, temperature=0.2, timeout=REQUEST_TIMEOUT_S)
    out = resp.choices[0].message.content or ""

    prompt_toks = estimate_tokens_for_provider("mistral", "\n".join([m["content"] for m in messages]))
    completion_toks = estimate_tokens_for_provider("mistral", out)
    return LLMResult(
        provider="mistral",
        model=model,
        prompt_tokens=prompt_toks,
        completion_tokens=completion_toks,
        total_tokens=prompt_toks+completion_toks,
        cost_usd=_estimate_cost("mistral", prompt_toks, completion_toks),
        output_text=out.strip()
    )


def summarize(text: str, provider: str, model: Optional[str]=None, system: Optional[str]=None) -> LLMResult:
    provider = (provider or "").lower()
    if provider == "gemini":
        return gemini_summary(text, model=model, system=system)
    if provider == "openai":
        return openai_summary(text, model=model, system=system)
    if provider == "mistral":
        return mistral_summary(text, model=model, system=system)
    raise ValueError(f"Unsupported provider: {provider}")
