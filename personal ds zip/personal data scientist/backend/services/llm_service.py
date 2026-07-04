"""
llm_service.py
--------------
Centralised LLM layer with automatic provider fallback.

Priority order:
  1. Gemini 2.5 Flash  (Google Generative AI)
  2. Groq              (Llama 3.3 70B Versatile)
  3. OpenRouter        (DeepSeek V3)

Public API
----------
  generate_response(prompt) -> LLMResponse
  generate_chat_response(prompt, system_instruction, contents) -> LLMResponse
"""

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

import requests
from dotenv import load_dotenv

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ── Model identifiers ─────────────────────────────────────────────────────────
GEMINI_MODEL = "gemini-2.5-flash"
GROQ_MODEL = "llama-3.3-70b-versatile"
OPENROUTER_MODEL = "deepseek/deepseek-chat-v3-0324:free"

# ── Retry config ──────────────────────────────────────────────────────────────
RATE_LIMIT_MAX_RETRIES = 3
NETWORK_MAX_RETRIES = 2
BACKOFF_BASE_SECONDS = 5


# ── Response dataclass ────────────────────────────────────────────────────────
@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str


# ── Lazy key reader — always re-reads .env using absolute path ───────────────
_ENV_PATH = Path(__file__).resolve().parents[3] / ".env"


def _get_key(name: str) -> str:
    load_dotenv(dotenv_path=_ENV_PATH, override=True)
    return os.getenv(name, "")


# ── Error classifiers ─────────────────────────────────────────────────────────
def _is_daily_quota(err: str) -> bool:
    markers = [
        "GenerateRequestsPerDayPerProjectPerModel",
        "generate_content_free_tier_requests",
        "PerDay",
        "per_day",
        "daily quota",
        "quota exceeded",
    ]
    return any(m.lower() in err.lower() for m in markers)


def _is_rate_limit(err: str) -> bool:
    markers = ["429", "too many requests", "rate limit", "retry after", "resource_exhausted"]
    return any(m.lower() in err.lower() for m in markers)


def _is_network_error(err: str) -> bool:
    markers = ["connection", "timeout", "network", "unreachable", "socket"]
    return any(m.lower() in err.lower() for m in markers)


# ── Provider: Gemini ──────────────────────────────────────────────────────────
def call_gemini(prompt: str, system_instruction: str = None, contents: list = None) -> LLMResponse:
    try:
        import google.generativeai as genai
    except ImportError as exc:
        raise RuntimeError("google-generativeai not installed") from exc

    key = _get_key("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set in .env")

    genai.configure(api_key=key)
    kwargs = {"model_name": GEMINI_MODEL}
    if system_instruction:
        kwargs["system_instruction"] = system_instruction

    model = genai.GenerativeModel(**kwargs)
    payload = contents if contents is not None else prompt
    response = model.generate_content(payload)
    return LLMResponse(text=response.text, provider="gemini", model=GEMINI_MODEL)


# ── Provider: Groq ────────────────────────────────────────────────────────────
def call_groq(prompt: str, system_instruction: str = None) -> LLMResponse:
    key = _get_key("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set in .env")

    messages = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
    messages.append({"role": "user", "content": prompt})

    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"model": GROQ_MODEL, "messages": messages},
        timeout=60,
    )
    resp.raise_for_status()
    return LLMResponse(
        text=resp.json()["choices"][0]["message"]["content"],
        provider="groq",
        model=GROQ_MODEL,
    )


# ── Provider: OpenRouter ──────────────────────────────────────────────────────
def call_openrouter(prompt: str, system_instruction: str = None) -> LLMResponse:
    key = _get_key("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set in .env")

    messages = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
    messages.append({"role": "user", "content": prompt})

    resp = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/personal-data-scientist",
            "X-Title": "Personal Data Scientist",
        },
        json={"model": OPENROUTER_MODEL, "messages": messages},
        timeout=60,
    )
    resp.raise_for_status()
    return LLMResponse(
        text=resp.json()["choices"][0]["message"]["content"],
        provider="openrouter",
        model=OPENROUTER_MODEL,
    )


# ── Retry wrapper ─────────────────────────────────────────────────────────────
def _call_with_retry(provider_fn, label: str, *args, **kwargs) -> LLMResponse:
    last_exc = None
    attempt = 0

    while attempt <= max(RATE_LIMIT_MAX_RETRIES, NETWORK_MAX_RETRIES):
        try:
            return provider_fn(*args, **kwargs)
        except Exception as exc:
            err = str(exc)
            last_exc = exc

            # Missing API key — skip this provider immediately, no retry
            if "not set in .env" in err or "not installed" in err:
                logger.warning("%s skipped: %s", label, err)
                raise

            if _is_daily_quota(err):
                logger.warning("%s daily quota exceeded. Switching provider immediately.", label)
                raise  # no sleep — quota is gone for the day

            if _is_rate_limit(err):
                if attempt < RATE_LIMIT_MAX_RETRIES:
                    wait = BACKOFF_BASE_SECONDS * (2 ** attempt)
                    logger.warning("%s rate-limited. Retrying in %ds (attempt %d/%d)...",
                                   label, wait, attempt + 1, RATE_LIMIT_MAX_RETRIES)
                    time.sleep(wait)
                    attempt += 1
                    continue
                logger.warning("%s rate-limit retries exhausted. Switching provider.", label)
                raise

            if _is_network_error(err):
                if attempt < NETWORK_MAX_RETRIES:
                    logger.warning("%s network error. Retrying in %ds (attempt %d/%d)...",
                                   label, BACKOFF_BASE_SECONDS, attempt + 1, NETWORK_MAX_RETRIES)
                    time.sleep(BACKOFF_BASE_SECONDS)
                    attempt += 1
                    continue
                logger.warning("%s network retries exhausted. Switching provider.", label)
                raise

            raise  # unknown error — fail fast

    raise last_exc


# ── Public API ────────────────────────────────────────────────────────────────
def generate_response(prompt: str) -> LLMResponse:
    """Gemini → Groq → OpenRouter fallback chain for simple prompts."""
    logger.info("Trying Gemini (%s)...", GEMINI_MODEL)
    try:
        result = _call_with_retry(call_gemini, "Gemini", prompt)
        logger.info("Gemini succeeded.")
        return result
    except Exception as exc:
        logger.warning("Gemini failed: %s", str(exc)[:200])

    logger.info("Switching to Groq (%s)...", GROQ_MODEL)
    try:
        result = _call_with_retry(call_groq, "Groq", prompt)
        logger.info("Groq succeeded.")
        return result
    except Exception as exc:
        logger.warning("Groq failed: %s", str(exc)[:200])

    logger.info("Switching to OpenRouter (%s)...", OPENROUTER_MODEL)
    try:
        result = _call_with_retry(call_openrouter, "OpenRouter", prompt)
        logger.info("OpenRouter succeeded.")
        return result
    except Exception as exc:
        logger.error("OpenRouter failed: %s", str(exc)[:200])
        raise RuntimeError("All LLM providers failed. Check your API keys and quotas.") from exc


def generate_chat_response(
    prompt: str,
    system_instruction: str = None,
    contents: list = None,
) -> LLMResponse:
    """Gemini → Groq → OpenRouter fallback chain with system instruction + chat history."""
    logger.info("Trying Gemini (%s)...", GEMINI_MODEL)
    try:
        result = _call_with_retry(call_gemini, "Gemini", prompt, system_instruction, contents)
        logger.info("Gemini succeeded.")
        return result
    except Exception as exc:
        logger.warning("Gemini failed: %s", str(exc)[:200])

    logger.info("Switching to Groq (%s)...", GROQ_MODEL)
    try:
        result = _call_with_retry(call_groq, "Groq", prompt, system_instruction)
        logger.info("Groq succeeded.")
        return result
    except Exception as exc:
        logger.warning("Groq failed: %s", str(exc)[:200])

    logger.info("Switching to OpenRouter (%s)...", OPENROUTER_MODEL)
    try:
        result = _call_with_retry(call_openrouter, "OpenRouter", prompt, system_instruction)
        logger.info("OpenRouter succeeded.")
        return result
    except Exception as exc:
        logger.error("OpenRouter failed: %s", str(exc)[:200])
        raise RuntimeError("All LLM providers failed. Check your API keys and quotas.") from exc
