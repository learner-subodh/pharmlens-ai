"""Opt-in OpenAI-compatible LangChain adapters, no automatic paid fallback."""
import os
from dataclasses import dataclass

@dataclass(frozen=True)
class Provider:
    label: str
    key_env: str
    base_url: str
    model: str
    docs: str

PROVIDERS = {
    "groq": Provider("Groq", "GROQ_API_KEY", "https://api.groq.com/openai/v1",
                     "openai/gpt-oss-20b", "https://console.groq.com/docs/rate-limits"),
    "gemini": Provider("Google AI Studio", "GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai/",
                       "gemini-3.1-flash-lite", "https://ai.google.dev/gemini-api/docs/pricing"),
    "openrouter": Provider("OpenRouter", "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1",
                           "openrouter/free", "https://openrouter.ai/docs/guides/routing/model-variants/free"),
    "cerebras": Provider("Cerebras (trial only)", "CEREBRAS_API_KEY", "https://api.cerebras.ai/v1",
                         "gpt-oss-120b", "https://inference-docs.cerebras.ai/support/rate-limits"),
}

def make_llm(provider, model_override="", *, confirmed_free=False):
    """Return (model, advertised identity); offline mode does not import SDK.

    The server owner must verify free access and no billing/overage before opting in.
    Rates, available models and account configuration can change independently of code.
    """
    if provider == "offline":
        return None, "Offline · curated evidence"
    if provider not in PROVIDERS:
        raise ValueError("Unknown inference provider.")
    if not confirmed_free:
        raise ValueError("Confirm the account's free-only quota before enabling network inference.")
    p = PROVIDERS[provider]
    key = os.getenv(p.key_env, "")
    if not key:
        raise ValueError(f"Missing {p.key_env}. Choose offline or add a secret.")
    model = model_override.strip() or p.model
    if provider == "openrouter" and model != "openrouter/free" and not model.endswith(":free"):
        raise ValueError("OpenRouter must use openrouter/free or an explicit :free model.")
    # Other providers have free account tiers rather than permanently free model slugs.
    # Never silently switch provider/model or enable plugins, search, or paid failover.
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model=model, api_key=key, base_url=p.base_url,
                     max_tokens=650, timeout=25, max_retries=0,
                     streaming=False, stream_usage=False)
    return llm, f"{p.label} · {model}"
