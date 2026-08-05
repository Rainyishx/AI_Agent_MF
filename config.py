"""
Central runtime configuration, entirely env-driven so the LLM backend and
the active dataset(s) can be swapped without touching code.

LLM selection
-------------
LLM_PROVIDER      "openai_compatible" (default - OpenRouter, OpenAI, vLLM,
                   LM Studio, anything speaking the OpenAI chat-completions
                   API) or "anthropic" (native Claude tool use).
LLM_MODEL         Model id/string for that provider, e.g.
                   "nvidia/nemotron-3-ultra-550b-a55b:free" (OpenRouter) or
                   "claude-sonnet-5" (Anthropic).
LLM_BASE_URL      Only used for openai_compatible; defaults to OpenRouter.
OPENROUTER_API_KEY / ANTHROPIC_API_KEY   Picked automatically based on
                   provider, or set an explicit key via LLM_MAIN_API_KEY /
                   LLM_CODEGEN_API_KEY below.

Two roles can be configured independently, since the custom-analysis
code-generation call (see analysis.py / agent.py) doesn't need the same
model as the main conversational loop - e.g. a cheaper/faster model for
codegen, a stronger one for the chat loop:

    LLM_MAIN_PROVIDER, LLM_MAIN_MODEL, LLM_MAIN_API_KEY, LLM_MAIN_BASE_URL
    LLM_CODEGEN_PROVIDER, LLM_CODEGEN_MODEL, LLM_CODEGEN_API_KEY, LLM_CODEGEN_BASE_URL

Any LLM_MAIN_*/LLM_CODEGEN_* var overrides the plain LLM_* default for that
role only. See llm_provider.py for the provider implementations.

Dataset selection
------------------
ACTIVE_DATASOURCES   Comma-separated list of registered datasource names
                      (see datasource.py + datasources/) to expose to the
                      agent this run. Defaults to just "smt_parquet".
                      Multiple can be active at once - e.g. the existing
                      SMT_0415 sensor dataset alongside a future
                      "maintenance_docs" RAG datasource - and the agent
                      merges tools/prompt sections from all of them.
"""
import os

DEFAULT_OPENROUTER_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def _role_llm_config(role_prefix: str) -> dict:
    provider = os.environ.get(f"{role_prefix}_PROVIDER") or os.environ.get("LLM_PROVIDER", "openai_compatible")
    model = os.environ.get(f"{role_prefix}_MODEL") or os.environ.get("LLM_MODEL", DEFAULT_OPENROUTER_MODEL)

    api_key = os.environ.get(f"{role_prefix}_API_KEY")
    if not api_key:
        api_key = (
            os.environ.get("ANTHROPIC_API_KEY")
            if provider == "anthropic"
            else os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
        )

    base_url = os.environ.get(f"{role_prefix}_BASE_URL") or os.environ.get("LLM_BASE_URL")
    if not base_url and provider == "openai_compatible":
        base_url = DEFAULT_OPENROUTER_BASE_URL

    return {"provider": provider, "model": model, "api_key": api_key, "base_url": base_url}


# role -> {"provider", "model", "api_key", "base_url"}
LLM_CONFIG = {
    "main": _role_llm_config("LLM_MAIN"),
    "codegen": _role_llm_config("LLM_CODEGEN"),
}

ACTIVE_DATASOURCE_NAMES = [
    n.strip() for n in os.environ.get("ACTIVE_DATASOURCES", "smt_parquet").split(",") if n.strip()
]