"""
LLM backend abstraction, so the agent's tool-calling loop doesn't care
whether it's talking to OpenRouter, OpenAI, a local OpenAI-compatible
server, or Claude natively.

The rest of the app (agent.py) works entirely in an OpenAI-style message
list: {"role": "system"|"user"|"assistant"|"tool", ...}, with assistant
messages optionally carrying "tool_calls" (id/name/JSON-string-arguments)
and tool messages carrying "tool_call_id"/"content". That's the one
internal format everything else builds around. Each provider below is
responsible for translating that format to/from its own API on every call -
callers never need provider-specific branching.

Add a new backend by subclassing LLMProvider and registering it in
PROVIDER_REGISTRY; nothing else in the app needs to change.
"""
import json
import os
import time as _time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict = field(default_factory=dict)


@dataclass
class LLMResponse:
    content: str
    tool_calls: list  # list[ToolCall]


class LLMProvider(ABC):
    @abstractmethod
    def chat(self, messages: list, tools: list = None, temperature: float = 0.4,
              max_tokens: int = 900) -> LLMResponse:
        """messages/tools are OpenAI-style (see module docstring). Returns a
        normalized LLMResponse regardless of backend."""
        raise NotImplementedError


def _safe_json_loads(s):
    try:
        return json.loads(s or "{}")
    except (TypeError, json.JSONDecodeError):
        return {}


class LLMProviderError(RuntimeError):
    """Raised when the backend returned something that isn't a usable chat
    completion (no choices) instead of a normal completion object -
    typically an upstream/provider-side failure smuggled through as an
    HTTP 200 (rate limit, provider overload, routing error), which is
    common with free-tier or heavily-shared models. Kept distinct from
    network/auth errors, which the SDK already raises properly on its own -
    this is specifically the 'got a 200 but it wasn't actually a
    completion' case that would otherwise surface as a confusing
    AttributeError/TypeError deep in the response-parsing code."""
    pass


# ---------------------------------------------------------------------------
# OpenAI-compatible (OpenRouter, OpenAI, vLLM, LM Studio, ...)
# ---------------------------------------------------------------------------

class OpenAICompatibleProvider(LLMProvider):
    def __init__(self, model: str, api_key: str = None, base_url: str = None, max_retries: int = 2):
        from openai import OpenAI
        self.model = model
        self.max_retries = max_retries
        self._client = OpenAI(base_url=base_url, api_key=api_key or "not-set")

    @staticmethod
    def _response_error_detail(resp) -> str:
        """Best-effort extraction of whatever the backend actually sent back
        when there's no usable `choices` - so a failure is diagnosable
        instead of just 'NoneType is not subscriptable'."""
        try:
            return json.dumps(resp.model_dump(), default=str)[:800]
        except Exception:
            return str(resp)[:800]

    def chat(self, messages, tools=None, temperature=0.4, max_tokens=900):
        last_detail = None
        for attempt in range(self.max_retries + 1):
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            choices = getattr(resp, "choices", None)
            if choices:
                msg = choices[0].message
                tool_calls = [
                    ToolCall(id=tc.id, name=tc.function.name, arguments=_safe_json_loads(tc.function.arguments))
                    for tc in (msg.tool_calls or [])
                ]
                return LLMResponse(content=msg.content or "", tool_calls=tool_calls)

            # HTTP 200 but no real completion - almost always an upstream
            # error the proxy passed through instead of raising. Retry a
            # couple times (transient overload/rate-limit is common on
            # free-tier models) before giving up with full diagnostics.
            last_detail = self._response_error_detail(resp)
            if attempt < self.max_retries:
                _time.sleep(1.5 * (attempt + 1))
                continue

        raise LLMProviderError(
            f"Model '{self.model}' returned no completion after {self.max_retries + 1} attempt(s) - "
            "this is an upstream failure (rate limit, provider overload, or a routing error on "
            "the backend), not something wrong with the request itself. This is especially common "
            "on free-tier/heavily-shared OpenRouter models under load. Raw response: " + str(last_detail)
        )


# ---------------------------------------------------------------------------
# Anthropic (native tool use)
# ---------------------------------------------------------------------------

class AnthropicProvider(LLMProvider):
    def __init__(self, model: str, api_key: str = None):
        import anthropic
        self.model = model
        self._client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))

    @staticmethod
    def _translate_tools(tools):
        if not tools:
            return []
        translated = []
        for t in tools:
            fn = t["function"]
            translated.append({
                "name": fn["name"],
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
            })
        return translated

    @staticmethod
    def _translate_messages(messages):
        """Returns (system_text, anthropic_messages). Anthropic uses a
        top-level `system` param instead of a system message, tool calls as
        `tool_use` content blocks on the assistant turn, and tool results as
        `tool_result` content blocks on a *user* turn (not a separate role)."""
        system_parts = []
        out = []
        for m in messages:
            role = m["role"]
            if role == "system":
                system_parts.append(m["content"])
            elif role == "user":
                out.append({"role": "user", "content": m["content"]})
            elif role == "assistant":
                blocks = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": m["content"]})
                for tc in m.get("tool_calls") or []:
                    args = tc["function"]["arguments"]
                    if isinstance(args, str):
                        args = _safe_json_loads(args)
                    blocks.append({
                        "type": "tool_use", "id": tc["id"],
                        "name": tc["function"]["name"], "input": args,
                    })
                out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
            elif role == "tool":
                out.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": m["tool_call_id"],
                        "content": m["content"],
                    }],
                })
        return "\n\n".join(system_parts), out

    def chat(self, messages, tools=None, temperature=0.4, max_tokens=900):
        system_text, anthropic_messages = self._translate_messages(messages)
        resp = self._client.messages.create(
            model=self.model,
            system=system_text or "",
            messages=anthropic_messages,
            tools=self._translate_tools(tools),
            temperature=temperature,
            max_tokens=max_tokens,
        )
        content_text = ""
        tool_calls = []
        for block in resp.content:
            if block.type == "text":
                content_text += block.text
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(id=block.id, name=block.name, arguments=block.input or {}))
        return LLMResponse(content=content_text, tool_calls=tool_calls)


PROVIDER_REGISTRY = {
    "openai_compatible": OpenAICompatibleProvider,
    "anthropic": AnthropicProvider,
}


def build_provider(cfg: dict) -> LLMProvider:
    """cfg: {"provider", "model", "api_key", "base_url"} - see config.py."""
    kind = cfg["provider"]
    cls = PROVIDER_REGISTRY.get(kind)
    if cls is None:
        raise ValueError(f"Unknown LLM provider '{kind}'. Registered: {list(PROVIDER_REGISTRY)}")
    if kind == "anthropic":
        return cls(model=cfg["model"], api_key=cfg.get("api_key"))
    return cls(model=cfg["model"], api_key=cfg.get("api_key"), base_url=cfg.get("base_url"))


_provider_cache = {}


def get_llm_provider(role: str = "main") -> LLMProvider:
    """role: 'main' (chat loop) or 'codegen' (custom-analysis code
    generation) - see config.LLM_CONFIG. Cached per role/process."""
    if role not in _provider_cache:
        from config import LLM_CONFIG
        cfg = LLM_CONFIG.get(role) or LLM_CONFIG["main"]
        _provider_cache[role] = build_provider(cfg)
    return _provider_cache[role]