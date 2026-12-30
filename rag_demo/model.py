"""Live ZDR OpenRouter and OpenAI model adapters, spend guard ledger, and Turn protocol."""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
OPENROUTER_ZDR_URL = f"{OPENROUTER_API_BASE}/endpoints/zdr"
OPENROUTER_CHAT_URL = f"{OPENROUTER_API_BASE}/chat/completions"
DEFAULT_OPENAI_BASE = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"
DEFAULT_OPENAI_PRICE_IN = 0.40 / 1_000_000
DEFAULT_OPENAI_PRICE_OUT = 1.60 / 1_000_000
DEFAULT_TIMEOUT = 60.0

VALID_ANSWER_STATUSES: frozenset[str] = frozenset(
    {"answered", "not_found", "clarify", "out_of_scope"}
)

Transport = Callable[
    [str, str, dict[str, str], dict[str, Any] | None, float],
    dict[str, Any],
]


class ModelError(Exception):
    """Safe user-facing error raised when a model call fails or violates policy."""


class SpendLimitError(ModelError):
    """Raised before any network call when projected spend would exceed the configured limit."""


@dataclass(frozen=True)
class ToolCall:
    """Single function call emitted by a model during a tool round."""

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class Turn:
    """Normalized output of one model.step() invocation."""

    message: dict[str, Any]
    tool_calls: tuple[ToolCall, ...]
    data: dict[str, Any] | None
    cost: float = 0.0
    seconds: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0


class Model(Protocol):
    """Minimal protocol shared by scripted demo models and live HTTP model adapters."""

    name: str

    def step(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        final: bool,
    ) -> Turn: ...


def closed_schema(node: Any) -> Any:
    """Recursively copy a JSON Schema node and set additionalProperties: False on object schemas."""
    if isinstance(node, list):
        return [closed_schema(item) for item in node]
    if not isinstance(node, Mapping):
        return node

    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == "properties" and isinstance(value, Mapping):
            out[key] = {prop_name: closed_schema(prop_val) for prop_name, prop_val in value.items()}
        elif key in ("$defs", "definitions") and isinstance(value, Mapping):
            out[key] = {def_name: closed_schema(def_val) for def_name, def_val in value.items()}
        elif key in ("items", "additionalProperties") and isinstance(value, Mapping):
            out[key] = closed_schema(value)
        elif key in ("anyOf", "oneOf", "allOf") and isinstance(value, list):
            out[key] = [closed_schema(branch) for branch in value]
        else:
            out[key] = closed_schema(value) if isinstance(value, (Mapping, list)) else value

    schema_type = out.get("type")
    is_object = (
        schema_type == "object"
        or (isinstance(schema_type, list) and "object" in schema_type)
        or "properties" in out
    )
    if is_object:
        out["additionalProperties"] = False
    return out


ANSWER_SCHEMA: dict[str, Any] = closed_schema(
    {
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": ["answered", "not_found", "clarify", "out_of_scope"],
            },
            "answer": {"type": "string"},
            "record_ids": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": ["status", "answer", "record_ids"],
    }
)


class _SpendReservation:
    """Handle for recording actual or estimated cost inside a SpendLedger.reserve() block."""

    def __init__(self, ledger: SpendLedger) -> None:
        self._ledger = ledger
        self.committed = False

    def commit(self, entry: dict[str, Any]) -> None:
        if self.committed:
            return
        self._ledger.record(entry)
        self.committed = True


class SpendLedger:
    """Thread-safe JSONL spend ledger with atomic worst-case cost reservation."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._reserved = 0.0

    def _spent_unlocked(self) -> float:
        if not self.path.is_file():
            return 0.0
        total = 0.0
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    entry = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if isinstance(entry, dict):
                    try:
                        total += float(entry.get("cost", 0.0))
                    except (TypeError, ValueError):
                        continue
        return total

    def spent(self) -> float:
        """Return total recorded spend from the JSONL ledger."""
        with self._lock:
            return self._spent_unlocked()

    @property
    def reserved(self) -> float:
        """Return currently reserved worst-case spend across in-flight requests."""
        with self._lock:
            return self._reserved

    def record(self, entry: dict[str, Any]) -> None:
        """Append one timestamped spend record to the JSONL file."""
        payload = dict(entry)
        payload.setdefault("timestamp", datetime.now(UTC).isoformat())
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()

    @contextmanager
    def reserve(self, worst: float, limit: float) -> Iterator[_SpendReservation]:
        """Atomically verify spend + reserved + worst <= limit before allowing a network call."""
        projected_worst = max(0.0, float(worst))
        budget_limit = float(limit)
        with self._lock:
            current_spent = self._spent_unlocked()
            projected_total = current_spent + self._reserved + projected_worst
            if projected_total > budget_limit + 1e-12:
                raise SpendLimitError(
                    f"Spend limit reached (${current_spent:.4f} spent, "
                    f"${self._reserved:.4f} reserved, ${projected_worst:.4f} worst-case "
                    f"> ${budget_limit:.4f} limit)."
                )
            self._reserved += projected_worst

        slot = _SpendReservation(self)
        try:
            yield slot
        finally:
            with self._lock:
                self._reserved = max(0.0, self._reserved - projected_worst)


@dataclass(frozen=True)
class LiveZDRProfile:
    """Pinned OpenRouter Zero Data Retention provider profile."""

    model: str
    provider_slug: str
    provider_name: str
    effort: str
    max_tokens: int
    strict_tools: bool


PROFILES: dict[str, LiveZDRProfile] = {
    "openrouter-gpt": LiveZDRProfile(
        model="openai/gpt-4.1-mini",
        provider_slug="openai",
        provider_name="OpenAI",
        effort="",
        max_tokens=2048,
        strict_tools=True,
    ),
    "openrouter-claude": LiveZDRProfile(
        model="anthropic/claude-sonnet-4",
        provider_slug="anthropic",
        provider_name="Anthropic",
        effort="medium",
        max_tokens=2048,
        strict_tools=False,
    ),
}


def _urllib_json_request(
    method: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any] | None,
    timeout: float,
) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raise ModelError(f"Model provider request failed with HTTP {exc.code}.") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ModelError("Could not reach the model provider.") from exc

    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ModelError("Model provider returned non-JSON data.") from exc
    if not isinstance(decoded, dict):
        raise ModelError("Model provider returned an unexpected JSON payload.")
    return decoded


def _prepare_tools(tools: list[dict[str, Any]], strict_tools: bool) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    for item in tools:
        fn = dict(item.get("function") or {})
        if strict_tools:
            fn["strict"] = True
        else:
            fn.pop("strict", None)
        prepared.append({"type": "function", "function": fn})
    return prepared


def _worst_case_cost(
    body: dict[str, Any],
    price_in: float,
    price_out: float,
    max_tokens: int,
) -> float:
    encoded_chars = len(json.dumps(body, ensure_ascii=False))
    est_prompt_tokens = encoded_chars / 2.5
    return est_prompt_tokens * price_in + max_tokens * price_out


def _extract_usage(
    response: Mapping[str, Any],
    price_in: float,
    price_out: float,
    fallback_cost: float,
) -> tuple[int, int, int, float, bool]:
    usage = response.get("usage")
    if not isinstance(usage, Mapping):
        return 0, 0, 0, fallback_cost, True

    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)

    cached_tokens = 0
    prompt_details = usage.get("prompt_tokens_details")
    if isinstance(prompt_details, Mapping):
        cached_tokens = int(prompt_details.get("cached_tokens") or 0)
    elif usage.get("cached_tokens") is not None:
        cached_tokens = int(usage.get("cached_tokens") or 0)

    raw_cost = usage.get("cost")
    if raw_cost is not None:
        try:
            return prompt_tokens, completion_tokens, cached_tokens, float(raw_cost), False
        except (TypeError, ValueError):
            pass

    if prompt_tokens > 0 or completion_tokens > 0:
        computed = prompt_tokens * price_in + completion_tokens * price_out
        return prompt_tokens, completion_tokens, cached_tokens, computed, False

    return prompt_tokens, completion_tokens, cached_tokens, fallback_cost, True


def _parse_answer_json(raw_text: str) -> dict[str, Any] | None:
    stripped = raw_text.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    if set(parsed.keys()) != {"status", "answer", "record_ids"}:
        return None
    status = parsed.get("status")
    answer = parsed.get("answer")
    record_ids = parsed.get("record_ids")
    if status not in VALID_ANSWER_STATUSES:
        return None
    if not isinstance(answer, str):
        return None
    if not isinstance(record_ids, list) or not all(isinstance(r, str) for r in record_ids):
        return None
    return {"status": status, "answer": answer, "record_ids": record_ids}


def _parse_turn(
    response: Mapping[str, Any],
    *,
    final: bool,
    cost: float,
    seconds: float,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int,
) -> Turn:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ModelError("Model provider returned no response choices.")
    choice = choices[0]
    if not isinstance(choice, Mapping):
        raise ModelError("Model provider returned an invalid response choice.")

    finish_reason = choice.get("finish_reason")
    if finish_reason == "content_filter":
        raise ModelError("The model provider blocked this response with a content filter.")

    raw_msg = choice.get("message")
    if not isinstance(raw_msg, Mapping):
        raise ModelError("Model provider returned an invalid assistant message.")

    raw_content = raw_msg.get("content")
    content_text = raw_content if isinstance(raw_content, str) else ""

    raw_calls = raw_msg.get("tool_calls") or []
    tool_calls: list[ToolCall] = []
    if not final and isinstance(raw_calls, list) and raw_calls:
        for idx, item in enumerate(raw_calls, start=1):
            if not isinstance(item, Mapping):
                raise ModelError("Model returned an invalid tool call payload.")
            fn = item.get("function")
            if not isinstance(fn, Mapping):
                raise ModelError("Model returned a tool call without a function body.")
            call_id = str(item.get("id") or f"call_{idx}")
            call_name = str(fn.get("name") or "")
            raw_args = fn.get("arguments", "{}")
            args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args)
            tool_calls.append(ToolCall(id=call_id, name=call_name, arguments=args_str))

        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": raw_content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for tc in tool_calls
            ],
        }
        return Turn(
            message=assistant_msg,
            tool_calls=tuple(tool_calls),
            data=None,
            cost=cost,
            seconds=seconds,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
        )

    parsed_data = _parse_answer_json(content_text)
    if final and parsed_data is None:
        raise ModelError("Model returned an invalid structured JSON answer.")

    assistant_msg = {"role": "assistant", "content": content_text}
    return Turn(
        message=assistant_msg,
        tool_calls=(),
        data=parsed_data,
        cost=cost,
        seconds=seconds,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
    )


def _endpoint_matches(ep: Mapping[str, Any], profile: LiveZDRProfile) -> bool:
    model_candidates = {
        str(ep.get(key) or "").strip()
        for key in ("model_id", "id", "canonical_slug", "model_name")
        if ep.get(key)
    }
    if profile.model not in model_candidates:
        return False
    provider_name = str(ep.get("provider_name") or "").strip()
    tag_prefix = str(ep.get("tag") or "").split("/", 1)[0].strip().lower()
    return provider_name == profile.provider_name or tag_prefix == profile.provider_slug.lower()


def _parse_endpoint_pricing(endpoints: list[Mapping[str, Any]]) -> tuple[float, float]:
    price_in = 0.0
    price_out = 0.0
    for ep in endpoints:
        pricing = ep.get("pricing")
        if not isinstance(pricing, Mapping):
            continue
        try:
            prompt_val = float(pricing.get("prompt") or 0.0)
            completion_val = float(pricing.get("completion") or 0.0)
        except (TypeError, ValueError):
            continue
        price_in = max(price_in, prompt_val)
        price_out = max(price_out, completion_val)
    return price_in, price_out


class OpenRouterZDRModel:
    """OpenRouter chat model pinned strictly to a verified Zero Data Retention endpoint."""

    def __init__(
        self,
        profile: LiveZDRProfile,
        *,
        api_key: str,
        ledger: SpendLedger,
        limit: float,
        price_in: float,
        price_out: float,
        transport: Transport | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.profile = profile
        self.name = f"openrouter:{profile.model}"
        self._api_key = api_key
        self.ledger = ledger
        self.limit = float(limit)
        self.price_in = float(price_in)
        self.price_out = float(price_out)
        self._transport = transport or _urllib_json_request
        self._timeout = float(timeout)

    @classmethod
    def connect(
        cls,
        profile: str | LiveZDRProfile,
        ledger: SpendLedger,
        limit: float,
        *,
        api_key: str | None = None,
        transport: Transport | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> OpenRouterZDRModel:
        """Verify ZDR routing and safety_retention policy on OpenRouter before constructing."""
        resolved = PROFILES.get(profile) if isinstance(profile, str) else profile
        if resolved is None:
            valid = ", ".join(sorted(PROFILES))
            raise ModelError(f"Unknown OpenRouter profile {profile!r}. Expected one of: {valid}.")

        key = (api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY", "")).strip()
        if not key:
            raise ModelError("OPENROUTER_API_KEY is not set.")

        http = transport or _urllib_json_request
        headers = {
            "Authorization": f"Bearer {key}",
            "Accept": "application/json",
        }
        payload = http("GET", OPENROUTER_ZDR_URL, headers, None, float(timeout))
        raw_endpoints = payload.get("data")
        if not isinstance(raw_endpoints, list):
            raise ModelError("OpenRouter ZDR directory returned an invalid response.")

        matches = [
            ep
            for ep in raw_endpoints
            if isinstance(ep, Mapping) and _endpoint_matches(ep, resolved)
        ]
        if not matches:
            raise ModelError(
                f"No Zero Data Retention endpoint found for {resolved.model} "
                f"on provider {resolved.provider_name}."
            )
        if any(bool(ep.get("safety_retention")) for ep in matches):
            raise ModelError(
                f"Refusing to connect: ZDR endpoint for {resolved.model} on "
                f"{resolved.provider_name} reports safety_retention enabled."
            )

        price_in, price_out = _parse_endpoint_pricing(matches)
        return cls(
            resolved,
            api_key=key,
            ledger=ledger,
            limit=limit,
            price_in=price_in,
            price_out=price_out,
            transport=http,
            timeout=timeout,
        )

    def step(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        final: bool,
    ) -> Turn:
        """Send one ZDR-pinned OpenRouter request guarded by worst-case budget reservation."""
        body: dict[str, Any] = {
            "model": self.profile.model,
            "messages": messages,
            "max_tokens": self.profile.max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "technical_doc_answer",
                    "strict": True,
                    "schema": ANSWER_SCHEMA,
                },
            },
            "provider": {
                "only": [self.profile.provider_slug],
                "allow_fallbacks": False,
                "zdr": True,
                "data_collection": "deny",
                "require_parameters": True,
            },
        }
        if self.profile.effort:
            body["reasoning"] = {"effort": self.profile.effort}
        if tools:
            body["tools"] = _prepare_tools(tools, self.profile.strict_tools)
            body["tool_choice"] = "none" if final else "auto"

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        worst = _worst_case_cost(body, self.price_in, self.price_out, self.profile.max_tokens)
        started = time.monotonic()

        with self.ledger.reserve(worst=worst, limit=self.limit) as slot:
            try:
                response = self._transport(
                    "POST", OPENROUTER_CHAT_URL, headers, body, self._timeout
                )
            except ModelError as exc:
                slot.commit(
                    {
                        "model": self.profile.model,
                        "provider": self.profile.provider_name,
                        "cost": worst,
                        "estimated": True,
                        "error": str(exc),
                    }
                )
                raise
            except Exception as exc:
                slot.commit(
                    {
                        "model": self.profile.model,
                        "provider": self.profile.provider_name,
                        "cost": worst,
                        "estimated": True,
                        "error": type(exc).__name__,
                    }
                )
                raise ModelError("Model provider request failed.") from exc

            elapsed = time.monotonic() - started
            prompt_tokens, completion_tokens, cached_tokens, cost, estimated = _extract_usage(
                response, self.price_in, self.price_out, worst
            )
            slot.commit(
                {
                    "model": self.profile.model,
                    "provider": response.get("provider") or self.profile.provider_name,
                    "cost": cost,
                    "estimated": estimated,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "cached_tokens": cached_tokens,
                }
            )

        returned_provider = response.get("provider")
        if returned_provider != self.profile.provider_name:
            raise ModelError(
                f"Provider verification failed: expected {self.profile.provider_name!r}, "
                f"got {returned_provider!r}."
            )

        return _parse_turn(
            response,
            final=final,
            cost=cost,
            seconds=elapsed,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
        )


class OpenAIModel:
    """Direct OpenAI-compatible chat model sharing SpendLedger and structured Turn parsing."""

    def __init__(
        self,
        *,
        ledger: SpendLedger,
        limit: float,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_tokens: int = 2048,
        strict_tools: bool = True,
        price_in: float = DEFAULT_OPENAI_PRICE_IN,
        price_out: float = DEFAULT_OPENAI_PRICE_OUT,
        transport: Transport | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        key = (api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")).strip()
        if not key:
            raise ModelError("OPENAI_API_KEY is not set.")
        resolved_base = (
            base_url if base_url is not None else os.environ.get("OPENAI_BASE_URL", "")
        ).strip() or DEFAULT_OPENAI_BASE
        resolved_model = (
            model if model is not None else os.environ.get("OPENAI_MODEL", "")
        ).strip() or DEFAULT_OPENAI_MODEL

        self._api_key = key
        self.base_url = resolved_base.rstrip("/")
        self.model = resolved_model
        self.name = f"openai:{resolved_model}"
        self.ledger = ledger
        self.limit = float(limit)
        self.max_tokens = int(max_tokens)
        self.strict_tools = bool(strict_tools)
        self.price_in = float(price_in)
        self.price_out = float(price_out)
        self._transport = transport or _urllib_json_request
        self._timeout = float(timeout)

    def step(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        final: bool,
    ) -> Turn:
        """Send one OpenAI-compatible chat completion guarded by worst-case budget reservation."""
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "technical_doc_answer",
                    "strict": True,
                    "schema": ANSWER_SCHEMA,
                },
            },
        }
        if tools:
            body["tools"] = _prepare_tools(tools, self.strict_tools)
            body["tool_choice"] = "none" if final else "auto"

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        url = f"{self.base_url}/chat/completions"
        worst = _worst_case_cost(body, self.price_in, self.price_out, self.max_tokens)
        started = time.monotonic()

        with self.ledger.reserve(worst=worst, limit=self.limit) as slot:
            try:
                response = self._transport("POST", url, headers, body, self._timeout)
            except ModelError as exc:
                slot.commit(
                    {
                        "model": self.model,
                        "provider": "openai",
                        "cost": worst,
                        "estimated": True,
                        "error": str(exc),
                    }
                )
                raise
            except Exception as exc:
                slot.commit(
                    {
                        "model": self.model,
                        "provider": "openai",
                        "cost": worst,
                        "estimated": True,
                        "error": type(exc).__name__,
                    }
                )
                raise ModelError("Model provider request failed.") from exc

            elapsed = time.monotonic() - started
            prompt_tokens, completion_tokens, cached_tokens, cost, estimated = _extract_usage(
                response, self.price_in, self.price_out, worst
            )
            slot.commit(
                {
                    "model": self.model,
                    "provider": "openai",
                    "cost": cost,
                    "estimated": estimated,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "cached_tokens": cached_tokens,
                }
            )

        return _parse_turn(
            response,
            final=final,
            cost=cost,
            seconds=elapsed,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
        )
