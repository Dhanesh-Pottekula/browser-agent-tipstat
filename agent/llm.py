"""Grok & OpenAI-compatible LLM adapter for both the Parent Planner and `browser-use` Sub-Agent.

Supported providers (strictly via environment variables, never hardcoded):
- Local OmniRoute AI Gateway (`OMNIROUTE_API_KEY` -> `http://127.0.0.1:20128/v1`)
- Direct xAI Grok (`GROK_API_KEY` or `XAI_API_KEY` -> `https://api.x.ai/v1`, with `gsk_` prefix routing to Groq)
- Standard grader fallbacks (`GROQ_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`)

Reliability features:
- Auto-discovers healthy fast model pools via `/v1/models` (cached per process) and automatically fails over to
  backup models on HTTP 401/402/403/404/429/5xx, timeouts, or repeated schema validation errors.
- Two-tier structured output for `PlannerAgent` (`chat.completions.parse` -> `json_object` + Pydantic repair retry).
- `FenceSafeBrowserLLM` preserves full `anyOf` action unions for `browser-use` and strips markdown JSON fences.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from dotenv import load_dotenv
from openai import APIError, APITimeoutError, AsyncOpenAI, OpenAI, RateLimitError
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

XAI_BASE_URL = "https://api.x.ai/v1"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_OMNIROUTE_BASE_URL = "http://127.0.0.1:20128/v1"

PREFERRED_GROK_MODELS: tuple[str, ...] = (
    "grok-4-1-fast-non-reasoning",
    "grok-4-fast-non-reasoning",
    "grok-4-1-fast",
    "grok-4-fast",
    "grok-3-fast",
    "grok-3-fast-latest",
    "grok-3-mini-fast",
    "grok-3-mini",
    "grok-4.7",
    "grok-4",
    "grok-3",
    "grok-3-latest",
    "grok-2-1212",
    "grok-2-latest",
)

PREFERRED_OMNIROUTE_COMBOS: tuple[str, ...] = (
    "antigravity/gemini-3-flash",
    "agy/gemini-3-flash",
    "agy/gemini-3.5-flash-lite",
    "agy/gemini-4-hydrogen-low",
    "antigravity/gemini-3.1-flash-lite",
    "agy/gemini-4-neon-low",
    "auto/fast",
    "auto",
)

PREFERRED_GROQ_MODELS: tuple[str, ...] = (
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "moonshotai/kimi-k2-instruct",
    "llama-3.3-70b-versatile",
)

_DISCOVERED_POOL_CACHE: dict[tuple[str, str, tuple[str, ...]], tuple[str, ...]] = {}


class MissingApiKeyError(RuntimeError):
    """Raised when no valid LLM API key is found in the environment."""


@dataclass(frozen=True)
class LLMConfig:
    """Resolved runtime LLM endpoint, credentials, primary model, and failover pool."""

    provider: str
    api_key: str
    base_url: str | None
    model: str
    fallback_models: tuple[str, ...] = ()

    @property
    def candidate_models(self) -> tuple[str, ...]:
        """Ordered deduplicated tuple of `(primary_model, *fallback_models)`."""
        seen: list[str] = [self.model]
        for m in self.fallback_models:
            if m and m not in seen:
                seen.append(m)
        return tuple(seen)


def _discover_model_pool(api_key: str, base_url: str, candidates: tuple[str, ...], fallback: str) -> tuple[str, ...]:
    key_digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
    cache_key = (base_url, key_digest, candidates)
    if cache_key in _DISCOVERED_POOL_CACHE:
        return _DISCOVERED_POOL_CACHE[cache_key]

    matched: list[str] = []
    try:
        with OpenAI(api_key=api_key, base_url=base_url, timeout=8.0, max_retries=1) as client:
            available = {m.id for m in client.models.list().data}
            if available:
                matched = [c for c in candidates if c in available]
                if not matched:
                    chat_like = sorted(
                        m
                        for m in available
                        if not any(
                            skip in m.lower()
                            for skip in ("image", "embed", "aurora", "tts", "audio", "whisper", "video", "transcribe")
                        )
                    )
                    if chat_like:
                        grok_fast = [m for m in chat_like if "grok" in m.lower() and "fast" in m.lower()]
                        grok_any = [m for m in chat_like if "grok" in m.lower()]
                        fast_any = [m for m in chat_like if any(k in m.lower() for k in ("fast", "flash", "mini"))]
                        dedup: list[str] = []
                        for item in grok_fast + grok_any + fast_any + chat_like:
                            if item not in dedup:
                                dedup.append(item)
                        matched = dedup[:4]
    except Exception as exc:
        logger.debug("Model pool discovery skipped (%s); using default %s", exc, fallback)

    pool = tuple(matched) if matched else (fallback,)
    _DISCOVERED_POOL_CACHE[cache_key] = pool
    return pool


def _is_placeholder_key(val: str) -> bool:
    low = val.strip().lower()
    return not low or "your-" in low or low.endswith("-here") or low in ("changeme", "placeholder")


def resolve_llm_config() -> LLMConfig:
    """Resolves the runtime LLM provider, base URL, API key, and failover model pool from environment variables."""
    repo_root = Path(__file__).resolve().parents[1]
    load_dotenv(repo_root / ".env")
    load_dotenv()

    omni_model = (os.environ.get("OMNIROUTE_MODEL") or "").strip()
    grok_model = (os.environ.get("GROK_MODEL") or "").strip()
    generic_model = (os.environ.get("LLM_MODEL") or "").strip()

    omni_base_url = (os.environ.get("OMNIROUTE_BASE_URL") or "").strip() or DEFAULT_OMNIROUTE_BASE_URL
    generic_base_url = (os.environ.get("LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "").strip()

    # 1. Local OmniRoute AI Gateway (`http://127.0.0.1:20128/v1`)
    omni_key = (os.environ.get("OMNIROUTE_API_KEY") or "").strip()
    if not _is_placeholder_key(omni_key):
        base_url = generic_base_url or omni_base_url
        chosen_override = omni_model or generic_model
        pool = (
            (chosen_override, *PREFERRED_OMNIROUTE_COMBOS)
            if chosen_override
            else _discover_model_pool(omni_key, base_url, PREFERRED_OMNIROUTE_COMBOS, "auto")
        )
        return LLMConfig(provider="omniroute", api_key=omni_key, base_url=base_url, model=pool[0], fallback_models=pool[1:])

    # 2. Explicit generic `LLM_BASE_URL` / `OPENAI_BASE_URL` override
    if generic_base_url:
        any_key = next(
            (
                k
                for k in (
                    (os.environ.get("GROK_API_KEY") or "").strip(),
                    (os.environ.get("XAI_API_KEY") or "").strip(),
                    (os.environ.get("OPENAI_API_KEY") or "").strip(),
                    (os.environ.get("LLM_API_KEY") or "").strip(),
                )
                if not _is_placeholder_key(k)
            ),
            "",
        )
        if any_key:
            chosen_override = generic_model or grok_model or omni_model
            pool = (
                (chosen_override, *PREFERRED_OMNIROUTE_COMBOS)
                if chosen_override
                else _discover_model_pool(any_key, generic_base_url, PREFERRED_OMNIROUTE_COMBOS, "auto")
            )
            return LLMConfig(
                provider="omniroute",
                api_key=any_key,
                base_url=generic_base_url,
                model=pool[0],
                fallback_models=pool[1:],
            )

    # 3. Direct xAI Grok (`https://api.x.ai/v1`) or `gsk_` Groq key
    grok_key = (os.environ.get("GROK_API_KEY") or os.environ.get("XAI_API_KEY") or "").strip()
    if not _is_placeholder_key(grok_key):
        chosen_override = grok_model or generic_model
        if grok_key.startswith("gsk_"):
            pool = (
                (chosen_override, *PREFERRED_GROQ_MODELS)
                if chosen_override
                else _discover_model_pool(grok_key, GROQ_BASE_URL, PREFERRED_GROQ_MODELS, "llama-3.3-70b-versatile")
            )
            return LLMConfig(provider="groq", api_key=grok_key, base_url=GROQ_BASE_URL, model=pool[0], fallback_models=pool[1:])
        pool = (
            (chosen_override, *PREFERRED_GROK_MODELS)
            if chosen_override
            else _discover_model_pool(grok_key, XAI_BASE_URL, PREFERRED_GROK_MODELS, "grok-3-fast")
        )
        return LLMConfig(provider="grok", api_key=grok_key, base_url=XAI_BASE_URL, model=pool[0], fallback_models=pool[1:])

    # 4. Direct Groq (`GROQ_API_KEY`)
    groq_key = (os.environ.get("GROQ_API_KEY") or "").strip()
    if not _is_placeholder_key(groq_key):
        pool = (
            (generic_model, *PREFERRED_GROQ_MODELS)
            if generic_model
            else _discover_model_pool(groq_key, GROQ_BASE_URL, PREFERRED_GROQ_MODELS, "llama-3.3-70b-versatile")
        )
        return LLMConfig(provider="groq", api_key=groq_key, base_url=GROQ_BASE_URL, model=pool[0], fallback_models=pool[1:])

    # 5. Direct OpenAI (`OPENAI_API_KEY`)
    openai_key = (os.environ.get("OPENAI_API_KEY") or "").strip()
    if not _is_placeholder_key(openai_key):
        return LLMConfig(
            provider="openai",
            api_key=openai_key,
            base_url=None,
            model=generic_model or "gpt-4.1-mini",
            fallback_models=("gpt-4o-mini",),
        )

    # 6. Direct Google Gemini (`GEMINI_API_KEY`)
    gemini_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if not _is_placeholder_key(gemini_key):
        return LLMConfig(
            provider="gemini",
            api_key=gemini_key,
            base_url=GEMINI_OPENAI_BASE_URL,
            model=generic_model or "gemini-2.5-flash",
        )

    raise MissingApiKeyError(
        "No valid LLM API key found in environment. Set OMNIROUTE_API_KEY (for local OmniRoute http://127.0.0.1:20128/v1) "
        "or GROK_API_KEY / XAI_API_KEY in product-engineer-takehome/.env."
    )


def _extract_json_text(raw: str) -> str:
    """Strips optional ```json ... ``` markdown fences around JSON objects."""
    cleaned = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        return cleaned[first_brace : last_brace + 1]
    return cleaned


class GrokPlannerLLM:
    """Structured-output client for the Parent Planner Agent (`Realm 2`) with multi-model failover."""

    def __init__(self, config: LLMConfig | None = None, timeout: float = 25.0, max_retries: int = 3) -> None:
        """Initializes the synchronous OpenAI-compatible client for `PlannerAgent`."""
        self.config = config or resolve_llm_config()
        self.max_retries = max_retries
        self.client = OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
            timeout=timeout,
            max_retries=0,
        )
        self._supports_native_parse: bool = self.config.provider not in ("groq", "omniroute")
        self._active_model_idx: int = 0

    @property
    def active_model(self) -> str:
        """Returns the currently selected model slug from `candidate_models`."""
        models = self.config.candidate_models
        return models[min(self._active_model_idx, len(models) - 1)]

    def _rotate_model_if_available(self, err: Exception) -> bool:
        models = self.config.candidate_models
        if self._active_model_idx + 1 < len(models):
            old_m = self.active_model
            self._active_model_idx += 1
            logger.warning("Planner LLM failing over from %s to %s due to %s", old_m, self.active_model, err)
            return True
        return False

    def generate_structured(self, system_prompt: str, user_prompt: str, schema: type[T]) -> T:
        """Generates a validated Pydantic `schema` instance using 2-tier structured outputs + model failover."""
        last_error: Exception | None = None
        total_attempts = max(self.max_retries, len(self.config.candidate_models) + 1)

        for attempt in range(total_attempts):
            is_last_attempt = attempt >= total_attempts - 1
            try:
                if self._supports_native_parse:
                    try:
                        completion = self.client.chat.completions.parse(
                            model=self.active_model,
                            temperature=0.0,
                            messages=[
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_prompt},
                            ],
                            response_format=schema,
                        )
                        if completion.choices:
                            parsed = completion.choices[0].message.parsed
                            if parsed is not None:
                                return parsed
                            raw_content = completion.choices[0].message.content or ""
                            if raw_content:
                                return schema.model_validate_json(_extract_json_text(raw_content))
                    except APIError as parse_err:
                        status_code = getattr(parse_err, "status_code", None)
                        if status_code in (400, 422):
                            logger.debug("Switching %s to JSON-schema prompt fallback (%s)", self.active_model, parse_err)
                            self._supports_native_parse = False
                        else:
                            raise

                return self._generate_via_json_mode(system_prompt, user_prompt, schema)

            except ValidationError as val_err:
                last_error = val_err
                if not self._rotate_model_if_available(val_err) and is_last_attempt:
                    raise
            except (RateLimitError, APITimeoutError) as transient_err:
                last_error = transient_err
                if not self._rotate_model_if_available(transient_err) and not is_last_attempt:
                    time.sleep(min(8.0, 1.5 * (2**attempt)))
            except APIError as api_err:
                last_error = api_err
                code = getattr(api_err, "status_code", 500)
                if code in (401, 402, 403, 404, 429) or code >= 500:
                    if not self._rotate_model_if_available(api_err):
                        if not is_last_attempt and (code >= 500 or code == 429):
                            time.sleep(min(8.0, 1.5 * (2**attempt)))
                        elif code not in (429,) and code < 500:
                            raise
                else:
                    raise

        raise RuntimeError(f"LLM structured generation failed after {total_attempts} attempts: {last_error}")

    def _generate_via_json_mode(self, system_prompt: str, user_prompt: str, schema: type[T]) -> T:
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        augmented_system = (
            f"{system_prompt}\n\n"
            f"Respond ONLY with a single valid JSON object conforming strictly to this JSON Schema "
            f"(no markdown commentary, no extra keys):\n{schema_json}"
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": augmented_system},
            {"role": "user", "content": user_prompt},
        ]

        for repair_turn in range(2):
            kwargs: dict[str, Any] = {
                "model": self.active_model,
                "temperature": 0.0,
                "messages": messages,
            }
            if repair_turn == 0:
                kwargs["response_format"] = {"type": "json_object"}
            try:
                resp = self.client.chat.completions.create(**kwargs)
            except APIError as err:
                if getattr(err, "status_code", None) == 400 and "response_format" in kwargs:
                    kwargs.pop("response_format", None)
                    resp = self.client.chat.completions.create(**kwargs)
                else:
                    raise

            raw = (resp.choices[0].message.content or "{}") if resp.choices else "{}"
            extracted = _extract_json_text(raw)
            try:
                return schema.model_validate_json(extracted)
            except ValidationError as val_err:
                if repair_turn == 1:
                    raise
                messages.append({"role": "assistant", "content": raw})
                messages.append(
                    {
                        "role": "user",
                        "content": f"Validation error: {val_err}. Return ONLY the corrected JSON object.",
                    }
                )

        raise RuntimeError(f"Failed to validate structured output for {schema.__name__}")


class FenceSafeBrowserLLM:
    """`browser_use.BaseChatModel` adapter preserving full `anyOf` action unions, fence stripping, and failover."""

    _verified_api_keys: bool = True

    def __init__(self, config: LLMConfig, timeout: float = 25.0, max_retries: int = 3) -> None:
        """Initializes the async OpenAI-compatible client for `browser-use`."""
        self.config = config
        self._active_idx = 0
        self.model = config.model
        self.max_retries = max_retries
        self.client = AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=timeout,
            max_retries=0,
        )

    def _rotate_model_if_available(self, err: Exception) -> bool:
        models = self.config.candidate_models
        if self._active_idx + 1 < len(models):
            old_m = self.model
            self._active_idx += 1
            self.model = models[self._active_idx]
            logger.warning("Browser LLM failing over from %s to %s due to %s", old_m, self.model, err)
            return True
        return False

    @property
    def provider(self) -> str:
        """Provider identifier for `browser-use` telemetry/logging."""
        return self.config.provider

    @property
    def name(self) -> str:
        """Currently active model identifier."""
        return self.model

    @property
    def model_name(self) -> str:
        """Legacy `browser-use` active model name accessor."""
        return self.model

    def _serialize_messages(self, messages: list[Any], schema: type[Any] | None) -> list[dict[str, Any]]:
        from browser_use.llm.openai.serializer import OpenAIMessageSerializer

        serialized = OpenAIMessageSerializer.serialize_messages(messages)
        if schema is not None:
            schema_json = json.dumps(schema.model_json_schema())
            schema_instruction = (
                "\n\n<json_output_contract>\n"
                "CRITICAL: Respond ONLY with a single valid JSON object matching this exact JSON Schema "
                "(no prose before or after JSON):\n"
                f"{schema_json}\n"
                "</json_output_contract>"
            )
            if serialized and serialized[0].get("role") == "system" and isinstance(serialized[0].get("content"), str):
                serialized[0] = {**serialized[0], "content": serialized[0]["content"] + schema_instruction}
            else:
                serialized.insert(0, {"role": "system", "content": schema_instruction.strip()})
        return serialized

    async def ainvoke(self, messages: list[Any], output_format: type[T] | None = None, **kwargs: Any) -> Any:
        """Executes one async browser-agent completion turn with JSON fence cleaning, validation repair, and failover."""
        from browser_use.llm.views import ChatInvokeCompletion

        openai_msgs = self._serialize_messages(messages, output_format)
        last_err: Exception | None = None
        total_attempts = max(self.max_retries, len(self.config.candidate_models) + 1)

        for attempt in range(total_attempts):
            is_last_attempt = attempt >= total_attempts - 1
            try:
                working_msgs = list(openai_msgs)
                for repair_turn in range(2):
                    resp = await self.client.chat.completions.create(
                        model=self.model,
                        temperature=0.0,
                        messages=working_msgs,
                    )
                    raw = ((resp.choices[0].message.content or "") if resp.choices else "").strip()
                    if output_format is None:
                        return ChatInvokeCompletion(completion=raw, usage=None)

                    cleaned = _extract_json_text(raw)
                    try:
                        parsed = output_format.model_validate_json(cleaned)
                        return ChatInvokeCompletion(completion=parsed, usage=None)
                    except ValidationError as val_err:
                        last_err = val_err
                        if repair_turn == 1:
                            raise
                        working_msgs.append({"role": "assistant", "content": raw})
                        working_msgs.append(
                            {
                                "role": "user",
                                "content": (
                                    f"JSON validation failed: {val_err}. "
                                    f"Return ONLY the corrected JSON object conforming to the schema."
                                ),
                            }
                        )
            except ValidationError as val_err:
                last_err = val_err
                if not self._rotate_model_if_available(val_err) and is_last_attempt:
                    raise
            except (RateLimitError, APITimeoutError) as transient_err:
                last_err = transient_err
                if not self._rotate_model_if_available(transient_err) and not is_last_attempt:
                    await asyncio.sleep(min(8.0, 1.5 * (2**attempt)))
            except APIError as api_err:
                last_err = api_err
                code = getattr(api_err, "status_code", 500)
                if code in (401, 402, 403, 404, 429) or code >= 500:
                    if not self._rotate_model_if_available(api_err):
                        if not is_last_attempt and (code >= 500 or code == 429):
                            await asyncio.sleep(min(8.0, 1.5 * (2**attempt)))
                        elif code not in (429,) and code < 500:
                            raise
                else:
                    raise

        raise RuntimeError(f"Browser LLM generation failed after {total_attempts} attempts: {last_err}")


def create_browser_use_llm(config: LLMConfig | None = None) -> Any:
    """Creates a fence-safe, union-preserving `BaseChatModel` for `browser-use`."""
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")
    cfg = config or resolve_llm_config()
    return FenceSafeBrowserLLM(config=cfg)
