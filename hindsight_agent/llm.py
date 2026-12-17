"""Optional pluggable LLM client hooks (Groq + Google GenAI) with retry/repair and deterministic fallback."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Protocol


class LLMClient(Protocol):
    """Protocol for optional natural-language postmortem/runbook synthesis."""

    @property
    def provider_name(self) -> str:
        """Human-readable identifier of the active LLM provider."""
        ...

    @property
    def is_available(self) -> bool:
        """Whether an external LLM backend is configured and ready."""
        ...

    def synthesize(self, prompt: str) -> str | None:
        """Return synthesized prose, or None to trigger deterministic fallback."""
        ...


class NullLLMClient:
    """Default deterministic no-op client used when no LLM API key is configured."""

    @property
    def provider_name(self) -> str:
        return "deterministic-local"

    @property
    def is_available(self) -> bool:
        return False

    def synthesize(self, prompt: str) -> str | None:
        return None


_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def extract_or_repair_json(raw_text: str) -> dict[str, Any] | None:
    """Parse JSON from an LLM response, stripping markdown fences or trailing commas."""
    text = raw_text.strip()
    if not text:
        return None

    fence_match = _JSON_BLOCK_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    # Locate outermost JSON object if extra prose wrapped it
    if not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]

    # Remove common trailing-comma artifacts produced by small/fast models
    cleaned = re.sub(r",\s*([}\]])", r"\1", text)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


class GroqLLMClient:
    """Groq OpenAI-compatible client (openai/gpt-oss-120b, qwen/qwen3-32b) with retry/repair logic."""

    GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        fallback_model: str = "qwen/qwen3-32b",
        max_retries: int = 2,
        timeout_sec: float = 12.0,
    ) -> None:
        self._api_key = api_key or os.getenv("GROQ_API_KEY")
        self._model = model or os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b"
        self._fallback_model = fallback_model
        self._max_retries = max_retries
        self._timeout_sec = timeout_sec

    @property
    def provider_name(self) -> str:
        return f"groq:{self._model}"

    @property
    def is_available(self) -> bool:
        return bool(self._api_key)

    def _call_chat(self, model: str, messages: list[dict[str, str]]) -> str | None:
        if not self._api_key:
            return None
        try:
            import httpx

            headers = {
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": model,
                "messages": messages,
                "temperature": 0.2,
                "max_tokens": 512,
            }
            with httpx.Client(timeout=self._timeout_sec) as client:
                resp = client.post(self.GROQ_CHAT_URL, json=payload, headers=headers)
                if resp.status_code != 200:
                    return None
                data = resp.json()
                choices = data.get("choices") or []
                if not choices:
                    return None
                content = choices[0].get("message", {}).get("content")
                return content.strip() if isinstance(content, str) and content.strip() else None
        except Exception:
            return None

    def synthesize(self, prompt: str) -> str | None:
        if not self._api_key:
            return None

        messages = [
            {
                "role": "system",
                "content": "You are a concise Staff SRE writing factual postmortem rationales.",
            },
            {"role": "user", "content": prompt},
        ]
        for attempt in range(self._max_retries + 1):
            active_model = self._model if attempt < self._max_retries else self._fallback_model
            result = self._call_chat(active_model, messages)
            if result:
                return result
        return None

    def synthesize_structured(
        self,
        prompt: str,
        required_keys: tuple[str, ...],
    ) -> dict[str, Any] | None:
        """Request JSON output and automatically retry/repair malformed tool or JSON responses."""
        if not self._api_key:
            return None

        messages = [
            {
                "role": "system",
                "content": (
                    "Respond ONLY with a valid JSON object containing keys: "
                    f"{', '.join(required_keys)}. Do not include prose outside JSON."
                ),
            },
            {"role": "user", "content": prompt},
        ]

        for attempt in range(self._max_retries + 1):
            active_model = self._model if attempt == 0 else self._fallback_model
            raw = self._call_chat(active_model, messages)
            if not raw:
                continue
            parsed = extract_or_repair_json(raw)
            if parsed and all(k in parsed for k in required_keys):
                return parsed

            # Append explicit repair instruction for the next retry
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous output could not be parsed as valid JSON with required keys "
                        f"{list(required_keys)}. Return ONLY a valid JSON object now."
                    ),
                }
            )
        return None


class GoogleGenAIClient:
    """Optional google-genai wrapper that falls back cleanly if no API key is set."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-2.5-flash",
    ) -> None:
        self._api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self._model = model
        self._client = None

        if self._api_key:
            try:
                from google import genai  # type: ignore[import-not-found]

                self._client = genai.Client(api_key=self._api_key)
            except Exception:
                self._client = None

    @property
    def provider_name(self) -> str:
        return f"google-genai:{self._model}"

    @property
    def is_available(self) -> bool:
        return self._client is not None

    def synthesize(self, prompt: str) -> str | None:
        if self._client is None:
            return None
        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=prompt,
            )
            text = getattr(response, "text", None)
            if isinstance(text, str) and text.strip():
                return text.strip()
            return None
        except Exception:
            return None


def build_llm_client() -> LLMClient:
    """Auto-select Groq (recommended in hackathon spec), Google GenAI, or deterministic fallback."""
    groq = GroqLLMClient()
    if groq.is_available:
        return groq
    genai = GoogleGenAIClient()
    if genai.is_available:
        return genai
    return NullLLMClient()
