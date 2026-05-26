"""Google Gemini adapters: `GeminiEmbedder` + `GeminiRoutingLLM`.

Requires: `pip install master-assistant-query-routing[gemini]` (which pulls `google-genai`).
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any


_CODE_FENCE_RE = re.compile(r"^```[a-zA-Z]*\n")


def _strip_code_fence(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = _CODE_FENCE_RE.sub("", s, count=1)
        if s.endswith("```"):
            s = s[:-3]
        s = s.strip()
    return s


class GeminiEmbedder:
    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-embedding-2-preview",
        dim: int = 3072,
    ) -> None:
        try:
            from google import genai
        except ImportError as e:
            raise ImportError(
                "google-genai is required for GeminiEmbedder. "
                'Install with: pip install "master-assistant-query-routing[gemini]"'
            ) from e
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._dim = dim

    async def aembed_query(self, text: str, *, max_retries: int = 3) -> list[float]:
        last_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                result = await self._client.aio.models.embed_content(
                    model=self._model,
                    contents=text,
                    config={
                        "output_dimensionality": self._dim,
                        "task_type": "RETRIEVAL_QUERY",
                    },
                )
                vec = list(result.embeddings[0].values)
                if len(vec) != self._dim:
                    raise RuntimeError(
                        f"Embedding dim mismatch: got {len(vec)}, expected {self._dim}"
                    )
                return vec
            except Exception as e:
                last_err = e
                if attempt < max_retries - 1:
                    await asyncio.sleep(2**attempt)
        raise RuntimeError(
            f"Gemini embedding failed after {max_retries} attempts: {last_err}"
        )


class GeminiRoutingLLM:
    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-2.5-flash",
        temperature: float = 0.0,
        top_p: float = 0.9,
    ) -> None:
        try:
            from google import genai
        except ImportError as e:
            raise ImportError(
                "google-genai is required for GeminiRoutingLLM. "
                'Install with: pip install "master-assistant-query-routing[gemini]"'
            ) from e
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._temperature = temperature
        self._top_p = top_p

    async def aroute_json(
        self,
        *,
        system_prompt: str,
        user_message: str,
        max_retries: int = 1,
    ) -> dict[str, Any]:
        last_err: Exception | None = None
        msg = user_message
        for attempt in range(max_retries + 1):
            response = await self._client.aio.models.generate_content(
                model=self._model,
                contents=msg,
                config={
                    "system_instruction": system_prompt,
                    "temperature": self._temperature,
                    "top_p": self._top_p,
                    "response_mime_type": "application/json",
                },
            )
            raw = (response.text or "").strip()
            if not raw:
                last_err = RuntimeError("Gemini returned empty response")
            else:
                try:
                    return json.loads(_strip_code_fence(raw))
                except json.JSONDecodeError as e:
                    last_err = e
                    msg = (
                        user_message
                        + "\n\nIMPORTANT: Your previous response was not valid JSON. "
                        "Return ONLY a single JSON object — no prose, no markdown, no code fences."
                    )
        raise RuntimeError(
            f"Gemini routing call failed after {max_retries + 1} attempts: {last_err}"
        )
