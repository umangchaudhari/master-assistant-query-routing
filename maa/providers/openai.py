"""OpenAI adapters: `OpenAIEmbedder` + `OpenAIRoutingLLM`.

Requires: `pip install master-assistant-query-routing[openai]`.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any


class OpenAIEmbedder:
    def __init__(
        self,
        *,
        api_key: str,
        model: str = "text-embedding-3-large",
        dim: int | None = None,
        base_url: str | None = None,
    ) -> None:
        try:
            from openai import AsyncOpenAI
        except ImportError as e:
            raise ImportError(
                "openai is required for OpenAIEmbedder. "
                'Install with: pip install "master-assistant-query-routing[openai]"'
            ) from e
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self._model = model
        self._dim = dim

    async def aembed_query(self, text: str, *, max_retries: int = 3) -> list[float]:
        last_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                kwargs: dict[str, Any] = {"model": self._model, "input": text}
                if self._dim is not None:
                    kwargs["dimensions"] = self._dim
                resp = await self._client.embeddings.create(**kwargs)
                vec = list(resp.data[0].embedding)
                if self._dim is not None and len(vec) != self._dim:
                    raise RuntimeError(
                        f"Embedding dim mismatch: got {len(vec)}, expected {self._dim}"
                    )
                return vec
            except Exception as e:
                last_err = e
                if attempt < max_retries - 1:
                    await asyncio.sleep(2**attempt)
        raise RuntimeError(
            f"OpenAI embedding failed after {max_retries} attempts: {last_err}"
        )


class OpenAIRoutingLLM:
    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
        base_url: str | None = None,
    ) -> None:
        try:
            from openai import AsyncOpenAI
        except ImportError as e:
            raise ImportError(
                "openai is required for OpenAIRoutingLLM. "
                'Install with: pip install "master-assistant-query-routing[openai]"'
            ) from e
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self._model = model
        self._temperature = temperature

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
            resp = await self._client.chat.completions.create(
                model=self._model,
                temperature=self._temperature,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": msg},
                ],
            )
            raw = (resp.choices[0].message.content or "").strip()
            if not raw:
                last_err = RuntimeError("OpenAI returned empty response")
            else:
                try:
                    return json.loads(raw)
                except json.JSONDecodeError as e:
                    last_err = e
                    msg = (
                        user_message
                        + "\n\nIMPORTANT: Return ONLY a single JSON object — no prose."
                    )
        raise RuntimeError(
            f"OpenAI routing call failed after {max_retries + 1} attempts: {last_err}"
        )
