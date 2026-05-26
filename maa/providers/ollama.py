"""Ollama adapters: `OllamaEmbedder` + `OllamaRoutingLLM` (local models).

Requires: `pip install master-assistant-query-routing[ollama]`.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any


class OllamaEmbedder:
    def __init__(
        self,
        *,
        host: str = "http://localhost:11434",
        model: str = "nomic-embed-text",
        dim: int | None = None,
    ) -> None:
        try:
            from ollama import AsyncClient
        except ImportError as e:
            raise ImportError(
                "ollama is required for OllamaEmbedder. "
                'Install with: pip install "master-assistant-query-routing[ollama]"'
            ) from e
        self._client = AsyncClient(host=host)
        self._model = model
        self._dim = dim

    async def aembed_query(self, text: str, *, max_retries: int = 3) -> list[float]:
        last_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                resp = await self._client.embed(model=self._model, input=text)
                vec = list(resp["embeddings"][0])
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
            f"Ollama embedding failed after {max_retries} attempts: {last_err}"
        )


class OllamaRoutingLLM:
    def __init__(
        self,
        *,
        host: str = "http://localhost:11434",
        model: str = "llama3.1",
        temperature: float = 0.0,
    ) -> None:
        try:
            from ollama import AsyncClient
        except ImportError as e:
            raise ImportError(
                "ollama is required for OllamaRoutingLLM. "
                'Install with: pip install "master-assistant-query-routing[ollama]"'
            ) from e
        self._client = AsyncClient(host=host)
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
            resp = await self._client.chat(
                model=self._model,
                format="json",
                options={"temperature": self._temperature},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": msg},
                ],
            )
            raw = (resp["message"]["content"] or "").strip()
            if not raw:
                last_err = RuntimeError("Ollama returned empty response")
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
            f"Ollama routing call failed after {max_retries + 1} attempts: {last_err}"
        )
