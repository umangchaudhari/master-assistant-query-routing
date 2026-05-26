"""Anthropic adapter: `AnthropicRoutingLLM`.

Anthropic has no first-party embeddings API. Pair this routing LLM with an
embedder from another provider (`GeminiEmbedder`, `OpenAIEmbedder`,
`OllamaEmbedder`, or any custom `Embedder`). The embedder used at query time
MUST match the embedder used at ingest time, or routing breaks silently.

Requires: `pip install master-assistant-query-routing[anthropic]`.

Forces JSON output via tool-use with a single required tool. The tool input
schema is intentionally permissive (`additionalProperties: true`) because
MAA validates the shape downstream, not here.
"""

from __future__ import annotations

from typing import Any


_FORCE_JSON_TOOL = {
    "name": "submit_routing_decision",
    "description": "Submit the final routing decision as a JSON object.",
    "input_schema": {
        "type": "object",
        "properties": {
            "collections": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Names of collections to route to.",
            },
            "analysis": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "collection": {"type": "string"},
                        "confidence": {"type": "string"},
                        "evidence": {"type": "string"},
                    },
                    "required": ["collection", "confidence", "evidence"],
                },
            },
            "reasoning": {"type": "string"},
        },
        "required": ["collections", "analysis", "reasoning"],
        "additionalProperties": True,
    },
}


class AnthropicRoutingLLM:
    def __init__(
        self,
        *,
        api_key: str,
        model: str = "claude-haiku-4-5-20251001",
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> None:
        try:
            from anthropic import AsyncAnthropic
        except ImportError as e:
            raise ImportError(
                "anthropic is required for AnthropicRoutingLLM. "
                'Install with: pip install "master-assistant-query-routing[anthropic]"'
            ) from e
        self._client = AsyncAnthropic(api_key=api_key)
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens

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
            resp = await self._client.messages.create(
                model=self._model,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                system=system_prompt,
                tools=[_FORCE_JSON_TOOL],
                tool_choice={"type": "tool", "name": "submit_routing_decision"},
                messages=[{"role": "user", "content": msg}],
            )
            for block in resp.content:
                if getattr(block, "type", None) == "tool_use":
                    return dict(block.input)
            last_err = RuntimeError("Anthropic returned no tool_use block")
            msg = (
                user_message
                + "\n\nIMPORTANT: You MUST call the submit_routing_decision tool."
            )
        raise RuntimeError(
            f"Anthropic routing call failed after {max_retries + 1} attempts: {last_err}"
        )
