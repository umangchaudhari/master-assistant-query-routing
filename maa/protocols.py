"""Protocols that adapters implement.

The agent depends only on these three interfaces. Anything that satisfies the
protocol — first-party adapter, custom user class, or test fake — works.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .types import ChunkHit


@runtime_checkable
class Embedder(Protocol):
    """Turns a query string into a dense vector."""

    async def aembed_query(self, text: str) -> list[float]: ...


@runtime_checkable
class RoutingLLM(Protocol):
    """Takes (system_prompt, user_message) → parsed JSON dict.

    The implementation owns:
      - asking its provider to emit JSON (native mode, tool use, or prompt suffix)
      - parsing the response text back to a dict
      - retrying on parse failure if it chooses

    The agent never sees raw text.
    """

    async def aroute_json(
        self,
        *,
        system_prompt: str,
        user_message: str,
    ) -> dict: ...


@runtime_checkable
class VectorStore(Protocol):
    """Vector similarity search over a named collection."""

    async def asearch(
        self,
        *,
        collection: str,
        query_vector: list[float],
        top_k: int,
    ) -> list[ChunkHit]: ...

    async def aclose(self) -> None: ...
