"""Qdrant adapter for the `VectorStore` protocol.

Requires: `pip install master-assistant-query-routing[qdrant]`.
"""

from __future__ import annotations

from ..types import ChunkHit


class QdrantVectorStore:
    """Thin wrapper over `AsyncQdrantClient` exposing the `VectorStore` protocol.

    `collection_prefix` is prepended to every collection name passed to
    `asearch` — useful when a deployment namespaces collections (e.g. all
    department collections share a `dept_` prefix) but callers refer to them
    by base-name.

    `text_payload_key` names the payload field that holds the chunk text. The
    rest of the payload is passed through verbatim on each `ChunkHit.payload`.
    """

    def __init__(
        self,
        *,
        host: str = "localhost",
        port: int = 6333,
        api_key: str | None = None,
        https: bool = False,
        collection_prefix: str = "",
        text_payload_key: str = "text",
        client=None,
    ) -> None:
        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            try:
                from qdrant_client import AsyncQdrantClient
            except ImportError as e:
                raise ImportError(
                    "qdrant-client is required for QdrantVectorStore. "
                    'Install with: pip install "master-assistant-query-routing[qdrant]"'
                ) from e
            self._client = AsyncQdrantClient(
                host=host, port=port, api_key=api_key, https=https
            )
            self._owns_client = True
        self._prefix = collection_prefix
        self._text_key = text_payload_key

    async def asearch(
        self,
        *,
        collection: str,
        query_vector: list[float],
        top_k: int,
    ) -> list[ChunkHit]:
        full = f"{self._prefix}{collection}"
        res = await self._client.query_points(
            collection_name=full,
            query=query_vector,
            limit=top_k,
        )
        hits: list[ChunkHit] = []
        for p in res.points:
            payload = dict(p.payload or {})
            text = str(payload.pop(self._text_key, "") or "")
            hits.append(ChunkHit(text=text, score=float(p.score), payload=payload))
        return hits

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.close()
