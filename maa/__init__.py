"""Master Assistant Agent (MAA).

A drop-in router for multi-collection RAG. Given a query, MAA probes every
configured collection in parallel, scores them by retrieval relevance, hands
the top-N collections and their chunks to a routing LLM, and returns a
structured JSON decision: which collections to route to, per-collection
evidence + confidence, and an overall reasoning string.

Public API:

    from maa import route_query, Config

    cfg = Config.from_env()
    decision = await route_query("solar rooftop policy budget", cfg)

For cross-provider mixing or custom adapters:

    from maa import route_query
    from maa.providers.gemini import GeminiEmbedder
    from maa.providers.anthropic import AnthropicRoutingLLM
    from maa.stores.qdrant import QdrantVectorStore

    decision = await route_query(
        "your query",
        cfg,
        embedder=GeminiEmbedder(api_key=..., dim=3072),
        llm=AnthropicRoutingLLM(api_key=...),
        store=QdrantVectorStore(host="...", collection_prefix="dept_"),
    )
"""

__version__ = "0.2.0"

from .agent import route_query
from .config import Config, build_default_adapters
from .protocols import Embedder, RoutingLLM, VectorStore
from .types import ChunkHit, ProbeResult

__all__ = [
    "route_query",
    "Config",
    "build_default_adapters",
    "Embedder",
    "RoutingLLM",
    "VectorStore",
    "ChunkHit",
    "ProbeResult",
    "__version__",
]
