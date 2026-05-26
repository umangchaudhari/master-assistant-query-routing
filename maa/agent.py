"""The Master Assistant Agent.

Pipeline (one round-trip per call):
  1. Embed query (via `Embedder` protocol).
  2. Parallel probe every configured collection (via `VectorStore` protocol).
  3. Score-threshold + top-N filter.
  4. Send chunks + query to routing LLM (via `RoutingLLM` protocol), parsed JSON.
  5. Return parsed JSON dict.

The agent depends only on protocols — no provider SDK is imported here.
"""

from __future__ import annotations

from typing import Any

from .config import Config, build_default_adapters
from .prompts import build_system_prompt, build_user_message
from .protocols import Embedder, RoutingLLM, VectorStore
from .search import format_search_results, probe_collections, probe_to_dict


async def route_query(
    query: str,
    cfg: Config | None = None,
    *,
    embedder: Embedder | None = None,
    llm: RoutingLLM | None = None,
    store: VectorStore | None = None,
    prompt: str | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Route a query to the best-matching collection(s).

    Pass `cfg` to construct default adapters via the env-driven `Config`, or
    pass `embedder` / `llm` / `store` directly to mix providers (e.g. Gemini
    embeddings + Anthropic routing LLM + Qdrant store). Any combination is
    valid; explicit arguments override `cfg` defaults.

    Returns:
        {
            "query": str,
            "collections": list[str],     # routing decision
            "analysis": list[dict],       # per-collection confidence + evidence
            "reasoning": str,             # overall LLM rationale
            "fallback_used": bool,        # True if LLM call failed
            # Only present when verbose=True:
            "probe": [{"name": str, "avg_score": float, "chunks": [...]}, ...],
        }
    """
    if cfg is None and (embedder is None or llm is None or store is None):
        raise ValueError(
            "route_query needs either `cfg` (to build default adapters) or all "
            "of `embedder`, `llm`, `store` to be passed explicitly."
        )

    owned_store = False
    if embedder is None or llm is None or store is None:
        assert cfg is not None
        default_embedder, default_llm, default_store = build_default_adapters(cfg)
        embedder = embedder or default_embedder
        llm = llm or default_llm
        if store is None:
            store = default_store
            owned_store = True

    top_k = cfg.top_k_per_collection if cfg else 3
    threshold = cfg.score_threshold if cfg else 0.5
    max_for_llm = cfg.max_collections_for_llm if cfg else 6
    max_returned = cfg.max_collections_returned if cfg else 3
    chunk_chars = cfg.chunk_text_max_chars if cfg else 300
    payload_keys = cfg.payload_keys if cfg else None
    collections = cfg.collections if cfg else []
    no_match_route = cfg.no_match_route if cfg else None
    system_prompt = prompt or build_system_prompt(max_collections=max_returned)

    if not collections:
        raise ValueError(
            "No collections configured. Set `cfg.collections` or `MAA_COLLECTIONS` env var."
        )

    try:
        vector = await embedder.aembed_query(query)

        probes = await probe_collections(
            store=store,
            query_vector=vector,
            collections=collections,
            top_k_per_collection=top_k,
            score_threshold=threshold,
            max_collections_for_llm=max_for_llm,
        )

        if not probes:
            result: dict[str, Any] = {
                "query": query,
                "collections": [no_match_route] if no_match_route else [],
                "analysis": [],
                "reasoning": "No collection passed the relevance threshold.",
                "fallback_used": False,
            }
            if verbose:
                result["probe"] = []
            return result

        search_results = format_search_results(
            probes,
            chunk_text_max_chars=chunk_chars,
            payload_keys=payload_keys,
        )
        try:
            decision = await llm.aroute_json(
                system_prompt=system_prompt,
                user_message=build_user_message(query, search_results),
            )
            raw_collections = (
                decision.get("collections") or decision.get("departments") or []
            )
            raw_analysis = decision.get("analysis") or []
            result = {
                "query": query,
                "collections": raw_collections[:max_returned],
                "analysis": raw_analysis[:max_returned],
                "reasoning": decision.get("reasoning") or "",
                "fallback_used": False,
            }
            if verbose:
                result["probe"] = [probe_to_dict(p) for p in probes]
            return result
        except Exception as e:
            fallback = [p.name for p in probes[:max_returned]]
            result = {
                "query": query,
                "collections": fallback,
                "analysis": [],
                "reasoning": (
                    "Routing LLM failed — falling back to score-only ranking. "
                    f"Error: {type(e).__name__}: {e}"
                ),
                "fallback_used": True,
            }
            if verbose:
                result["probe"] = [probe_to_dict(p) for p in probes]
            return result
    finally:
        if owned_store:
            await store.aclose()
