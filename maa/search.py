"""Parallel probe across configured collections + LLM-prompt formatter.

Scoring pipeline (per call):
  1. For each collection, retrieve top-K chunks in parallel.
  2. Compute a max-aware routing score per collection:
        routing_score = alpha * max(chunks) + (1 - alpha) * mean(chunks)
     This rewards collections with a peaked match over collections with
     broadly-warm-but-not-specific results — critical when one collection
     contains the exact query terms but has a generally diffuse score
     distribution.
  3. Standardize routing scores across collections (z-score) so the prompt
     can show the LLM whether a result is a standout in the distribution or
     just one of a flat cluster.
  4. Threshold-filter, rank by routing_score, compute gap-to-next, return top-N.

No LLM call here, no provider-specific code — only the `VectorStore` protocol.
"""

from __future__ import annotations

import asyncio
import statistics
from typing import Iterable

from .protocols import VectorStore
from .types import ChunkHit, ProbeResult

# Weight on max-score vs avg-score in the routing aggregation.
# 0.0 = legacy avg-only behavior. 0.6 emphasizes "best chunk" without
# discarding the broader signal. Tunable per deployment.
DEFAULT_MAX_WEIGHT = 0.6


def _aggregate(hits: list[ChunkHit], max_weight: float) -> tuple[float, float, float]:
    """Return (avg, max, routing_score) for one collection's hits."""
    if not hits:
        return 0.0, 0.0, 0.0
    scores = [h.score for h in hits]
    avg = sum(scores) / len(scores)
    mx = max(scores)
    routing = max_weight * mx + (1.0 - max_weight) * avg
    return avg, mx, routing


def _z_score(value: float, mean: float, stdev: float) -> float | None:
    """Standardized score; None when stdev is effectively zero (flat distribution)."""
    if stdev < 1e-9:
        return None
    return (value - mean) / stdev


async def probe_collections(
    *,
    store: VectorStore,
    query_vector: list[float],
    collections: Iterable[str],
    top_k_per_collection: int,
    score_threshold: float,
    max_collections_for_llm: int,
    max_weight: float = DEFAULT_MAX_WEIGHT,
) -> list[ProbeResult]:
    """Probe every collection in parallel; rank by max-aware routing score.

    Threshold is applied to `routing_score`, not `avg_score`. Tune your
    `score_threshold` accordingly when upgrading from the avg-only version
    (routing_score is typically higher than avg by ~max_weight * gap).
    """

    async def probe_one(name: str) -> ProbeResult:
        try:
            hits = await store.asearch(
                collection=name,
                query_vector=query_vector,
                top_k=top_k_per_collection,
            )
        except Exception as e:
            return ProbeResult(
                name=name,
                avg_score=0.0,
                max_score=0.0,
                routing_score=0.0,
                error=f"{type(e).__name__}: {e}",
            )
        if not hits:
            return ProbeResult(
                name=name, avg_score=0.0, max_score=0.0, routing_score=0.0
            )
        avg, mx, routing = _aggregate(hits, max_weight)
        return ProbeResult(
            name=name,
            avg_score=avg,
            max_score=mx,
            routing_score=routing,
            chunks=hits,
        )

    results = await asyncio.gather(*[probe_one(c) for c in collections])

    # Filter by threshold on the routing_score, not avg_score.
    above = [r for r in results if r.routing_score >= score_threshold and not r.error]

    # Compute cross-collection z-scores from the *survivors* (after threshold)
    # so the LLM sees how each kept collection compares to the kept pool.
    # If you want z-scores across ALL probed collections, swap `above` for `results`.
    if len(above) >= 2:
        routing_values = [r.routing_score for r in above]
        mean_r = statistics.fmean(routing_values)
        stdev_r = statistics.pstdev(routing_values)
        for r in above:
            r.z_score = _z_score(r.routing_score, mean_r, stdev_r)

    above.sort(key=lambda r: r.routing_score, reverse=True)

    # Compute gap-to-next after sorting. Last item gets 0.0 by convention.
    for i, r in enumerate(above):
        if i + 1 < len(above):
            r.gap_to_next = r.routing_score - above[i + 1].routing_score
        else:
            r.gap_to_next = 0.0

    return above[:max_collections_for_llm]


def _format_chunk(
    chunk: ChunkHit,
    *,
    chunk_text_max_chars: int,
    payload_keys: list[str] | None,
) -> str:
    text = chunk.text[:chunk_text_max_chars]
    if payload_keys is None:
        keys = sorted(chunk.payload.keys())
    else:
        keys = [k for k in payload_keys if k in chunk.payload]
    meta = ""
    if keys:
        meta_parts = [f"{k}={chunk.payload[k]}" for k in keys]
        meta = " | " + ", ".join(meta_parts)
    return f"  - (score: {round(chunk.score, 3)}{meta}): {text}"


def _format_collection_header(r: ProbeResult) -> str:
    """One-line header per collection with all routing signals.

    Format:
      [name] (routing: 0.601, max: 0.585, avg: 0.586, z: +1.40, gap: +0.012)

    Missing/undefined fields are omitted rather than shown as 'None' or 'nan'.
    """
    parts = [f"routing: {r.routing_score:.3f}"]
    parts.append(f"max: {r.max_score:.3f}")
    parts.append(f"avg: {r.avg_score:.3f}")
    if r.z_score is not None:
        parts.append(f"z: {r.z_score:+.2f}")
    if r.gap_to_next is not None and r.gap_to_next > 0:
        parts.append(f"gap: +{r.gap_to_next:.3f}")
    return f"\n[{r.name}] (" + ", ".join(parts) + ")"


def format_search_results(
    probes: list[ProbeResult],
    *,
    chunk_text_max_chars: int = 300,
    payload_keys: list[str] | None = None,
) -> str:
    """Render probe output for the LLM prompt.

    The header line now surfaces routing_score, max, avg, z-score, and
    gap-to-next so the LLM can ground confidence labels in actual statistics
    rather than guessing from chunk content alone.
    """
    if not probes:
        return "  No relevant chunks were retrieved from any collection."

    lines: list[str] = []
    for r in probes:
        lines.append(_format_collection_header(r))
        for chunk in r.chunks:
            lines.append(
                _format_chunk(
                    chunk,
                    chunk_text_max_chars=chunk_text_max_chars,
                    payload_keys=payload_keys,
                )
            )
    return "\n".join(lines)


def probe_to_dict(p: ProbeResult) -> dict:
    """Serialize a ProbeResult for the public `probe` field of route_query output."""
    return {
        "name": p.name,
        "avg_score": p.avg_score,
        "max_score": p.max_score,
        "routing_score": p.routing_score,
        "z_score": p.z_score,
        "gap_to_next": p.gap_to_next,
        "chunks": [
            {"text": c.text, "score": round(c.score, 3), "payload": c.payload}
            for c in p.chunks
        ],
        **({"error": p.error} if p.error else {}),
    }
