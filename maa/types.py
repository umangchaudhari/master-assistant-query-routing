"""Data types passed across protocol boundaries."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ChunkHit:
    """One retrieved chunk from a vector store."""

    text: str
    score: float
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ProbeResult:
    """Aggregated probe result for one collection.

    Scoring fields:
      - `avg_score`: mean of top-K chunk scores (legacy, kept for compatibility)
      - `max_score`: best single chunk score in this collection
      - `routing_score`: max-aware combination used for ranking (alpha*max + (1-alpha)*avg)
      - `z_score`: cross-collection standardized routing_score (None if only one collection)
      - `gap_to_next`: routing_score minus routing_score of the next-ranked collection
                      (0.0 for the last-ranked collection; None until ranked)
    """

    name: str
    avg_score: float
    max_score: float = 0.0
    routing_score: float = 0.0
    z_score: float | None = None
    gap_to_next: float | None = None
    chunks: list[ChunkHit] = field(default_factory=list)
    error: str | None = None
