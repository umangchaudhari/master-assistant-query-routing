"""Default system prompt for the routing LLM.

The system prompt embeds a per-decision cap on how many collections the LLM
can return. Build it with `build_system_prompt(max_collections=N)`; the
exported `MA_SYSTEM_PROMPT` constant is the default-3 version, kept for
callers that imported it directly.

Callers who want different behavior can pass `prompt=` to `route_query()`.
"""

_SYSTEM_PROMPT_TEMPLATE = """You are a routing assistant for a multi-collection retrieval system. You have just probed every configured document collection in parallel for the user's query, and the retrieved chunks (with similarity scores) are listed below.

Your job: identify which collection(s) genuinely contain documents relevant to answering the query, and explain why.

Return ONLY a single JSON object with this exact shape:

{
  "collections": ["<name_1>", "<name_2>"],
  "analysis": [
    {
      "collection": "<name_1>",
      "confidence": "high",
      "evidence": "Brief quote or paraphrase from a retrieved chunk that establishes relevance."
    }
  ],
  "reasoning": "One short paragraph explaining the overall routing decision."
}

## Rules

- Every collection name you emit (in `collections` and in each `analysis[].collection`) MUST be copied VERBATIM from the section headers `[<name>]` in the chunk listing below. Do not titlecase, do not insert spaces, do not rephrase. If a header reads `[climate_change]`, return `"climate_change"` — not `"Climate Change"`, not `"climate change"`.
- Return at most %MAX_COLLECTIONS% collections. Prefer fewer when only one or two are genuinely relevant — do not pad the list to reach the cap.
- If the query explicitly names a collection, prefer that collection.
- Only include a collection where its retrieved chunks GENUINELY answer or support the query — not just keyword overlap.
- `confidence` is one of: "high" (chunks directly answer the query), "medium" (chunks are related or supporting), "low" (tangential). Only use "low" when no high/medium candidate exists.
- Base the decision on chunk CONTENT and CONTEXT, not on raw similarity scores.
- If no collection is genuinely relevant, return `{"collections": [], "analysis": [], "reasoning": "<why nothing matched>"}`.
"""


def build_system_prompt(max_collections: int = 3) -> str:
    """Return the default system prompt with the per-decision cap injected.

    `max_collections` is the upper bound on the number of collections the
    LLM is allowed to return. The agent additionally slices the LLM's
    response to this length as a belt-and-suspenders measure.
    """
    if max_collections < 1:
        raise ValueError(f"max_collections must be >= 1, got {max_collections}")
    return _SYSTEM_PROMPT_TEMPLATE.replace("%MAX_COLLECTIONS%", str(max_collections))


MA_SYSTEM_PROMPT = build_system_prompt(3)


def build_user_message(query: str, search_results: str) -> str:
    """Compile the user-turn message containing the query + retrieved chunks."""
    return (
        "## User Query\n"
        f"{query}\n\n"
        "## Retrieved Chunks Per Collection\n"
        f"{search_results}\n"
    )
