# Changelog

All notable changes to this project are documented here. The format is loosely
based on [Keep a Changelog](https://keepachangelog.com/), and the project aims
to follow semantic versioning once it reaches 1.0.

## [0.2.0] — initial public release

First open-source release of MAA as a pip-installable library.

### Added
- `route_query()` async pipeline: embed → parallel probe → score/filter → routing LLM → structured JSON.
- Provider abstraction via three protocols (`Embedder`, `RoutingLLM`, `VectorStore`).
- First-party adapters: Gemini, OpenAI, Anthropic, Ollama (LLM/embedder) and Qdrant (store).
- Cross-provider mixing (e.g. Gemini embeddings + Anthropic routing LLM).
- `verbose=False` default — the heavy `probe` field is omitted unless requested.
- Slug-fidelity, evidence-grounding, and bounded-breadth output contract.
- `max_collections_returned` output cap (default 3), enforced in prompt + post-hoc slice.
- `no_match_route` configurable empty-probe behavior (default `None` → `[]`).
- Env-driven `Config.from_env()` and programmatic `Config(...)`.
- CLI entry point (`python -m maa "..."`, also reads stdin).

### Notes
- Core install has zero required dependencies; provider SDKs are optional extras.
- Requires Python ≥ 3.10.
- Gemini adapters verified end-to-end against live Qdrant; OpenAI/Anthropic/Ollama
  adapters conform to the protocols but have not been smoke-tested against their
  live APIs yet.
