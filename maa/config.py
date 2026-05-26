"""Environment-loaded configuration + default-adapter factory.

`Config` carries all knobs; `from_env()` builds it from environment variables;
`build_default_adapters(cfg)` constructs the `(Embedder, RoutingLLM, VectorStore)`
triple based on `cfg.provider`. Both halves are independent — callers can
build a `Config` programmatically and skip the factory entirely.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from .protocols import Embedder, RoutingLLM, VectorStore


def _env_csv(name: str, default: str = "") -> list[str]:
    raw = os.environ.get(name, default)
    return [item.strip() for item in raw.split(",") if item.strip()]


def _env_or_none(name: str) -> str | None:
    v = os.environ.get(name, "").strip()
    return v or None


@dataclass(slots=True)
class Config:
    # ── Provider selection ─────────────────────────────────────────────
    # Which provider's adapters `build_default_adapters` constructs.
    # Use "custom" to require explicit `embedder=` / `llm=` arguments.
    provider: str = "gemini"  # gemini | openai | anthropic | ollama | custom

    # ── API keys (only the relevant one is consulted per provider) ─────
    gemini_api_key: str | None = None
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    ollama_host: str = "http://localhost:11434"

    # ── Models — None means "adapter's own default" ───────────────────
    embedding_model: str | None = None
    embedding_dim: int | None = None
    routing_model: str | None = None

    # ── Vector store ──────────────────────────────────────────────────
    store: str = "qdrant"  # qdrant (only built-in store today)
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_api_key: str | None = None
    qdrant_https: bool = False
    collection_prefix: str = ""
    text_payload_key: str = "text"
    collections: list[str] = field(default_factory=list)

    # ── Probe tuning ──────────────────────────────────────────────────
    top_k_per_collection: int = 3
    score_threshold: float = 0.50
    max_collections_for_llm: int = 6
    max_collections_returned: int = 3
    chunk_text_max_chars: int = 300
    payload_keys: list[str] | None = None

    # ── Routing behavior ──────────────────────────────────────────────
    # If set, an empty-probe result returns `{"collections": [no_match_route], ...}`
    # instead of `[]`. Useful for routers that have a fixed "fallback agent"
    # downstream.
    no_match_route: str | None = None

    @classmethod
    def from_env(cls) -> "Config":
        """Build config from environment variables.

        Required vars depend on `MAA_PROVIDER`:
          - gemini:    GEMINI_API_KEY
          - openai:    OPENAI_API_KEY
          - anthropic: ANTHROPIC_API_KEY  (plus a separate embedder provider)
          - ollama:    OLLAMA_HOST defaults to http://localhost:11434

        Always required: MAA_COLLECTIONS (comma-separated).
        """
        provider = os.environ.get("MAA_PROVIDER", "gemini").strip().lower()
        if provider not in {"gemini", "openai", "anthropic", "ollama", "custom"}:
            raise RuntimeError(
                f"MAA_PROVIDER={provider!r} is not recognized. "
                "Use one of: gemini, openai, anthropic, ollama, custom."
            )

        collections = _env_csv("MAA_COLLECTIONS")
        if not collections:
            raise RuntimeError(
                "MAA_COLLECTIONS is required — comma-separated list of collection "
                "names (without any prefix). Example:\n"
                "  export MAA_COLLECTIONS=finance,education,health"
            )

        embedding_dim_env = os.environ.get("MAA_EMBEDDING_DIM", "").strip()
        payload_keys_env = _env_csv("MAA_PAYLOAD_KEYS") or None

        cfg = cls(
            provider=provider,
            gemini_api_key=_env_or_none("GEMINI_API_KEY"),
            openai_api_key=_env_or_none("OPENAI_API_KEY"),
            anthropic_api_key=_env_or_none("ANTHROPIC_API_KEY"),
            ollama_host=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
            embedding_model=_env_or_none("MAA_EMBEDDING_MODEL"),
            embedding_dim=int(embedding_dim_env) if embedding_dim_env else None,
            routing_model=_env_or_none("MAA_ROUTING_MODEL"),
            store=os.environ.get("MAA_STORE", "qdrant").strip().lower(),
            qdrant_host=os.environ.get("QDRANT_HOST", "localhost"),
            qdrant_port=int(os.environ.get("QDRANT_PORT", "6333")),
            qdrant_api_key=_env_or_none("QDRANT_API_KEY"),
            qdrant_https=os.environ.get("QDRANT_HTTPS", "").strip().lower()
            in {"1", "true", "yes"},
            collection_prefix=os.environ.get("MAA_COLLECTION_PREFIX", ""),
            text_payload_key=os.environ.get("MAA_TEXT_PAYLOAD_KEY", "text"),
            collections=collections,
            top_k_per_collection=int(os.environ.get("MAA_TOP_K", "3")),
            score_threshold=float(os.environ.get("MAA_SCORE_THRESHOLD", "0.50")),
            max_collections_for_llm=int(os.environ.get("MAA_MAX_COLLECTIONS", "6")),
            max_collections_returned=int(os.environ.get("MAA_MAX_RETURNED", "3")),
            chunk_text_max_chars=int(os.environ.get("MAA_CHUNK_MAX_CHARS", "300")),
            payload_keys=payload_keys_env,
            no_match_route=_env_or_none("MAA_NO_MATCH_ROUTE"),
        )
        return cfg


def _build_embedder(cfg: Config) -> Embedder:
    if cfg.provider == "gemini":
        if not cfg.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is required for provider=gemini.")
        from .providers.gemini import GeminiEmbedder

        return GeminiEmbedder(
            api_key=cfg.gemini_api_key,
            model=cfg.embedding_model or "gemini-embedding-2-preview",
            dim=cfg.embedding_dim or 3072,
        )
    if cfg.provider == "openai":
        if not cfg.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required for provider=openai.")
        from .providers.openai import OpenAIEmbedder

        return OpenAIEmbedder(
            api_key=cfg.openai_api_key,
            model=cfg.embedding_model or "text-embedding-3-large",
            dim=cfg.embedding_dim,
        )
    if cfg.provider == "ollama":
        from .providers.ollama import OllamaEmbedder

        return OllamaEmbedder(
            host=cfg.ollama_host,
            model=cfg.embedding_model or "nomic-embed-text",
            dim=cfg.embedding_dim,
        )
    if cfg.provider == "anthropic":
        raise RuntimeError(
            "Anthropic has no first-party embeddings API. Pass an `embedder=` "
            "explicitly (e.g. GeminiEmbedder or OpenAIEmbedder) or set "
            "MAA_PROVIDER to one that includes an embedder."
        )
    raise RuntimeError(
        f"Cannot build a default embedder for provider={cfg.provider!r}. "
        "Pass `embedder=` explicitly."
    )


def _build_llm(cfg: Config) -> RoutingLLM:
    if cfg.provider == "gemini":
        if not cfg.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is required for provider=gemini.")
        from .providers.gemini import GeminiRoutingLLM

        return GeminiRoutingLLM(
            api_key=cfg.gemini_api_key,
            model=cfg.routing_model or "gemini-2.5-flash",
        )
    if cfg.provider == "openai":
        if not cfg.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required for provider=openai.")
        from .providers.openai import OpenAIRoutingLLM

        return OpenAIRoutingLLM(
            api_key=cfg.openai_api_key,
            model=cfg.routing_model or "gpt-4o-mini",
        )
    if cfg.provider == "anthropic":
        if not cfg.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is required for provider=anthropic.")
        from .providers.anthropic import AnthropicRoutingLLM

        return AnthropicRoutingLLM(
            api_key=cfg.anthropic_api_key,
            model=cfg.routing_model or "claude-haiku-4-5-20251001",
        )
    if cfg.provider == "ollama":
        from .providers.ollama import OllamaRoutingLLM

        return OllamaRoutingLLM(
            host=cfg.ollama_host,
            model=cfg.routing_model or "llama3.1",
        )
    raise RuntimeError(
        f"Cannot build a default LLM for provider={cfg.provider!r}. "
        "Pass `llm=` explicitly."
    )


def _build_store(cfg: Config) -> VectorStore:
    if cfg.store == "qdrant":
        from .stores.qdrant import QdrantVectorStore

        return QdrantVectorStore(
            host=cfg.qdrant_host,
            port=cfg.qdrant_port,
            api_key=cfg.qdrant_api_key,
            https=cfg.qdrant_https,
            collection_prefix=cfg.collection_prefix,
            text_payload_key=cfg.text_payload_key,
        )
    raise RuntimeError(
        f"Cannot build a default store for store={cfg.store!r}. "
        "Pass `store=` explicitly."
    )


def build_default_adapters(cfg: Config) -> tuple[Embedder, RoutingLLM, VectorStore]:
    """Construct the (embedder, llm, store) triple for `cfg.provider`."""
    return _build_embedder(cfg), _build_llm(cfg), _build_store(cfg)
