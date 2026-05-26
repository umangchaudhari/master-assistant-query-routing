"""
Terminal entry point.

Usage:
    python -m maa "what is the policy on solar rooftops?"
    python -m maa "OBC scholarship eligibility"

Reads config from environment (see .env.example). Prints the routing decision
as pretty-printed JSON to stdout.
"""

from __future__ import annotations

import asyncio
import json
import sys

from .agent import route_query
from .config import Config


def _read_query(argv: list[str]) -> str:
    if len(argv) > 1:
        return " ".join(argv[1:]).strip()
    # No positional arg → read from stdin (single line)
    if not sys.stdin.isatty():
        return sys.stdin.read().strip()
    print(
        'Usage: python -m maa "your query here"\n'
        "       echo 'your query' | python -m maa",
        file=sys.stderr,
    )
    sys.exit(2)


async def _main_async(query: str) -> int:
    cfg = Config.from_env()
    decision = await route_query(query, cfg)
    print(json.dumps(decision, indent=2, ensure_ascii=False))
    return 0


def main() -> None:
    query = _read_query(sys.argv)
    if not query:
        print("Empty query.", file=sys.stderr)
        sys.exit(2)
    try:
        rc = asyncio.run(_main_async(query))
    except RuntimeError as e:
        print(f"Config error: {e}", file=sys.stderr)
        sys.exit(2)
    except Exception as e:
        print(f"Runtime error: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)
    sys.exit(rc)


if __name__ == "__main__":
    main()
