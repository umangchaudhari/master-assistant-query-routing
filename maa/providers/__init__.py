"""Provider adapters.

Each adapter is gated behind an optional dependency. Importing this package
itself does NOT import any provider SDK — adapters lazy-import their SDK
inside `__init__` so users only need to install the providers they use.
"""
