"""Allow running the unified CLI via `python -m vg_rag`."""

from __future__ import annotations

from vg_rag.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
