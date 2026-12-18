"""Convenience top-level launcher (`python main.py ...`)."""

from __future__ import annotations

from pathlib import Path
import sys

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from uav_traffic_monitor.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
