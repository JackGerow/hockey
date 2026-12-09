"""Simulate every NHL game on today's Eastern slate.

Usage:
    python scripts/simulate_today.py
    python scripts/simulate_today.py --date 2026-12-09 --sims 10000
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from simhockey.pipeline import main

if __name__ == "__main__":
    main()
