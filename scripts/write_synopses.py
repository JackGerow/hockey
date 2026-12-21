"""Write prop synopses for a slate that is already simulated.

Usage:
    python scripts/write_synopses.py
    python scripts/write_synopses.py --date 2026-12-21
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from simhockey.model import EASTERN
from simhockey.synopsis import write_synopses


def main() -> None:
    parser = argparse.ArgumentParser(description="Write local-model prop synopses from saved sims and project data.")
    parser.add_argument("--date", help="Slate date YYYY-MM-DD. Defaults to today in Eastern time.")
    args = parser.parse_args()
    day = args.date or datetime.now(EASTERN).date().isoformat()
    out_dir = ROOT / "output" / day
    if not (out_dir / "summary.json").exists():
        raise SystemExit(f"No simulation output for {day}.")
    write_synopses(out_dir, day, ROOT / "data" / "raw")


if __name__ == "__main__":
    main()
