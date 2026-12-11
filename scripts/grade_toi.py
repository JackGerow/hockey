"""Grade pregame time-on-ice predictions against every finished game.

The number the sim publishes is skater_minutes: a 0.80 decay over the
player's own games before that date. Re-run this after new box scores land.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simhockey.model import STARTER_MINUTES, Store, projected_skater_minutes, skater_minutes  # noqa: E402

BOX = ROOT / "data" / "raw" / "boxscore" / "20262027"


def clock(value: object) -> float:
    if not isinstance(value, str) or ":" not in value:
        return 0.0
    minutes, seconds = value.split(":", 1)
    try:
        return int(minutes) + int(seconds) / 60.0
    except ValueError:
        return 0.0


def load() -> list[dict]:
    rows = []
    for path in BOX.glob("202602*.json"):
        try:
            box = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if box.get("gameType") != 2 or box.get("gameState") not in {"OFF", "FINAL"}:
            continue
        date = str(box.get("gameDate") or "")
        gid = str(box.get("id") or path.stem)
        for side in ("homeTeam", "awayTeam"):
            team = (box.get(side) or {}).get("abbrev") or ""
            stats = (box.get("playerByGameStats") or {}).get(side) or {}
            for group, code in (("forwards", "F"), ("defense", "D"), ("goalies", "G")):
                for player in stats.get(group) or []:
                    minutes = clock(player.get("toi"))
                    if minutes <= 0 or not player.get("playerId"):
                        continue
                    rows.append(
                        {
                            "pid": int(player["playerId"]),
                            "name": ((player.get("name") or {}).get("default")) or "",
                            "date": date,
                            "gid": gid,
                            "team": team,
                            "group": code,
                            "min": minutes,
                        }
                    )
    rows.sort(key=lambda row: (row["date"], row["gid"], row["team"], -row["min"]))
    return rows


def show(title: str, errors: list[float]) -> None:
    if not errors:
        print(f"{title:32} n=0")
        return
    abs_err = np.abs(np.array(errors))
    print(
        f"{title:32} n={len(abs_err):5}  MAE={abs_err.mean():5.2f}  median={np.median(abs_err):4.2f}"
        f"  within 1 min={np.mean(abs_err <= 1):5.1%}  within 3={np.mean(abs_err <= 3):5.1%}"
    )


def main() -> None:
    rows = load()
    by_player: dict[int, list[dict]] = defaultdict(list)
    ranks: dict[tuple[str, int], int] = {}
    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in rows:
        by_player[row["pid"]].append(row)
        grouped[(row["gid"], row["team"], row["group"])].append(row)
    for players in grouped.values():
        for rank, row in enumerate(sorted(players, key=lambda item: -item["min"])):
            ranks[(row["gid"], row["pid"])] = rank

    own: list[float] = []
    own_dec: list[float] = []
    by_group = {"F": [], "D": []}
    oracle: list[float] = []
    goalie: list[float] = []
    for pid, games in by_player.items():
        for index, game in enumerate(games):
            if game["group"] == "G":
                if index >= 3 and game["min"] >= 20:
                    goalie.append(STARTER_MINUTES - game["min"])
                continue
            history = [row["min"] for row in games[:index]]
            if len(history) < 5:
                continue
            predicted = skater_minutes(history)
            if predicted is None:
                continue
            own.append(predicted - game["min"])
            by_group[game["group"]].append(predicted - game["min"])
            if game["date"] >= "2026-12-01":
                own_dec.append(predicted - game["min"])
            this_rank = ranks.get((game["gid"], pid))
            same = [row["min"] for row in games[:index] if ranks.get((row["gid"], pid)) == this_rank]
            if this_rank is not None and len(same) >= 3:
                oracle.append(float(np.median(same[-8:])) - game["min"])

    print(f"Regular season {rows[0]['date']} through {rows[-1]['date']}")
    print("Skaters who played, predicted from their earlier games only")
    show("decay 0.80", own)
    show("forwards", by_group["F"])
    show("defense", by_group["D"])
    show("since Dec 1", own_dec)
    show("same role tonight (not usable)", oracle)
    show("starting goalie at 60:00", goalie)

    store = Store(ROOT / "data" / "raw")
    print()
    for name, player_id in (("Ryan McLeod", 8480802), ("Connor McDavid", 8478402)):
        minutes = projected_skater_minutes(store, player_id, "2026-12-11")
        text = f"{minutes:.1f}" if minutes else "none"
        print(f"{name:20} before Dec 11: {text} min")
    print("Starting goalies are 60.0 min")


if __name__ == "__main__":
    main()
