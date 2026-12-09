"""Run the day's slate: 10,000 sims per game, then the most common final score."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from simhockey.engine import simulate_many, simulate_one
from simhockey.model import EASTERN, build_world

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
MINUTES_FLOOR = 5.0
POINT_FLOOR = 0.75


def _today() -> str:
    return datetime.now(EASTERN).date().isoformat()


def _player_row(team: str, skater, goals, assists, sog, hits, blocks, minutes: float, starter: bool) -> dict:
    key = str(skater.player_id)
    goal_n = float(np.mean(goals.get(key, 0)))
    assist_n = float(np.mean(assists.get(key, 0)))
    return {
        "team": team,
        "person_id": skater.player_id,
        "name": skater.name,
        "jersey": skater.jersey,
        "position": skater.position,
        "starter": int(starter),
        "headshot": skater.headshot,
        "minutes": round(minutes, 1),
        "goals": round(goal_n, 2),
        "assists": round(assist_n, 2),
        "points": round(goal_n + assist_n, 2),
        "sog": round(float(np.mean(sog.get(key, 0))), 1),
        "hits": round(float(np.mean(hits.get(key, 0))), 1),
        "blocks": round(float(np.mean(blocks.get(key, 0))), 1),
    }


def _goalie_row(team: str, goalie, minutes: float, shots, goals_against) -> dict:
    sa = float(np.mean(shots))
    ga = float(np.mean(goals_against))
    return {
        "team": team,
        "person_id": goalie.player_id,
        "name": goalie.name,
        "jersey": goalie.jersey,
        "position": "G",
        "starter": 1,
        "headshot": goalie.headshot,
        "minutes": round(minutes, 1),
        "goals": 0,
        "assists": 0,
        "points": 0,
        "sog": 0,
        "hits": 0,
        "blocks": 0,
        "saves": round(max(0.0, sa - ga), 1),
        "shots_against": round(sa, 1),
        "goals_against": round(ga, 2),
    }


def _starters(model) -> set[int]:
    first = model.groups[0].players if model.groups else ()
    return set(first)


def run_game(home, away, game, n_sims: int, seed: int, out_dir: Path) -> dict:
    label = f"{away.abbrev} @ {home.abbrev}"
    print(f"Simulating {label}  ({n_sims:,} games)", flush=True)
    print(
        f"  lines {away.abbrev} {len(away.groups)} / {home.abbrev} {len(home.groups)}"
        f"  goalies {away.goalie.name} ({away.goalie.save_pct:.3f}) and {home.goalie.name} ({home.goalie.save_pct:.3f})"
        f"  ES target {away.es_gf:.2f}-{home.es_gf:.2f}",
        flush=True,
    )
    batch = simulate_many(home, away, n_sims, seed)
    pairs = list(zip(batch.away_score.astype(int).tolist(), batch.home_score.astype(int).tolist()))
    counts = Counter(pairs)
    selected, mode_count = counts.most_common(1)[0]
    filmed = None
    for offset in range(400):
        filmed = simulate_one(home, away, seed + 50_000 + offset)
        if (filmed.away_score, filmed.home_score) == selected:
            break
    slug = f"{away.abbrev}_at_{home.abbrev}"
    folder = out_dir / slug
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "score_sims.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sim", "home_score", "away_score"])
        for index, (away_score, home_score) in enumerate(pairs):
            writer.writerow([index, home_score, away_score])

    home_starters = _starters(home)
    away_starters = _starters(away)
    players = []
    for model, starters in ((away, away_starters), (home, home_starters)):
        for skater in model.skaters:
            minutes = batch.toi.get(str(skater.player_id), 0.0)
            if minutes < MINUTES_FLOOR:
                continue
            players.append(
                _player_row(model.abbrev, skater, batch.goals, batch.assists, batch.sog, batch.hits, batch.blocks, minutes, skater.player_id in starters)
            )
        minutes = model.goalie.minutes or 58.0
        shots = batch.home_goalie_sa if model is home else batch.away_goalie_sa
        against = batch.home_goalie_ga if model is home else batch.away_goalie_ga
        players.append(_goalie_row(model.abbrev, model.goalie, minutes, shots, against))

    away_scores = batch.away_score
    home_scores = batch.home_score
    home_wins = float(np.mean(home_scores > away_scores))
    summary = {
        "game_id": game.game_id,
        "slug": slug,
        "tip_est": game.tip_est,
        "arena": game.arena,
        "away": {"abbrev": away.abbrev, "city": away.city, "name": away.name},
        "home": {"abbrev": home.abbrev, "city": home.city, "name": home.name},
        "sims": n_sims,
        "home_win_prob": round(home_wins, 4),
        "mean_score": [round(float(away_scores.mean()), 1), round(float(home_scores.mean()), 1)],
        "p10_score": [int(np.percentile(away_scores, 10)), int(np.percentile(home_scores, 10))],
        "p90_score": [int(np.percentile(away_scores, 90)), int(np.percentile(home_scores, 90))],
        "selected_score": [selected[0], selected[1]],
        "mode_count": int(mode_count),
        "video": str((folder / "score_sims.csv").relative_to(ROOT)).replace("\\", "/"),
        "players": players,
        "goals": filmed.events if filmed else [],
    }
    print(
        f"  {label}  mean {summary['mean_score'][0]:.1f}-{summary['mean_score'][1]:.1f}"
        f"  {home.abbrev} win {home_wins:.1%}"
        f"  filmed {selected[0]}-{selected[1]} ({mode_count} of {n_sims:,})",
        flush=True,
    )
    return summary


def _board(day: str, summaries: list[dict], injuries: list[dict]) -> dict:
    featured = []
    for game in summaries:
        opponent = {game["away"]["abbrev"]: game["home"]["abbrev"], game["home"]["abbrev"]: game["away"]["abbrev"]}
        for player in game["players"]:
            if player["position"] == "G" or player["points"] < POINT_FLOOR:
                continue
            featured.append(
                {
                    "person_id": player["person_id"],
                    "name": player["name"],
                    "team": player["team"],
                    "opponent": opponent[player["team"]],
                    "slug": game["slug"],
                    "game_id": game["game_id"],
                    "starter": bool(player["starter"]),
                    "position": player["position"],
                    "jersey": player["jersey"],
                    "headshot": player["headshot"],
                    "points": player["points"],
                    "goals": player["goals"],
                    "assists": player["assists"],
                    "minutes": player["minutes"],
                }
            )
    featured.sort(key=lambda row: row["points"], reverse=True)
    return {"date": day, "players": featured, "injuries": injuries}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Simulate today's NHL slate from shift charts and recent results.")
    parser.add_argument("--date", help="Slate date YYYY-MM-DD. Defaults to today in Eastern time.")
    parser.add_argument("--sims", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args(argv)
    day = args.date or _today()
    slate, models, injuries = build_world(RAW, day)
    if not slate:
        print(f"No NHL games scheduled on {day}.")
        return
    print(f"{day}  {len(slate)} games  {args.sims:,} simulations", flush=True)
    for abbrev, model in models.items():
        sitting = [row["name"] for row in injuries if row["teamAbbr"] == abbrev and row["sits"]]
        print(f"  {abbrev} goalie {model.goalie.name}  sitting {', '.join(sitting) if sitting else 'none'}", flush=True)
    out_dir = ROOT / "output" / day
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for index, game in enumerate(slate):
        summaries.append(run_game(models[game.home], models[game.away], game, args.sims, args.seed + index * 1009, out_dir))
    payload = {"date": day, "sims_per_game": args.sims, "games": summaries}
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "board.json").write_text(json.dumps(_board(day, summaries, injuries), indent=2), encoding="utf-8")
    print()
    print(f"{day}   {len(summaries)} games   {args.sims:,} simulations each")
    for game in summaries:
        away, home = game["away"]["abbrev"], game["home"]["abbrev"]
        mean_a, mean_h = game["mean_score"]
        sel_a, sel_h = game["selected_score"]
        print(
            f"{away} {mean_a:5.1f} @ {home} {mean_h:5.1f}"
            f"   {home} {game['home_win_prob']:.1%}"
            f"   filmed {sel_a}-{sel_h} ({game['mode_count']} of {game['sims']:,})"
        )
