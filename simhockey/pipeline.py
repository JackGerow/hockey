"""Run the day's slate: 10,000 sims per game, then the most common final score."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import shutil
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from simhockey.engine import simulate_many, simulate_one
from simhockey.lineups import apply_lineup, fetch_rotogrinders, load_lineups, match_slate
from simhockey.model import EASTERN, Store, assign_projected_minutes, build_world, roster_players
from simhockey.synopsis import write_synopses

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
MINUTES_FLOOR = 5.0
POINT_FLOOR = 0.75


def _today() -> str:
    return datetime.now(EASTERN).date().isoformat()


def _player_row(team: str, skater, goals, assists, sog, hits, blocks, minutes: float, starter: bool, line: int | None = None, spot: int | None = None) -> dict:
    key = str(skater.player_id)
    goal_n = float(np.mean(goals.get(key, 0)))
    assist_n = float(np.mean(assists.get(key, 0)))
    row = {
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
    if line:
        row["line"] = line
        row["spot"] = spot or 0
    return row


def _goalie_row(team: str, goalie, minutes: float, shots, goals_against, line: int | None = None) -> dict:
    sa = float(np.mean(shots))
    ga = float(np.mean(goals_against))
    row = {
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
    if line:
        row["line"] = line
        row["spot"] = 0
    return row


def _tally(values) -> list[int]:
    counts = np.rint(np.asarray(values)).astype(int)
    counts = np.clip(counts, 0, None)
    if counts.size == 0:
        return [0]
    return np.bincount(counts).astype(int).tolist()


def _player_counts(players: list[dict], batch, home_abbrev: str) -> dict:
    rows = []
    for player in players:
        if not player.get("person_id"):
            continue
        if player.get("position") == "G":
            shots = batch.home_goalie_sa if player.get("team") == home_abbrev else batch.away_goalie_sa
            against = batch.home_goalie_ga if player.get("team") == home_abbrev else batch.away_goalie_ga
            saves = np.maximum(0, np.rint(shots) - np.rint(against))
            rows.append(
                {
                    "person_id": player["person_id"],
                    "name": player["name"],
                    "team": player["team"],
                    "saves": _tally(saves),
                }
            )
            continue
        key = str(player["person_id"])
        goals = batch.goals.get(key)
        assists = batch.assists.get(key)
        sog = batch.sog.get(key)
        hits = batch.hits.get(key)
        blocks = batch.blocks.get(key)
        if goals is None or assists is None or sog is None or hits is None or blocks is None:
            continue
        rows.append(
            {
                "person_id": player["person_id"],
                "name": player["name"],
                "team": player["team"],
                "goals": _tally(goals),
                "assists": _tally(assists),
                "points": _tally(np.asarray(goals) + np.asarray(assists)),
                "sog": _tally(sog),
                "hits": _tally(hits),
                "blocks": _tally(blocks),
            }
        )
    return {"sims": int(len(batch.home_score)), "players": rows}


def _line_slots(model) -> dict[int, tuple[int, int]]:
    slots: dict[int, tuple[int, int]] = {}
    counts = {"F": 0, "D": 0, "G": 0}
    for kind, ids in model.units:
        if kind not in counts:
            continue
        counts[kind] += 1
        for spot, player_id in enumerate(ids):
            slots[player_id] = (counts[kind], spot)
    return slots


def _starters(model) -> set[int]:
    first = model.groups[0].players if model.groups else ()
    return set(first)


def run_game(home, away, game, n_sims: int, seed: int, out_dir: Path, through: str = "") -> dict:
    label = f"{away.abbrev} @ {home.abbrev}"
    print(f"Simulating {label}  ({n_sims:,} games)", flush=True)
    print(
        f"  lines {away.abbrev} {len(away.groups)} / {home.abbrev} {len(home.groups)}"
        f"  goalies {away.goalie.name} ({away.goalie.save_pct:.3f}) and {home.goalie.name} ({home.goalie.save_pct:.3f})"
        f"  ES target {away.es_gf:.2f}-{home.es_gf:.2f}",
        flush=True,
    )
    batch = simulate_many(home, away, n_sims, seed, through)
    pairs = list(zip(batch.away_score.astype(int).tolist(), batch.home_score.astype(int).tolist()))
    counts = Counter(pairs)
    selected, mode_count = counts.most_common(1)[0]
    filmed = None
    for offset in range(400):
        filmed = simulate_one(home, away, seed + 50_000 + offset, through)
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
        slots = _line_slots(model)
        for skater in model.skaters:
            played = batch.toi.get(str(skater.player_id))
            minutes = float(np.mean(played)) if played is not None else 0.0
            if minutes < MINUTES_FLOOR:
                continue
            line, spot = slots.get(skater.player_id, (None, None))
            players.append(
                _player_row(
                    model.abbrev,
                    skater,
                    batch.goals,
                    batch.assists,
                    batch.sog,
                    batch.hits,
                    batch.blocks,
                    minutes,
                    skater.player_id in starters,
                    line,
                    spot,
                )
            )
        minutes = float((batch.home_goalie_min if model is home else batch.away_goalie_min).mean())
        shots = batch.home_goalie_sa if model is home else batch.away_goalie_sa
        against = batch.home_goalie_ga if model is home else batch.away_goalie_ga
        goalie_line = slots.get(model.goalie.player_id, (1, 0))[0] if model.units else None
        players.append(_goalie_row(model.abbrev, model.goalie, minutes, shots, against, goalie_line))

    (folder / "player_counts.json").write_text(json.dumps(_player_counts(players, batch, home.abbrev), indent=2), encoding="utf-8")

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
    parser = argparse.ArgumentParser(description="Simulate today's NHL slate from recent results and, when published, NHL.com projected lines.")
    parser.add_argument("--date", help="Slate date YYYY-MM-DD. Defaults to today in Eastern time.")
    parser.add_argument("--sims", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--no-lineups", action="store_true", help="Keep shift-chart groups and the most recent starting goalie.")
    parser.add_argument("--no-compare", action="store_true", help="Skip the shift-chart run when projected lines are used.")
    parser.add_argument("--no-synopses", action="store_true", help="Skip the local-model prop synopses.")
    args = parser.parse_args(argv)
    day = args.date or _today()
    slate, models, injuries = build_world(RAW, day)
    if not slate:
        print(f"No NHL games scheduled on {day}.")
        return
    print(f"{day}  {len(slate)} games  {args.sims:,} simulations", flush=True)
    for abbrev in models:
        sitting = [row["name"] for row in injuries if row["teamAbbr"] == abbrev and row["sits"]]
        print(f"  {abbrev} sitting {', '.join(sitting) if sitting else 'none'}", flush=True)
    reports, historical = _apply_projected_lines(slate, models, args.no_lineups, day)
    if reports:
        _print_lineups(slate, reports)
    minute_store = Store(RAW)
    for model in models.values():
        assign_projected_minutes(model, minute_store, day)
    out_dir = ROOT / "output" / day
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    comparisons = []
    for index, game in enumerate(slate):
        seed = args.seed + index * 1009
        chart = None
        if historical and not args.no_compare and (game.home in reports or game.away in reports):
            print(f"Shift charts {game.away} @ {game.home}  ({args.sims:,} games)", flush=True)
            chart_batch = simulate_many(historical[game.home], historical[game.away], args.sims, seed, day)
            chart = _means(chart_batch)
            del chart_batch
        summary = run_game(models[game.home], models[game.away], game, args.sims, seed, out_dir, day)
        summary["lineup_source"] = "nhl-projections" if game.home in reports or game.away in reports else "shift-charts"
        summaries.append(summary)
        if chart:
            comparisons.append((summary, chart))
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
    if comparisons:
        print()
        print("Shift charts vs projected lines")
        for summary, chart in comparisons:
            away, home = summary["away"]["abbrev"], summary["home"]["abbrev"]
            mean_a, mean_h, win = chart
            proj_a, proj_h = summary["mean_score"]
            print(
                f"{away} @ {home}   charts {mean_a:.1f}-{mean_h:.1f}  {home} {win:.1%}"
                f"    projected {proj_a:.1f}-{proj_h:.1f}  {home} {summary['home_win_prob']:.1%}"
            )
    if not args.no_synopses:
        try:
            write_synopses(out_dir, day, RAW)
        except Exception as exc:
            print(f"Synopses skipped ({exc}).", flush=True)
    _publish_results(out_dir)


def _projected_games():
    saved = load_lineups(RAW / "lineups" / "projections.json")
    if saved:
        return saved
    print("No saved lineup projections. Fetching RotoGrinders.", flush=True)
    return fetch_rotogrinders()


def _apply_projected_lines(slate, models, skip: bool, day: str):
    if skip:
        return {}, None
    try:
        matched = match_slate(slate, _projected_games())
    except Exception as exc:
        print(f"Projected lineups unavailable ({exc}). Using shift charts.", flush=True)
        return {}, None
    if not matched:
        print("No projected lineup matched this slate. Using shift charts.", flush=True)
        return {}, None
    historical = copy.deepcopy(models)
    rosters = roster_players(Store(RAW))
    reports = {}
    for abbrev, lineup in matched.items():
        report = apply_lineup(models[abbrev], lineup, rosters, Store(RAW), day)
        if report:
            reports[abbrev] = report
        else:
            print(f"  {abbrev} lineup could not be read. Keeping shift-chart groups.", flush=True)
    if not reports:
        return {}, None
    return reports, historical


def _print_lineups(slate, reports) -> None:
    print("Projected lines from RotoGrinders. Shot and save rates still come from recent games.", flush=True)
    for game in slate:
        used = [abbrev for abbrev in (game.away, game.home) if abbrev in reports]
        if not used:
            continue
        print(f"{game.away} @ {game.home}", flush=True)
        for abbrev in (game.away, game.home):
            report = reports.get(abbrev)
            if not report:
                print(f"  {abbrev}  shift charts", flush=True)
                continue
            change = ""
            if report.goalie_before != report.goalie_after:
                change = f"  charts had {report.goalie_before} ({report.save_before:.3f})"
            status = " likely" if report.goalie_status == "likely" else ""
            print(
                f"  {abbrev}  {report.goalie_after} ({report.save_after:.3f}){status}{change}"
                f"  {report.chart_groups} chart groups -> {report.projected_groups} units",
                flush=True,
            )
            for index, line in enumerate(report.lines, start=1):
                print(f"    L{index} {line}", flush=True)
            for index, pair in enumerate(report.pairs, start=1):
                print(f"    D{index} {pair}", flush=True)
            if report.pp1:
                print(f"    PP1 {' -- '.join(report.pp1)}", flush=True)
            if report.pp2:
                print(f"    PP2 {' -- '.join(report.pp2)}", flush=True)
            if report.scratched:
                print(f"    scratched  {', '.join(report.scratched)}", flush=True)
            if report.removed:
                print(f"    out vs charts  {', '.join(report.removed)}", flush=True)
            if report.added:
                print(f"    in vs charts  {', '.join(report.added)}", flush=True)
            if report.missing:
                print(f"    unmatched  {', '.join(report.missing)}", flush=True)
            if report.chart_group:
                print(f"    heaviest chart group  {report.chart_group}", flush=True)


def _means(batch) -> tuple[float, float, float]:
    return (
        float(batch.away_score.mean()),
        float(batch.home_score.mean()),
        float(np.mean(batch.home_score > batch.away_score)),
    )


def _git_executable() -> str:
    """Find the git binary on macOS, Linux, and Windows."""
    found = shutil.which("git")
    if os.name != "nt":
        if found:
            return found
        for path in (
            Path("/usr/bin/git"),
            Path("/opt/homebrew/bin/git"),
            Path("/usr/local/bin/git"),
        ):
            if path.is_file():
                return str(path)
        raise FileNotFoundError("git was not found. Install git or add it to PATH.")

    # Python on Windows cannot launch git.cmd, so a PATH entry that points at
    # the cmd shim still has to be turned into git.exe.
    if found and found.lower().endswith(".exe"):
        return found
    candidates: list[Path] = []
    if found:
        candidates.append(Path(found).with_suffix(".exe"))
    roots = [
        os.environ.get("ProgramFiles", r"C:\Program Files"),
        os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
        os.environ.get("LocalAppData", ""),
    ]
    for root in roots:
        if not root:
            continue
        base = Path(root) / "Git"
        candidates.extend(
            [
                base / "cmd" / "git.exe",
                base / "bin" / "git.exe",
                base / "mingw64" / "bin" / "git.exe",
                Path(root) / "Programs" / "Git" / "cmd" / "git.exe",
            ]
        )
    for path in candidates:
        if path.is_file():
            return str(path)
    raise FileNotFoundError("git was not found. Install Git for Windows or add it to PATH.")


def _git(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_git_executable(), *args],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


def _publish_results(out_dir: Path) -> None:
    """Commit this slate's output and push it to origin."""
    rel = out_dir.relative_to(ROOT).as_posix()
    try:
        added = _git(["add", "--", rel])
    except FileNotFoundError as exc:
        print(str(exc), flush=True)
        return
    if added.returncode != 0:
        print(added.stderr.strip() or "Could not stage the sim results.", flush=True)
        return
    staged = _git(["diff", "--cached", "--quiet", "--", rel])
    if staged.returncode == 0:
        print("Sim results already match the repo. Nothing to push.", flush=True)
        return
    committed = _git(["commit", "-m", f"Add {out_dir.name} simulation results."])
    if committed.returncode != 0:
        detail = (committed.stderr or committed.stdout).strip()
        print(detail or "Could not commit the sim results.", flush=True)
        return
    pushed = _git(["push", "origin", "HEAD"])
    if pushed.returncode != 0:
        print((pushed.stderr or pushed.stdout).strip() or "Could not push the sim results.", flush=True)
        return
    print(f"Pushed {rel} to origin.", flush=True)
