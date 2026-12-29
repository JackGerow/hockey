"""Write a prop synopsis for each player from the saved sims and local NHL files."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

PREFERRED_MODELS = ("llama3.2:latest", "llama3.2", "qwen2.5:7b", "llama3.1:8b", "llama3.2:1b")
OLLAMA = "http://127.0.0.1:11434"
SEASON = "20262027"
PROPS = (
    "1+ goal",
    "2+ goals",
    "1+ assist",
    "2+ assists",
    "1+ point",
    "2+ points",
    "3+ points",
    "2+ shots",
    "3+ shots",
    "4+ shots",
    "20+ saves",
    "25+ saves",
    "30+ saves",
)
SCHEMA = {
    "type": "object",
    "properties": {
        "person_id": {"type": "integer"},
        "synopsis": {"type": "string"},
    },
    "required": ["person_id", "synopsis"],
}
# Display label, simulation-rate key, mean stat, line, and family.
CANDIDATES = (
    ("4+ shots", "4+ sog", "sog", 4, "shots"),
    ("3+ shots", "3+ sog", "sog", 3, "shots"),
    ("2+ shots", "2+ sog", "sog", 2, "shots"),
    ("2+ goals", "2+ goals", "goals", 2, "goals"),
    ("1+ goal", "1+ goals", "goals", 1, "goals"),
    ("2+ assists", "2+ assists", "assists", 2, "assists"),
    ("1+ assist", "1+ assists", "assists", 1, "assists"),
    ("3+ points", "3+ points", "points", 3, "points"),
    ("2+ points", "2+ points", "points", 2, "points"),
    ("1+ point", "1+ points", "points", 1, "points"),
    ("30+ saves", "30+ saves", "saves", 30, "saves"),
    ("25+ saves", "25+ saves", "saves", 25, "saves"),
    ("20+ saves", "20+ saves", "saves", 20, "saves"),
)


def write_synopses(out_dir: Path, day: str, raw: Path) -> None:
    summary_path = out_dir / "summary.json"
    if not summary_path.exists():
        print("No simulation summary, so synopses were skipped.", flush=True)
        return
    model = _ready_model()
    if not model:
        print("Ollama is not ready, so synopses were skipped.", flush=True)
        return
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    board = _read_json(out_dir / "board.json") or {}
    history = _History(raw, day)
    payload = {"date": day, "model": model, "players": {}}
    for game in summary.get("games") or []:
        slug = game.get("slug") or ""
        counts = _read_json(out_dir / slug / "player_counts.json") or {}
        dossier = _game_dossier(game, counts, board, history, day)
        print(f"Synopsis {game['away']['abbrev']} @ {game['home']['abbrev']}", flush=True)
        written = _ask_game(model, dossier)
        print(f"  {len(written)} of {len(dossier['players'])} players", flush=True)
        payload["players"].update(written)
        (out_dir / "synopses.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {len(payload['players'])} player synopses.", flush=True)


def _ready_model() -> str | None:
    if not _ollama_up():
        binary = _ollama_bin()
        if not binary:
            return None
        subprocess.Popen([binary, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(20):
            time.sleep(0.5)
            if _ollama_up():
                break
    if not _ollama_up():
        return None
    names = _model_names()
    for model in PREFERRED_MODELS:
        if model in names or f"{model}:latest" in names:
            return model if model in names else f"{model}:latest"
    return names[0] if names else None


def _ollama_bin() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    roots = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Ollama" / "ollama.exe",
    ]
    for path in roots:
        if path.is_file():
            return str(path)
    return None


def _ollama_up() -> bool:
    try:
        with urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=3) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError):
        return False


def _model_names() -> list[str]:
    try:
        with urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=10) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return []
    return [row.get("name") for row in body.get("models") or [] if row.get("name")]


def _ask_game(model: str, dossier: dict) -> dict[str, dict]:
    written: dict[str, dict] = {}
    for player in dossier.get("players") or []:
        note = _ask(model, player) or _ask(model, player) or _fallback(player)
        written[str(player["person_id"])] = note
    return written


# Simulation-rate floors differ because goals and assists land less often than shots or points.
SIM_FLOOR = {"shots": 0.58, "points": 0.58, "assists": 0.55, "goals": 0.42, "saves": 0.58}
SEASON_FLOOR = {"shots": 0.48, "points": 0.48, "assists": 0.45, "goals": 0.40, "saves": 0.48}


def choose_prop(player: dict) -> str | None:
    goalie = player.get("position") == "G"
    sim_rates = player.get("sim_rates") or {}
    history = player.get("history") or {}
    season_rates = history.get("season_rates") or {}
    last5_rates = history.get("last5_rates") or {}
    venue_key = "home" if player.get("home") else "away"
    venue_rates = history.get(f"{venue_key}_rates") or {}
    venue_games = int(history.get(f"{venue_key}_games") or 0)
    sim = player.get("sim") or {}
    best: dict[str, tuple[str, float]] = {}
    for label, rate_key, stat, line, family in CANDIDATES:
        if goalie != (family == "saves"):
            continue
        season = season_rates.get(label)
        if season is None:
            continue
        last5 = last5_rates.get(label)
        venue = venue_rates.get(label) if venue_games >= 5 else None
        sim_floor = SIM_FLOOR[family]
        season_floor = SEASON_FLOOR[family]
        sim_rate = sim_rates.get(rate_key)
        if sim_rate is not None:
            if sim_rate < sim_floor or season < season_floor:
                continue
            if venue is not None and venue < season_floor:
                continue
            if last5 is not None and history.get("season_games", 0) >= 5 and last5 < 0.50:
                continue
            score = sim_rate * 0.6 + season * 0.4
        else:
            mean = sim.get(stat)
            mean_floor = line + (0.15 if family == "goals" else 0.25 if family == "assists" else 0.35)
            if mean is None or mean < mean_floor or season < max(season_floor, 0.40):
                continue
            if venue is not None and venue < season_floor:
                continue
            if last5 is not None and history.get("season_games", 0) >= 5 and last5 < 0.50:
                continue
            score = season
        current = best.get(family)
        if current is None or score > current[1]:
            best[family] = (label, score)
    if not best:
        return None
    goals = float(sim.get("goals") or 0)
    assists = float(sim.get("assists") or 0)
    if "assists" in best and assists >= goals:
        return best["assists"][0]
    if "goals" in best and goals > assists:
        return best["goals"][0]
    return max(best.values(), key=lambda item: item[1])[0]


def _pct(value: float | None) -> str | None:
    if value is None:
        return None
    return f"{value * 100:.1f}%"


def _note_facts(player: dict, prop: str | None) -> dict:
    history = player.get("history") or {}
    allowed = player.get("opponent_allowed") or {}
    hand = player.get("shoots")
    split = None
    if hand == "L":
        split = allowed.get("left")
    elif hand == "R":
        split = allowed.get("right")
    rate_key = next((rate for label, rate, *_rest in CANDIDATES if label == prop), None)
    recent = (history.get("last5") or [None])[0]
    return {
        "person_id": player.get("person_id"),
        "name": player.get("name"),
        "team": player.get("team"),
        "opponent": player.get("opponent"),
        "home": player.get("home"),
        "position": player.get("position"),
        "shoots": hand,
        "selected_prop": prop,
        "tonight_split": "home" if player.get("home") else "away",
        "home_averages": history.get("home"),
        "away_averages": history.get("away"),
        "home_games": history.get("home_games"),
        "away_games": history.get("away_games"),
        "tonight_rate_for_selected_prop": _pct(
            ((history.get("home_rates") if player.get("home") else history.get("away_rates")) or {}).get(prop) if prop else None
        ),
        "simulation_averages": player.get("sim"),
        "simulation_rate_for_selected_prop": _pct((player.get("sim_rates") or {}).get(rate_key) if rate_key else None),
        "season_averages": history.get("season"),
        "season_games": history.get("season_games"),
        "season_rate_for_selected_prop": _pct((history.get("season_rates") or {}).get(prop) if prop else None),
        "last5_rate_for_selected_prop": _pct((history.get("last5_rates") or {}).get(prop) if prop else None),
        "most_recent_game": recent,
        "opponent_allowed_per_game": allowed.get("all"),
        "opponent_allowed_to_this_shot": split,
        "injury": player.get("injury"),
        "closest_season_rates": history.get("season_rates") if not prop else None,
        "closest_simulation_rates": player.get("sim_rates") if not prop else None,
    }


def _fallback(player: dict) -> dict:
    prop = choose_prop(player)
    history = player.get("history") or {}
    sim = player.get("sim") or {}
    if prop:
        stat = next((item[2] for item in CANDIDATES if item[0] == prop), "points")
        label = {"sog": "shots", "blocks": "blocks", "hits": "hits", "goals": "goals", "assists": "assists", "points": "points", "saves": "saves"}.get(stat, stat)
        rate = (history.get("season_rates") or {}).get(prop)
        last5 = (history.get("last5_rates") or {}).get(prop)
        text = (
            f"{player.get('name')} is the clearest prop at {prop}. "
            f"The simulations average {sim.get(stat)} {label}. "
            f"The season rate for that prop is {rate}, and the last-five rate is {last5}."
        )
    else:
        text = (
            f"No prop is clear for {player.get('name')}. "
            f"The simulations average {sim.get('points', sim.get('saves'))} "
            f"{'points' if player.get('position') != 'G' else 'saves'}, "
            "and the season and last-five rates do not support a single prop."
        )
    return {"prop": prop, "synopsis": text}


def _ask(model: str, player: dict) -> dict | None:
    prop = choose_prop(player)
    facts = _note_facts(player, prop)
    prompt = (
        "Write a two to four sentence NHL prop note for this one player. "
        f"The selected prop is {prop or 'none'}. "
        "The only props are goals, assists, points, shots, and saves. "
        "tonight_split is whether this player is home or away. "
        "home_averages and away_averages are per-game averages. "
        "tonight_rate_for_selected_prop is the home or away rate for tonight's split. "
        "If the selected prop is none, say that no prop is clear and cite the closest rates. "
        "Use only the numbers below. Do not invent a stat, a game, or a player status. "
        "Copy the supplied numbers exactly. A rate already includes a percent sign. An average is a per-game number. "
        "Do not turn 0.94 into 94, and do not call a rate an average. "
        "season_rate_for_selected_prop is the season rate. "
        "last5_rate_for_selected_prop is the share of the last five games that hit the prop. "
        "most_recent_game is the latest game. Describe that game only if you mention a recent game. "
        "opponent_allowed_per_game is the opponent's average allowed line against every shooter. "
        "opponent_allowed_to_this_shot is the split for this player's shot. "
        "Mention an injury only when injury is filled. "
        "Cite the matching simulation average, the selected prop rate, and the most recent game.\n\n"
        + json.dumps(facts, separators=(",", ":"))
    )
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": SCHEMA,
            "options": {"temperature": 0.1, "num_predict": 220},
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{OLLAMA}/api/generate",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            raw = json.loads(response.read().decode("utf-8")).get("response") or ""
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"  synopsis request failed: {exc}", flush=True)
        return None
    parsed = _parse_json(raw)
    synopsis = str(parsed.get("synopsis") or "").strip() if isinstance(parsed, dict) else ""
    try:
        person_id = int(parsed.get("person_id"))
    except (TypeError, ValueError):
        person_id = None
    if synopsis and person_id in (None, player.get("person_id")):
        return {"prop": prop, "synopsis": synopsis}
    print(f"  synopsis missing for {player.get('name')}.", flush=True)
    return None


def _parse_json(text: str) -> dict:
    text = text.strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return {}
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}


def _game_dossier(game: dict, counts: dict, board: dict, history: "_History", day: str) -> dict:
    by_id = {row.get("person_id"): row for row in counts.get("players") or []}
    injuries = [
        {
            "name": row.get("name"),
            "team": row.get("teamAbbr"),
            "status": row.get("status"),
            "injury": row.get("injury"),
        }
        for row in board.get("injuries") or []
        if row.get("slug") == game.get("slug")
    ]
    players = []
    for player in game.get("players") or []:
        person_id = player.get("person_id")
        if not person_id:
            continue
        opponent = game["home"]["abbrev"] if player.get("team") == game["away"]["abbrev"] else game["away"]["abbrev"]
        count = by_id.get(person_id) or {}
        players.append(
            {
                "person_id": person_id,
                "name": player.get("name"),
                "team": player.get("team"),
                "opponent": opponent,
                "home": player.get("team") == game["home"]["abbrev"],
                "position": player.get("position"),
                "line": player.get("line"),
                "minutes": player.get("minutes"),
                "shoots": history.hand(person_id),
                "sim": {
                    key: player.get(key)
                    for key in (
                        ("minutes", "saves", "shots_against", "goals_against")
                        if player.get("position") == "G"
                        else ("minutes", "goals", "assists", "points", "sog", "hits", "blocks")
                    )
                    if player.get(key) is not None
                },
                "sim_rates": _rates(count, int(counts.get("sims") or game.get("sims") or 0)),
                "history": history.player(person_id, player.get("team"), opponent, player.get("position") == "G"),
                "injury": next(
                    (
                        {"status": row.get("status"), "injury": row.get("injury")}
                        for row in board.get("injuries") or []
                        if row.get("player_id") == person_id
                    ),
                    None,
                ),
                "opponent_allowed": None if player.get("position") == "G" else history.allowed(opponent),
            }
        )
    return {
        "date": day,
        "sims": game.get("sims"),
        "away": game["away"]["abbrev"],
        "home": game["home"]["abbrev"],
        "mean_score": game.get("mean_score"),
        "home_win_prob": game.get("home_win_prob"),
        "injuries": injuries,
        "players": players,
    }


def _rates(count: dict, sims: int) -> dict:
    if not count or sims <= 0:
        return {}
    rates = {}
    for key, marks in (
        ("goals", (1, 2)),
        ("assists", (1, 2)),
        ("points", (1, 2, 3)),
        ("sog", (2, 3, 4)),
        ("saves", (20, 25, 30)),
    ):
        row = count.get(key)
        if not isinstance(row, list):
            continue
        for mark in marks:
            hit = sum(row[mark:]) if mark < len(row) else 0
            rates[f"{mark}+ {key}"] = round(hit / sims, 3)
    return rates


class _History:
    def __init__(self, raw: Path, day: str):
        self.raw = raw
        self.day = day
        self.games = self._load_games()
        self.hands = self._load_hands()

    def hand(self, person_id: int) -> str | None:
        return self.hands.get(person_id)

    def player(self, person_id: int, team: str | None, opponent: str, goalie: bool) -> dict:
        logs = []
        for game in self.games:
            row = game["players"].get(person_id)
            if not row or row["minutes"] <= 0:
                continue
            logs.append(row)
        logs.sort(key=lambda row: row["date"], reverse=True)
        season = _average(logs, goalie)
        last5 = [_log_line(row, goalie) for row in logs[:5]]
        versus = [row for row in logs if row["opponent"] == opponent]
        home = [row for row in logs if row["home"]]
        away = [row for row in logs if not row["home"]]
        return {
            "season_games": len(logs),
            "season": season,
            "season_rates": _hist_rates(logs, goalie),
            "last5": last5,
            "last5_rates": _hist_rates(logs[:5], goalie),
            "versus_games": len(versus),
            "versus": _average(versus, goalie),
            "home": _average(home, goalie),
            "home_games": len(home),
            "home_rates": _hist_rates(home, goalie),
            "away": _average(away, goalie),
            "away_games": len(away),
            "away_rates": _hist_rates(away, goalie),
            "team": team,
        }

    def allowed(self, opponent: str) -> dict | None:
        games = [game for game in self.games if opponent in (game["home"], game["away"])]
        if not games:
            return None
        all_rows = []
        left_rows = []
        right_rows = []
        for game in games:
            other = game["away"] if game["home"] == opponent else game["home"]
            totals = {"all": _blank(), "L": _blank(), "R": _blank()}
            for person_id, row in game["players"].items():
                if row["team"] != other or row["goalie"]:
                    continue
                _add(totals["all"], row)
                hand = self.hands.get(person_id)
                if hand in ("L", "R"):
                    _add(totals[hand], row)
            all_rows.append(totals["all"])
            left_rows.append(totals["L"])
            right_rows.append(totals["R"])
        return {
            "games": len(games),
            "all": _mean_allowed(all_rows),
            "left": _mean_allowed(left_rows),
            "right": _mean_allowed(right_rows),
        }

    def _load_games(self) -> list[dict]:
        folder = self.raw / "boxscore" / SEASON
        games = []
        if not folder.exists():
            return games
        for path in folder.glob("*.json"):
            body = _read_json(path)
            if not body or body.get("gameType") != 2:
                continue
            if (body.get("gameDate") or "") >= self.day:
                continue
            if body.get("gameState") not in ("OFF", "FINAL"):
                continue
            home = (body.get("homeTeam") or {}).get("abbrev")
            away = (body.get("awayTeam") or {}).get("abbrev")
            players = {}
            for side, team, opp, is_home in (
                ("awayTeam", away, home, False),
                ("homeTeam", home, away, True),
            ):
                block = (body.get("playerByGameStats") or {}).get(side) or {}
                for group, goalie in (("forwards", False), ("defense", False), ("goalies", True)):
                    for row in block.get(group) or []:
                        person_id = row.get("playerId")
                        if not person_id:
                            continue
                        minutes = _minutes(row.get("toi"))
                        players[person_id] = {
                            "date": body.get("gameDate"),
                            "team": team,
                            "opponent": opp,
                            "home": is_home,
                            "goalie": goalie,
                            "minutes": minutes,
                            "goals": int(row.get("goals") or 0),
                            "assists": int(row.get("assists") or 0),
                            "points": int(row.get("points") or 0),
                            "sog": int(row.get("sog") or 0),
                            "hits": int(row.get("hits") or 0),
                            "blocks": int(row.get("blockedShots") or 0),
                            "saves": int(row.get("saves") or 0),
                            "shots_against": int(row.get("shotsAgainst") or 0),
                            "goals_against": int(row.get("goalsAgainst") or 0),
                        }
            games.append({"home": home, "away": away, "players": players})
        return games

    def _load_hands(self) -> dict[int, str]:
        hands: dict[int, str] = {}
        roster_dir = self.raw / "rosters" / SEASON
        if roster_dir.exists():
            for path in roster_dir.glob("*.json"):
                body = _read_json(path) or {}
                for group in ("forwards", "defensemen", "goalies"):
                    for row in body.get(group) or []:
                        if row.get("id") and row.get("shootsCatches") in ("L", "R"):
                            hands[int(row["id"])] = row["shootsCatches"]
        player_dir = self.raw / "players"
        if player_dir.exists():
            for path in player_dir.glob("*.json"):
                body = _read_json(path) or {}
                person_id = body.get("playerId")
                if person_id and body.get("shootsCatches") in ("L", "R"):
                    hands[int(person_id)] = body["shootsCatches"]
        return hands


def _blank() -> dict:
    return {"goals": 0, "assists": 0, "points": 0, "sog": 0, "hits": 0, "blocks": 0}


def _add(total: dict, row: dict) -> None:
    for key in total:
        total[key] += row[key]


def _mean_allowed(rows: list[dict]) -> dict | None:
    if not rows:
        return None
    return {key: round(sum(row[key] for row in rows) / len(rows), 2) for key in rows[0]}


def _log_line(row: dict, goalie: bool) -> dict:
    keys = ("minutes", "saves", "shots_against", "goals_against") if goalie else ("minutes", "goals", "assists", "points", "sog", "hits", "blocks")
    line = {"date": row["date"], "opponent": row["opponent"], "home": row["home"]}
    for key in keys:
        value = row[key]
        line[key] = round(value, 1) if key == "minutes" else value
    return line


def _hist_rates(rows: list[dict], goalie: bool) -> dict:
    if not rows:
        return {}
    checks = (
        (("20+ saves", "saves", 20), ("25+ saves", "saves", 25), ("30+ saves", "saves", 30))
        if goalie
        else (
            ("1+ goal", "goals", 1),
            ("2+ goals", "goals", 2),
            ("1+ assist", "assists", 1),
            ("2+ assists", "assists", 2),
            ("1+ point", "points", 1),
            ("2+ points", "points", 2),
            ("3+ points", "points", 3),
            ("2+ shots", "sog", 2),
            ("3+ shots", "sog", 3),
            ("4+ shots", "sog", 4),
        )
    )
    return {label: round(sum(1 for row in rows if row[key] >= mark) / len(rows), 3) for label, key, mark in checks}


def _average(rows: list[dict], goalie: bool) -> dict | None:
    if not rows:
        return None
    keys = ("minutes", "saves", "shots_against", "goals_against") if goalie else ("minutes", "goals", "assists", "points", "sog", "hits", "blocks")
    return {key: round(sum(row[key] for row in rows) / len(rows), 2) for key in keys}


def _minutes(value: object) -> float:
    text = str(value or "")
    if ":" not in text:
        return float(value or 0)
    minutes, seconds = text.split(":", 1)
    return int(minutes) + int(seconds) / 60


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
