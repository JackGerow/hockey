"""Team ratings and even-strength groups from the raw NHL dump.

Ice time for the projection is each skater's own recent games. Linemates
still come from shift charts or the published lineup. Shooting, assists, hits,
and goalie saves come from the box scores of those recent games. A player new
to the team keeps the rates from the games he already played. Injured reserve
and out players are removed before a group is used.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

EASTERN = timezone(timedelta(hours=-5))
LEAGUE_SH = 0.103
LEAGUE_SV = 0.901
LEAGUE_GF = 3.05
PP_SH = 0.155
RECENT_GAMES = 12
DECAY = 0.88
# Newer games count more. 0.80 had the lowest error of the decays tested on
# every finished skater game this season: about 1.8 minutes, and no pregame
# feature got that under a minute.
TOI_DECAY = 0.80
STARTER_MINUTES = 60.0


@dataclass
class Skater:
    player_id: int
    name: str
    jersey: str
    position: str
    headshot: str
    shots_per_sec: float
    shoot_pct: float
    assists_per_60: float
    hits_per_60: float
    blocks_per_60: float
    es_seconds: float
    pp_seconds: float
    sh_seconds: float
    minutes: float = 0.0


@dataclass
class Goalie:
    player_id: int
    name: str
    jersey: str
    headshot: str
    save_pct: float
    minutes: float
    starter: bool


@dataclass
class Group:
    players: tuple[int, ...]
    seconds: float
    mean_shift: float


@dataclass
class TeamModel:
    abbrev: str
    city: str
    name: str
    skaters: list[Skater]
    goalie: Goalie
    groups: list[Group]
    pp_ids: tuple[int, ...]
    es_budget: float
    es_gf: float
    es_ga: float
    pp_for: float
    pp_against: float
    script: list[tuple[float, tuple[int, ...]]] = field(default_factory=list)
    pool: list[Skater] = field(default_factory=list)
    goalies: list[Goalie] = field(default_factory=list)
    units: list[tuple[str, tuple[int, ...]]] = field(default_factory=list)


@dataclass
class SlateGame:
    game_id: str
    tip_est: str
    arena: str
    home: str
    away: str
    city: dict[str, str]
    nickname: dict[str, str]


def text(value: object) -> str:
    if isinstance(value, dict):
        return str(value.get("default") or "")
    return str(value or "")


def norm(value: str) -> str:
    folded = unicodedata.normalize("NFKD", value)
    return "".join(ch for ch in folded.lower() if ch.isalnum())


def clock(value: object) -> int:
    if value is None:
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    parts = str(value).split(":")
    if len(parts) != 2:
        return 0
    try:
        return int(parts[0]) * 60 + int(parts[1])
    except ValueError:
        return 0


def load_json(path: Path) -> dict | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def season_of(game_id: str) -> str:
    year = int(game_id[:4])
    return f"{year}{year + 1}"


class Store:
    def __init__(self, raw: Path) -> None:
        self.raw = raw
        self._cache: dict[str, dict | None] = {}

    def read(self, *parts: str) -> dict | None:
        key = "/".join(parts)
        if key not in self._cache:
            self._cache[key] = load_json(self.raw.joinpath(*parts))
        return self._cache[key]


def schedule_games(store: Store) -> list[dict]:
    folder = store.raw / "schedule" / "20262027"
    found: dict[str, dict] = {}
    if not folder.exists():
        return []
    for path in folder.glob("????-??-??.json"):
        payload = load_json(path)
        if not payload:
            continue
        for day in payload.get("gameWeek") or []:
            date = str(day.get("date") or "")
            for game in day.get("games") or []:
                game_id = str(game.get("id") or "")
                if len(game_id) < 6 or game_id[4:6] != "02" or game_id in found:
                    continue
                home = game.get("homeTeam") or {}
                away = game.get("awayTeam") or {}
                found[game_id] = {
                    "id": game_id,
                    "date": date,
                    "state": game.get("gameState") or "",
                    "arena": text(game.get("venue")),
                    "start": game.get("startTimeUTC") or "",
                    "home": text(home.get("abbrev")),
                    "away": text(away.get("abbrev")),
                    "home_city": text(home.get("placeName")),
                    "away_city": text(away.get("placeName")),
                    "home_name": text(home.get("commonName")),
                    "away_name": text(away.get("commonName")),
                    "home_score": home.get("score"),
                    "away_score": away.get("score"),
                }
    return list(found.values())


def tip_est(start: str) -> str:
    if not start:
        return ""
    stamp = datetime.fromisoformat(start.replace("Z", "+00:00")).astimezone(EASTERN)
    return stamp.strftime("%Y-%m-%d %H:%M:%S")


def slate_on(games: list[dict], day: str) -> list[SlateGame]:
    rows = []
    for game in games:
        if game["date"] != day or game["state"] not in {"FUT", "PRE", "LIVE"}:
            continue
        rows.append(
            SlateGame(
                game_id=game["id"],
                tip_est=tip_est(game["start"]),
                arena=game["arena"],
                home=game["home"],
                away=game["away"],
                city={game["home"]: game["home_city"], game["away"]: game["away_city"]},
                nickname={game["home"]: game["home_name"], game["away"]: game["away_name"]},
            )
        )
    rows.sort(key=lambda game: game.tip_est)
    return rows


def recent_games(games: list[dict], abbrev: str) -> list[dict]:
    played = [
        game
        for game in games
        if game["state"] in {"OFF", "FINAL"} and abbrev in {game["home"], game["away"]}
    ]
    played.sort(key=lambda game: game["date"], reverse=True)
    return played[:RECENT_GAMES]


def roster_players(store: Store) -> dict[str, list[dict]]:
    folder = store.raw / "rosters" / "current"
    teams: dict[str, list[dict]] = {}
    if not folder.exists():
        return teams
    for path in folder.glob("*.json"):
        payload = load_json(path)
        if not payload:
            continue
        people = []
        for group in ("forwards", "defensemen", "goalies"):
            for player in payload.get(group) or []:
                player_id = player.get("id")
                if not player_id:
                    continue
                people.append(
                    {
                        "id": int(player_id),
                        "name": f"{text(player.get('firstName'))} {text(player.get('lastName'))}".strip(),
                        "jersey": str(player.get("sweaterNumber") or ""),
                        "position": text(player.get("positionCode")) or "C",
                        "headshot": player.get("headshot")
                        or f"https://assets.nhle.com/mugs/nhl/20262027/{path.stem}/{player_id}.png",
                    }
                )
        teams[path.stem] = people
    return teams


def special_teams_time(store: Store) -> dict[int, tuple[float, float]]:
    payload = store.read("stats", "skater", "timeonice", "20262027-2.json")
    found: dict[int, tuple[float, float]] = {}
    for row in (payload or {}).get("data") or []:
        player_id = row.get("playerId")
        if player_id:
            found[int(player_id)] = (float(row.get("ppTimeOnIcePerGame") or 0), float(row.get("shTimeOnIcePerGame") or 0))
    return found


def box_side(box: dict, side: str) -> list[dict]:
    stats = (box.get("playerByGameStats") or {}).get(side) or {}
    rows = []
    for group in ("forwards", "defense", "goalies"):
        rows.extend(stats.get(group) or [])
    return rows


def even_strength_stints(shifts: dict, abbrev: str, positions: dict[int, str]) -> list[tuple[int, int, int, frozenset[int]]]:
    """5-on-5 stints for one team. Times are seconds elapsed in the period."""
    events: list[tuple[int, int, int, str, int]] = []
    seen: set[tuple[str, int, int, int, int]] = set()
    for row in shifts.get("data") or []:
        if row.get("typeCode") != 517:
            continue
        start = clock(row.get("startTime"))
        end = clock(row.get("endTime"))
        period = int(row.get("period") or 0)
        player_id = int(row.get("playerId") or 0)
        team = str(row.get("teamAbbrev") or "")
        key = (team, player_id, period, start, end)
        if period < 1 or period > 3 or end <= start or not player_id or not team or key in seen:
            continue
        seen.add(key)
        events.append((period, start, 1, team, player_id))
        events.append((period, end, 0, team, player_id))
    events.sort()
    active: dict[str, dict[int, str]] = {}
    stints = []
    cursor = (0, 0)

    def skater_set(team: str) -> tuple[frozenset[int], bool]:
        players = active.get(team) or {}
        skaters = frozenset(pid for pid, pos in players.items() if pos != "G")
        return skaters, any(pos == "G" for pos in players.values())

    for period, moment, turn_on, team, player_id in events:
        if (period, moment) != cursor:
            end = moment if period == cursor[0] else 1200
            if cursor[0] and end > cursor[1]:
                ours, our_goalie = skater_set(abbrev)
                theirs = [skater_set(other) for other in active if other != abbrev]
                if len(ours) == 5 and our_goalie and any(len(skaters) == 5 and goalie for skaters, goalie in theirs):
                    stints.append((cursor[0], cursor[1], end, ours))
            if period != cursor[0]:
                active = {}
            cursor = (period, moment)
        side = active.setdefault(team, {})
        if turn_on:
            side[player_id] = positions.get(player_id, "C")
        else:
            side.pop(player_id, None)
    return stints


def attribute_shots(
    pbp: dict | None,
    home: str,
    away: str,
    stints: dict[str, list[tuple[int, int, int, frozenset[int]]]],
) -> dict[str, dict[int, list[int]]]:
    """Even-strength shots and goals credited to the shooter, keyed by team."""
    credited = {home: {}, away: {}}
    if not pbp:
        return credited
    home_id = (pbp.get("homeTeam") or {}).get("id")
    away_id = (pbp.get("awayTeam") or {}).get("id")
    owners = {}
    if home_id is not None:
        owners[int(home_id)] = home
    if away_id is not None:
        owners[int(away_id)] = away
    indexed: dict[str, dict[int, list[tuple[int, int, frozenset[int]]]]] = {}
    for abbrev, rows in stints.items():
        by_period: dict[int, list[tuple[int, int, frozenset[int]]]] = {}
        for period, start, end, skaters in rows:
            by_period.setdefault(period, []).append((start, end, skaters))
        indexed[abbrev] = by_period
    for play in pbp.get("plays") or []:
        kind = play.get("typeDescKey")
        if kind not in {"shot-on-goal", "goal"} or str(play.get("situationCode")) != "1551":
            continue
        period = int((play.get("periodDescriptor") or {}).get("number") or 0)
        if period < 1 or period > 3:
            continue
        details = play.get("details") or {}
        abbrev = owners.get(int(details.get("eventOwnerTeamId") or 0))
        if not abbrev:
            continue
        moment = clock(play.get("timeInPeriod"))
        group = None
        for start, end, skaters in indexed.get(abbrev, {}).get(period, []):
            if start <= moment < end:
                group = skaters
                break
        if not group:
            continue
        shooter = details.get("scoringPlayerId") if kind == "goal" else details.get("shootingPlayerId")
        if not shooter:
            continue
        bucket = credited[abbrev].setdefault(int(shooter), [0, 0])
        bucket[0] += 1
        if kind == "goal":
            bucket[1] += 1
    return credited


def _player_game_index(store: Store) -> dict[int, list[dict]]:
    """Games each player dressed for this season, from every team's box scores."""
    cached = getattr(store, "_player_games", None)
    if cached is not None:
        return cached
    found: dict[int, list[dict]] = {}
    folder = store.raw / "boxscore" / "20262027"
    if not folder.exists():
        store._player_games = found
        return found
    for path in folder.glob("*.json"):
        game_id = path.stem
        if len(game_id) < 6 or game_id[4:6] != "02":
            continue
        box = load_json(path)
        if not box or box.get("gameState") not in {"OFF", "FINAL"}:
            continue
        home = box.get("homeTeam") or {}
        away = box.get("awayTeam") or {}
        game = {
            "id": str(box.get("id") or game_id),
            "date": str(box.get("gameDate") or ""),
            "home": text(home.get("abbrev")),
            "away": text(away.get("abbrev")),
            "home_score": home.get("score"),
            "away_score": away.get("score"),
        }
        for side, team in (("homeTeam", game["home"]), ("awayTeam", game["away"])):
            for player in box_side(box, side):
                player_id = int(player.get("playerId") or 0)
                if not player_id or clock(player.get("toi")) <= 0:
                    continue
                row = dict(game)
                row["team"] = team
                row["toi"] = clock(player.get("toi")) / 60.0
                row["position"] = text(player.get("position")) or "C"
                found.setdefault(player_id, []).append(row)
    store._player_games = found
    return found


def skater_minutes(history: list[float], decay: float = TOI_DECAY) -> float | None:
    """Decay-weighted average of a skater's own time on ice, newest last."""
    if not history:
        return None
    weight = 0.0
    total = 0.0
    for age, value in enumerate(reversed(history)):
        w = decay**age
        weight += w
        total += w * value
    return total / weight if weight else None


def projected_skater_minutes(store: Store, player_id: int, through: str) -> float | None:
    """Minutes from games strictly before the slate, on any team."""
    played = [
        game
        for game in _player_game_index(store).get(player_id, [])
        if game["date"] < through and game.get("position") != "G" and float(game.get("toi") or 0) > 0
    ]
    played.sort(key=lambda game: (game["date"], game["id"]))
    return skater_minutes([float(game["toi"]) for game in played])


def assign_projected_minutes(model: TeamModel, store: Store, through: str) -> None:
    """Use each dressed skater's own recent minutes. A starting goalie is 60."""
    for skater in model.skaters:
        projected = projected_skater_minutes(store, skater.player_id, through)
        if projected:
            skater.minutes = projected
    model.goalie.minutes = STARTER_MINUTES


def recent_player_games(store: Store, player_id: int, through: str) -> list[dict]:
    """The player's own last games, including the team he just left."""
    picked = []
    seen: set[str] = set()
    games = [game for game in _player_game_index(store).get(player_id, []) if game["date"] <= through]
    games.sort(key=lambda game: (game["date"], game["id"]), reverse=True)
    for game in games:
        if game["id"] in seen:
            continue
        seen.add(game["id"])
        picked.append(game)
        if len(picked) >= RECENT_GAMES:
            break
    return picked


def _positions_from_box(box: dict) -> dict[int, str]:
    found = {}
    for side in ("homeTeam", "awayTeam"):
        for player in box_side(box, side):
            player_id = int(player.get("playerId") or 0)
            if player_id:
                found[player_id] = text(player.get("position")) or "C"
    return found


def borrow_skater(store: Store, player: dict, through: str) -> Skater | None:
    """Rates for a roster player who has not played for his current team."""
    games = recent_player_games(store, player["id"], through)
    if not games:
        return None
    es_sog = es_goals = es_seconds = 0.0
    assists = hits = blocks = 0.0
    stint_weight = 0.0
    for index, game in enumerate(games):
        weight = DECAY**index
        season = season_of(game["id"])
        box = store.read("boxscore", season, f"{game['id']}.json")
        if not box:
            continue
        shifts = store.read("shifts", season, f"{game['id']}.json")
        pbp = store.read("play-by-play", season, f"{game['id']}.json")
        team = game["team"]
        positions = _positions_from_box(box)
        stints = even_strength_stints(shifts, team, positions) if shifts and int(shifts.get("total") or 0) else []
        credited = attribute_shots(pbp, game["home"], game["away"], {team: stints}).get(team, {}) if stints and pbp else {}
        player_seconds = 0.0
        if stints:
            for period, start, end, skaters in stints:
                if player["id"] in skaters:
                    player_seconds += float(end - start)
        side = "homeTeam" if game["home"] == team else "awayTeam"
        for row in box_side(box, side):
            if int(row.get("playerId") or 0) != player["id"] or text(row.get("position")) == "G":
                continue
            assists += float(row.get("assists") or 0) * weight
            hits += float(row.get("hits") or 0) * weight
            blocks += float(row.get("blockedShots") or 0) * weight
            if not stints:
                pp_goals = float(row.get("powerPlayGoals") or 0)
                es_sog += max(0.0, float(row.get("sog") or 0) - pp_goals / PP_SH) * weight
                es_goals += max(0.0, float(row.get("goals") or 0) - pp_goals) * weight
                player_seconds = float(clock(row.get("toi"))) * 0.8
        if player_seconds <= 0:
            continue
        if stints:
            shot_n, goal_n = credited.get(player["id"], [0, 0])
            es_sog += shot_n * weight
            es_goals += goal_n * weight
        es_seconds += player_seconds * weight
        stint_weight += weight
    if stint_weight <= 0 or es_seconds < 60:
        return None
    per_sec, shoot = _finish_rates(es_sog, es_goals, es_seconds)
    per_60 = 3600 / es_seconds
    pp_sec, sh_sec = special_teams_time(store).get(player["id"], (0.0, 0.0))
    teams = []
    for game in games:
        if game["team"] not in teams:
            teams.append(game["team"])
    print(f"  {player['name']} rated from {len(games)} games with {', '.join(teams)}", flush=True)
    return Skater(
        player_id=player["id"],
        name=player["name"],
        jersey=player["jersey"],
        position=player["position"],
        headshot=player["headshot"],
        shots_per_sec=per_sec,
        shoot_pct=shoot,
        assists_per_60=assists * per_60,
        hits_per_60=hits * per_60,
        blocks_per_60=blocks * per_60,
        es_seconds=es_seconds / stint_weight,
        pp_seconds=pp_sec,
        sh_seconds=sh_sec,
    )


def borrow_goalie(store: Store, player: dict, through: str) -> Goalie | None:
    """Save percentage for a goalie who has not played for his current team."""
    games = recent_player_games(store, player["id"], through)
    if not games:
        return None
    saves = shots = start_toi = start_weight = 0.0
    for index, game in enumerate(games):
        weight = DECAY**index
        box = store.read("boxscore", season_of(game["id"]), f"{game['id']}.json")
        if not box:
            continue
        side = "homeTeam" if game["home"] == game["team"] else "awayTeam"
        for row in box_side(box, side):
            if int(row.get("playerId") or 0) != player["id"] or text(row.get("position")) != "G":
                continue
            toi = float(clock(row.get("toi")))
            saves += float(row.get("saves") or 0) * weight
            shots += float(row.get("shotsAgainst") or 0) * weight
            if toi >= 20 * 60:
                start_toi += toi * weight
                start_weight += weight
    if shots <= 0:
        return None
    teams = []
    for game in games:
        if game["team"] not in teams:
            teams.append(game["team"])
    print(f"  {player['name']} rated from {len(games)} games with {', '.join(teams)}", flush=True)
    save_pct = (saves + 250 * LEAGUE_SV) / (shots + 250)
    return Goalie(
        player_id=player["id"],
        name=player["name"],
        jersey=player["jersey"],
        headshot=player["headshot"],
        save_pct=min(0.945, max(0.860, save_pct)),
        minutes=(start_toi / 60 / start_weight) if start_weight else 0.0,
        starter=False,
    )


def _finish_rates(total_sog: float, total_goals: float, total_seconds: float) -> tuple[float, float]:
    shoot = (total_goals + 25 * LEAGUE_SH) / (total_sog + 25) if total_sog + 25 else LEAGUE_SH
    per_sec = total_sog / total_seconds if total_seconds > 30 else 7.0 / 3600
    return per_sec, min(0.28, max(0.03, shoot))


def build_team(
    abbrev: str,
    games: list[dict],
    store: Store,
    roster: list[dict],
    positions: dict[int, str],
    specials: dict[int, tuple[float, float]],
    sitting: set[int],
) -> TeamModel:
    roster_by_id = {player["id"]: player for player in roster}
    weight_sum = 0.0
    stint_weight = 0.0
    es_sog: dict[int, float] = {}
    es_goals: dict[int, float] = {}
    es_seconds: dict[int, float] = {}
    fallback_sog: dict[int, float] = {}
    fallback_goals: dict[int, float] = {}
    fallback_seconds: dict[int, float] = {}
    assists: dict[int, float] = {}
    hits: dict[int, float] = {}
    blocks: dict[int, float] = {}
    group_seconds: dict[frozenset[int], float] = {}
    group_lengths: dict[frozenset[int], list[float]] = {}
    es_gf = es_ga = pp_for = pp_against = 0.0
    es_budget = 0.0
    goalie_saves: dict[int, float] = {}
    goalie_shots: dict[int, float] = {}
    goalie_toi: dict[int, float] = {}
    goalie_start_toi: dict[int, float] = {}
    goalie_start_weight: dict[int, float] = {}
    last_start: dict[int, int] = {}

    for index, game in enumerate(games):
        weight = DECAY**index
        season = season_of(game["id"])
        box = store.read("boxscore", season, f"{game['id']}.json")
        if not box:
            continue
        side = "homeTeam" if game["home"] == abbrev else "awayTeam"
        other = "awayTeam" if side == "homeTeam" else "homeTeam"
        own_pp = 0.0
        opp_pp = 0.0
        for player in box_side(box, side):
            if text(player.get("position")) == "G":
                continue
            own_pp += float(player.get("powerPlayGoals") or 0)
        for player in box_side(box, other):
            if text(player.get("position")) == "G":
                continue
            opp_pp += float(player.get("powerPlayGoals") or 0)
        score_for = game["home_score"] if side == "homeTeam" else game["away_score"]
        score_against = game["away_score"] if side == "homeTeam" else game["home_score"]
        score_for = float(score_for or 0)
        score_against = float(score_against or 0)
        weight_sum += weight
        es_gf += max(0.0, score_for - own_pp) * weight
        es_ga += max(0.0, score_against - opp_pp) * weight
        pp_for += own_pp * weight
        pp_against += opp_pp * weight

        shifts = store.read("shifts", season, f"{game['id']}.json")
        pbp = store.read("play-by-play", season, f"{game['id']}.json")
        stints = even_strength_stints(shifts, abbrev, positions) if shifts and int(shifts.get("total") or 0) else []
        credited = attribute_shots(pbp, game["home"], game["away"], {abbrev: stints}).get(abbrev, {}) if stints and pbp else {}
        game_es = 0.0
        for period, start, end, skaters in stints:
            duration = float(end - start)
            game_es += duration
            group_seconds[skaters] = group_seconds.get(skaters, 0.0) + duration * weight
            group_lengths.setdefault(skaters, []).append(duration)
            for player_id in skaters:
                es_seconds[player_id] = es_seconds.get(player_id, 0.0) + duration * weight
        if stints:
            stint_weight += weight
            es_budget += game_es * weight
        used_pbp = bool(stints and pbp)
        for player in box_side(box, side):
            player_id = int(player.get("playerId") or 0)
            if not player_id:
                continue
            position = text(player.get("position"))
            toi = float(clock(player.get("toi")))
            if position == "G":
                saves = float(player.get("saves") or 0)
                shots = float(player.get("shotsAgainst") or 0)
                goalie_saves[player_id] = goalie_saves.get(player_id, 0.0) + saves * weight
                goalie_shots[player_id] = goalie_shots.get(player_id, 0.0) + shots * weight
                goalie_toi[player_id] = goalie_toi.get(player_id, 0.0) + toi * weight
                if toi >= 20 * 60:
                    goalie_start_toi[player_id] = goalie_start_toi.get(player_id, 0.0) + toi * weight
                    goalie_start_weight[player_id] = goalie_start_weight.get(player_id, 0.0) + weight
                    if player_id not in last_start:
                        last_start[player_id] = index
                continue
            sog = float(player.get("sog") or 0)
            goals = float(player.get("goals") or 0)
            pp_goals = float(player.get("powerPlayGoals") or 0)
            if used_pbp:
                shot_n, goal_n = credited.get(player_id, [0, 0])
                es_sog[player_id] = es_sog.get(player_id, 0.0) + shot_n * weight
                es_goals[player_id] = es_goals.get(player_id, 0.0) + goal_n * weight
            else:
                fallback_sog[player_id] = fallback_sog.get(player_id, 0.0) + max(0.0, sog - pp_goals / PP_SH) * weight
                fallback_goals[player_id] = fallback_goals.get(player_id, 0.0) + max(0.0, goals - pp_goals) * weight
                fallback_seconds[player_id] = fallback_seconds.get(player_id, 0.0) + toi * 0.8 * weight
            assists[player_id] = assists.get(player_id, 0.0) + float(player.get("assists") or 0) * weight
            hits[player_id] = hits.get(player_id, 0.0) + float(player.get("hits") or 0) * weight
            blocks[player_id] = blocks.get(player_id, 0.0) + float(player.get("blockedShots") or 0) * weight

    if weight_sum <= 0:
        weight_sum = 1.0
    if stint_weight <= 0:
        es_sog, es_goals, es_seconds = fallback_sog, fallback_goals, fallback_seconds
        stint_weight = weight_sum
    es_budget = es_budget / stint_weight if es_budget else 46 * 60
    es_budget = min(54 * 60, max(36 * 60, es_budget))

    pool: list[Skater] = []
    for player_id, meta in roster_by_id.items():
        if meta["position"] == "G":
            continue
        seconds = es_seconds.get(player_id, 0.0)
        if seconds < 60 and player_id not in es_sog:
            continue
        per_sec, shoot = _finish_rates(es_sog.get(player_id, 0.0), es_goals.get(player_id, 0.0), max(seconds, 1.0))
        per_60 = 3600 / max(seconds, 1.0)
        pp_sec, sh_sec = specials.get(player_id, (0.0, 0.0))
        pool.append(
            Skater(
                player_id=player_id,
                name=meta["name"],
                jersey=meta["jersey"],
                position=meta["position"],
                headshot=meta["headshot"],
                shots_per_sec=per_sec,
                shoot_pct=shoot,
                assists_per_60=assists.get(player_id, 0.0) * per_60,
                hits_per_60=hits.get(player_id, 0.0) * per_60,
                blocks_per_60=blocks.get(player_id, 0.0) * per_60,
                es_seconds=seconds / stint_weight,
                pp_seconds=pp_sec,
                sh_seconds=sh_sec,
            )
        )
    pool.sort(key=lambda skater: skater.es_seconds, reverse=True)
    skaters = [skater for skater in pool if skater.player_id not in sitting]
    by_id = {skater.player_id: skater for skater in skaters}

    groups: list[Group] = []
    kept_seconds = 0.0
    observed = sum(group_seconds.values()) or 1.0
    extra: dict[int, float] = {}
    for skaters_on, seconds in sorted(group_seconds.items(), key=lambda item: item[1], reverse=True):
        if seconds < 20 or kept_seconds / observed >= 0.97:
            continue
        chosen: list[int] = []
        added: list[int] = []
        failed = False
        for player_id in skaters_on:
            if player_id in by_id and player_id not in sitting and player_id not in chosen:
                chosen.append(player_id)
                continue
            position = positions.get(player_id, "C")
            candidates = [
                skater
                for skater in skaters
                if skater.player_id not in chosen
                and skater.player_id not in sitting
                and (skater.position == "D") == (position == "D")
            ]
            if not candidates:
                failed = True
                break
            candidates.sort(key=lambda skater: (extra.get(skater.player_id, 0.0) / max(skater.es_seconds, 60.0), -skater.es_seconds))
            pick = candidates[0].player_id
            chosen.append(pick)
            added.append(pick)
        repaired = tuple(chosen)
        if failed or len(repaired) < 5:
            continue
        for pick in added:
            extra[pick] = extra.get(pick, 0.0) + seconds
        lengths = group_lengths.get(skaters_on) or [42]
        lengths.sort()
        groups.append(Group(repaired, seconds, min(70.0, max(24.0, lengths[len(lengths) // 2]))))
        kept_seconds += seconds
        if len(groups) >= 320:
            break
    if not groups and skaters:
        groups.append(Group(_repair(tuple(skater.player_id for skater in skaters[:5]), by_id, sitting, positions), 1.0, 42.0))

    goalies = []
    for player_id, meta in roster_by_id.items():
        if meta["position"] != "G":
            continue
        shots = goalie_shots.get(player_id, 0.0)
        save_pct = (goalie_saves.get(player_id, 0.0) + 250 * LEAGUE_SV) / (shots + 250)
        starts = goalie_start_weight.get(player_id) or (weight_sum if goalie_toi.get(player_id) else 0.0)
        goalies.append(
            (
                last_start.get(player_id, 99),
                Goalie(
                    player_id=player_id,
                    name=meta["name"],
                    jersey=meta["jersey"],
                    headshot=meta["headshot"],
                    save_pct=min(0.945, max(0.860, save_pct)),
                    minutes=((goalie_start_toi.get(player_id) or goalie_toi.get(player_id, 0.0)) / 60 / starts) if starts else 0.0,
                    starter=False,
                ),
            )
        )
    goalies = [goalie for _, goalie in sorted(goalies, key=lambda item: (item[0], -item[1].minutes))]
    available = [goalie for goalie in goalies if goalie.player_id not in sitting]
    if not available:
        available = goalies
    if not available:
        available = [Goalie(0, "Goalie", "", "", LEAGUE_SV, 60.0, True)]
        goalies = available
    for goalie in goalies:
        goalie.starter = False
    available[0].starter = True

    forwards = [skater.player_id for skater in skaters if skater.position != "D"]
    defense = [skater.player_id for skater in skaters if skater.position == "D"]
    by_pp = sorted(skaters, key=lambda skater: skater.pp_seconds, reverse=True)
    pp_ids = _unit(by_pp, forwards, defense, 3, 2) or tuple(skater.player_id for skater in by_pp[:5])
    script = _script(groups, {skater.player_id: skater.es_seconds for skater in skaters}, es_budget)
    return TeamModel(
        abbrev=abbrev,
        city="",
        name=abbrev,
        skaters=skaters,
        goalie=available[0],
        groups=groups,
        pp_ids=pp_ids,
        es_budget=es_budget,
        es_gf=es_gf / weight_sum,
        es_ga=es_ga / weight_sum,
        pp_for=pp_for / weight_sum,
        pp_against=pp_against / weight_sum,
        script=script,
        pool=pool,
        goalies=goalies,
    )


def _repair(players: tuple[int, ...], by_id: dict[int, Skater], sitting: set[int], positions: dict[int, str]) -> tuple[int, ...]:
    chosen: list[int] = []
    for player_id in players:
        if player_id in by_id and player_id not in sitting and player_id not in chosen:
            chosen.append(player_id)
            continue
        position = positions.get(player_id, "C")
        pool = [
            skater
            for skater in by_id.values()
            if skater.player_id not in sitting
            and skater.player_id not in chosen
            and (skater.position == "D") == (position == "D")
        ]
        pool.sort(key=lambda skater: skater.es_seconds, reverse=True)
        if not pool:
            return tuple()
        chosen.append(pool[0].player_id)
    return tuple(chosen) if len(chosen) == 5 else tuple()


def _unit(ordered: list[Skater], forwards: list[int], defense: list[int], forward_n: int, defense_n: int) -> tuple[int, ...]:
    picked_f = [skater.player_id for skater in ordered if skater.position != "D"][:forward_n]
    picked_d = [skater.player_id for skater in ordered if skater.position == "D"][:defense_n]
    if len(picked_f) < forward_n:
        picked_f.extend(player_id for player_id in forwards if player_id not in picked_f)
    if len(picked_d) < defense_n:
        picked_d.extend(player_id for player_id in defense if player_id not in picked_d)
    unit = tuple((picked_f[:forward_n] + picked_d[:defense_n])[: forward_n + defense_n])
    return unit if len(unit) == forward_n + defense_n else tuple()


def _script(groups: list[Group], targets: dict[int, float], budget: float) -> list[tuple[float, tuple[int, ...]]]:
    """Give each real group its share of the 5-on-5 clock, then rotate them."""
    if not groups:
        return []
    total = sum(group.seconds for group in groups) or 1.0
    buckets: list[list[tuple[float, tuple[int, ...]]]] = []
    for group in groups:
        share = budget * group.seconds / total
        shifts = max(1, round(share / group.mean_shift))
        duration = share / shifts
        buckets.append([(duration, group.players)] * shifts)
    script: list[tuple[float, tuple[int, ...]]] = []
    while any(buckets):
        for bucket in buckets:
            if bucket:
                script.append(bucket.pop())
    return script


def refresh_rosters(raw: Path, abbrevs: set[str]) -> None:
    """Pull the current NHL roster for each team on the slate so same-day call-ups match."""
    import urllib.request

    if not abbrevs:
        return
    dest = raw / "rosters" / "current"
    dest.mkdir(parents=True, exist_ok=True)
    for abbrev in sorted(abbrevs):
        url = f"https://api-web.nhle.com/v1/roster/{abbrev}/current"
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                payload = response.read()
            (dest / f"{abbrev}.json").write_bytes(payload)
        except Exception as exc:
            print(f"Could not refresh the {abbrev} roster ({exc}). Using the saved roster.", flush=True)


def team_directory(store: Store) -> dict[str, str]:
    payload = store.read("standings", "now.json") or {}
    found = {}
    for row in payload.get("standings") or []:
        abbrev = text(row.get("teamAbbrev"))
        found[norm(text(row.get("teamName")))] = abbrev
    return found


def injuries_for(store: Store, teams: dict[str, list[dict]], names: dict[str, str]) -> tuple[dict[str, set[int]], list[dict]]:
    payload = store.read("injuries", "espn.json") or {}
    sitting: dict[str, set[int]] = {abbrev: set() for abbrev in teams}
    listed = []
    by_team = {norm(name): abbrev for name, abbrev in ((text(row.get("teamName")), text(row.get("teamAbbrev"))) for row in (store.read("standings", "now.json") or {}).get("standings") or [])}
    by_team.update({norm(full): abbrev for full, abbrev in names.items()})
    for block in payload.get("injuries") or []:
        abbrev = by_team.get(norm(block.get("displayName") or ""))
        if not abbrev or abbrev not in teams:
            continue
        roster = teams[abbrev]
        for row in block.get("injuries") or []:
            athlete = row.get("athlete") or {}
            status = row.get("status") or ""
            details = row.get("details") or {}
            position = athlete.get("position")
            if isinstance(position, dict):
                position = position.get("abbreviation") or ""
            player_id = _match_name(athlete.get("displayName") or "", roster)
            sits = status in {"Injured Reserve", "Out"}
            if sits and player_id:
                sitting[abbrev].add(player_id)
            listed.append(
                {
                    "name": athlete.get("displayName") or "",
                    "position": position or "",
                    "team": block.get("displayName") or abbrev,
                    "teamAbbr": abbrev,
                    "player_id": player_id,
                    "injury": details.get("type") or "",
                    "status": "IR" if status == "Injured Reserve" else status,
                    "returnDate": (details.get("returnDate") or "")[:10],
                    "detail": row.get("shortComment") or row.get("longComment") or "",
                    "sits": sits,
                }
            )
    return sitting, listed


def _match_name(display: str, roster: list[dict]) -> int | None:
    target = norm(display)
    if not target:
        return None
    for player in roster:
        if norm(player["name"]) == target:
            return player["id"]
    last = norm(display.split()[-1]) if display.split() else ""
    hits = [player for player in roster if last and norm(player["name"]).endswith(last)]
    if len(hits) == 1:
        return hits[0]["id"]
    return None


def build_world(raw: Path, day: str) -> tuple[list[SlateGame], dict[str, TeamModel], list[dict]]:
    store = Store(raw)
    games = schedule_games(store)
    slate = slate_on(games, day)
    specials = special_teams_time(store)
    needed = {abbrev for game in slate for abbrev in (game.home, game.away)}
    refresh_rosters(raw, needed)
    rosters = roster_players(store)
    positions = {player["id"]: player["position"] for people in rosters.values() for player in people}
    sitting, injury_rows = injuries_for(store, {abbrev: rosters.get(abbrev, []) for abbrev in needed}, {})
    models: dict[str, TeamModel] = {}
    for abbrev in sorted(needed):
        history = recent_games(games, abbrev)
        model = build_team(abbrev, history, store, rosters.get(abbrev, []), positions, specials, sitting.get(abbrev, set()))
        for game in slate:
            if abbrev in {game.home, game.away}:
                model.city = game.city.get(abbrev, model.city)
                model.name = game.nickname.get(abbrev, model.name)
                break
        models[abbrev] = model
    relevant = []
    for row in injury_rows:
        if row["teamAbbr"] not in needed:
            continue
        opponent = ""
        slug = ""
        for game in slate:
            if row["teamAbbr"] not in {game.home, game.away}:
                continue
            opponent = game.away if row["teamAbbr"] == game.home else game.home
            slug = f"{game.away}_at_{game.home}"
        row["opponentAbbr"] = opponent
        row["slug"] = slug
        relevant.append(row)
    return slate, models, relevant
