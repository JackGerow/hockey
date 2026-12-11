"""On-ice shooting for the skaters actually sharing the ice.

Shift charts say who was on the ice. The play-by-play says who shot. An exact
group is used when that group has been seen enough. A group that has not
falls back to how the player has shot next to each teammate, and to how
opposing skaters have fared against each of those defenders. Even strength,
the power play, and the penalty kill are kept separate.
"""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass, field
from pathlib import Path

from simhockey.model import clock, load_json

EXACT_MIN = 4
PAIR_MIN = 20
DEF_MIN = 60
PRIOR_SECONDS = 240.0


def _clamp(value: float, lo: float, hi: float) -> float:
    return lo if value < lo else hi if value > hi else value


@dataclass
class OnIceBook:
    """Shots are (shots, goals). Pairs are (shots by the unit, shots by the player)."""

    shots: dict[tuple[str, int], tuple[int, int]] = field(default_factory=dict)
    shared: dict[tuple[str, int], int] = field(default_factory=dict)
    seconds: dict[tuple[str, int], float] = field(default_factory=dict)
    pairs: dict[tuple[str, int, int], tuple[int, int]] = field(default_factory=dict)
    exact: dict[tuple, tuple[int, int, int]] = field(default_factory=dict)
    defense: dict[tuple[str, int], tuple[int, int]] = field(default_factory=dict)
    league_finish: dict[str, float] = field(default_factory=dict)
    games: int = 0


def _strength(own: int, opp: int) -> str:
    if own > opp:
        return "pp"
    if own < opp:
        return "pk"
    return "ev"


def _stints(shifts: dict, home: str, away: str, goalies: set[int]) -> dict[int, list[tuple[int, int, frozenset[int], frozenset[int]]]]:
    events: list[tuple[int, int, int, str, int]] = []
    seen: set[tuple] = set()
    for row in shifts.get("data") or []:
        if row.get("typeCode") != 517:
            continue
        start = clock(row.get("startTime"))
        end = clock(row.get("endTime"))
        period = int(row.get("period") or 0)
        player_id = int(row.get("playerId") or 0)
        team = str(row.get("teamAbbrev") or "")
        key = (team, player_id, period, start, end)
        if period < 1 or period > 3 or end <= start or not player_id or team not in {home, away} or key in seen:
            continue
        seen.add(key)
        events.append((period, start, 1, team, player_id))
        events.append((period, end, 0, team, player_id))
    events.sort()
    active: dict[str, set[int]] = {home: set(), away: set()}
    found: dict[int, list[tuple[int, int, frozenset[int], frozenset[int]]]] = {}
    cursor = (0, 0)

    def emit(period: int, start: int, end: int) -> None:
        if end <= start:
            return
        sides = {}
        tenders = {}
        for team in (home, away):
            on = active.get(team) or set()
            tenders[team] = any(player_id in goalies for player_id in on)
            sides[team] = frozenset(player_id for player_id in on if player_id not in goalies)
        if not tenders[home] or not tenders[away]:
            return
        if not (3 <= len(sides[home]) <= 5 and 3 <= len(sides[away]) <= 5):
            return
        found.setdefault(period, []).append((start, end, sides[home], sides[away]))

    for period, moment, turn_on, team, player_id in events:
        if (period, moment) != cursor:
            end = moment if period == cursor[0] else 1200
            if cursor[0]:
                emit(cursor[0], cursor[1], end)
            if period != cursor[0]:
                active = {home: set(), away: set()}
            cursor = (period, moment)
        side = active.setdefault(team, set())
        if turn_on:
            side.add(player_id)
        else:
            side.discard(player_id)
    if cursor[0]:
        emit(cursor[0], cursor[1], 1200)
    return found


def _goalies(box: dict) -> set[int]:
    found = set()
    stats = box.get("playerByGameStats") or {}
    for side in ("homeTeam", "awayTeam"):
        for player in (stats.get(side) or {}).get("goalies") or []:
            player_id = int(player.get("playerId") or 0)
            if player_id:
                found.add(player_id)
    return found


def _lookup(
    rows: list[tuple[int, int, frozenset[int], frozenset[int]]],
    moment: int,
    shooter: int = 0,
    home_offense: bool = True,
) -> tuple[frozenset[int], frozenset[int]] | None:
    """The ice at this second. A goal is often stamped on the second a shift ends."""
    hits = [(home, away) for start, end, home, away in rows if start <= moment <= end]
    if not hits:
        return None
    if shooter:
        for home, away in hits:
            side = home if home_offense else away
            if shooter in side:
                return home, away
    return hits[-1]


def build_book(raw: Path, through: str = "") -> OnIceBook:
    """Read every finished game before `through`. An empty date uses all of them."""
    folder = raw / "shifts" / "20262027"
    shots: dict[tuple[str, int], list[int]] = {}
    shared: dict[tuple[str, int], int] = {}
    seconds: dict[tuple[str, int], float] = {}
    pairs: dict[tuple[str, int, int], list[int]] = {}
    exact: dict[tuple, list[int]] = {}
    defense: dict[tuple[str, int], list[int]] = {}
    games = 0
    paths = sorted(folder.glob("202602*.json")) if folder.exists() else []
    for index, path in enumerate(paths):
        if index and index % 80 == 0:
            print(f"  on-ice book {index:,}/{len(paths):,} games", flush=True)
        box = load_json(raw / "boxscore" / "20262027" / path.name)
        shifts = load_json(path)
        pbp = load_json(raw / "play-by-play" / "20262027" / path.name)
        if not box or not shifts or box.get("gameType") != 2 or box.get("gameState") not in {"OFF", "FINAL"}:
            continue
        played = str(box.get("gameDate") or "")
        if through and played >= through:
            continue
        home = str((box.get("homeTeam") or {}).get("abbrev") or "")
        away = str((box.get("awayTeam") or {}).get("abbrev") or "")
        if not home or not away:
            continue
        goalies = _goalies(box)
        periods = _stints(shifts, home, away, goalies)
        if not periods:
            continue
        games += 1
        for rows in periods.values():
            for start, end, home_skaters, away_skaters in rows:
                duration = float(end - start)
                for team_skaters, other in ((home_skaters, away_skaters), (away_skaters, home_skaters)):
                    kind = _strength(len(team_skaters), len(other))
                    for player_id in team_skaters:
                        key = (kind, player_id)
                        seconds[key] = seconds.get(key, 0.0) + duration
        if not pbp:
            continue
        home_id = int((pbp.get("homeTeam") or {}).get("id") or 0)
        away_id = int((pbp.get("awayTeam") or {}).get("id") or 0)
        owners = {}
        if home_id:
            owners[home_id] = home
        if away_id:
            owners[away_id] = away
        for play in pbp.get("plays") or []:
            kind = play.get("typeDescKey")
            if kind not in {"shot-on-goal", "goal"}:
                continue
            period = int((play.get("periodDescriptor") or {}).get("number") or 0)
            if period < 1 or period > 3:
                continue
            details = play.get("details") or {}
            abbrev = owners.get(int(details.get("eventOwnerTeamId") or 0))
            shooter = int((details.get("scoringPlayerId") if kind == "goal" else details.get("shootingPlayerId")) or 0)
            if not abbrev or not shooter:
                continue
            home_offense = abbrev == home
            on_ice = _lookup(periods.get(period) or [], clock(play.get("timeInPeriod")), shooter, home_offense)
            if on_ice is None:
                continue
            home_skaters, away_skaters = on_ice
            if home_offense:
                offense, defenders = home_skaters, away_skaters
            else:
                offense, defenders = away_skaters, home_skaters
            if shooter not in offense:
                continue
            state = _strength(len(offense), len(defenders))
            goal = 1 if kind == "goal" else 0
            opps = tuple(sorted(defenders))
            shot_key = (state, shooter)
            row = shots.get(shot_key)
            if row is None:
                row = [0, 0]
                shots[shot_key] = row
            row[0] += 1
            row[1] += goal
            for player_id in offense:
                shared[(state, player_id)] = shared.get((state, player_id), 0) + 1
                mates = tuple(sorted(other for other in offense if other != player_id))
                cell = exact.get((state, player_id, mates, opps))
                if cell is None:
                    cell = [0, 0, 0]
                    exact[(state, player_id, mates, opps)] = cell
                cell[0] += 1
                if player_id == shooter:
                    cell[1] += 1
                    cell[2] += goal
                for mate in mates:
                    pair = pairs.get((state, player_id, mate))
                    if pair is None:
                        pair = [0, 0]
                        pairs[(state, player_id, mate)] = pair
                    pair[0] += 1
                    if player_id == shooter:
                        pair[1] += 1
            for player_id in defenders:
                drow = defense.get((state, player_id))
                if drow is None:
                    drow = [0, 0]
                    defense[(state, player_id)] = drow
                drow[0] += 1
                drow[1] += goal
    finish = {}
    for state in ("ev", "pp", "pk"):
        taken = sum(row[0] for key, row in shots.items() if key[0] == state)
        scored = sum(row[1] for key, row in shots.items() if key[0] == state)
        finish[state] = (scored / taken) if taken else 0.10
    book = OnIceBook(
        shots={key: (row[0], row[1]) for key, row in shots.items()},
        shared=shared,
        seconds=seconds,
        pairs={key: (row[0], row[1]) for key, row in pairs.items() if row[0] >= PAIR_MIN},
        exact={key: (row[0], row[1], row[2]) for key, row in exact.items() if row[0] >= EXACT_MIN},
        defense={key: (row[0], row[1]) for key, row in defense.items() if row[0] >= DEF_MIN},
        league_finish=finish,
        games=games,
    )
    print(
        f"On-ice book  {games:,} games  "
        f"{sum(row[0] for row in book.shots.values()):,} shots  "
        f"{len(book.exact):,} groups  {len(book.pairs):,} teammate pairs",
        flush=True,
    )
    return book


_LOADED: dict[str, OnIceBook] = {}


def load_book(raw: Path, through: str = "") -> OnIceBook:
    label = through or "all"
    cached = _LOADED.get(label)
    if cached is not None:
        return cached
    cache = raw / "cache" / f"onice-{label}.pkl"
    if cache.exists():
        try:
            with cache.open("rb") as handle:
                book = pickle.load(handle)
            if isinstance(book, OnIceBook) and book.games:
                print(f"On-ice book  {book.games:,} games from {cache.name}", flush=True)
                _LOADED[label] = book
                return book
        except (OSError, pickle.UnpicklingError, EOFError):
            pass
    book = build_book(raw, through)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("wb") as handle:
        pickle.dump(book, handle, protocol=pickle.HIGHEST_PROTOCOL)
    _LOADED[label] = book
    return book


def shot_rate(book: OnIceBook, player: int, strength: str, fallback: float) -> float:
    """Shots per second on ice at this strength, shrunk toward the player's even-strength rate."""
    factor = {"ev": 1.0, "pp": 1.7, "pk": 0.45}.get(strength, 1.0)
    base = max(0.0002, fallback * factor)
    seconds = book.seconds.get((strength, player), 0.0)
    taken, _goals = book.shots.get((strength, player), (0, 0))
    if seconds < 180:
        return base
    return (taken + base * PRIOR_SECONDS) / (seconds + PRIOR_SECONDS)


def usage_multiplier(book: OnIceBook, player: int, teammates: list[int], opponents: list[int], strength: str) -> float:
    """How this player's share of the shots moves with these teammates."""
    taken, _goals = book.shots.get((strength, player), (0, 0))
    shared = book.shared.get((strength, player), 0)
    if taken < 8 or shared < 40:
        return 1.0
    base_share = taken / shared
    logs = []
    for mate in teammates:
        pair = book.pairs.get((strength, player, mate))
        if pair is None:
            continue
        unit, used = pair
        share = (used + 80.0 * base_share) / (unit + 80.0)
        logs.append(math.log(_clamp(share / base_share, 0.5, 1.8)))
    mult = math.exp(sum(logs) / len(logs)) if logs else 1.0
    cell = book.exact.get((strength, player, tuple(sorted(teammates)), tuple(sorted(opponents))))
    if cell is not None and cell[0] >= EXACT_MIN and base_share > 0:
        exact_share = (cell[1] + 20.0 * base_share) / (cell[0] + 20.0)
        weight = cell[0] / (cell[0] + 24.0)
        mult = (1.0 - weight) * mult + weight * _clamp(exact_share / base_share, 0.5, 1.8)
    return _clamp(mult, 0.62, 1.55)


def shot_multiplier(book: OnIceBook, player: int, teammates: list[int], opponents: list[int], strength: str) -> float:
    """Finish multiplier for this shooter against the skaters across from him."""
    league = book.league_finish.get(strength) or 0.10
    num = 0.0
    den = 0.0
    for pid in opponents:
        row = book.defense.get((strength, pid))
        if row is None:
            continue
        shots, goals = row
        rate = (goals + 40.0 * league) / (shots + 40.0)
        weight = min(shots, 800)
        num += weight * (rate / league if league else 1.0)
        den += weight
    defense = 1.0 if den <= 0 else _clamp(1.0 + (num / den - 1.0) * 0.65, 0.90, 1.10)
    cell = book.exact.get((strength, player, tuple(sorted(teammates)), tuple(sorted(opponents))))
    exact = 1.0
    base = book.shots.get((strength, player))
    if cell is not None and base is not None and base[0] >= 20 and cell[1] >= 4:
        base_finish = base[1] / base[0]
        cell_finish = (cell[2] + 12.0 * base_finish) / (cell[1] + 12.0)
        if base_finish > 0.02:
            weight = cell[1] / (cell[1] + 16.0)
            exact = _clamp(1.0 + weight * (cell_finish / base_finish - 1.0), 0.88, 1.12)
    return _clamp(defense * exact, 0.86, 1.14)
