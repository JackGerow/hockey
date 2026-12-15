"""On-ice shooting for the skaters actually sharing the ice.

Shift charts say who was on the ice. The play-by-play says who shot. The book
reads every finished regular-season game in the downloaded seasons, the same
three-season window the basketball matchup book uses. Each shot is charged to
the shooter, the teammates on the ice with him, and the skaters across from
him. At even strength that is four teammates and five opponents. That full
group rarely shares enough shots to stand on its own, so the rate also uses
his forward line, that line against the other team's forwards, each teammate,
and each defender.
Even strength, the power play, and the penalty kill are kept separate. The
goalie stays out of the group, and his save percentage is applied on top.
"""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass, field
from pathlib import Path

from simhockey.model import clock, load_json

# Same bars as the basketball book where the sample exists: 30 shots with a
# teammate, 80 shots against a defender. A full ten-skater group almost never
# reaches basketball's 20, so that cell is used from 8 shots and shrunk hard.
# The repeating hockey group is a forward line against the other forward line.
EXACT_MIN = 8
LINE_MIN = 8
UNIT_MIN = 40
PP_MIN = 20
PK_MIN = 12
PAIR_MIN = 30
DEF_MIN = 80
PRIOR_SECONDS = 240.0
BOOK_VERSION = 3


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
    lines: dict[tuple, tuple[int, int, int]] = field(default_factory=dict)
    units: dict[tuple, tuple[int, int, int]] = field(default_factory=dict)
    defense: dict[tuple[str, int], tuple[int, int]] = field(default_factory=dict)
    league_finish: dict[str, float] = field(default_factory=dict)
    games: int = 0
    version: int = BOOK_VERSION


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


def _regular_season_files(raw: Path) -> list[tuple[str, Path]]:
    """Regular-season shift charts in every downloaded season. Game type 02."""
    root = raw / "shifts"
    found: list[tuple[str, Path]] = []
    if not root.exists():
        return found
    for season_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        for path in sorted(season_dir.glob("*.json")):
            game_id = path.stem
            if len(game_id) >= 6 and game_id[4:6] == "02":
                found.append((season_dir.name, path))
    return found


def _skater_sides(box: dict) -> tuple[set[int], set[int]]:
    forwards: set[int] = set()
    defense: set[int] = set()
    stats = box.get("playerByGameStats") or {}
    for side in ("homeTeam", "awayTeam"):
        block = stats.get(side) or {}
        for player in block.get("forwards") or []:
            player_id = int(player.get("playerId") or 0)
            if player_id:
                forwards.add(player_id)
        for player in block.get("defense") or []:
            player_id = int(player.get("playerId") or 0)
            if player_id:
                defense.add(player_id)
    return forwards, defense


def _bump(table: dict[tuple, list[int]], key: tuple, shooter: bool, goal: int) -> None:
    cell = table.get(key)
    if cell is None:
        cell = [0, 0, 0]
        table[key] = cell
    cell[0] += 1
    if shooter:
        cell[1] += 1
        cell[2] += goal


def _shot_ladder(rows: dict[tuple, list[int]], state: str) -> str:
    marks = (8, 12, 20, 40, 80)
    counts = {minimum: 0 for minimum in marks}
    for key, row in rows.items():
        if key[0] != state:
            continue
        shots = row[0]
        for minimum in marks:
            if shots >= minimum:
                counts[minimum] += 1
    return "  ".join(f"{minimum}:{counts[minimum]:,}" for minimum in marks)


def _ladder(exact: dict[tuple, list[int]], state: str, mates: int, opponents: int) -> str:
    marks = (4, 8, 12, 20)
    counts = {minimum: 0 for minimum in marks}
    for key, row in exact.items():
        if key[0] != state or len(key[2]) != mates or len(key[3]) != opponents:
            continue
        shots = row[0]
        for minimum in marks:
            if shots >= minimum:
                counts[minimum] += 1
    return "  ".join(f"{minimum}:{counts[minimum]:,}" for minimum in marks)


def build_book(raw: Path, through: str = "") -> OnIceBook:
    """Read every finished regular-season game before `through`. An empty date uses all of them."""
    files = _regular_season_files(raw)
    shots: dict[tuple[str, int], list[int]] = {}
    shared: dict[tuple[str, int], int] = {}
    seconds: dict[tuple[str, int], float] = {}
    pairs: dict[tuple[str, int, int], list[int]] = {}
    exact: dict[tuple, list[int]] = {}
    lines: dict[tuple, list[int]] = {}
    units: dict[tuple, list[int]] = {}
    defense: dict[tuple[str, int], list[int]] = {}
    games = 0
    first = ""
    last = ""
    print(f"Reading on-ice groups from {len(files):,} regular-season games", flush=True)
    for index, (season, path) in enumerate(files):
        if index and index % 400 == 0:
            print(f"  on-ice book {index:,}/{len(files):,} games", flush=True)
        box = load_json(raw / "boxscore" / season / path.name)
        shifts = load_json(path)
        pbp = load_json(raw / "play-by-play" / season / path.name)
        if not box or not shifts or box.get("gameType") != 2 or box.get("gameState") not in {"OFF", "FINAL"}:
            continue
        played = str(box.get("gameDate") or "")
        if through and played >= through:
            continue
        if not first:
            first = played
        last = played
        home = str((box.get("homeTeam") or {}).get("abbrev") or "")
        away = str((box.get("awayTeam") or {}).get("abbrev") or "")
        if not home or not away:
            continue
        goalies = _goalies(box)
        forwards, _defense = _skater_sides(box)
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
                is_shooter = player_id == shooter
                if state == "ev" and player_id in forwards:
                    fwd_mates = tuple(sorted(other for other in offense if other in forwards and other != player_id))
                    if len(fwd_mates) == 2:
                        _bump(units, ("ev", player_id, fwd_mates), is_shooter, goal)
                        opp_fwd = tuple(sorted(other for other in defenders if other in forwards))
                        if len(opp_fwd) == 3:
                            _bump(lines, ("ev", player_id, fwd_mates, opp_fwd), is_shooter, goal)
                elif state == "pp" and len(mates) == 4:
                    _bump(units, ("pp", player_id, mates), is_shooter, goal)
                elif state == "pk" and len(mates) == 3:
                    _bump(units, ("pk", player_id, mates), is_shooter, goal)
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
    print(f"  5-on-5 groups by shots  {_ladder(exact, 'ev', 4, 5)}", flush=True)
    print(f"  forward lines by shots  {_shot_ladder(units, 'ev')}", flush=True)
    print(f"  line vs line by shots  {_shot_ladder(lines, 'ev')}", flush=True)
    print(f"  power-play units by shots  {_shot_ladder(units, 'pp')}", flush=True)
    print(f"  penalty-kill units by shots  {_shot_ladder(units, 'pk')}", flush=True)
    book = OnIceBook(
        shots={key: (row[0], row[1]) for key, row in shots.items()},
        shared=shared,
        seconds=seconds,
        pairs={key: (row[0], row[1]) for key, row in pairs.items() if row[0] >= PAIR_MIN},
        exact={key: (row[0], row[1], row[2]) for key, row in exact.items() if row[0] >= 4},
        lines={key: tuple(row) for key, row in lines.items() if row[0] >= 8},
        units={key: tuple(row) for key, row in units.items() if row[0] >= 8},
        defense={key: (row[0], row[1]) for key, row in defense.items() if row[0] >= DEF_MIN},
        league_finish=finish,
        games=games,
        version=BOOK_VERSION,
    )
    five = sum(1 for key, row in book.exact.items() if len(key[2]) == 4 and len(key[3]) == 5 and row[0] >= EXACT_MIN)
    kept_lines = sum(1 for row in book.lines.values() if row[0] >= LINE_MIN)
    print(
        f"On-ice book  {games:,} games  {first} through {last}  "
        f"{sum(row[0] for row in book.shots.values()):,} shots  "
        f"{five:,} full 5-on-5 groups  {kept_lines:,} line matchups  "
        f"{len(book.units):,} units  {len(book.pairs):,} teammate pairs  {len(book.defense):,} defenders",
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
            saved_version = book.__dict__.get("version", 0) if isinstance(book, OnIceBook) else 0
            if isinstance(book, OnIceBook) and book.games and saved_version == BOOK_VERSION:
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


def _forward_ids(ids: list[int], positions: dict[int, str]) -> tuple[int, ...]:
    return tuple(sorted(pid for pid in ids if positions.get(pid) not in {None, "D", "G"}))


def _blend_share(mult: float, base_share: float, cell: tuple[int, int, int] | None, minimum: int) -> float:
    if cell is None or cell[0] < minimum or base_share <= 0:
        return mult
    share = (cell[1] + 40.0 * base_share) / (cell[0] + 40.0)
    exact_mult = _clamp(share / base_share, 0.45, 1.8)
    weight = cell[0] / (cell[0] + 80.0)
    return (1.0 - weight) * mult + weight * exact_mult


def _blend_finish(factor: float, base: tuple[int, int] | None, cell: tuple[int, int, int] | None, minimum: int) -> float:
    if cell is None or base is None or base[0] < 40 or cell[0] < minimum or cell[1] < 8:
        return factor
    base_finish = base[1] / base[0]
    if base_finish <= 0.05:
        return factor
    cell_finish = (cell[2] + 25.0 * base_finish) / (cell[1] + 25.0)
    weight = cell[1] / (cell[1] + 40.0)
    pulled = _clamp(1.0 + weight * (cell_finish / base_finish - 1.0), 0.88, 1.12)
    return factor * pulled


def usage_multiplier(
    book: OnIceBook,
    player: int,
    teammates: list[int],
    opponents: list[int],
    strength: str,
    positions: dict[int, str] | None = None,
) -> float:
    """How this player's share of the shots moves with the skaters on the ice."""
    taken, _goals = book.shots.get((strength, player), (0, 0))
    shared = book.shared.get((strength, player), 0)
    if taken < 20 or shared < DEF_MIN:
        return 1.0
    base_share = taken / shared
    logs = []
    for mate in teammates:
        pair = book.pairs.get((strength, player, mate))
        if pair is None:
            continue
        unit, used = pair
        share = (used + 100.0 * base_share) / (unit + 100.0)
        logs.append(math.log(_clamp(share / base_share, 0.45, 1.8)))
    # Each teammate's number already includes the others he usually plays with.
    mult = math.exp(0.5 * sum(logs) / len(logs)) if logs else 1.0
    posted = positions or {}
    if strength == "ev":
        fwd_mates = _forward_ids(teammates, posted)
        if len(fwd_mates) == 2:
            mult = _blend_share(mult, base_share, book.units.get(("ev", player, fwd_mates)), UNIT_MIN)
            opp_fwd = _forward_ids(opponents, posted)
            if len(opp_fwd) == 3:
                mult = _blend_share(mult, base_share, book.lines.get(("ev", player, fwd_mates, opp_fwd)), LINE_MIN)
    else:
        minimum = {"pp": PP_MIN, "pk": PK_MIN}.get(strength, UNIT_MIN)
        mult = _blend_share(mult, base_share, book.units.get((strength, player, tuple(sorted(teammates)))), minimum)
    cell = book.exact.get((strength, player, tuple(sorted(teammates)), tuple(sorted(opponents))))
    mult = _blend_share(mult, base_share, cell, EXACT_MIN)
    return _clamp(mult, 0.62, 1.55)


def shot_multiplier(
    book: OnIceBook,
    player: int,
    teammates: list[int],
    opponents: list[int],
    strength: str,
    positions: dict[int, str] | None = None,
) -> float:
    """Finish multiplier for this shooter against the skaters across from him."""
    league = book.league_finish.get(strength) or 0.10
    num = 0.0
    den = 0.0
    for pid in opponents:
        row = book.defense.get((strength, pid))
        if row is None:
            continue
        shots, goals = row
        rate = (goals + 80.0 * league) / (shots + 80.0)
        weight = min(shots, 900)
        num += weight * (rate / league if league else 1.0)
        den += weight
    defense = 1.0 if den <= 0 else _clamp(1.0 + (num / den - 1.0) * 0.7, 0.90, 1.10)
    base = book.shots.get((strength, player))
    factor = 1.0
    posted = positions or {}
    if strength == "ev":
        fwd_mates = _forward_ids(teammates, posted)
        opp_fwd = _forward_ids(opponents, posted)
        if len(fwd_mates) == 2 and len(opp_fwd) == 3:
            factor = _blend_finish(factor, base, book.lines.get(("ev", player, fwd_mates, opp_fwd)), LINE_MIN)
    else:
        minimum = {"pp": PP_MIN, "pk": PK_MIN}.get(strength, UNIT_MIN)
        factor = _blend_finish(factor, base, book.units.get((strength, player, tuple(sorted(teammates)))), minimum)
    cell = book.exact.get((strength, player, tuple(sorted(teammates)), tuple(sorted(opponents))))
    factor = _blend_finish(factor, base, cell, EXACT_MIN)
    return _clamp(defense * factor, 0.86, 1.14)
