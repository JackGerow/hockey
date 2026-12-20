"""Tonight's lines and starting goalies from RotoGrinders.

The stats API has no lineup feed. RotoGrinders publishes the day's four
forward lines, defensive pairs, the likely or confirmed starter, and PP1
and PP2 when they have them. Player shot and save rates stay on the
shift-chart model. This only replaces who shares the ice and which goalie starts.
"""

from __future__ import annotations

import html
import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

from simhockey.model import (
    LEAGUE_SV,
    Goalie,
    Group,
    Skater,
    Store,
    TeamModel,
    _finish_rates,
    _script,
    _unit,
    borrow_goalie,
    borrow_skater,
    norm,
)

LINEUP_URL = "https://rotogrinders.com/lineups/nhl"
# RotoGrinders still uses the old Montreal code.
ABBREV_FIX = {"MON": "MTL"}
SECTION = re.compile(r'<span class="bold small[^"]*">\s*(Line \d+|Defensive Pairs)\s*</span>')
FORWARD_SLOT = (16 * 60, 14 * 60, 12 * 60, 9 * 60, 8 * 60)
DEFENSE_SLOT = (20 * 60, 17 * 60, 14 * 60, 12 * 60)


@dataclass
class TeamLineup:
    label: str
    abbrev: str
    lines: list[list[str]]
    pairs: list[list[str]]
    goalie: str
    pp1: list[str] = field(default_factory=list)
    pp2: list[str] = field(default_factory=list)
    goalie_status: str = "likely"
    positions: dict[str, str] = field(default_factory=dict)
    scratched: list[str] = field(default_factory=list)
    injured: list[str] = field(default_factory=list)

    @property
    def rows(self) -> list[list[str]]:
        rows = [list(line) for line in self.lines] + [list(pair) for pair in self.pairs]
        if self.goalie:
            rows.append([self.goalie])
        return rows


@dataclass
class ProjectedGame:
    away: str
    home: str
    teams: dict[str, TeamLineup]
    away_name: str = ""
    home_name: str = ""


@dataclass
class AppliedLineup:
    abbrev: str
    goalie_before: str
    goalie_after: str
    save_before: float
    save_after: float
    lines: list[str]
    pairs: list[str]
    scratched: list[str]
    added: list[str]
    removed: list[str]
    missing: list[str]
    chart_group: str
    chart_groups: int
    projected_groups: int
    pp1: list[str] = field(default_factory=list)
    pp2: list[str] = field(default_factory=list)
    goalie_status: str = ""


def _nhl_abbrev(code: str) -> str:
    return ABBREV_FIX.get(code, code)


def _nameplates(chunk: str, default: str = "") -> list[dict]:
    marks = list(re.finditer(r'data-position="([A-Z]*)"', chunk))
    found = []
    for index, mark in enumerate(marks):
        end = marks[index + 1].start() if index + 1 < len(marks) else len(chunk)
        piece = chunk[mark.start() : end]
        name = re.search(r'player-nameplate-name"[\s\S]*?>\s*([^<]+)', piece)
        if not name:
            # Grayed-out players have no player link. The name is a plain span.
            name = re.search(r'player-nameplate-info">\s*<span>\s*([^<]+)', piece)
        if not name:
            continue
        position = mark.group(1)
        if not position:
            muted = re.search(r'class="small muted">\s*([A-Z])\s*<', piece)
            position = muted.group(1) if muted else ""
        unit = re.search(r">\s*(PP[12])\s*<", piece)
        found.append(
            {
                "name": " ".join(html.unescape(name.group(1)).split()),
                "position": position or default,
                "pp": unit.group(1) if unit else "",
            }
        )
    return found


def _pair_rows(piece: str) -> list[list[str]]:
    pairs = []
    for part in re.split(r"<span class=lineup-card-bench>", piece):
        names = [player["name"] for player in _nameplates(part, "D")]
        if len(names) > 2:
            while names:
                pairs.append(names[:2])
                names = names[2:]
        elif names:
            pairs.append(names)
    return pairs


def _team_card(card: str, abbrev: str, label: str) -> TeamLineup | None:
    pitcher, _, players = card.partition("lineup-card-players")
    goalies = [player for player in _nameplates(pitcher, "G") if player["position"] == "G"]
    if not goalies:
        return None
    body = re.search(r'lineup-card-body([^"]*)"', card)
    likely = bool(body and "unconfirmed" in body.group(1))
    lines: list[list[str]] = []
    pairs: list[list[str]] = []
    pp1: list[str] = []
    pp2: list[str] = []
    spots = {player["name"]: player["position"] for player in goalies}
    sections = list(SECTION.finditer(players))
    for index, section in enumerate(sections):
        end = sections[index + 1].start() if index + 1 < len(sections) else len(players)
        piece = players[section.end() : end]
        people = _nameplates(piece, "D" if section.group(1) == "Defensive Pairs" else "")
        if section.group(1) == "Defensive Pairs":
            pairs.extend(_pair_rows(piece))
        elif people:
            lines.append([player["name"] for player in people])
        for player in people:
            if player["position"]:
                spots[player["name"]] = player["position"]
            if player["pp"] == "PP1" and player["name"] not in pp1:
                pp1.append(player["name"])
            elif player["pp"] == "PP2" and player["name"] not in pp2:
                pp2.append(player["name"])
    return TeamLineup(
        label=label,
        abbrev=abbrev,
        lines=lines,
        pairs=pairs,
        goalie=goalies[0]["name"],
        pp1=pp1,
        pp2=pp2,
        goalie_status="likely" if likely else "confirmed",
        positions=spots,
    )


def parse_rotogrinders(page: str) -> list[ProjectedGame]:
    """Four lines, defensive pairs, the starter, and power-play units for each team."""
    body = re.sub(r"<style[\s\S]*?</style>", "", page)
    body = re.sub(r"<script[\s\S]*?</script>", "", body)
    games = []
    for chunk in re.split(r'<div class="game-card-teams">', body)[1:]:
        header, _, rest = chunk.partition("game-card-lineups")
        codes = re.findall(r'data-abbr="([A-Z]+)"', header)
        if len(codes) < 2:
            continue
        names = re.findall(
            r'team-nameplate-city">([^<]+)</span>\s*<span class="team-nameplate-mascot">([^<]+)',
            header,
        )
        labels = [f"{html.unescape(city).strip()} {html.unescape(mascot).strip()}" for city, mascot in names]
        cards = re.split(r'<div class="lineup-card">', rest)[1:3]
        teams = {}
        sides = []
        for index, code in enumerate(codes[:2]):
            abbrev = _nhl_abbrev(code)
            label = labels[index] if index < len(labels) else abbrev
            if index >= len(cards):
                continue
            team = _team_card(cards[index], abbrev, label)
            if team is None:
                continue
            teams[abbrev] = team
            sides.append(abbrev)
        if len(sides) == 2:
            games.append(
                ProjectedGame(
                    away=sides[0],
                    home=sides[1],
                    teams=teams,
                    away_name=labels[0] if labels else sides[0],
                    home_name=labels[1] if len(labels) > 1 else sides[1],
                )
            )
    return games


def dump_lineups(games: list[ProjectedGame]) -> dict:
    payload = []
    for game in games:
        teams = {}
        for abbrev, team in game.teams.items():
            teams[abbrev] = {
                "label": team.label,
                "lines": team.lines,
                "pairs": team.pairs,
                "goalie": team.goalie,
                "goalie_status": team.goalie_status,
                "pp1": team.pp1,
                "pp2": team.pp2,
                "positions": team.positions,
            }
        payload.append(
            {
                "away": game.away,
                "home": game.home,
                "away_name": game.away_name,
                "home_name": game.home_name,
                "teams": teams,
            }
        )
    return {"source": LINEUP_URL, "games": payload}


def load_lineups(path) -> list[ProjectedGame] | None:
    """Lineups written by scripts/pull_nhl_data.py."""
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    games = []
    for row in payload.get("games") or []:
        if not isinstance(row, dict):
            continue
        teams = {}
        for abbrev, team in (row.get("teams") or {}).items():
            if not isinstance(team, dict) or not team.get("goalie"):
                continue
            teams[abbrev] = TeamLineup(
                label=str(team.get("label") or abbrev),
                abbrev=abbrev,
                lines=[list(line) for line in team.get("lines") or []],
                pairs=[list(pair) for pair in team.get("pairs") or []],
                goalie=str(team["goalie"]),
                pp1=[str(name) for name in team.get("pp1") or []],
                pp2=[str(name) for name in team.get("pp2") or []],
                goalie_status=str(team.get("goalie_status") or "likely"),
                positions={str(name): str(pos) for name, pos in (team.get("positions") or {}).items()},
            )
        away = str(row.get("away") or "")
        home = str(row.get("home") or "")
        if away in teams and home in teams:
            games.append(
                ProjectedGame(
                    away=away,
                    home=home,
                    teams=teams,
                    away_name=str(row.get("away_name") or ""),
                    home_name=str(row.get("home_name") or ""),
                )
            )
    return games or None


def fetch_rotogrinders() -> list[ProjectedGame]:
    request = urllib.request.Request(LINEUP_URL, headers={"User-Agent": "Mozilla/5.0", "Accept": "text/html"})
    with urllib.request.urlopen(request, timeout=30) as response:
        page = response.read().decode("utf-8", "replace")
    games = parse_rotogrinders(page)
    if not games:
        raise ValueError("RotoGrinders returned no NHL lineups.")
    return games


def match_slate(slate, games: list[ProjectedGame]) -> dict[str, TeamLineup]:
    """Map a slate team abbrev to the lineup for that matchup."""
    found: dict[str, TeamLineup] = {}
    for game in slate:
        for projected in games:
            if projected.away == game.away and projected.home == game.home:
                away = projected.teams.get(projected.away)
                home = projected.teams.get(projected.home)
                if away:
                    found[game.away] = away
                if home:
                    found[game.home] = home
    return found


def apply_lineup(
    model: TeamModel,
    lineup: TeamLineup,
    rosters: dict[str, list[dict]],
    store: Store | None = None,
    through: str = "",
) -> AppliedLineup | None:
    """Replace shift-chart groups with the projected lines. Ratings stay put."""
    roster = rosters.get(model.abbrev, [])
    by_id = {skater.player_id: skater for skater in model.pool}
    resolved_rows = []
    missing = []
    extras: dict[int, dict] = {}
    by_source: dict[str, dict] = {}
    for row in lineup.rows:
        unit = []
        for name in row:
            spot = lineup.positions.get(name, "")
            player = _match(name, roster, position=spot) or _match(name, [person for people in rosters.values() for person in people], fuzzy=False, position=spot)
            if not player:
                player = _search_player(name, model.abbrev)
                if player:
                    extras[player["id"]] = player
            if not player:
                missing.append(name)
                continue
            by_source[norm(name)] = player
            unit.append(player)
        if unit:
            resolved_rows.append(unit)

    lines, pairs, extra_forwards, extra_defense, goalie_rows = _classify(resolved_rows)
    for player in extra_forwards:
        short = next((line for line in lines if len(line) < 3), None)
        if short is not None:
            short.append(player)
    if len(lines) < 2 or len(pairs) < 2 or not goalie_rows:
        return None
    def resolve(name: str) -> dict | None:
        player = by_source.get(norm(name))
        if player is not None:
            return player
        spot = lineup.positions.get(name, "")
        player = _match(name, roster, position=spot) or _match(name, [person for people in rosters.values() for person in people], fuzzy=False, position=spot)
        if not player:
            player = _search_player(name, model.abbrev)
            if player:
                extras[player["id"]] = player
        if not player:
            missing.append(name)
            return None
        by_source[norm(name)] = player
        return player

    pp1_players = [player for name in lineup.pp1 if (player := resolve(name))]
    pp2_players = [player for name in lineup.pp2 if (player := resolve(name))]

    chart_group = _heaviest(model)
    chart_groups = len(model.groups)
    goalie_before = model.goalie.name
    save_before = model.goalie.save_pct

    dressed_ids = [player["id"] for unit in lines + pairs for player in unit]
    dressed_ids.extend(player["id"] for player in extra_defense)
    dressed = set(dressed_ids)
    for player in pp1_players + pp2_players:
        if player["id"] not in dressed:
            dressed_ids.append(player["id"])
            dressed.add(player["id"])
    before = {skater.player_id: skater.name for skater in model.skaters}
    skaters = []
    seen = set()
    added = []
    for player_id in dressed_ids:
        if player_id in seen:
            continue
        seen.add(player_id)
        skater = by_id.get(player_id)
        if skater is None:
            meta = extras.get(player_id) or next(person for people in rosters.values() for person in people if person["id"] == player_id)
            skater = borrow_skater(store, meta, through) if store is not None and through else None
            if skater is None:
                skater = _prior_skater(meta)
            added.append(skater.name)
        elif player_id not in before:
            added.append(skater.name)
        skaters.append(skater)
    removed = [name for player_id, name in before.items() if player_id not in seen]

    groups = _groups(lines, pairs, extra_defense, skaters)
    if len(groups) < 4:
        return None
    forwards = [skater.player_id for skater in skaters if skater.position != "D"]
    defense = [skater.player_id for skater in skaters if skater.position == "D"]
    ordered = sorted(skaters, key=lambda skater: skater.pp_seconds, reverse=True)
    pp_ids = []
    for player in pp1_players + pp2_players:
        if player["id"] not in pp_ids:
            pp_ids.append(player["id"])
    starter = _goalie(goalie_rows[0], model, store, through)
    for goalie in model.goalies:
        goalie.starter = goalie.player_id == starter.player_id
    starter.starter = True

    model.skaters = skaters
    model.units = _display_units(resolved_rows)
    model.groups = groups
    model.script = _script(groups, {skater.player_id: skater.es_seconds for skater in skaters}, model.es_budget)
    if len(pp1_players) >= 3:
        model.pp_ids = tuple(pp_ids[:5])
    else:
        model.pp_ids = _unit(ordered, forwards, defense, 3, 2) or tuple(skater.player_id for skater in ordered[:5])
    model.goalie = starter

    scratched = []
    for name in lineup.scratched:
        player = _match(name, roster, fuzzy=True)
        if player and player["id"] not in seen:
            scratched.append(player["name"])
        elif player is None:
            scratched.append(name)
    return AppliedLineup(
        abbrev=model.abbrev,
        goalie_before=goalie_before,
        goalie_after=starter.name,
        save_before=save_before,
        save_after=starter.save_pct,
        lines=[" -- ".join(player["name"] for player in line) for line in lines],
        pairs=[" -- ".join(player["name"] for player in pair) for pair in pairs],
        scratched=scratched,
        added=added,
        removed=removed,
        missing=missing,
        chart_group=chart_group,
        chart_groups=chart_groups,
        projected_groups=len(groups),
        pp1=[player["name"] for player in pp1_players],
        pp2=[player["name"] for player in pp2_players],
        goalie_status=lineup.goalie_status,
    )


def _display_units(rows: list[list[dict]]) -> list[tuple[str, tuple[int, ...]]]:
    """Forward lines, defensive pairs, and the goalie, in the published order."""
    units = []
    for row in rows:
        forwards = tuple(player["id"] for player in row if player["position"] not in {"D", "G"})
        defense = tuple(player["id"] for player in row if player["position"] == "D")
        goalies = tuple(player["id"] for player in row if player["position"] == "G")
        if forwards:
            units.append(("F", forwards))
        if defense:
            units.append(("D", defense))
        if goalies:
            units.append(("G", goalies))
    return units


def _classify(rows: list[list[dict]]) -> tuple[list, list, list, list, list]:
    lines, pairs, extra_forwards, extra_defense, goalies = [], [], [], [], []
    for row in rows:
        positions = [player["position"] for player in row]
        if all(position == "G" for position in positions):
            goalies.extend(row)
        elif len(row) >= 2 and all(position not in {"D", "G"} for position in positions):
            lines.append(row)
        elif len(row) >= 2 and all(position == "D" for position in positions):
            pairs.append(row)
        elif len(row) == 1 and positions[0] == "D":
            extra_defense.append(row[0])
        elif len(row) == 1 and positions[0] not in {"D", "G"}:
            extra_forwards.append(row[0])
        elif len(row) == 1 and positions[0] == "G":
            goalies.extend(row)
        else:
            forwards = [player for player in row if player["position"] not in {"D", "G"}]
            defense = [player for player in row if player["position"] == "D"]
            tenders = [player for player in row if player["position"] == "G"]
            if len(forwards) >= 2:
                lines.append(forwards)
            else:
                extra_forwards.extend(forwards)
            if len(defense) >= 2:
                pairs.append(defense)
            else:
                extra_defense.extend(defense)
            goalies.extend(tenders)
    return lines, pairs, extra_forwards, extra_defense, goalies


def _search_player(name: str, abbrev: str) -> dict | None:
    """Roster files omit some call-ups. The NHL player search still has them."""
    query = urllib.parse.quote(name)
    url = f"https://search.d3.nhle.com/api/v1/search/player?culture=en-us&limit=8&q={query}"
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        return None
    target = norm(name)
    hits = []
    for row in payload if isinstance(payload, list) else []:
        if norm(str(row.get("name") or "")) != target:
            continue
        team = row.get("teamAbbrev") or row.get("lastTeamAbbrev")
        if team and team != abbrev:
            continue
        hits.append(row)
    if len(hits) != 1:
        return None
    row = hits[0]
    player_id = int(row["playerId"])
    return {
        "id": player_id,
        "name": row.get("name") or name,
        "jersey": str(row.get("sweaterNumber") or ""),
        "position": row.get("positionCode") or "C",
        "headshot": f"https://assets.nhle.com/mugs/nhl/20262027/{abbrev}/{player_id}.png",
    }


def _one_letter(left: str, right: str) -> bool:
    """True when the longer name is the shorter one plus a single letter."""
    if abs(len(left) - len(right)) != 1:
        return False
    longer, shorter = (left, right) if len(left) > len(right) else (right, left)
    return any(longer[:index] + longer[index + 1 :] == shorter for index in range(len(longer)))


def _match(name: str, roster: list[dict], fuzzy: bool = True, position: str = "") -> dict | None:
    target = norm(name)
    exact = [player for player in roster if norm(player["name"]) == target]
    if len(exact) == 1:
        return exact[0]
    if not fuzzy or not target:
        return None
    parts = [norm(part) for part in name.replace(".", " ").replace("'", "").split() if norm(part)]
    if not parts:
        return None
    last = parts[-1]
    hits = [player for player in roster if norm(player["name"].split()[-1]) == last]
    if len(hits) == 1:
        return hits[0]
    first = parts[0]
    narrowed = [player for player in hits if norm(player["name"].split()[0]) == first]
    if len(narrowed) == 1:
        return narrowed[0]
    pool = narrowed or hits
    if position and len(pool) > 1:
        want_defense = position == "D"
        by_position = [player for player in pool if (player["position"] == "D") == want_defense]
        if len(by_position) == 1:
            return by_position[0]
    if fuzzy and len(parts) >= 2:
        close = []
        for player in roster:
            tokens = [norm(part) for part in player["name"].replace(".", " ").replace("'", "").split() if norm(part)]
            if tokens and tokens[0] == first and _one_letter(tokens[-1], last):
                close.append(player)
        if position and len(close) > 1:
            want_defense = position == "D"
            close = [player for player in close if (player["position"] == "D") == want_defense]
        if len(close) == 1:
            return close[0]
    return None


def _heaviest(model: TeamModel) -> str:
    if not model.groups:
        return ""
    group = max(model.groups, key=lambda item: item.seconds)
    names = {skater.player_id: skater.name for skater in model.pool}
    return " / ".join(names.get(player_id, str(player_id)) for player_id in group.players)


def _weight(skater: Skater, default: float) -> float:
    if skater.es_seconds >= 6 * 60:
        return skater.es_seconds
    return default


def _groups(lines: list[list[dict]], pairs: list[list[dict]], extra_defense: list[dict], skaters: list[Skater]) -> list[Group]:
    by_id = {skater.player_id: skater for skater in skaters}
    line_weights = []
    for index, line in enumerate(lines):
        default = FORWARD_SLOT[min(index, len(FORWARD_SLOT) - 1)]
        line_weights.append(sum(_weight(by_id[player["id"]], default) for player in line))
    pair_weights = []
    for index, pair in enumerate(pairs):
        default = DEFENSE_SLOT[min(index, len(DEFENSE_SLOT) - 1)]
        pair_weights.append(sum(_weight(by_id[player["id"]], default) for player in pair))

    use_extra = extra_defense and any(len(line) < 3 for line in lines)
    groups = []
    for line, line_weight in zip(lines, line_weights):
        short = len(line) < 3
        for pair, pair_weight in zip(pairs, pair_weights):
            players = [player["id"] for player in line + pair]
            if short and use_extra:
                players.append(extra_defense[0]["id"])
            players = tuple(dict.fromkeys(players))
            if len(players) < 4:
                continue
            groups.append(Group(players, line_weight * pair_weight, 42.0))
    if extra_defense and not use_extra and pairs:
        extra = extra_defense[0]
        bottom = pairs[-1]
        bottom_ids = [player["id"] for player in bottom]
        lighter = min(bottom_ids, key=lambda player_id: by_id[player_id].es_seconds)
        swapped = tuple(extra["id"] if player_id == lighter else player_id for player_id in bottom_ids)
        # The extra defenseman takes half of the bottom pair's shifts.
        for group in groups:
            if set(bottom_ids).issubset(group.players):
                group.seconds *= 0.5
                forwards = tuple(player_id for player_id in group.players if player_id not in set(bottom_ids))
                groups.append(Group(forwards + swapped, group.seconds, 42.0))
    groups.sort(key=lambda group: group.seconds, reverse=True)
    return groups


def _goalie(player: dict, model: TeamModel, store: Store | None, through: str) -> Goalie:
    found = next((goalie for goalie in model.goalies if goalie.player_id == player["id"]), None)
    if found is not None and found.minutes > 0:
        return found
    if store is not None and through:
        borrowed = borrow_goalie(store, player, through)
        if borrowed:
            return borrowed
    if found is not None:
        return found
    return Goalie(player["id"], player["name"], player["jersey"], player.get("headshot") or "", LEAGUE_SV, 58.0, True)


def _prior_skater(player: dict) -> Skater:
    per_sec, shoot = _finish_rates(0, 0, 0)
    defense = player["position"] == "D"
    return Skater(
        player_id=player["id"],
        name=player["name"],
        jersey=player["jersey"],
        position=player["position"],
        headshot=player["headshot"],
        shots_per_sec=per_sec,
        shoot_pct=shoot,
        assists_per_60=0.45 if defense else 0.9,
        hits_per_60=1.6 if defense else 1.2,
        blocks_per_60=2.4 if defense else 0.6,
        es_seconds=0.0,
        pp_seconds=0.0,
        sh_seconds=0.0,
    )
