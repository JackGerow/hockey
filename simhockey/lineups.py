"""Tonight's lines and starting goalies from the NHL.com projections article.

The stats API has no lineup feed. The daily story publishes a NewsArticle
JSON-LD block whose articleBody is the lines, scratches, and goalies. Player
shot and save rates stay on the shift-chart model. This only replaces who
shares the ice and which goalie starts.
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

ARTICLE_URL = "https://www.nhl.com/news/nhl-lineup-projections-2026-27-season"
LINE_SPLIT = re.compile(r"\s*(?:--|–|—)\s*")
GAME_HEADER = re.compile(
    r"([A-Z][A-Z .'\-]+?)\s+\(\d+-\d+-\d+\)\s+at\s+([A-Z][A-Z .'\-]+?)\s+\(\d+-\d+-\d+\)"
)
LINEUP_HEADER = re.compile(r"\*\*(.+?) projected lineup\s*\*\*", re.IGNORECASE)
FORWARD_SLOT = (16 * 60, 14 * 60, 12 * 60, 9 * 60, 8 * 60)
DEFENSE_SLOT = (20 * 60, 17 * 60, 14 * 60, 12 * 60)


@dataclass
class TeamLineup:
    label: str
    rows: list[list[str]]
    scratched: list[str] = field(default_factory=list)
    injured: list[str] = field(default_factory=list)


@dataclass
class ProjectedGame:
    away: str
    home: str
    teams: dict[str, TeamLineup]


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


def fetch_article() -> str:
    request = urllib.request.Request(ARTICLE_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        page = response.read().decode("utf-8", "replace")
    for raw in re.findall(r'<script type="application/ld&#x2B;json">(.*?)</script>', page, re.S):
        payload = json.loads(html.unescape(raw))
        if isinstance(payload, dict) and payload.get("@type") == "NewsArticle" and payload.get("articleBody"):
            return str(payload["articleBody"])
    raise ValueError("The lineup article has no NewsArticle body.")


def parse_article(body: str) -> list[ProjectedGame]:
    text = body.replace("\xa0", " ")
    headers = list(GAME_HEADER.finditer(text))
    games = []
    for index, header in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        chunk = text[header.end() : end]
        away = _title(header.group(1))
        home = _title(header.group(2))
        teams = _team_blocks(chunk)
        games.append(ProjectedGame(away, home, teams))
    return games


def match_slate(slate, games: list[ProjectedGame]) -> dict[str, TeamLineup]:
    """Map a slate team abbrev to the lineup for that matchup."""
    found: dict[str, TeamLineup] = {}
    for game in slate:
        for projected in games:
            away_name = game.nickname.get(game.away, "")
            home_name = game.nickname.get(game.home, "")
            if norm(projected.away) != norm(away_name) or norm(projected.home) != norm(home_name):
                continue
            away = projected.teams.get(norm(projected.away))
            home = projected.teams.get(norm(projected.home))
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
    for row in lineup.rows:
        unit = []
        for name in row:
            player = _match(name, roster) or _match(name, [person for people in rosters.values() for person in people], fuzzy=False)
            if not player:
                player = _search_player(name, model.abbrev)
                if player:
                    extras[player["id"]] = player
            if not player:
                missing.append(name)
                continue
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

    chart_group = _heaviest(model)
    chart_groups = len(model.groups)
    goalie_before = model.goalie.name
    save_before = model.goalie.save_pct

    dressed_ids = [player["id"] for unit in lines + pairs for player in unit]
    dressed_ids.extend(player["id"] for player in extra_defense)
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
    starter = _goalie(goalie_rows[0], model, store, through)
    for goalie in model.goalies:
        goalie.starter = goalie.player_id == starter.player_id
    starter.starter = True

    model.skaters = skaters
    model.groups = groups
    model.script = _script(groups, {skater.player_id: skater.es_seconds for skater in skaters}, model.es_budget)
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
    )


def _title(value: str) -> str:
    return " ".join(part.capitalize() for part in value.strip(" *#").split())


def _team_blocks(chunk: str) -> dict[str, TeamLineup]:
    markers = list(LINEUP_HEADER.finditer(chunk))
    teams = {}
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(chunk)
        block = chunk[marker.end() : end]
        status = re.search(r"\*\*Status report\*\*", block, re.IGNORECASE)
        if status:
            block = block[: status.start()]
        label = marker.group(1).strip()
        rows, scratched, injured = _rows(block)
        teams[norm(label)] = TeamLineup(label, rows, scratched, injured)
    return teams


def _rows(block: str) -> tuple[list[list[str]], list[str], list[str]]:
    rows = []
    scratched: list[str] = []
    injured: list[str] = []
    for raw in block.splitlines():
        line = raw.strip()
        if not line:
            continue
        scratch = re.search(r"scratched:\**\s*(.+)$", line, re.IGNORECASE)
        if scratch:
            scratched = _names(scratch.group(1))
            continue
        hurt = re.search(r"injured:\**\s*(.+)$", line, re.IGNORECASE)
        if hurt:
            injured = _names(hurt.group(1))
            continue
        if line.startswith("**"):
            continue
        cleaned = line.strip("*").strip()
        parts = [part.strip(" *") for part in LINE_SPLIT.split(cleaned) if part.strip(" *")]
        if parts and all(re.search(r"[A-Za-z]", part) for part in parts):
            rows.append(parts)
    return rows, scratched, injured


def _names(value: str) -> list[str]:
    cleaned = value.replace("*", "").strip()
    if not cleaned or cleaned.lower() == "none":
        return []
    found = []
    for part in cleaned.split(","):
        name = re.sub(r"\([^)]*\)", "", part).strip()
        if name and name.lower() != "none":
            found.append(name)
    return found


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


def _match(name: str, roster: list[dict], fuzzy: bool = True) -> dict | None:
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
    narrowed = [player for player in hits if norm(player["name"]).startswith(first[:1])]
    if len(narrowed) == 1:
        return narrowed[0]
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
