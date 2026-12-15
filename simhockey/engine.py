"""Ten thousand game simulations, one game at a time.

Each sim puts skaters on the ice for their own minutes, including the power
play and the penalty kill. A shot uses how that player has shot with the
teammates and opponents who are out there. The goalie's save percentage
decides the finish.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from simhockey.matchups import OnIceBook, load_book, shot_multiplier, shot_rate, usage_multiplier
from simhockey.model import LEAGUE_SV, Goalie, Skater, TeamModel

ASSISTS_PER_GOAL = 1.55
PP_SH = 0.155
HOME_SHOT = 1.05


@dataclass
class Side:
    abbrev: str
    skaters: list[Skater]
    script: list[tuple[float, tuple[int, ...]]]
    pp: tuple[int, ...]
    goalie: Goalie
    shot_scale: float
    pp_lambda: float
    es_per_min: float


@dataclass
class SimBatch:
    home_score: np.ndarray
    away_score: np.ndarray
    goals: dict[str, np.ndarray]
    assists: dict[str, np.ndarray]
    sog: dict[str, np.ndarray]
    hits: dict[str, np.ndarray]
    blocks: dict[str, np.ndarray]
    toi: dict[str, np.ndarray]
    home_goalie_sa: np.ndarray
    away_goalie_sa: np.ndarray
    home_goalie_ga: np.ndarray
    away_goalie_ga: np.ndarray
    home_goalie_min: np.ndarray
    away_goalie_min: np.ndarray


@dataclass
class Filmed:
    home_score: int
    away_score: int
    goals: dict[str, float] = field(default_factory=dict)
    assists: dict[str, float] = field(default_factory=dict)
    sog: dict[str, float] = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)


def finish_prob(shoot_pct: float, save_pct: float) -> float:
    base = shoot_pct * (1.0 - save_pct) / (1.0 - LEAGUE_SV)
    return min(0.4, max(0.02, base))


def _merge(home: list[tuple[float, tuple[int, ...]]], away: list[tuple[float, tuple[int, ...]]]) -> list[tuple]:
    if not home or not away:
        return []
    hi = ai = 0
    hrem, arem = home[0][0], away[0][0]
    segments = []
    while hi < len(home) and ai < len(away):
        step = min(hrem, arem)
        if step > 0.05:
            segments.append((step, home[hi][1], away[ai][1]))
        hrem -= step
        arem -= step
        if hrem <= 0.05:
            hi += 1
            if hi < len(home):
                hrem = home[hi][0]
        if arem <= 0.05:
            ai += 1
            if ai < len(away):
                arem = away[ai][0]
    return segments


def _expected(script: list[tuple[float, tuple[int, ...]]], skaters: list[Skater], save_pct: float, scale: float) -> float:
    total = 0.0
    by_id = {skater.player_id: skater for skater in skaters}
    for duration, players in script:
        for player_id in players:
            skater = by_id.get(player_id)
            if not skater:
                continue
            shots = skater.shots_per_sec * scale * duration
            total += shots * finish_prob(skater.shoot_pct, save_pct)
    return total


def prepare(home: TeamModel, away: TeamModel) -> tuple[Side, Side, list]:
    home_target = 0.5 * (home.es_gf + away.es_ga)
    away_target = 0.5 * (away.es_gf + home.es_ga)
    home_base = _expected(home.script, home.skaters, away.goalie.save_pct, 1.0) or home_target or 1.0
    away_base = _expected(away.script, away.skaters, home.goalie.save_pct, 1.0) or away_target or 1.0

    def scale(target: float, base: float, home_ice: float = 1.0) -> float:
        if base < 0.4 or target <= 0:
            return home_ice
        return min(2.2, max(0.55, home_ice * target / base))

    home_side = Side(
        home.abbrev,
        home.skaters,
        home.script,
        tuple(player_id for player_id in home.pp_ids if any(skater.player_id == player_id for skater in home.skaters)),
        home.goalie,
        scale(home_target, home_base, HOME_SHOT),
        0.5 * (home.pp_for + away.pp_against),
        home.es_gf / 60.0,
    )
    away_side = Side(
        away.abbrev,
        away.skaters,
        away.script,
        tuple(player_id for player_id in away.pp_ids if any(skater.player_id == player_id for skater in away.skaters)),
        away.goalie,
        scale(away_target, away_base),
        0.5 * (away.pp_for + home.pp_against),
        away.es_gf / 60.0,
    )
    return home_side, away_side, _merge(home.script, away.script)


def _lookup(side: Side) -> dict[int, Skater]:
    return {skater.player_id: skater for skater in side.skaters}


def _zero(ids: list[int], n: int) -> dict[str, np.ndarray]:
    return {str(player_id): np.zeros(n, dtype=np.float32) for player_id in ids}


def _toi(side: Side) -> dict[str, float]:
    seconds: dict[int, float] = {skater.player_id: skater.pp_seconds + skater.sh_seconds for skater in side.skaters}
    for duration, players in side.script:
        for player_id in players:
            seconds[player_id] = seconds.get(player_id, 0.0) + duration
    minutes = {str(player_id): value / 60.0 for player_id, value in seconds.items()}
    for skater in side.skaters:
        if skater.minutes > 0:
            minutes[str(skater.player_id)] = skater.minutes
    return minutes


def _pp_arrays(rng: np.random.Generator, side: Side, save_pct: float, n: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    goals = {str(player_id): np.zeros(n, dtype=np.float32) for player_id in side.pp}
    shots = {str(player_id): np.zeros(n, dtype=np.float32) for player_id in side.pp}
    if not side.pp or side.pp_lambda <= 0:
        return goals, shots, np.zeros(n, dtype=np.float32)
    by_id = _lookup(side)
    weights = np.array([max(0.05, by_id[player_id].shots_per_sec) if player_id in by_id else 0.05 for player_id in side.pp])
    weights = weights / weights.sum()
    chance = min(0.35, max(0.05, PP_SH * (1.0 - save_pct) / (1.0 - LEAGUE_SV)))
    total_goals = np.zeros(n, dtype=np.float32)
    for player_id, weight in zip(side.pp, weights):
        shot_n = rng.poisson(side.pp_lambda * float(weight) / chance, size=n).astype(np.int16)
        goal_n = rng.binomial(shot_n, chance).astype(np.float32)
        shots[str(player_id)] += shot_n
        goals[str(player_id)] += goal_n
        total_goals += goal_n
    return goals, shots, total_goals


def _assist(goals: np.ndarray, players: tuple[int, ...], rate: dict[int, float]) -> dict[str, np.ndarray]:
    credited = {str(player_id): np.zeros(goals.shape[0], dtype=np.float32) for player_id in players}
    if goals.ndim != 2 or goals.shape[1] == 0:
        return credited
    weights = np.array([max(0.05, rate.get(player_id, 0.05)) for player_id in players], dtype=np.float32)
    weights = weights / weights.sum()
    others = goals.sum(axis=1, keepdims=True) - goals
    share = others * (ASSISTS_PER_GOAL * weights)
    for column, player_id in enumerate(players):
        credited[str(player_id)] += share[:, column]
    return credited


SLOT = 30
N_SLOTS = 3600 // SLOT
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def _defense_ids(model: TeamModel) -> set[int]:
    return {skater.player_id for skater in model.skaters if skater.position == "D"}


def _targets(model: TeamModel) -> dict[int, float]:
    found = {}
    for skater in model.skaters:
        total = skater.minutes * 60.0 if skater.minutes > 0 else skater.es_seconds + skater.pp_seconds + skater.sh_seconds
        found[skater.player_id] = max(0.0, total)
    return found


def _five(model: TeamModel, prefer) -> tuple[int, ...]:
    chosen = [player_id for player_id in prefer if any(skater.player_id == player_id for skater in model.skaters)]
    if len(chosen) >= 5:
        return tuple(chosen[:5])
    rest = sorted(model.skaters, key=lambda skater: skater.pp_seconds, reverse=True)
    for skater in rest:
        if skater.player_id not in chosen:
            chosen.append(skater.player_id)
        if len(chosen) == 5:
            break
    return tuple(chosen[:5])


def _pk(model: TeamModel) -> tuple[int, ...]:
    forwards = sorted((skater for skater in model.skaters if skater.position != "D"), key=lambda skater: skater.sh_seconds, reverse=True)
    defense = sorted((skater for skater in model.skaters if skater.position == "D"), key=lambda skater: skater.sh_seconds, reverse=True)
    chosen = [skater.player_id for skater in list(forwards[:2]) + list(defense[:2])]
    for skater in forwards[2:] + defense[2:]:
        if len(chosen) >= 4:
            break
        if skater.player_id not in chosen:
            chosen.append(skater.player_id)
    return tuple(chosen[:4])


def _ev_units(model: TeamModel) -> list[tuple[int, ...]]:
    units = []
    weights = []
    for group in model.groups:
        players = tuple(dict.fromkeys(group.players))
        if len(players) == 5 and all(any(skater.player_id == player_id for skater in model.skaters) for player_id in players):
            units.append(players)
            weights.append(max(1.0, group.seconds))
    if units:
        total = sum(weights)
        sequence = []
        owing = [0.0] * len(units)
        for _ in range(24):
            owing = [have + weight for have, weight in zip(owing, weights)]
            pick = max(range(len(units)), key=lambda index: owing[index])
            owing[pick] -= total
            sequence.append(units[pick])
        return sequence
    fallback = _five(model, model.pp_ids)
    return [fallback] if len(fallback) == 5 else []


def _special_marks(rng: np.random.Generator, home_seconds: float, away_seconds: float) -> list[str]:
    marks = ["ev"] * N_SLOTS
    used: set[int] = set()

    def place(count: int, label: str) -> None:
        placed = 0
        tries = 0
        width = max(1, 120 // SLOT)
        while placed < count and tries < 30:
            tries += 1
            start = int(rng.integers(0, max(1, N_SLOTS - width)))
            window = range(start, start + width)
            if any(index in used for index in window):
                continue
            for index in window:
                marks[index] = label
                used.add(index)
            placed += 1

    place(int(rng.poisson(max(0.2, home_seconds / 120.0))), "home_pp")
    place(int(rng.poisson(max(0.2, away_seconds / 120.0))), "away_pp")
    return marks


def _team_special_seconds(model: TeamModel) -> float:
    if not model.skaters:
        return 240.0
    power = sum(skater.pp_seconds for skater in model.skaters) / 5.0
    kill = sum(skater.sh_seconds for skater in model.skaters) / 4.0
    return min(420.0, max(120.0, 0.5 * (power + kill)))


def _fit(plan: list[list[int]], targets: dict[int, float], defense: set[int]) -> None:
    """Scale minute targets onto the slots that exist, then swap until they fit."""
    forward_slots = sum(1 for group in plan for player_id in group if player_id not in defense)
    defense_slots = sum(1 for group in plan for player_id in group if player_id in defense)
    forward_want = sum(seconds for player_id, seconds in targets.items() if player_id not in defense) or 1.0
    defense_want = sum(seconds for player_id, seconds in targets.items() if player_id in defense) or 1.0
    scaled = {}
    for player_id, seconds in targets.items():
        budget = defense_slots * SLOT / defense_want if player_id in defense else forward_slots * SLOT / forward_want
        scaled[player_id] = seconds * budget
    want = {player_id: min(len(plan), int(round(seconds / SLOT))) for player_id, seconds in scaled.items()}
    counts: dict[int, int] = {}
    where: dict[int, list[int]] = {}
    for index, group in enumerate(plan):
        for player_id in group:
            counts[player_id] = counts.get(player_id, 0) + 1
            where.setdefault(player_id, []).append(index)
    for player_id in want:
        counts.setdefault(player_id, 0)
        where.setdefault(player_id, [])
    stuck: set[int] = set()
    for _ in range(len(plan) * 2):
        short = max(
            (player_id for player_id in want if player_id not in stuck),
            key=lambda player_id: want[player_id] - counts.get(player_id, 0),
            default=None,
        )
        if short is None or want[short] - counts.get(short, 0) <= 0:
            break
        short_d = short in defense
        donors = sorted(
            (player_id for player_id in counts if player_id != short and (player_id in defense) == short_d),
            key=lambda player_id: counts[player_id] - want.get(player_id, 0),
            reverse=True,
        )
        swapped = False
        for donor in donors:
            if counts[donor] - want.get(donor, 0) <= 0:
                break
            slot = next((index for index in where[donor] if short not in plan[index]), None)
            if slot is None:
                continue
            plan[slot] = [short if player_id == donor else player_id for player_id in plan[slot]]
            counts[donor] -= 1
            counts[short] += 1
            where[donor].remove(slot)
            where[short].append(slot)
            swapped = True
            break
        if not swapped:
            stuck.add(short)


def _plan(model: TeamModel, marks: list[str], side: str, rng: np.random.Generator) -> list[list[int]]:
    """Who is on the ice for each 30-second slice. Penalties use the special-teams units."""
    pp = list(_five(model, model.pp_ids))
    pk = list(_pk(model))
    cycle = _ev_units(model)
    if not cycle and pp:
        cycle = [tuple(pp)]
    offset = int(rng.integers(0, max(1, len(cycle))))
    ev_index = 0
    plan: list[list[int]] = []
    for mark in marks:
        if mark == f"{side}_pp" and len(pp) >= 4:
            plan.append(list(pp[:5]))
        elif mark not in {"ev", f"{side}_pp"} and len(pk) >= 4:
            plan.append(list(pk[:4]))
        elif cycle:
            plan.append(list(cycle[(offset + ev_index) % len(cycle)]))
            ev_index += 1
        elif pp:
            plan.append(list(pp[:5]))
        else:
            plan.append([])
    _fit(plan, _targets(model), _defense_ids(model))
    return plan


def _profile(
    book: OnIceBook,
    offense: list[int],
    defense: list[int],
    strength: str,
    rates: dict[int, Skater],
    save: float,
    positions: dict[int, str],
) -> list[tuple[int, float, float]]:
    rows = []
    for player_id in offense:
        skater = rates.get(player_id)
        if skater is None:
            continue
        mates = [other for other in offense if other != player_id]
        rate = shot_rate(book, player_id, strength, skater.shots_per_sec)
        rate *= usage_multiplier(book, player_id, mates, defense, strength, positions)
        ev_finish = book.league_finish.get("ev") or 0.10
        strength_finish = (book.league_finish.get(strength) or ev_finish) / ev_finish
        finish = finish_prob(skater.shoot_pct, save) * strength_finish * shot_multiplier(book, player_id, mates, defense, strength, positions)
        rows.append((player_id, max(0.0, rate), min(0.45, max(0.02, finish))))
    return rows


def _choose(rng: np.random.Generator, weights: list[float]) -> int:
    total = sum(weights)
    if total <= 0:
        return 0
    mark = float(rng.random()) * total
    acc = 0.0
    for index, weight in enumerate(weights):
        acc += weight
        if acc >= mark:
            return index
    return len(weights) - 1


def _top3(model: TeamModel) -> list[int]:
    forwards = sorted((skater for skater in model.skaters if skater.position != "D"), key=lambda skater: skater.minutes or skater.es_seconds, reverse=True)
    defense = sorted((skater for skater in model.skaters if skater.position == "D"), key=lambda skater: skater.minutes or skater.es_seconds, reverse=True)
    chosen = [skater.player_id for skater in list(forwards[:2]) + list(defense[:1])]
    return chosen


def simulate_game(home: TeamModel, away: TeamModel, book: OnIceBook, seed: int, record: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    home_rates = {skater.player_id: skater for skater in home.skaters}
    away_rates = {skater.player_id: skater for skater in away.skaters}
    names = {skater.player_id: skater.name for skater in home.skaters + away.skaters}
    positions = {skater.player_id: skater.position for skater in home.skaters + away.skaters}
    marks = _special_marks(rng, _team_special_seconds(home), _team_special_seconds(away))
    home_plan = _plan(home, marks, "home", rng)
    away_plan = _plan(away, marks, "away", rng)
    goals: dict[int, int] = {}
    assists: dict[int, int] = {}
    sog: dict[int, int] = {}
    seconds = {skater.player_id: 0.0 for skater in home.skaters + away.skaters}
    home_score = away_score = 0
    home_sa = away_sa = 0
    home_ga = away_ga = 0
    events: list[dict] = []
    cache: dict[tuple, list[tuple[int, float, float]]] = {}

    def shoot(offense: list[int], defense: list[int], strength: str, rates: dict[int, Skater], save: float, home_offense: bool, elapsed: float) -> None:
        nonlocal home_score, away_score, home_sa, away_sa, home_ga, away_ga
        if not offense:
            return
        key = (tuple(offense), tuple(defense), strength, home_offense)
        profile = cache.get(key)
        if profile is None:
            profile = _profile(book, offense, defense, strength, rates, save, positions)
            cache[key] = profile
        if not profile:
            return
        scale = HOME_SHOT if home_offense else 1.0
        lam = sum(rate for _pid, rate, _finish in profile) * SLOT * scale
        taken = int(rng.poisson(lam)) if lam > 0 else 0
        if home_offense:
            away_sa += taken
        else:
            home_sa += taken
        weights = [rate for _pid, rate, _finish in profile]
        for _ in range(taken):
            row = profile[_choose(rng, weights)]
            player_id, _rate, chance = row
            sog[player_id] = sog.get(player_id, 0) + 1
            if float(rng.random()) >= chance:
                continue
            goals[player_id] = goals.get(player_id, 0) + 1
            if home_offense:
                home_score += 1
                away_ga += 1
            else:
                away_score += 1
                home_ga += 1
            mates = [other for other in offense if other != player_id]
            mate_w = [max(0.05, rates[other].assists_per_60) if other in rates else 0.05 for other in mates]
            assist_ids = []
            pool = list(zip(mates, mate_w))
            for _pick in range(2 if float(rng.random()) < 0.62 and len(pool) > 1 else 1):
                if not pool:
                    break
                index = _choose(rng, [weight for _pid, weight in pool])
                assist_ids.append(pool.pop(index)[0])
            for mate in assist_ids:
                assists[mate] = assists.get(mate, 0) + 1
            if record:
                elapsed_s = elapsed + float(rng.random()) * SLOT
                period = min(3, int(elapsed_s // 1200) + 1)
                remain = 1200 - (elapsed_s % 1200)
                events.append(
                    {
                        "period": period,
                        "clock": f"{int(remain // 60):02d}:{int(remain % 60):02d}",
                        "team": home.abbrev if home_offense else away.abbrev,
                        "scorer": names.get(player_id, "Goal"),
                        "assists": [names.get(mate, "") for mate in assist_ids if names.get(mate)],
                        "kind": "PP" if strength == "pp" else "SH" if strength == "pk" else "ES",
                    }
                )

    for index, mark in enumerate(marks):
        for player_id in home_plan[index] + away_plan[index]:
            seconds[player_id] = seconds.get(player_id, 0.0) + SLOT
        if mark == "home_pp":
            shoot(home_plan[index], away_plan[index], "pp", home_rates, away.goalie.save_pct, True, index * SLOT)
            shoot(away_plan[index], home_plan[index], "pk", away_rates, home.goalie.save_pct, False, index * SLOT)
        elif mark == "away_pp":
            shoot(away_plan[index], home_plan[index], "pp", away_rates, home.goalie.save_pct, False, index * SLOT)
            shoot(home_plan[index], away_plan[index], "pk", home_rates, away.goalie.save_pct, True, index * SLOT)
        else:
            shoot(home_plan[index], away_plan[index], "ev", home_rates, away.goalie.save_pct, True, index * SLOT)
            shoot(away_plan[index], home_plan[index], "ev", away_rates, home.goalie.save_pct, False, index * SLOT)

    home_gmin = 60.0
    away_gmin = 60.0
    if home_score != away_score and abs(home_score - away_score) <= 2 and float(rng.random()) < 0.55:
        if home_score > away_score:
            home_gmin = 58.5
            if float(rng.random()) < 0.22:
                away_score += 1
                if record:
                    events.append({"period": 3, "clock": "01:20", "team": away.abbrev, "scorer": "Empty net", "assists": [], "kind": "EN"})
        else:
            away_gmin = 58.5
            if float(rng.random()) < 0.22:
                home_score += 1
                if record:
                    events.append({"period": 3, "clock": "01:20", "team": home.abbrev, "scorer": "Empty net", "assists": [], "kind": "EN"})

    if home_score == away_score:
        home3 = _top3(home)
        away3 = _top3(away)
        for step in range(10):
            for player_id in home3 + away3:
                seconds[player_id] = seconds.get(player_id, 0.0) + SLOT
            before_h, before_a = home_score, away_score
            shoot(home3, away3, "ev", home_rates, away.goalie.save_pct, True, 3600 + step * SLOT)
            if home_score == before_h:
                shoot(away3, home3, "ev", away_rates, home.goalie.save_pct, False, 3600 + step * SLOT)
            home_gmin += SLOT / 60.0
            away_gmin += SLOT / 60.0
            if home_score != away_score:
                if record:
                    events.append(
                        {
                            "period": 4,
                            "clock": "OT",
                            "team": home.abbrev if home_score > away_score else away.abbrev,
                            "scorer": "Overtime",
                            "assists": [],
                            "kind": "OT",
                        }
                    )
                break
        if home_score == away_score:
            edge = min(0.65, max(0.35, 0.5 + (home.goalie.save_pct - away.goalie.save_pct) * 4.0))
            if float(rng.random()) < edge:
                home_score += 1
                winner = home.abbrev
            else:
                away_score += 1
                winner = away.abbrev
            if record:
                events.append({"period": 5, "clock": "SO", "team": winner, "scorer": "Shootout", "assists": [], "kind": "SO"})

    hits = {}
    blocks = {}
    for skater in home.skaters + away.skaters:
        played = seconds.get(skater.player_id, 0.0) / 60.0
        if played <= 0:
            continue
        hits[skater.player_id] = int(rng.poisson(skater.hits_per_60 * played / 60.0))
        blocks[skater.player_id] = int(rng.poisson(skater.blocks_per_60 * played / 60.0))
    if record:
        events.sort(key=lambda event: (event["period"], -_clock_key(event["clock"])))
    return {
        "home_score": home_score,
        "away_score": away_score,
        "goals": goals,
        "assists": assists,
        "sog": sog,
        "hits": hits,
        "blocks": blocks,
        "seconds": seconds,
        "home_sa": home_sa,
        "away_sa": away_sa,
        "home_ga": home_ga,
        "away_ga": away_ga,
        "home_gmin": home_gmin,
        "away_gmin": away_gmin,
        "events": events,
    }



def simulate_many(home: TeamModel, away: TeamModel, n: int, seed: int, through: str = "") -> SimBatch:
    book = load_book(RAW, through)
    parent = np.random.default_rng(seed)
    seeds = parent.integers(0, 2_147_483_647, size=n, dtype=np.int64)
    ids = [skater.player_id for skater in home.skaters + away.skaters]
    goals = _zero(ids, n)
    assists = _zero(ids, n)
    sog = _zero(ids, n)
    hits = _zero(ids, n)
    blocks = _zero(ids, n)
    toi = {str(player_id): np.zeros(n, dtype=np.float32) for player_id in ids}
    home_score = np.zeros(n, dtype=np.int16)
    away_score = np.zeros(n, dtype=np.int16)
    home_sa = np.zeros(n, dtype=np.float32)
    away_sa = np.zeros(n, dtype=np.float32)
    home_ga = np.zeros(n, dtype=np.float32)
    away_ga = np.zeros(n, dtype=np.float32)
    home_min = np.zeros(n, dtype=np.float32)
    away_min = np.zeros(n, dtype=np.float32)
    label = f"{away.abbrev}@{home.abbrev}"
    for index, game_seed in enumerate(seeds):
        if index and index % 2000 == 0:
            print(f"  {label}  {index:,}/{n:,}", flush=True)
        game = simulate_game(home, away, book, int(game_seed))
        home_score[index] = game["home_score"]
        away_score[index] = game["away_score"]
        home_sa[index] = game["home_sa"]
        away_sa[index] = game["away_sa"]
        home_ga[index] = game["home_ga"]
        away_ga[index] = game["away_ga"]
        home_min[index] = game["home_gmin"]
        away_min[index] = game["away_gmin"]
        for player_id, count in game["goals"].items():
            key = str(player_id)
            if key in goals:
                goals[key][index] = count
        for player_id, count in game["assists"].items():
            key = str(player_id)
            if key in assists:
                assists[key][index] = count
        for player_id, count in game["sog"].items():
            key = str(player_id)
            if key in sog:
                sog[key][index] = count
        for player_id, count in game["hits"].items():
            key = str(player_id)
            if key in hits:
                hits[key][index] = count
        for player_id, count in game["blocks"].items():
            key = str(player_id)
            if key in blocks:
                blocks[key][index] = count
        for player_id, played in game["seconds"].items():
            key = str(player_id)
            if key in toi:
                toi[key][index] = played / 60.0
    return SimBatch(
        home_score=home_score,
        away_score=away_score,
        goals=goals,
        assists=assists,
        sog=sog,
        hits=hits,
        blocks=blocks,
        toi=toi,
        home_goalie_sa=home_sa,
        away_goalie_sa=away_sa,
        home_goalie_ga=home_ga,
        away_goalie_ga=away_ga,
        home_goalie_min=home_min,
        away_goalie_min=away_min,
    )


def simulate_one(home: TeamModel, away: TeamModel, seed: int, through: str = "") -> Filmed:
    book = load_book(RAW, through)
    game = simulate_game(home, away, book, seed, record=True)
    return Filmed(
        game["home_score"],
        game["away_score"],
        {str(player_id): float(count) for player_id, count in game["goals"].items()},
        {str(player_id): float(count) for player_id, count in game["assists"].items()},
        {str(player_id): float(count) for player_id, count in game["sog"].items()},
        game["events"],
    )

def _clock_key(value: str) -> int:
    if ":" not in value:
        return 0
    minutes, seconds = value.split(":")
    return int(minutes) * 60 + int(seconds)


def _poisson(rng: random.Random, lam: float) -> int:
    if lam <= 0:
        return 0
    # Knuth, fine for the small per-shift means used here.
    limit = math.exp(-lam)
    count = 0
    product = 1.0
    while product > limit:
        count += 1
        product *= rng.random()
    return count - 1


def _weighted_sample(rng: random.Random, players: list[int], weights: list[float], k: int) -> list[int]:
    pool = list(zip(players, weights))
    picked = []
    for _ in range(min(k, len(pool))):
        total = sum(weight for _, weight in pool)
        if total <= 0:
            break
        mark = rng.random() * total
        acc = 0.0
        choice = 0
        for index, (_, weight) in enumerate(pool):
            acc += weight
            if acc >= mark:
                choice = index
                break
        picked.append(pool.pop(choice)[0])
    return picked
