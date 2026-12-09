"""Ten thousand game simulations.

Even strength walks the shift-chart groups. Each skater shoots at his recent
even-strength rate, and the goalie's save percentage decides the finish.
Power-play goals, an empty net, overtime, and a shootout are added on top so
the final score follows the same rules as a regular-season game.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np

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
    toi: dict[str, float]
    home_goalie_sa: np.ndarray
    away_goalie_sa: np.ndarray
    home_goalie_ga: np.ndarray
    away_goalie_ga: np.ndarray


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
    return {str(player_id): value / 60.0 for player_id, value in seconds.items()}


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


def simulate_many(home: TeamModel, away: TeamModel, n: int, seed: int) -> SimBatch:
    rng = np.random.default_rng(seed)
    home_side, away_side, segments = prepare(home, away)
    ids = [skater.player_id for skater in home.skaters + away.skaters]
    goals = _zero(ids, n)
    assists = _zero(ids, n)
    sog = _zero(ids, n)
    home_es = np.zeros(n, dtype=np.float32)
    away_es = np.zeros(n, dtype=np.float32)
    home_rates = _lookup(home_side)
    away_rates = _lookup(away_side)

    def shoot(side: Side, rates: dict[int, Skater], players: tuple[int, ...], save_pct: float, duration: float, into: np.ndarray) -> None:
        for player_id in players:
            skater = rates.get(player_id)
            if not skater:
                continue
            shot_n = rng.poisson(skater.shots_per_sec * side.shot_scale * duration, size=n).astype(np.int16)
            goal_n = rng.binomial(shot_n, finish_prob(skater.shoot_pct, save_pct)).astype(np.float32)
            sog[str(player_id)] += shot_n
            goals[str(player_id)] += goal_n
            into += goal_n

    # Segment goals are accumulated directly, then assists are assigned from the
    # on-ice mates using each skater's share of the group's goals.
    for duration, home_players, away_players in segments:
        before_h = {player_id: goals[str(player_id)].copy() for player_id in home_players}
        before_a = {player_id: goals[str(player_id)].copy() for player_id in away_players}
        shoot(home_side, home_rates, home_players, away.goalie.save_pct, duration, home_es)
        shoot(away_side, away_rates, away_players, home.goalie.save_pct, duration, away_es)
        home_seg = np.stack([goals[str(player_id)] - before_h[player_id] for player_id in home_players], axis=1)
        away_seg = np.stack([goals[str(player_id)] - before_a[player_id] for player_id in away_players], axis=1)
        for player_id, values in _assist(home_seg, home_players, {pid: home_rates[pid].assists_per_60 for pid in home_players if pid in home_rates}).items():
            assists[player_id] += values
        for player_id, values in _assist(away_seg, away_players, {pid: away_rates[pid].assists_per_60 for pid in away_players if pid in away_rates}).items():
            assists[player_id] += values

    home_pp_g, home_pp_s, home_pp_total = _pp_arrays(rng, home_side, away.goalie.save_pct, n)
    away_pp_g, away_pp_s, away_pp_total = _pp_arrays(rng, away_side, home.goalie.save_pct, n)
    for player_id, values in home_pp_g.items():
        goals[player_id] += values
    for player_id, values in away_pp_g.items():
        goals[player_id] += values
    for player_id, values in home_pp_s.items():
        sog[player_id] += values
    for player_id, values in away_pp_s.items():
        sog[player_id] += values
    if home_side.pp:
        matrix = np.stack([home_pp_g[str(player_id)] for player_id in home_side.pp], axis=1)
        for player_id, values in _assist(matrix, home_side.pp, {pid: home_rates[pid].assists_per_60 for pid in home_side.pp if pid in home_rates}).items():
            assists[player_id] += values
    if away_side.pp:
        matrix = np.stack([away_pp_g[str(player_id)] for player_id in away_side.pp], axis=1)
        for player_id, values in _assist(matrix, away_side.pp, {pid: away_rates[pid].assists_per_60 for pid in away_side.pp if pid in away_rates}).items():
            assists[player_id] += values

    home_score = home_es + home_pp_total
    away_score = away_es + away_pp_total
    home_ga = home_es + home_pp_total
    away_ga = away_es + away_pp_total
    # Empty net: a team down one or two with the goalie available adds a low-percentage chance.
    down_home = (home_score + 1 == away_score) | (home_score + 2 == away_score)
    down_away = (away_score + 1 == home_score) | (away_score + 2 == away_score)
    away_en = (rng.random(n) < 0.25) & down_home
    home_en = (rng.random(n) < 0.08) & down_home
    home_en2 = (rng.random(n) < 0.25) & down_away
    away_en2 = (rng.random(n) < 0.08) & down_away
    away_score = away_score + away_en.astype(np.float32) + away_en2.astype(np.float32)
    home_score = home_score + home_en.astype(np.float32) + home_en2.astype(np.float32)

    tied = home_score == away_score
    rh = max(0.02, home_side.es_per_min * 1.2)
    ra = max(0.02, away_side.es_per_min * 1.2)
    chance = 1.0 - math.exp(-(rh + ra) * 5.0)
    home_ot_p = chance * rh / (rh + ra)
    away_ot_p = chance * ra / (rh + ra)
    draw = rng.random(n)
    home_ot = tied & (draw < home_ot_p)
    away_ot = tied & (draw >= home_ot_p) & (draw < home_ot_p + away_ot_p)
    home_score = home_score + home_ot.astype(np.float32)
    away_score = away_score + away_ot.astype(np.float32)
    home_ga = home_ga + home_ot.astype(np.float32)
    away_ga = away_ga + away_ot.astype(np.float32)
    tied = home_score == away_score
    so_draw = rng.random(n)
    so_home = 0.5 + (home.goalie.save_pct - away.goalie.save_pct) * 4.0
    so_home = min(0.65, max(0.35, so_home))
    home_score = home_score + (tied & (so_draw < so_home)).astype(np.float32)
    away_score = away_score + (tied & (so_draw >= so_home)).astype(np.float32)

    hits = _zero(ids, n)
    blocks = _zero(ids, n)
    toi = {}
    toi.update(_toi(home_side))
    toi.update(_toi(away_side))
    for skater in home.skaters + away.skaters:
        key = str(skater.player_id)
        minutes = toi.get(key, 0.0)
        if minutes <= 0:
            continue
        hits[key] += rng.poisson(skater.hits_per_60 * minutes / 60.0, size=n)
        blocks[key] += rng.poisson(skater.blocks_per_60 * minutes / 60.0, size=n)

    return SimBatch(
        home_score=home_score,
        away_score=away_score,
        goals=goals,
        assists=assists,
        sog=sog,
        hits=hits,
        blocks=blocks,
        toi=toi,
        home_goalie_sa=_team_shots(away_side, sog, n),
        away_goalie_sa=_team_shots(home_side, sog, n),
        home_goalie_ga=away_ga,
        away_goalie_ga=home_ga,
    )


def _team_shots(side: Side, sog: dict[str, np.ndarray], n: int) -> np.ndarray:
    total = np.zeros(n, dtype=np.float32)
    for skater in side.skaters:
        total += sog.get(str(skater.player_id), 0)
    return total


def simulate_one(home: TeamModel, away: TeamModel, seed: int) -> Filmed:
    rng = random.Random(seed)
    home_side, away_side, segments = prepare(home, away)
    goals: dict[str, float] = {}
    assists: dict[str, float] = {}
    sog: dict[str, float] = {}
    events: list[dict] = []
    elapsed = 0.0

    def add_goal(side: Side, player_id: int, when: float, label: str) -> None:
        key = str(player_id)
        goals[key] = goals.get(key, 0.0) + 1
        mates = [pid for pid in side.pp if pid != player_id] if label == "PP" else []
        if label != "PP":
            mates = []
        names = {skater.player_id: skater for skater in side.skaters}
        period = min(3, int(when // 1200) + 1)
        remain = 1200 - (when % 1200)
        events.append(
            {
                "period": period,
                "clock": f"{int(remain // 60):02d}:{int(remain % 60):02d}",
                "team": side.abbrev,
                "scorer": names[player_id].name if player_id in names else label,
                "assists": [],
                "kind": label,
            }
        )

    home_goals = away_goals = 0
    for duration, home_players, away_players in segments:
        for side, players, save_pct, opp in (
            (home_side, home_players, away.goalie.save_pct, "home"),
            (away_side, away_players, home.goalie.save_pct, "away"),
        ):
            rates = _lookup(side)
            for player_id in players:
                skater = rates.get(player_id)
                if not skater:
                    continue
                shot_n = _poisson(rng, skater.shots_per_sec * side.shot_scale * duration)
                sog[str(player_id)] = sog.get(str(player_id), 0.0) + shot_n
                for _ in range(shot_n):
                    if rng.random() >= finish_prob(skater.shoot_pct, save_pct):
                        continue
                    add_goal(side, player_id, elapsed + rng.random() * duration, "ES")
                    mates = [pid for pid in players if pid != player_id and pid in rates]
                    weights = [max(0.05, rates[pid].assists_per_60) for pid in mates]
                    picks = _weighted_sample(rng, mates, weights, 2 if rng.random() < 0.62 else 1)
                    for mate in picks:
                        assists[str(mate)] = assists.get(str(mate), 0.0) + 1
                        events[-1]["assists"].append(rates[mate].name)
                    if opp == "home":
                        home_goals += 1
                    else:
                        away_goals += 1
        elapsed += duration

    def special(side: Side, save_pct: float, which: str) -> int:
        scored = 0
        if not side.pp or side.pp_lambda <= 0:
            return 0
        rates = _lookup(side)
        weights = [max(0.05, rates[pid].shots_per_sec) if pid in rates else 0.05 for pid in side.pp]
        chance = min(0.35, max(0.05, PP_SH * (1.0 - save_pct) / (1.0 - LEAGUE_SV)))
        shots = _poisson(rng, side.pp_lambda / chance)
        for _ in range(shots):
            scorer = _weighted_sample(rng, list(side.pp), weights, 1)
            if not scorer:
                continue
            player_id = scorer[0]
            sog[str(player_id)] = sog.get(str(player_id), 0.0) + 1
            if rng.random() >= chance:
                continue
            when = rng.random() * max(elapsed, 1.0)
            add_goal(side, player_id, when, "PP")
            mates = [pid for pid in side.pp if pid != player_id and pid in rates]
            mate_w = [max(0.05, rates[pid].assists_per_60) for pid in mates]
            for mate in _weighted_sample(rng, mates, mate_w, 1):
                assists[str(mate)] = assists.get(str(mate), 0.0) + 1
                events[-1]["assists"].append(rates[mate].name)
            scored += 1
        return scored

    home_goals += special(home_side, away.goalie.save_pct, "home")
    away_goals += special(away_side, home.goalie.save_pct, "away")
    if abs(home_goals - away_goals) in {1, 2}:
        leader_is_home = home_goals > away_goals
        if rng.random() < 0.25:
            if leader_is_home:
                home_goals += 1
                events.append({"period": 3, "clock": "01:12", "team": home.abbrev, "scorer": "Empty net", "assists": [], "kind": "EN"})
            else:
                away_goals += 1
                events.append({"period": 3, "clock": "01:12", "team": away.abbrev, "scorer": "Empty net", "assists": [], "kind": "EN"})
        if rng.random() < 0.08:
            if leader_is_home:
                away_goals += 1
            else:
                home_goals += 1
    if home_goals == away_goals:
        rh = max(0.02, home_side.es_per_min * 1.2)
        ra = max(0.02, away_side.es_per_min * 1.2)
        chance = 1.0 - math.exp(-(rh + ra) * 5.0)
        draw = rng.random()
        if draw < chance * rh / (rh + ra):
            home_goals += 1
            events.append({"period": 4, "clock": "OT", "team": home.abbrev, "scorer": "Overtime", "assists": [], "kind": "OT"})
        elif draw < chance:
            away_goals += 1
            events.append({"period": 4, "clock": "OT", "team": away.abbrev, "scorer": "Overtime", "assists": [], "kind": "OT"})
        else:
            so_home = min(0.65, max(0.35, 0.5 + (home.goalie.save_pct - away.goalie.save_pct) * 4.0))
            if rng.random() < so_home:
                home_goals += 1
                events.append({"period": 5, "clock": "SO", "team": home.abbrev, "scorer": "Shootout", "assists": [], "kind": "SO"})
            else:
                away_goals += 1
                events.append({"period": 5, "clock": "SO", "team": away.abbrev, "scorer": "Shootout", "assists": [], "kind": "SO"})
    events.sort(key=lambda event: (event["period"], -_clock_key(event["clock"])))
    return Filmed(home_goals, away_goals, goals, assists, sog, events)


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
