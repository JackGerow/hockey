#!/usr/bin/env python3
"""Download NHL stats, schedules, standings, box scores, play-by-play, and shift charts.

Writes raw JSON under data/raw. Safe to re-run: finished files for past seasons
are left in place, and the current season, live standings, active player pages,
and injury report are refreshed.

The default window is the current season and the two seasons before it.
Pass --seasons to pull a different set.

Sources (no API key):
  https://api-web.nhle.com/v1
      schedules, standings, rosters, player pages, box scores, play-by-play
  https://api.nhle.com/stats/rest/en
      skater, goalie, and team stat tables for regular season and playoffs,
      plus one shift chart per completed game
  https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries
      current injury status. The NHL feeds do not publish injuries.
  https://rotogrinders.com/lineups/nhl
      today's four forward lines, defensive pairs, starting goalie, and
      PP1 and PP2. The stats API has no lineup feed.

Season ids look like 20252026. Game ids from the schedule are
{startYear}{gameType}{number}, for example 2024020001.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB_BASE = "https://api-web.nhle.com/v1"
STATS_BASE = "https://api.nhle.com/stats/rest/en"
INJURY_URL = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries"
LINEUP_URL = "https://rotogrinders.com/lineups/nhl"
LINEUP_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "text/html",
    "Accept-Encoding": "gzip",
}
FINAL_STATES = {"OFF", "FINAL"}
PAGE_SIZE = 100
SHIFT_PAGE_SIZE = 500

# (group, report, sort field). Sort field keeps pages stable.
STAT_TABLES = [
    ("skater", "summary", "playerId"),
    ("skater", "realtime", "playerId"),
    ("skater", "timeonice", "playerId"),
    ("skater", "powerplay", "playerId"),
    ("skater", "penalties", "playerId"),
    ("skater", "faceoffpercentages", "playerId"),
    ("skater", "shottype", "playerId"),
    ("goalie", "summary", "playerId"),
    ("goalie", "advanced", "playerId"),
    ("goalie", "savesByStrength", "playerId"),
    ("team", "summary", "teamId"),
    ("team", "realtime", "teamId"),
    ("team", "powerplay", "teamId"),
    ("team", "penaltykill", "teamId"),
]
GAME_TYPES = (2, 3)  # regular season, playoffs

HEADERS = {
    "User-Agent": "hockey-1-pull/1.0 (personal NHL archive)",
    "Accept": "application/json",
    "Accept-Encoding": "gzip",
}

_LOG_LOCK = threading.Lock()


class NotFound(Exception):
    pass


class PermanentError(Exception):
    pass


def log(message: str) -> None:
    line = f"{datetime.now():%H:%M:%S} {message}"
    with _LOG_LOCK:
        print(line, flush=True)


def day(value: object) -> str | None:
    if not value:
        return None
    text = str(value)[:10]
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        return text
    return None


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    temporary.replace(path)


def saved(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def team_abbrev(row: dict) -> str | None:
    abbrev = row.get("teamAbbrev")
    if isinstance(abbrev, dict):
        abbrev = abbrev.get("default")
    if not abbrev:
        return None
    text = str(abbrev).strip()
    if not text or any(ch not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" for ch in text):
        return None
    return text


class RateLimiter:
    def __init__(self, requests_per_second: float) -> None:
        self.interval = 1.0 / requests_per_second
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delay = max(0.0, self._next - now)
            self._next = max(now, self._next) + self.interval
        if delay:
            time.sleep(delay)


class Client:
    def __init__(self, requests_per_second: float, retries: int = 6, timeout: float = 45) -> None:
        self.limiter = RateLimiter(requests_per_second)
        self.retries = retries
        self.timeout = timeout

    def get_json(self, url: str) -> dict:
        last_error: Exception | None = None
        for attempt in range(self.retries):
            self.limiter.wait()
            request = urllib.request.Request(url, headers=HEADERS)
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    raw = response.read()
                if raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                payload = json.loads(raw)
            except urllib.error.HTTPError as exc:
                detail = exc.read()[:300]
                if exc.code == 404:
                    raise NotFound(url) from exc
                if exc.code in {400, 422}:
                    raise PermanentError(f"HTTP {exc.code} for {url}: {detail!r}") from exc
                last_error = exc
                delay = _retry_delay(exc, attempt)
                time.sleep(delay)
                continue
            except (
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
                OSError,
                json.JSONDecodeError,
                gzip.BadGzipFile,
            ) as exc:
                last_error = exc
                time.sleep(min(30, 2**attempt))
                continue
            if not isinstance(payload, dict):
                raise PermanentError(f"Expected a JSON object from {url}")
            return payload
        raise PermanentError(f"{url} failed after {self.retries} tries: {last_error}")

    def get_text(self, url: str, headers: dict | None = None) -> str:
        last_error: Exception | None = None
        for attempt in range(self.retries):
            self.limiter.wait()
            request = urllib.request.Request(url, headers=headers or HEADERS)
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    raw = response.read()
                if raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                return raw.decode("utf-8", "replace")
            except urllib.error.HTTPError as exc:
                detail = exc.read()[:300]
                if exc.code == 404:
                    raise NotFound(url) from exc
                if exc.code in {400, 422}:
                    raise PermanentError(f"HTTP {exc.code} for {url}: {detail!r}") from exc
                last_error = exc
                time.sleep(_retry_delay(exc, attempt))
                continue
            except (
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
                OSError,
                gzip.BadGzipFile,
            ) as exc:
                last_error = exc
                time.sleep(min(30, 2**attempt))
                continue
        raise PermanentError(f"{url} failed after {self.retries} tries: {last_error}")


def _retry_delay(exc: urllib.error.HTTPError, attempt: int) -> float:
    if exc.code == 429:
        retry_after = exc.headers.get("Retry-After") if exc.headers else None
        if retry_after and retry_after.replace(".", "", 1).isdigit():
            return min(120.0, float(retry_after))
        return min(60.0, 5.0 * (attempt + 1))
    return min(30.0, float(2**attempt))


class Puller:
    def __init__(
        self,
        raw: Path,
        requests_per_second: float,
        workers: int,
        seasons: set[int] | None,
    ) -> None:
        self.raw = raw
        self.client = Client(requests_per_second)
        self.workers = workers
        self.seasons = seasons
        self.current_id: int | None = None
        self._fail_lock = threading.Lock()
        self.raw.mkdir(parents=True, exist_ok=True)

    def wanted(self, season_id: int) -> bool:
        return self.seasons is None or int(season_id) in self.seasons

    def is_current(self, season_id: int) -> bool:
        return self.current_id is not None and int(season_id) == self.current_id

    def fail(self, what: str, detail: object) -> None:
        record = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "what": what,
            "detail": str(detail),
        }
        with self._fail_lock:
            with (self.raw / "_failures.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        log(f"FAIL {what}: {detail}")

    def pool(self, label: str, fn, items: list) -> None:
        if not items:
            log(f"{label}: nothing to do")
            return
        errors = 0
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            futures = [executor.submit(fn, item) for item in items]
            for future in as_completed(futures):
                try:
                    result = future.result()
                except Exception as exc:
                    errors += 1
                    self.fail(label, exc)
                    continue
                if result == "error":
                    errors += 1
        log(f"{label}: {len(items) - errors} ok, {errors} failed")

    def paged(
        self,
        resource: str,
        cayenne: str | None,
        sort_property: str | None,
        limit: int = PAGE_SIZE,
    ) -> dict:
        rows: list = []
        total = 0
        start = 0
        while True:
            params: dict[str, str] = {"start": str(start), "limit": str(limit)}
            if cayenne:
                params["cayenneExp"] = cayenne
            if sort_property:
                params["sort"] = json.dumps(
                    [{"property": sort_property, "direction": "ASC"}],
                    separators=(",", ":"),
                )
            url = f"{STATS_BASE}/{resource}?{urllib.parse.urlencode(params)}"
            try:
                payload = self.client.get_json(url)
            except PermanentError:
                if sort_property:
                    return self.paged(resource, cayenne, None, limit=limit)
                raise
            total = int(payload.get("total") or 0)
            batch = payload.get("data") or []
            if not isinstance(batch, list):
                raise PermanentError(f"{resource} returned no data list")
            rows.extend(batch)
            if not batch or len(rows) >= total:
                break
            start += len(batch)
            if start > 200_000:
                break
        if len(rows) < total:
            raise PermanentError(f"{resource} {cayenne or ''} returned {len(rows)} of {total}")
        if len(rows) > total:
            rows = rows[:total]
        return {
            "resource": resource,
            "cayenneExp": cayenne,
            "total": total,
            "data": rows,
        }

    def pull_meta(self) -> list[dict]:
        log("meta: seasons, teams, franchises, standings index")
        seasons = self.paged("season", None, "id")
        teams = self.paged("team", None, "id")
        franchises = self.paged("franchise", None, "id")
        standings_index = self.client.get_json(f"{WEB_BASE}/standings-season")
        write_json(self.raw / "meta" / "seasons.json", seasons)
        write_json(self.raw / "meta" / "teams.json", teams)
        write_json(self.raw / "meta" / "franchises.json", franchises)
        write_json(self.raw / "meta" / "standings-seasons.json", standings_index)
        self.current_id = current_season_id(seasons["data"])
        log(f"meta: {seasons['total']} seasons, current is {self.current_id}")
        return seasons["data"]

    def pull_standings(self, standings_index: dict) -> None:
        log("standings: current table")
        write_json(self.raw / "standings" / "now.json", self.client.get_json(f"{WEB_BASE}/standings/now"))
        today = date.today().isoformat()
        jobs = []
        for entry in standings_index.get("seasons") or []:
            season_id = int(entry["id"])
            end = day(entry.get("standingsEnd"))
            if not self.wanted(season_id) or not end or end > today:
                continue
            path = self.raw / "standings" / f"{end}.json"
            if saved(path):
                continue
            jobs.append((season_id, end, path))

        def fetch(job: tuple[int, str, Path]) -> str:
            season_id, end, path = job
            try:
                write_json(path, self.client.get_json(f"{WEB_BASE}/standings/{end}"))
            except NotFound:
                self.fail(f"standings {season_id}", f"404 for {end}")
                return "error"
            except Exception as exc:
                self.fail(f"standings {season_id}", exc)
                return "error"
            return "ok"

        self.pool("standings", fetch, jobs)

    def pull_schedule(self, season_rows: list[dict]) -> None:
        jobs = [row for row in season_rows if self.wanted(int(row["id"]))]

        def fetch(row: dict) -> str:
            try:
                self._pull_one_schedule(row)
            except Exception as exc:
                self.fail(f"schedule {row.get('id')}", exc)
                return "error"
            return "ok"

        self.pool("schedule", fetch, jobs)

    def _pull_one_schedule(self, row: dict) -> None:
        season_id = int(row["id"])
        directory = self.raw / "schedule" / str(season_id)
        complete = directory / "_complete.json"
        week_files = list(directory.glob("????-??-??.json")) if directory.exists() else []
        refresh = self.is_current(season_id)
        if complete.exists() and week_files and not refresh:
            return
        start = day(row.get("preseasonStartdate") or row.get("startDate"))
        end = day(row.get("endDate") or row.get("regularSeasonEndDate"))
        if not start:
            raise PermanentError("season has no start date")
        directory.mkdir(parents=True, exist_ok=True)
        cursor = start
        seen: set[str] = set()
        game_ids: set[int] = set()
        weeks = 0
        finished = False
        while cursor and cursor not in seen and weeks < 70:
            seen.add(cursor)
            weeks += 1
            path = directory / f"{cursor}.json"
            payload = None
            if saved(path) and not refresh:
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    payload = None
            if payload is None:
                payload = self.client.get_json(f"{WEB_BASE}/schedule/{cursor}")
                write_json(path, payload)
            for game_day in payload.get("gameWeek") or []:
                for game in game_day.get("games") or []:
                    if game.get("season") == season_id and game.get("id") is not None:
                        game_ids.add(int(game["id"]))
            nxt = day(payload.get("nextStartDate"))
            if not nxt or nxt <= cursor or (end and nxt > end):
                finished = True
                break
            cursor = nxt
        if not finished:
            raise PermanentError(f"schedule walk stopped after {weeks} weeks at {cursor}")
        write_json(
            complete,
            {"seasonId": season_id, "weeks": weeks, "games": len(game_ids), "through": end},
        )
        log(f"schedule {season_id}: {len(game_ids)} games across {weeks} weeks")

    def pull_stats(self, season_rows: list[dict]) -> None:
        jobs = []
        for row in season_rows:
            season_id = int(row["id"])
            if not self.wanted(season_id):
                continue
            refresh = self.is_current(season_id)
            for group, report, sort_property in STAT_TABLES:
                for game_type in GAME_TYPES:
                    path = self.raw / "stats" / group / report / f"{season_id}-{game_type}.json"
                    rejected = path.with_name(path.name + ".missing")
                    if (saved(path) or rejected.exists()) and not refresh:
                        continue
                    cayenne = f"seasonId={season_id} and gameTypeId={game_type}"
                    jobs.append((f"{group}/{report}", cayenne, sort_property, path))

        def fetch(job: tuple[str, str, str, Path]) -> str:
            resource, cayenne, sort_property, path = job
            try:
                write_json(path, self.paged(resource, cayenne, sort_property))
            except PermanentError as exc:
                if "HTTP 400" in str(exc):
                    rejected = path.with_name(path.name + ".missing")
                    rejected.parent.mkdir(parents=True, exist_ok=True)
                    rejected.write_text(str(exc), encoding="utf-8")
                    return "ok"
                self.fail(f"stats {path.name} {resource}", exc)
                return "error"
            except Exception as exc:
                self.fail(f"stats {path.name} {resource}", exc)
                return "error"
            return "ok"

        log(f"stats: {len(jobs)} tables to fetch")
        self.pool("stats", fetch, jobs)

    def pull_rosters(self) -> None:
        jobs: list[tuple[str, str, Path, bool]] = []
        now_path = self.raw / "standings" / "now.json"
        if saved(now_path):
            now = json.loads(now_path.read_text(encoding="utf-8"))
            for abbrev in team_abbrevs(now):
                path = self.raw / "rosters" / "current" / f"{abbrev}.json"
                jobs.append((abbrev, f"{WEB_BASE}/roster/{abbrev}/current", path, True))

        index_path = self.raw / "meta" / "standings-seasons.json"
        if saved(index_path):
            index = json.loads(index_path.read_text(encoding="utf-8"))
            today = date.today().isoformat()
            for entry in index.get("seasons") or []:
                season_id = int(entry["id"])
                end = day(entry.get("standingsEnd"))
                if not self.wanted(season_id) or not end or end > today:
                    continue
                standings_path = self.raw / "standings" / f"{end}.json"
                if not saved(standings_path):
                    continue
                standings = json.loads(standings_path.read_text(encoding="utf-8"))
                refresh = self.is_current(season_id)
                for abbrev in team_abbrevs(standings):
                    path = self.raw / "rosters" / str(season_id) / f"{abbrev}.json"
                    missing = path.with_name(path.name + ".missing")
                    if saved(path) and not refresh:
                        continue
                    if missing.exists() and not refresh:
                        continue
                    jobs.append((abbrev, f"{WEB_BASE}/roster/{abbrev}/{season_id}", path, refresh))

        def fetch(job: tuple[str, str, Path, bool]) -> str:
            abbrev, url, path, refresh = job
            missing = path.with_name(path.name + ".missing")
            try:
                write_json(path, self.client.get_json(url))
                if missing.exists():
                    missing.unlink()
            except NotFound:
                if not refresh:
                    missing.parent.mkdir(parents=True, exist_ok=True)
                    missing.write_text("", encoding="utf-8")
                return "ok"
            except Exception as exc:
                self.fail(f"roster {url}", exc)
                return "error"
            return "ok"

        log(f"rosters: {len(jobs)} requests")
        self.pool("rosters", fetch, jobs)

    def pull_injuries(self) -> None:
        payload = self.client.get_json(INJURY_URL)
        write_json(self.raw / "injuries" / "espn.json", payload)
        teams = payload.get("injuries") or []
        count = sum(len(team.get("injuries") or []) for team in teams)
        log(f"injuries: {count} players on {len(teams)} team lists, dated {payload.get('timestamp')}")

    def pull_lineups(self) -> None:
        """Four forward lines, defensive pairs, the starter, and power-play units."""
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from simhockey.lineups import dump_lineups, parse_rotogrinders

        log("lineups: RotoGrinders lines, pairs, and goalies")
        page = self.client.get_text(LINEUP_URL, LINEUP_HEADERS)
        games = parse_rotogrinders(page)
        if not games:
            raise PermanentError("RotoGrinders returned no NHL lineups")
        payload = dump_lineups(games)
        payload["fetched"] = datetime.now().isoformat(timespec="seconds")
        write_json(self.raw / "lineups" / "projections.json", payload)
        teams = [team for game in games for team in game.teams.values()]
        complete = sum(1 for team in teams if len(team.lines) >= 4 and len(team.pairs) >= 3 and team.goalie)
        log(f"lineups: {len(games)} games, {complete} teams with four lines, three pairs, and a goalie")

    def pull_players(self) -> None:
        all_ids, current_ids = self._player_ids()
        jobs = []
        for player_id in sorted(all_ids):
            path = self.raw / "players" / f"{player_id}.json"
            missing = path.with_suffix(".missing")
            refresh = player_id in current_ids
            if saved(path) and not refresh:
                continue
            if missing.exists() and not refresh:
                continue
            jobs.append(player_id)

        def fetch(player_id: int) -> str:
            path = self.raw / "players" / f"{player_id}.json"
            missing = path.with_suffix(".missing")
            url = f"{WEB_BASE}/player/{player_id}/landing"
            try:
                write_json(path, self.client.get_json(url))
                if missing.exists():
                    missing.unlink()
            except NotFound:
                if player_id not in current_ids:
                    missing.parent.mkdir(parents=True, exist_ok=True)
                    missing.write_text("", encoding="utf-8")
                return "ok"
            except Exception as exc:
                self.fail(f"player {player_id}", exc)
                return "error"
            return "ok"

        log(f"players: {len(jobs)} profiles to fetch ({len(all_ids)} known, {len(current_ids)} current)")
        self.pool("players", fetch, jobs)

    def _player_ids(self) -> tuple[set[int], set[int]]:
        all_ids: set[int] = set()
        current_ids: set[int] = set()
        for group in ("skater", "goalie"):
            folder = self.raw / "stats" / group / "summary"
            if not folder.exists():
                continue
            for path in folder.glob("*.json"):
                season_text, _, _game_type = path.stem.partition("-")
                if not season_text.isdigit():
                    continue
                season_id = int(season_text)
                if not self.wanted(season_id):
                    continue
                payload = json.loads(path.read_text(encoding="utf-8"))
                for row in payload.get("data") or []:
                    player_id = row.get("playerId")
                    if not player_id:
                        continue
                    all_ids.add(int(player_id))
                    if self.is_current(season_id):
                        current_ids.add(int(player_id))
        return all_ids, current_ids

    def pull_games(self) -> None:
        games = self._games()
        pending = []
        for game_id, season_id, state in games:
            if state not in FINAL_STATES:
                continue
            season = str(season_id)
            gid = str(game_id)
            box = self.raw / "boxscore" / season / f"{gid}.json"
            pbp = self.raw / "play-by-play" / season / f"{gid}.json"
            shifts = self.raw / "shifts" / season / f"{gid}.json"
            box_missing = box.with_name(box.name + ".missing")
            pbp_missing = pbp.with_name(pbp.name + ".missing")
            shifts_missing = shifts.with_name(shifts.name + ".missing")
            need_box = not saved(box) and not box_missing.exists()
            need_pbp = not saved(pbp) and not pbp_missing.exists()
            need_shifts = not saved(shifts) and not shifts_missing.exists()
            if need_box or need_pbp or need_shifts:
                pending.append((gid, season, need_box, need_pbp, need_shifts))
        log(f"games: {len(pending)} completed games still need a box score, play-by-play, or shift chart")
        counter = {"done": 0}
        counter_lock = threading.Lock()
        started = time.monotonic()
        total = len(pending)

        def fetch(job: tuple[str, str, bool, bool, bool]) -> str:
            gid, season, need_box, need_pbp, need_shifts = job
            status = "ok"
            if need_box and not self._save_game_file(
                f"{WEB_BASE}/gamecenter/{gid}/boxscore",
                self.raw / "boxscore" / season / f"{gid}.json",
            ):
                status = "error"
            if need_pbp and not self._save_game_file(
                f"{WEB_BASE}/gamecenter/{gid}/play-by-play",
                self.raw / "play-by-play" / season / f"{gid}.json",
            ):
                status = "error"
            if need_shifts and not self._save_shift_chart(
                gid,
                self.raw / "shifts" / season / f"{gid}.json",
            ):
                status = "error"
            with counter_lock:
                counter["done"] += 1
                done = counter["done"]
                if done == total or done % 250 == 0:
                    elapsed = max(time.monotonic() - started, 0.001)
                    rate = done / elapsed
                    left = (total - done) / rate if rate else 0
                    log(f"games {done}/{total} ({rate:.1f}/s, about {left / 60:.0f} min left)")
                    (self.raw / "_progress.txt").write_text(
                        f"games {done}/{total} at {datetime.now().isoformat(timespec='seconds')}\n",
                        encoding="utf-8",
                    )
            return status

        self.pool("games", fetch, pending)

    def _save_game_file(self, url: str, path: Path) -> bool:
        missing = path.with_name(path.name + ".missing")
        try:
            write_json(path, self.client.get_json(url))
        except NotFound:
            missing.parent.mkdir(parents=True, exist_ok=True)
            missing.write_text("", encoding="utf-8")
            return True
        except Exception as exc:
            self.fail(url, exc)
            return False
        if missing.exists():
            missing.unlink()
        return True

    def _save_shift_chart(self, game_id: str, path: Path) -> bool:
        missing = path.with_name(path.name + ".missing")
        try:
            payload = self.paged("shiftcharts", f"gameId={game_id}", "id", limit=SHIFT_PAGE_SIZE)
            write_json(path, payload)
        except NotFound:
            missing.parent.mkdir(parents=True, exist_ok=True)
            missing.write_text("", encoding="utf-8")
            return True
        except Exception as exc:
            self.fail(f"shifts {game_id}", exc)
            return False
        if missing.exists():
            missing.unlink()
        return True

    def _games(self) -> list[tuple[int, int, str | None]]:
        found: dict[int, tuple[int, int, str | None]] = {}
        schedule_root = self.raw / "schedule"
        if not schedule_root.exists():
            return []
        for directory in schedule_root.iterdir():
            if not directory.is_dir() or not directory.name.isdigit():
                continue
            if not self.wanted(int(directory.name)):
                continue
            for path in directory.glob("????-??-??.json"):
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    self.fail(str(path), exc)
                    continue
                for game_day in payload.get("gameWeek") or []:
                    for game in game_day.get("games") or []:
                        game_id = game.get("id")
                        season_id = game.get("season")
                        if game_id is None or season_id is None:
                            continue
                        found[int(game_id)] = (int(game_id), int(season_id), game.get("gameState"))
        return list(found.values())


def team_abbrevs(standings: dict) -> list[str]:
    abbrevs = []
    for row in standings.get("standings") or []:
        abbrev = team_abbrev(row)
        if abbrev:
            abbrevs.append(abbrev)
    return abbrevs


def current_season_id(season_rows: list[dict]) -> int:
    today = date.today().isoformat()
    for row in season_rows:
        start = day(row.get("preseasonStartdate") or row.get("startDate"))
        end = day(row.get("endDate") or row.get("regularSeasonEndDate"))
        if start and end and start <= today <= end:
            return int(row["id"])
    return max(int(row["id"]) for row in season_rows)


def recent_season_ids(season_rows: list[dict], current_id: int, prior: int) -> set[int]:
    ids = sorted({int(row["id"]) for row in season_rows})
    if current_id not in ids:
        ids.append(current_id)
        ids.sort()
    index = ids.index(current_id)
    start = max(0, index - prior)
    return set(ids[start : index + 1])


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument(
        "--seasons",
        nargs="*",
        type=int,
        help="Season ids to pull (for example 20242025 20252026 20262027). "
        "Default is the current season and the two before it.",
    )
    parser.add_argument(
        "--prior-seasons",
        type=int,
        default=2,
        help="Seasons before the current one to include when --seasons is omitted. Default 2.",
    )
    parser.add_argument("--rps", type=float, default=12, help="Maximum requests per second. Default 12.")
    parser.add_argument("--workers", type=int, default=12, help="Concurrent downloads. Default 12.")
    parser.add_argument(
        "--skip-games",
        action="store_true",
        help="Skip box scores, play-by-play, and shift charts.",
    )
    parser.add_argument("--skip-players", action="store_true", help="Skip player landing pages.")
    args = parser.parse_args()
    if args.rps <= 0 or args.workers < 1:
        parser.error("--rps must be positive and --workers must be at least 1")
    if args.prior_seasons < 0:
        parser.error("--prior-seasons must be 0 or more")

    raw = args.data_dir if args.data_dir.is_absolute() else ROOT / args.data_dir
    seasons = set(args.seasons) if args.seasons else None
    puller = Puller(raw, args.rps, args.workers, seasons)
    log(f"writing to {raw}")

    season_rows = puller.pull_meta()
    if puller.seasons is None:
        puller.seasons = recent_season_ids(season_rows, puller.current_id, args.prior_seasons)
        chosen = ", ".join(str(season_id) for season_id in sorted(puller.seasons))
        log(f"seasons: {chosen} (current and {args.prior_seasons} prior)")
    standings_index = load_json(raw / "meta" / "standings-seasons.json")
    puller.pull_standings(standings_index)
    puller.pull_schedule(season_rows)
    puller.pull_stats(season_rows)
    puller.pull_rosters()
    try:
        puller.pull_injuries()
    except Exception as exc:
        puller.fail("injuries", exc)
    try:
        puller.pull_lineups()
    except Exception as exc:
        puller.fail("lineups", exc)
    if not args.skip_players:
        puller.pull_players()
    if not args.skip_games:
        puller.pull_games()
    log("done")


if __name__ == "__main__":
    main()
