"""Historical prop lines from The Odds API: estimate, pull (resumable), flatten to CSV.

Layout on disk (raw responses are cached so no call is ever paid for twice):
  data/raw_odds/events/<game_date>.json          one event list per game day (1 credit)
  data/raw_odds/<snapshot>/<event_id>.json       prop odds for one game at one snapshot
  data/lines_<start>_<end>.csv                   the flattened table the backtest reads
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from zoneinfo import ZoneInfo

import pandas as pd

from . import config, espn
from .oddsapi import OddsApiError, OddsClient, OutOfBudget
from .util import team_nick

ET = ZoneInfo("America/New_York")
UTC = dt.timezone.utc


def _iso(t: dt.datetime) -> str:
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse(iso: str) -> dt.datetime:
    return dt.datetime.fromisoformat(iso.replace("Z", "+00:00"))


def window_games(start: str, end: str) -> pd.DataFrame:
    g, _ = espn.load()
    g = g[(g.game_date >= start) & (g.game_date <= end)].copy()
    g["key"] = [f"{team_nick(a)}@{team_nick(h)}" for a, h in zip(g.away_name, g.home_name)]
    return g.reset_index(drop=True)


def _events_file(day: str):
    return config.RAW_ODDS / "events" / f"{day}.json"


def _odds_file(snapshot: str, event_id: str):
    return config.RAW_ODDS / snapshot / f"{event_id}.json"


def _match_events(day: str, games_day: pd.DataFrame) -> tuple[list[dict], list[str]]:
    """Pair the cached Odds API event list for `day` with ESPN games. -> (matched, unmatched keys)"""
    events = json.loads(_events_file(day).read_text()).get("data", [])
    by_key = {f"{team_nick(e['away_team'])}@{team_nick(e['home_team'])}": e for e in events}
    matched, missing = [], []
    for r in games_day.itertuples():
        away, _, home = r.key.partition("@")
        # neutral-site games can be listed with home/away swapped
        e = by_key.get(r.key) or by_key.get(f"{home}@{away}")
        if e is None:
            missing.append(r.key)
            continue
        matched.append(
            {
                "event_id": e["id"],
                "commence_time": e["commence_time"],
                "game_id": r.game_id,
                "game_date": day,
                "home": r.home,
                "away": r.away,
            }
        )
    return matched, missing


def _done_in_csv(start: str, end: str) -> set[tuple[str, str]]:
    """(game_id, snapshot) pairs already present in the lines CSV.

    The raw cache lives on local disk and can vanish between sessions; the CSV
    is committed. Treating its contents as done means a fresh checkout never
    pays twice for lines it already has."""
    f = config.lines_file(start, end)
    if f is None:
        return set()
    try:
        d = pd.read_csv(f, usecols=["game_id", "snapshot"], dtype=str)
    except (ValueError, pd.errors.EmptyDataError):
        return set()
    return set(zip(d.game_id, d.snapshot))


def plan(start: str, end: str, markets: list[str], snapshots: dict[str, int], regions: list[str]) -> dict:
    """What a pull would cost, counting only calls that are not already cached. Spends nothing."""
    games = window_games(start, end)
    per_call = 10 * len(markets) * len(regions)
    event_lists_todo, odds_calls_todo, odds_calls_cached = 0, 0, 0
    done = _done_in_csv(start, end)
    for day, gd in games.groupby("game_date"):
        need = [(gid, snap) for gid in gd.game_id for snap in snapshots if (gid, snap) not in done]
        odds_calls_cached += len(gd) * len(snapshots) - len(need)
        if not need:
            continue
        if not _events_file(day).exists():
            event_lists_todo += 1
            odds_calls_todo += len(need)
            continue
        matched, _ = _match_events(day, gd)
        for m in matched:
            for snap in snapshots:
                if (m["game_id"], snap) in done:
                    continue
                if _odds_file(snap, m["event_id"]).exists():
                    odds_calls_cached += 1
                else:
                    odds_calls_todo += 1
    return {
        "start": start,
        "end": end,
        "games": int(len(games)),
        "game_days": int(games.game_date.nunique()),
        "markets": markets,
        "snapshots": snapshots,
        "regions": regions,
        "credits_per_odds_call": per_call,
        "event_lists_todo": event_lists_todo,
        "odds_calls_todo": odds_calls_todo,
        "odds_calls_cached": odds_calls_cached,
        "estimate": event_lists_todo + odds_calls_todo * per_call,
        "full_cost": int(games.game_date.nunique()) + len(games) * len(snapshots) * per_call,
    }


def pull(start: str, end: str, markets: list[str], snapshots: dict[str, int], regions: list[str], client: OddsClient | None = None) -> dict:
    """Download every missing snapshot. Safe to re-run: cached calls are skipped."""
    client = client or OddsClient()
    client.check()
    games = window_games(start, end)
    stats = {"calls": 0, "skipped_cached": 0, "unmatched_games": [], "empty": 0, "stopped": None, "errors": []}
    worst = 10 * len(markets) * len(regions)
    streak = 0  # consecutive failed calls

    def log(msg: str) -> None:
        print(msg, file=sys.stderr, flush=True)

    log(f"[pull] {len(games)} games {start}..{end}; credits left {client.remaining}")
    done = _done_in_csv(start, end)
    try:
        for day, gd in games.groupby("game_date"):
            if all((gid, snap) in done for gid in gd.game_id for snap in snapshots):
                stats["skipped_cached"] += len(gd) * len(snapshots)
                continue
            f = _events_file(day)
            if not f.exists():
                d0 = dt.datetime.fromisoformat(day).replace(tzinfo=ET)
                data, _ = client.historical_events(
                    _iso(d0.replace(hour=9)),  # the slate as known at 9am ET
                    _iso(d0.replace(hour=6)),
                    _iso(d0.replace(hour=6) + dt.timedelta(days=1)),
                )
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(data))
            matched, missing = _match_events(day, gd)
            stats["unmatched_games"] += [f"{day} {k}" for k in missing]
            for m in matched:
                tip = _parse(m["commence_time"])
                for snap, mins_before in snapshots.items():
                    of = _odds_file(snap, m["event_id"])
                    if of.exists() or (m["game_id"], snap) in done:
                        stats["skipped_cached"] += 1
                        continue
                    asked = _iso(tip - dt.timedelta(minutes=mins_before))
                    try:
                        data, cost = client.historical_event_odds(m["event_id"], asked, markets, regions)
                    except OutOfBudget:
                        raise
                    except OddsApiError as e:
                        # one bad event must not sink the run; it is not cached, so a re-run retries it
                        streak += 1
                        stats["errors"].append(f"{day} {m['away']}@{m['home']} {snap}: {e}")
                        log(f"[pull] {day} {m['away']}@{m['home']} {snap:5s} FAILED: {e}")
                        if streak >= 5:
                            raise OutOfBudget("stopping: 5 calls in a row failed, something is wrong") from None
                        continue
                    streak = 0
                    data["_meta"] = {"snapshot": snap, "asked": asked, "cost": cost, **m}
                    of.parent.mkdir(parents=True, exist_ok=True)
                    of.write_text(json.dumps(data))  # keep what was paid for before any stop
                    stats["calls"] += 1
                    if cost > worst:
                        raise OutOfBudget(f"stopping: a call cost {cost} credits, more than the {worst} expected")
                    nbooks = len((data.get("data") or {}).get("bookmakers", []) or [])
                    stats["empty"] += int(nbooks == 0)
                    log(f"[pull] {day} {m['away']}@{m['home']} {snap:5s} books={nbooks:2d} cost={cost:3d} left={client.remaining}")
    except OutOfBudget as e:
        stats["stopped"] = str(e)
        log(f"[pull] {e}")
    stats["spent"] = client.spent_this_run
    stats["credits_left"] = client.remaining
    return stats


def build_csv(start: str, end: str, snapshots: dict[str, int]) -> pd.DataFrame:
    """Flatten every cached response in the window into one long table and write it."""
    games = window_games(start, end)
    rows = []
    for day, gd in games.groupby("game_date"):
        if not _events_file(day).exists():
            continue
        matched, _ = _match_events(day, gd)
        for m in matched:
            for snap in snapshots:
                of = _odds_file(snap, m["event_id"])
                if not of.exists():
                    continue
                resp = json.loads(of.read_text())
                ev = resp.get("data") or {}
                for bk in ev.get("bookmakers", []) or []:
                    for mk in bk.get("markets", []):
                        stat = config.MARKETS.get(mk["key"])
                        if stat is None:
                            continue
                        pairs: dict[tuple[str, float], dict] = {}
                        for o in mk.get("outcomes", []):
                            if o.get("point") is None or not o.get("description"):
                                continue
                            p = pairs.setdefault((o["description"], float(o["point"])), {})
                            p[o["name"].lower()] = o["price"]
                        for (player, line), p in pairs.items():
                            rows.append(
                                {
                                    "snapshot": snap,
                                    "snap_ts": resp.get("timestamp"),
                                    "game_date": day,
                                    "game_id": m["game_id"],
                                    "event_id": m["event_id"],
                                    "commence_time": m["commence_time"],
                                    "home": m["home"],
                                    "away": m["away"],
                                    "book": bk["key"],
                                    "market": mk["key"],
                                    "stat": stat,
                                    "player": player,
                                    "line": line,
                                    "over_price": p.get("over"),
                                    "under_price": p.get("under"),
                                    "book_update": mk.get("last_update"),
                                }
                            )
    cols = [
        "snapshot", "snap_ts", "game_date", "game_id", "event_id", "commence_time", "home", "away",
        "book", "market", "stat", "player", "line", "over_price", "under_price", "book_update",
    ]
    df = pd.DataFrame(rows, columns=cols)
    out = config.lines_path(start, end)
    prev = config.lines_file(start, end)
    if prev is not None:
        # keep rows whose raw responses are no longer on this disk
        try:
            old = pd.read_csv(prev, dtype={"game_id": str, "event_id": str})
            have = set(zip(df.game_id, df.snapshot))
            keep = old[[k not in have for k in zip(old.game_id, old.snapshot)]]
            if len(keep):
                df = pd.concat([df, keep[cols]], ignore_index=True)
        except (ValueError, KeyError, pd.errors.EmptyDataError):
            pass
    if len(df):
        df = df.sort_values(["game_date", "game_id", "snapshot", "stat", "player", "book", "line"]).reset_index(drop=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    gz = out.with_name(out.name + ".gz")
    df.to_csv(out, index=False)
    if out.stat().st_size > config.MAX_PLAIN_CSV_BYTES:
        df.to_csv(gz, index=False, compression="gzip")  # too big for git as plain text
        out.unlink()
    elif gz.exists():
        gz.unlink()
    return df


def load_csv(start: str, end: str) -> pd.DataFrame:
    f = config.lines_file(start, end)
    if f is None:
        raise FileNotFoundError(f"no lines file for {start}..{end}: run `bash run_backtest.sh --go` first")
    return pd.read_csv(f, dtype={"game_id": str, "event_id": str})
