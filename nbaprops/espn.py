"""Box scores from ESPN's public JSON endpoints (free, no key).

Produces two tables:
  data/cache/games.csv      one row per game
  data/cache/boxscores.csv  one row per player per game (only players who were
                            listed in the box score; `played` says if they got minutes)

Everything is cached per game, so re-running only fetches what is new.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from . import config

BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
ET = ZoneInfo("America/New_York")
SB_DIR = config.CACHE / "espn" / "scoreboard"
BOX_DIR = config.CACHE / "espn" / "box"
GAMES_CSV = config.CACHE / "games.csv"
BOX_CSV = config.CACHE / "boxscores.csv"

NBA_TEAMS = frozenset(
    "ATL BOS BKN CHA CHI CLE DAL DEN DET GS HOU IND LAC LAL MEM MIA MIL MIN NO NY "
    "OKC ORL PHI PHX POR SAC SA TOR UTAH WSH".split()
)

_session = requests.Session()
_session.headers.update({"User-Agent": "nbaprops-backtest/0.1", "Accept-Encoding": "gzip"})


def _get(url: str, params: dict, tries: int = 5) -> dict:
    last = None
    for i in range(tries):
        try:
            r = _session.get(url, params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}"
        except requests.RequestException as e:  # network blip
            last = type(e).__name__
        time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"ESPN request failed after {tries} tries ({last}): {url} {params}")


def _et_date(iso_utc: str) -> str:
    t = dt.datetime.fromisoformat(iso_utc.replace("Z", "+00:00"))
    return t.astimezone(ET).date().isoformat()


def fetch_scoreboard(day: dt.date) -> list[dict]:
    """Games listed for one US-Eastern day. Cached once every game is final."""
    f = SB_DIR / f"{day:%Y%m%d}.json"
    if f.exists():
        return json.loads(f.read_text())
    d = _get(f"{BASE}/scoreboard", {"dates": f"{day:%Y%m%d}", "limit": 100})
    games = []
    for e in d.get("events", []):
        c = e["competitions"][0]
        home = next(t for t in c["competitors"] if t["homeAway"] == "home")
        away = next(t for t in c["competitors"] if t["homeAway"] == "away")
        games.append(
            {
                "game_id": e["id"],
                "tip_utc": e["date"],
                "game_date": _et_date(e["date"]),
                "season": e["season"]["year"],
                "season_type": e["season"]["type"],
                "status": e["status"]["type"]["name"],
                "neutral": bool(c.get("neutralSite", False)),
                "home": home["team"]["abbreviation"],
                "away": away["team"]["abbreviation"],
                "home_name": home["team"]["displayName"],
                "away_name": away["team"]["displayName"],
                "home_score": int(home.get("score") or 0),
                "away_score": int(away.get("score") or 0),
            }
        )
    settled = all(g["status"] in ("STATUS_FINAL", "STATUS_POSTPONED", "STATUS_CANCELED") for g in games)
    if settled and day < dt.datetime.now(ET).date():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(games))
    return games


def _split(v: str) -> tuple[int, int]:
    a, _, b = v.partition("-")
    return int(a or 0), int(b or 0)


def _num(v: str) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def fetch_box(game: dict) -> list[dict]:
    """Player rows for one final game. Cached."""
    f = BOX_DIR / f"{game['game_id']}.json"
    if f.exists():
        return json.loads(f.read_text())
    d = _get(f"{BASE}/summary", {"event": game["game_id"]})
    rows = []
    for t in d.get("boxscore", {}).get("players", []):
        team = t["team"]["abbreviation"]
        opp = game["away"] if team == game["home"] else game["home"]
        for grp in t.get("statistics", []):
            keys = grp.get("keys", [])
            for a in grp.get("athletes", []):
                ath = a["athlete"]
                s = dict(zip(keys, a.get("stats") or []))
                fgm, fga = _split(s.get("fieldGoalsMade-fieldGoalsAttempted", "0-0"))
                tpm, tpa = _split(s.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted", "0-0"))
                ftm, fta = _split(s.get("freeThrowsMade-freeThrowsAttempted", "0-0"))
                mins = _num(s.get("minutes", 0))
                rows.append(
                    {
                        "game_id": game["game_id"],
                        "team": team,
                        "opp": opp,
                        "is_home": int(team == game["home"]),
                        "player_id": ath["id"],
                        "player": ath.get("displayName", ""),
                        "pos": (ath.get("position") or {}).get("abbreviation", ""),
                        "starter": int(bool(a.get("starter"))),
                        "played": int(bool(s) and not a.get("didNotPlay") and (mins > 0 or fga > 0 or _num(s.get("points")) > 0)),
                        "min": mins,
                        "pts": _num(s.get("points")),
                        "reb": _num(s.get("rebounds")),
                        "ast": _num(s.get("assists")),
                        "tpm": tpm,
                        "tpa": tpa,
                        "fgm": fgm,
                        "fga": fga,
                        "ftm": ftm,
                        "fta": fta,
                        "oreb": _num(s.get("offensiveRebounds")),
                        "dreb": _num(s.get("defensiveRebounds")),
                        "stl": _num(s.get("steals")),
                        "blk": _num(s.get("blocks")),
                        "tov": _num(s.get("turnovers")),
                        "pf": _num(s.get("fouls")),
                    }
                )
    if not rows:
        raise RuntimeError(f"no box score rows for game {game['game_id']}")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(rows))
    return rows


def update(start: str = config.HISTORY_START, end: str | None = None, workers: int = 6, quiet: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch every regular-season game in [start, end] and write the two CSVs."""
    d0 = dt.date.fromisoformat(start)
    d1 = dt.date.fromisoformat(end) if end else dt.datetime.now(ET).date() - dt.timedelta(days=1)
    days = [d0 + dt.timedelta(days=i) for i in range((d1 - d0).days + 1)]
    # NBA has no regular-season games mid-June through mid-October
    days = [d for d in days if not (d.month in (7, 8, 9) or (d.month == 6 and d.day > 25) or (d.month == 10 and d.day < 15))]

    def log(msg: str) -> None:
        if not quiet:
            print(msg, file=sys.stderr, flush=True)

    log(f"[espn] scoreboards for {len(days)} days ({d0} .. {d1})")
    with ThreadPoolExecutor(workers) as ex:
        boards = list(ex.map(fetch_scoreboard, days))
    games = [g for b in boards for g in b]
    # regular season only (type 2), actually played, real NBA teams
    # (ESPN files the All-Star exhibition under the regular season)
    final = [
        g
        for g in games
        if g["season_type"] == 2 and g["status"] == "STATUS_FINAL" and g["home"] in NBA_TEAMS and g["away"] in NBA_TEAMS
    ]
    seen, uniq = set(), []
    for g in final:
        if g["game_id"] not in seen:
            seen.add(g["game_id"])
            uniq.append(g)
    todo = [g for g in uniq if not (BOX_DIR / f"{g['game_id']}.json").exists()]
    log(f"[espn] {len(uniq)} final regular-season games, {len(todo)} box scores to fetch")

    done = 0

    def one(g: dict) -> list[dict]:
        nonlocal done
        rows = fetch_box(g)
        done += 1
        if done % 200 == 0:
            log(f"[espn]   {done}/{len(todo)} fetched")
        return rows

    with ThreadPoolExecutor(workers) as ex:
        all_rows = list(ex.map(one if todo else fetch_box, uniq))

    gdf = pd.DataFrame(uniq).sort_values(["tip_utc", "game_id"]).reset_index(drop=True)
    bdf = pd.DataFrame([r for rows in all_rows for r in rows])
    bdf = bdf.merge(gdf[["game_id", "game_date", "tip_utc", "season"]], on="game_id", how="left")
    bdf = bdf.sort_values(["tip_utc", "game_id", "team", "player_id"]).reset_index(drop=True)
    config.CACHE.mkdir(parents=True, exist_ok=True)
    gdf.to_csv(GAMES_CSV, index=False)
    bdf.to_csv(BOX_CSV, index=False)
    log(f"[espn] wrote {len(gdf)} games, {len(bdf)} player rows -> {BOX_CSV}")
    return gdf, bdf


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not (GAMES_CSV.exists() and BOX_CSV.exists()):
        raise FileNotFoundError("box scores not downloaded yet: run `python -m nbaprops boxscores`")
    g = pd.read_csv(GAMES_CSV, dtype={"game_id": str})
    b = pd.read_csv(BOX_CSV, dtype={"game_id": str, "player_id": str})
    b["pos"] = b["pos"].fillna("")
    return g, b


if __name__ == "__main__":
    update()
