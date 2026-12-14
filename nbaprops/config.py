"""Central configuration. Everything a run depends on lives here."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "out"
CACHE = DATA / "cache"
RAW_ODDS = DATA / "raw_odds"

# ---- backtest window (US Eastern game dates, inclusive) ----
START = "2026-11-13"
END = "2026-12-13"

# ---- box-score history used to train (first day of the 2024-25 season) ----
HISTORY_START = "2024-10-22"

# ---- The Odds API ----
ODDS_HOST = "https://api.the-odds-api.com"
SPORT = "basketball_nba"
REGIONS = ["us"]
# Odds API market key -> box score stat column
MARKETS = {
    "player_points": "pts",
    "player_rebounds": "reb",
    "player_assists": "ast",
    "player_threes": "tpm",
}
# snapshot name -> minutes before scheduled tip.
# "bet" is when we would place the bet; "close" is the last look before tip,
# used only to measure closing-line value (never as a model input).
SNAPSHOTS = {"bet": 120, "close": 10}
# stop pulling when credits left would fall below this
CREDIT_RESERVE = 500

# ---- model ----
STATS = ["pts", "reb", "ast", "tpm"]
ROTATION_MIN = 12.0   # ewma minutes for a player to count as "rotation"
STAR_MIN = 24.0       # ewma minutes above which a missing prop line means "out"
REFIT_DAYS = 14       # walk-forward refit cadence
OOS_START = "2025-10-21"  # first date with out-of-sample predictions


# GitHub warns at 50 MB and rejects at 100 MB; above this the lines file is gzipped
MAX_PLAIN_CSV_BYTES = 40_000_000


def lines_path(start: str = START, end: str = END) -> Path:
    return DATA / f"lines_{start}_{end}.csv"


def lines_file(start: str = START, end: str = END) -> Path | None:
    """The lines file that exists on disk (plain or gzipped), if any."""
    plain = lines_path(start, end)
    gz = plain.with_name(plain.name + ".gz")
    return plain if plain.exists() else gz if gz.exists() else None


def scorecard_dir(start: str = START, end: str = END) -> Path:
    return OUT / f"scorecard_{start}_{end}"
