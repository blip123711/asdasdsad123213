"""The market's view of each prop: a consensus line, a no-vig probability, and
the best price available. Also maps sportsbook player names to box-score ids."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .util import american_to_decimal, devig_over, match_player, norm_name

KEY = ["snapshot", "game_id", "stat", "pkey"]
META = ["game_date", "event_id", "commence_time", "home", "away", "snap_ts", "player", "player_id", "team"]


def consensus(lines: pd.DataFrame) -> pd.DataFrame:
    """One row per (snapshot, game, stat, player).

    The consensus line is the one most books hang (ties go to the line nearest
    the median). `p_mkt` is the median no-vig P(over) across books at that
    line. Best and average prices are taken at that line only.
    """
    l = lines.dropna(subset=["over_price", "under_price"]).copy()
    if "player_id" not in l.columns:
        l["player_id"], l["team"] = None, ""
    # books spell names differently; key each prop on the matched id where we have one
    l["pkey"] = np.where(l.player_id.notna(), l.player_id.astype(object), "name:" + l.player.map(norm_name))
    if l.empty:
        return pd.DataFrame(columns=KEY + META + ["line", "p_mkt", "n_books", "n_books_any", "n_lines", "hold",
                                                  "best_over", "best_under", "avg_over", "avg_under", "best_over_book", "best_under_book"])
    l["p_over_nv"] = devig_over(l.over_price, l.under_price)
    l["dec_over"] = american_to_decimal(l.over_price)
    l["dec_under"] = american_to_decimal(l.under_price)
    l["hold"] = 1 / l.dec_over + 1 / l.dec_under - 1

    per_line = l.groupby(KEY + ["line"], as_index=False).agg(books=("book", "nunique"))
    per_line["med"] = per_line.groupby(KEY).line.transform("median")
    per_line["dist"] = (per_line.line - per_line.med).abs()
    modal = per_line.sort_values(KEY + ["books", "dist", "line"], ascending=[True] * len(KEY) + [False, True, True]).drop_duplicates(KEY)
    spread = l.groupby(KEY, as_index=False).agg(n_books_any=("book", "nunique"), n_lines=("line", "nunique"))

    at = l.merge(modal[KEY + ["line"]], on=KEY + ["line"])
    agg = at.groupby(KEY + ["line"], as_index=False).agg(
        p_mkt=("p_over_nv", "median"), n_books=("book", "nunique"), hold=("hold", "mean"),
        best_over=("dec_over", "max"), best_under=("dec_under", "max"),
        avg_over=("dec_over", "mean"), avg_under=("dec_under", "mean"),
        **{c: (c, "first") for c in META},
    )
    bo = at.loc[at.groupby(KEY).dec_over.idxmax(), KEY + ["book"]].rename(columns={"book": "best_over_book"})
    bu = at.loc[at.groupby(KEY).dec_under.idxmax(), KEY + ["book"]].rename(columns={"book": "best_under_book"})
    out = agg.merge(spread, on=KEY).merge(bo, on=KEY).merge(bu, on=KEY)
    return out.sort_values(["game_date", "game_id", "snapshot", "stat", "player"]).reset_index(drop=True)


def attach_players(lines: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Add `player_id` and `team` using rosters as they stood BEFORE each game.

    Matching against the game's own box score would leak: a player who had a
    line posted and was then scratched would silently vanish from the board.
    """
    lines = lines.drop(columns=["player_id", "team"], errors="ignore")
    names_needed = lines[["game_date", "game_id", "home", "away", "player"]].drop_duplicates()
    bs = b.sort_values(["tip_utc", "game_id"])
    found = []
    for day, nd in names_needed.groupby("game_date"):
        last = bs[bs.game_date < day].drop_duplicates("player_id", keep="last")
        by_team: dict[str, dict[str, str]] = {}
        for pid, name, team in zip(last.player_id, last.player, last.team):
            by_team.setdefault(team, {})[norm_name(name)] = pid
        normed = pd.Series(last.player.map(norm_name).to_numpy(), index=last.player_id.to_numpy())
        uniq = normed[~normed.duplicated(keep=False)]
        league = dict(zip(uniq.to_numpy(), uniq.index))
        for (gid, home, away), ng in nd.groupby(["game_id", "home", "away"]):
            cands = {**by_team.get(home, {}), **by_team.get(away, {})}
            team_of = {pid: home for pid in by_team.get(home, {}).values()}
            team_of.update({pid: away for pid in by_team.get(away, {}).values()})
            for name in ng.player:
                pid = match_player(name, cands) or league.get(norm_name(name))
                if pid is not None:
                    found.append((gid, name, pid, team_of.get(pid, "")))
    m = pd.DataFrame(found, columns=["game_id", "player", "player_id", "team"])
    out = lines.merge(m, on=["game_id", "player"], how="left")
    out["player_id"] = out.player_id.astype(object).where(out.player_id.notna(), None)
    out["team"] = out.team.fillna("")
    return out


def side_prices(df: pd.DataFrame, side_over: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(best, average) decimal price for the chosen side of each prop."""
    best = np.where(side_over, df.best_over, df.best_under)
    avg = np.where(side_over, df.avg_over, df.avg_under)
    return best, avg
