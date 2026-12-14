"""Join the market's lines to the model's projections, with no look-ahead.

For every prop on the bet-time board this produces: the consensus line and
no-vig probability, the model's probability, what actually happened, and (if a
closing snapshot exists) where the market finished.

Information discipline
----------------------
* Model weights: trained only on games before the block being priced.
* Player features: built only from that player's earlier games.
* Who is out: inferred from the bet-time prop board (`features.infer_active`),
  never from who actually played.
* League drift, dispersion and calibration: fitted only on earlier dates.
* The closing snapshot is used to grade bets (CLV), never as an input.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import config, espn, features, lines, market, model


def _log(msg: str, quiet: bool) -> None:
    if not quiet:
        print(msg, file=sys.stderr, flush=True)


def carry_forward_active(snaps: dict) -> dict:
    """The no-news view: every rotation player repeats his last game's status."""
    return {k: {c.pid for c in cands if c.missed == 0} for k, cands in snaps.items()}


def fit_models(end: str | None = None, quiet: bool = False) -> tuple:
    """Features + walk-forward models. Split out so tests can fit once and reuse."""
    g, b = espn.load()
    f, snaps = features.build(b, g)
    return g, b, f, snaps, model.WalkForward(f, end=end, quiet=quiet)


def run(start: str = config.START, end: str = config.END, quiet: bool = False, fitted: tuple | None = None) -> dict:
    g, b, f, snaps, wf = fitted or fit_models(end, quiet)
    raw = lines.load_csv(start, end)
    cons = market.attach_players(market.consensus(raw), b)
    bet = cons[cons.snapshot == "bet"].copy()
    close = cons[cons.snapshot == "close"].copy()
    _log(f"[backtest] {len(raw)} line rows -> {len(bet)} bet-time props, {len(close)} closing props", quiet)

    # ---- three views of who is out -------------------------------------
    cf = carry_forward_active(snaps)
    f_cf = features.apply_absences(f, snaps, cf)
    pred = wf.predict(f_cf)  # no-news view everywhere ...

    win_games = g[(g.game_date >= start) & (g.game_date <= end)]
    win_keys = {(r.game_id, t) for r in win_games.itertuples() for t in (r.home, r.away)}
    listed: dict[tuple[str, str], set[str]] = {}
    for gid, team, pid in zip(bet.game_id, bet.team, bet.player_id):
        if pid is not None and team:
            listed.setdefault((gid, team), set()).add(pid)
    inferred = {k: (features.infer_active(snaps.get(k, []), listed[k]) if k in listed else cf.get(k, set())) for k in win_keys}
    f_board = features.apply_absences(f_cf, snaps, inferred, only=win_keys)
    in_win = (f_board.game_date >= start) & (f_board.game_date <= end)
    pred_board = wf.predict(f_board[in_win])
    pred.loc[pred_board.index] = pred_board  # ... except the window, which sees the board

    # ---- online corrections fitted on earlier dates only ----------------
    drift = model.drift_factors(f, pred)
    pred = model.apply_drift(f, pred, drift)
    dists = model.fit_dists(f, pred, before=start)

    # ---- score each prop ------------------------------------------------
    fw = f.loc[in_win, ["game_id", "player_id", "team", "min", "min_base", "gp_total"] + features.STAT_COLS].join(pred, how="left")
    fw = fw.rename(columns={"team": "team_actual", "min": "min_actual"})
    p = bet.merge(fw, on=["game_id", "player_id"], how="left")
    p["played"] = p.min_actual.notna()
    p["mu"] = np.nan
    p["actual"] = np.nan
    for s in features.STAT_COLS:
        m = p.stat == s
        p.loc[m, "mu"] = p.loc[m, f"mu_{s}"]
        p.loc[m, "actual"] = p.loc[m, s]
    p["p_model"] = np.nan
    p["mkt_mu"] = np.nan
    for s in features.STAT_COLS:
        m = (p.stat == s) & p.mu.notna()
        if m.any():
            p.loc[m, "p_model"] = dists[s].win_prob_over(p.loc[m, "mu"].to_numpy(), p.loc[m, "line"].to_numpy())
        m = (p.stat == s) & p.played
        if m.any():
            p.loc[m, "mkt_mu"] = [dists[s].implied_mean(l, q) for l, q in zip(p.loc[m, "line"], p.loc[m, "p_mkt"])]
    p["result"] = np.select(
        [~p.played, p.actual > p.line, p.actual < p.line], ["void", "over", "under"], default="push"
    )
    p["status"] = np.where(p.player_id.isna(), "unmatched", np.where(~p.played, "void", np.where(p.mu.isna(), "no_model", "ok")))

    # ---- closing line ---------------------------------------------------
    if len(close):
        c = close[["game_id", "stat", "player", "line", "p_mkt", "n_books"]].rename(
            columns={"line": "close_line", "p_mkt": "p_close_raw", "n_books": "close_books"}
        )
        p = p.merge(c, on=["game_id", "stat", "player"], how="left")
        p["p_close"] = np.where(p.close_line == p.line, p.p_close_raw, np.nan)
        moved = p.close_line.notna() & (p.close_line != p.line)
        for s in features.STAT_COLS:
            m = moved & (p.stat == s)
            if m.any():
                mu_c = np.array([dists[s].implied_mean(l, q) for l, q in zip(p.loc[m, "close_line"], p.loc[m, "p_close_raw"])])
                p.loc[m, "p_close"] = dists[s].win_prob_over(mu_c, p.loc[m, "line"].to_numpy())
    else:
        p["close_line"] = np.nan
        p["p_close"] = np.nan

    keep = [
        "game_date", "game_id", "event_id", "commence_time", "home", "away", "team", "player", "player_id", "stat", "line",
        "n_books", "n_lines", "hold", "p_mkt", "best_over", "best_under", "avg_over", "avg_under", "best_over_book", "best_under_book",
        "mu", "mu_min", "mkt_mu", "p_model", "actual", "min_actual", "result", "status", "close_line", "p_close",
    ]
    props = p[keep].sort_values(["game_date", "game_id", "stat", "player"]).reset_index(drop=True)

    return {
        "props": props,
        "absence_check": _absence_check(snaps, inferred, features.actual_active(b), set(listed)),
        "unmatched": sorted(bet.loc[bet.player_id.isna(), "player"].unique().tolist()),
        "drift": drift.loc[(drift.index >= start) & (drift.index <= end)],
        "dists": dists,
        "coverage": {
            "games_in_window": int(len(win_games)),
            "games_with_bet_lines": int(bet.game_id.nunique()),
            "games_with_close_lines": int(close.game_id.nunique()),
            "books": sorted(raw.book.dropna().unique().tolist()),
            "line_rows": int(len(raw)),
        },
    }


def _absence_check(snaps: dict, inferred: dict, actual: dict, boards: set) -> dict:
    """How well did the prop board tell us who would sit? (Graded after the fact.)"""
    out = {"rotation_players": 0, "status_right": 0, "new_out_actual": 0, "new_out_caught": 0, "called_out": 0, "called_out_right": 0}
    for k in boards:
        act = actual.get(k, set())
        for c in snaps.get(k, []):
            said_active, was_active = c.pid in inferred[k], c.pid in act
            out["rotation_players"] += 1
            out["status_right"] += int(said_active == was_active)
            if c.missed == 0:
                out["new_out_actual"] += int(not was_active)
                out["new_out_caught"] += int(not was_active and not said_active)
                out["called_out"] += int(not said_active)
                out["called_out_right"] += int(not said_active and not was_active)
    return out
