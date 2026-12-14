"""Walk-forward features. Every number on a row is computed from games that
tipped *before* that row's game. Nothing from the game being predicted is used
except facts known beforehand (who plays whom, where, on how much rest).

The one feature family that needs care is teammate absences:
  * for training rows we know who actually sat out past games;
  * for a prop we are pricing, we must NOT look at who actually played. The
    backtest instead infers who is out from the prop board itself (see
    `infer_active`), which is the same information a bettor has at bet time.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config

STAT_COLS = ["pts", "reb", "ast", "tpm"]
SUM_COLS = ["one", "min", "pts", "reb", "ast", "tpm", "fga", "tpa", "fta", "tov", "oreb", "starter", "pf", "stocks"]
HALFLIVES = (3, 10, 30)
PRIOR_MINUTES = 120.0  # strength of the positional prior on per-minute rates
ABS_KEYS = [
    "miss_min_new", "miss_min_old", "miss_use_new", "miss_use_old", "miss_pts_new",
    "miss_reb_new", "miss_ast_new", "ret_min", "n_out_new", "n_out_old",
]
ABS_POS_KEYS = ["miss_min_new_pos", "miss_min_old_pos", "ret_min_pos"]


def pos_group(pos: str) -> str:
    p = (pos or "").upper()
    if p.startswith("C") or p in ("F-C", "C-F"):
        return "C"
    if "G" in p:
        return "G"
    return "F"


def _decayed_prior(values: np.ndarray, groups: np.ndarray, halflife: float) -> np.ndarray:
    """For each row, the exponentially-decayed sum of the *earlier* rows of its group."""
    d = 0.5 ** (1.0 / halflife)
    out = np.zeros_like(values, dtype=float)
    acc: dict = {}
    zero = np.zeros(values.shape[1])
    for i in range(len(values)):
        a = acc.get(groups[i], zero)
        out[i] = a
        acc[groups[i]] = a * d + values[i]
    return out


# ------------------------------------------------------------------ teams


def team_table(b: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game with pre-game rolling pace / offence / defence."""
    p = b[b.played == 1]
    t = p.groupby(["game_id", "team"], as_index=False).agg(
        pts=("pts", "sum"), fga=("fga", "sum"), fta=("fta", "sum"), oreb=("oreb", "sum"),
        tov=("tov", "sum"), tmin=("min", "sum"),
    )
    t["poss"] = t.fga - t.oreb + t.tov + 0.44 * t.fta
    o = t[["game_id", "team", "pts", "poss"]].rename(columns={"team": "opp", "pts": "opp_pts", "poss": "opp_poss"})
    t = t.merge(o, on="game_id")
    t = t[t.team != t.opp].copy()
    t = t.merge(g[["game_id", "game_date", "tip_utc", "season", "home", "neutral"]], on="game_id")
    t["is_home"] = (t.team == t.home).astype(int)
    gposs = (t.poss + t.opp_poss) / 2
    t["pace"] = gposs * 240.0 / t.tmin.clip(lower=200)
    t["off"] = 100 * t.pts / gposs
    t["deff"] = 100 * t.opp_pts / gposs
    t = t.sort_values(["tip_utc", "game_id", "team"]).reset_index(drop=True)
    t["tgn"] = t.groupby("team").cumcount()
    grp = t.groupby("team")
    for c in ("pace", "off", "deff"):
        t[f"t_{c}"] = grp[c].transform(lambda x: x.shift(1).ewm(halflife=12, min_periods=1).mean())
    # league baselines known before each date (expanding over earlier dates)
    daily = t.groupby("game_date")[["pace", "off"]].agg(["sum", "count"])
    for c in ("pace", "off"):
        cs = daily[(c, "sum")].cumsum().shift(1)
        cn = daily[(c, "count")].cumsum().shift(1)
        t[f"lg_{c}"] = t.game_date.map(cs / cn)
    for c in ("pace", "off"):
        t[f"lg_{c}"] = t[f"lg_{c}"].fillna(t[c].mean())
    t["t_pace"] = t.t_pace.fillna(t.lg_pace)
    t["t_off"] = t.t_off.fillna(t.lg_off)
    t["t_deff"] = t.t_deff.fillna(t.lg_off)
    d = pd.to_datetime(t.game_date)
    t["t_rest"] = (d - d.groupby(t.team).shift(1)).dt.days.clip(upper=7).fillna(7)
    # a new season is a fresh start for rest
    t.loc[t.season != t.groupby("team").season.shift(1), "t_rest"] = 7
    return t


def opp_allowed(b: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    """What each defence has allowed per minute to each position group, relative to
    league average, using only that defence's earlier games."""
    p = b[b.played == 1].copy()
    p["pg"] = p.pos.map(pos_group)
    a = p.groupby(["game_id", "opp", "pg"], as_index=False)[["min"] + STAT_COLS].sum().rename(columns={"opp": "def_team"})
    a = a.merge(g[["game_id", "tip_utc", "game_date"]], on="game_id").sort_values(["tip_utc", "game_id"]).reset_index(drop=True)
    vals = a[["min"] + STAT_COLS].to_numpy(float)
    key = (a.def_team + "|" + a.pg).to_numpy()
    dec = _decayed_prior(vals, key, 15)
    # league rate per position group from all earlier dates
    dly = a.groupby(["pg", "game_date"], as_index=False)[["min"] + STAT_COLS].sum().sort_values(["pg", "game_date"])
    cum = dly.groupby("pg")[["min"] + STAT_COLS].cumsum() - dly[["min"] + STAT_COLS]
    for s in STAT_COLS:
        dly[f"lg_{s}"] = cum[s] / cum["min"].replace(0, np.nan)
    a = a.merge(dly[["pg", "game_date"] + [f"lg_{s}" for s in STAT_COLS]], on=["pg", "game_date"], how="left")
    shrink = 300.0  # minutes of league-average play mixed in
    for i, s in enumerate(STAT_COLS, start=1):
        lg = a[f"lg_{s}"].fillna((a[s].sum() / a["min"].sum()))
        a[f"oa_{s}"] = ((dec[:, i] + shrink * lg) / (dec[:, 0] + shrink)) / lg
    return a[["game_id", "def_team", "pg"] + [f"oa_{s}" for s in STAT_COLS]]


# -------------------------------------------------------------- absences


@dataclass
class Cand:
    """A rotation player as his team knew him going into a game."""
    pid: str
    pg: str
    emin: float
    euse: float
    epts: float
    ereb: float
    east: float
    missed: int  # consecutive team games missed going in (0 = played the last one)


def rotation_snapshots(b: pd.DataFrame, t: pd.DataFrame) -> dict[tuple[str, str], list[Cand]]:
    """For every (game_id, team): the rotation as of tip-off, built from earlier games only."""
    d = 0.5 ** (1.0 / 5.0)
    p = b[b.played == 1].merge(t[["game_id", "team", "tgn", "season", "tip_utc"]], on=["game_id", "team", "season", "tip_utc"])
    p = p.sort_values(["tip_utc", "game_id"])
    rows_by_tg = {k: v for k, v in p.groupby(["game_id", "team"], sort=False)}
    state: dict[str, dict] = {}
    roster: dict[str, set] = {}
    snaps: dict[tuple[str, str], list[Cand]] = {}
    for r in t.sort_values(["tip_utc", "game_id"]).itertuples():
        cands = []
        for pid in roster.get(r.team, ()):
            s = state[pid]
            missed = r.tgn - s["tgn"] - 1
            if s["team"] != r.team or s["season"] != r.season or missed > 15:
                continue
            emin = s["M"] / s["W"]
            if emin < config.ROTATION_MIN:
                continue
            cands.append(Cand(pid, s["pg"], emin, s["U"] / s["W"], s["P"] / s["W"], s["R"] / s["W"], s["A"] / s["W"], missed))
        snaps[(r.game_id, r.team)] = cands
        rows = rows_by_tg.get((r.game_id, r.team))
        if rows is None:
            continue
        for x in rows.itertuples():
            s = state.get(x.player_id)
            if s is None:
                s = state[x.player_id] = {"W": 0.0, "M": 0.0, "U": 0.0, "P": 0.0, "R": 0.0, "A": 0.0}
            s["W"] = s["W"] * d + 1
            s["M"] = s["M"] * d + x.min
            s["U"] = s["U"] * d + (x.fga + 0.44 * x.fta + x.tov)
            s["P"] = s["P"] * d + x.pts
            s["R"] = s["R"] * d + x.reb
            s["A"] = s["A"] * d + x.ast
            s.update(team=r.team, season=r.season, tgn=r.tgn, pg=pos_group(x.pos))
            roster.setdefault(r.team, set()).add(x.player_id)
    return snaps


def absence_feats(cands: list[Cand], active: set[str]) -> tuple[dict, dict]:
    """Team-level absence numbers, plus the same split by position group."""
    f = dict.fromkeys(ABS_KEYS, 0.0)
    bypos = {pg: dict.fromkeys(ABS_POS_KEYS, 0.0) for pg in "GFC"}
    for c in cands:
        if c.pid in active:
            if c.missed >= 1:
                f["ret_min"] += c.emin
                bypos[c.pg]["ret_min_pos"] += c.emin
        elif c.missed == 0:
            f["miss_min_new"] += c.emin
            f["miss_use_new"] += c.euse
            f["miss_pts_new"] += c.epts
            f["miss_reb_new"] += c.ereb
            f["miss_ast_new"] += c.east
            f["n_out_new"] += 1
            bypos[c.pg]["miss_min_new_pos"] += c.emin
        else:
            f["miss_min_old"] += c.emin
            f["miss_use_old"] += c.euse
            f["n_out_old"] += 1
            bypos[c.pg]["miss_min_old_pos"] += c.emin
    return f, bypos


def infer_active(cands: list[Cand], listed: set[str]) -> set[str]:
    """Who we expect to play, judged only from the prop board at bet time.

    * a player with a prop posted is expected to play;
    * a regular starter with no prop, on a team whose board is otherwise up, is
      treated as out (books pull props for players who are out or doubtful);
    * anyone else is assumed to repeat what he did in the team's last game.
    """
    board_up = len(listed) >= 4
    active = set()
    for c in cands:
        if c.pid in listed:
            active.add(c.pid)
        elif c.emin >= config.STAR_MIN and board_up:
            continue
        elif c.missed == 0:
            active.add(c.pid)
    return active


# ---------------------------------------------------------------- players

FEATURES: list[str] = []


def build(b: pd.DataFrame, g: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Feature frame: one row per player-game actually played. Returns (frame, rotation snapshots)."""
    t = team_table(b, g)
    oa = opp_allowed(b, g)
    snaps = rotation_snapshots(b, t)

    p = b[b.played == 1].copy()
    p = p.sort_values(["tip_utc", "game_id", "team", "player_id"]).reset_index(drop=True)
    p["pg"] = p.pos.map(pos_group)
    p["one"] = 1.0
    p["stocks"] = p.stl + p.blk
    vals = p[SUM_COLS].to_numpy(float)
    pid = p.player_id.to_numpy()
    dec = {h: _decayed_prior(vals, pid, h) for h in HALFLIVES}
    ix = {c: i for i, c in enumerate(SUM_COLS)}

    f = p[["game_id", "game_date", "tip_utc", "season", "team", "opp", "is_home", "player_id", "player", "pg", "min"] + STAT_COLS].copy()
    for h in HALFLIVES:
        W, M = dec[h][:, ix["one"]], dec[h][:, ix["min"]]
        with np.errstate(divide="ignore", invalid="ignore"):
            f[f"n_{h}"] = W
            f[f"min_{h}"] = np.where(W > 0, M / W, np.nan)
            for s in ("pts", "reb", "ast", "tpm", "fga", "tpa", "fta", "tov", "oreb", "pf", "stocks"):
                f[f"{s}_pm_{h}"] = np.where(M > 0, dec[h][:, ix[s]] / M, np.nan)
            f[f"start_{h}"] = np.where(W > 0, dec[h][:, ix["starter"]] / W, np.nan)

    grp = p.groupby("player_id")
    f["gp_total"] = grp.cumcount()
    f["gp_season"] = p.groupby(["player_id", "season"]).cumcount()
    f["min_last"] = grp["min"].shift(1)
    f["min_sd"] = grp["min"].transform(lambda x: x.shift(1).rolling(10, min_periods=3).std())
    d = pd.to_datetime(p.game_date)
    f["days_rest"] = (d - d.groupby(p.player_id).shift(1)).dt.days.clip(upper=15).fillna(15)
    f["new_team"] = (p.team != grp["team"].shift(1)).astype(int)
    f.loc[f.gp_total == 0, "new_team"] = 0

    # team context
    tc = t[["game_id", "team", "tgn", "t_pace", "t_off", "t_deff", "t_rest", "lg_pace", "lg_off", "neutral"]]
    f = f.merge(tc, on=["game_id", "team"], how="left")
    oc = t[["game_id", "team", "t_pace", "t_off", "t_deff", "t_rest"]].rename(
        columns={"team": "opp", "t_pace": "o_pace", "t_off": "o_off", "t_deff": "o_deff", "t_rest": "o_rest"}
    )
    f = f.merge(oc, on=["game_id", "opp"], how="left")
    f["exp_pace"] = f.t_pace + f.o_pace - f.lg_pace
    f["exp_team_pts"] = (f.t_off + f.o_deff - f.lg_off) * f.exp_pace / 100
    hca = np.where(f.neutral, 0.0, np.where(f.is_home == 1, 2.5, -2.5))
    f["exp_margin"] = ((f.t_off - f.t_deff) - (f.o_off - f.o_deff)) / 2 * f.exp_pace / 100 + hca
    f["abs_margin"] = f.exp_margin.abs()

    # how many team games the player sat out before this one
    prev_tgn = f.groupby(["player_id", "team", "season"]).tgn.shift(1)
    f["missed_prev"] = (f.tgn - prev_tgn - 1).clip(lower=0, upper=20).fillna(0)

    # defence vs position
    f = f.merge(oa.rename(columns={"def_team": "opp"}), on=["game_id", "opp", "pg"], how="left")
    for s in STAT_COLS:
        f[f"oa_{s}"] = f[f"oa_{s}"].fillna(1.0)

    # baseline projection = shrunk minutes x shrunk per-minute rate
    m30 = f.min_30.fillna(f.min_10)
    f["min_base"] = ((dec[3][:, ix["min"]] + 0.5 * m30.fillna(0)) / (dec[3][:, ix["one"]] + 0.5 * m30.notna())).astype(float)
    f.loc[f.gp_total == 0, "min_base"] = np.nan
    lg = _league_rates(p)
    for s in STAT_COLS:
        num = dec[10][:, ix[s]] + dec[30][:, ix[s]] + PRIOR_MINUTES * lg[s].to_numpy()
        den = dec[10][:, ix["min"]] + dec[30][:, ix["min"]] + PRIOR_MINUTES
        f[f"rate_base_{s}"] = num / den
        f[f"base_{s}"] = (f.min_base * f[f"rate_base_{s}"]).clip(lower=0.02)

    f["pg_code"] = f.pg.map({"G": 0, "F": 1, "C": 2}).astype(int)
    f = apply_absences(f, snaps, actual_active(b))

    global FEATURES
    FEATURES = feature_list(f)
    return f, snaps


def _league_rates(p: pd.DataFrame) -> pd.DataFrame:
    """Per-minute league rate for each row's position group, from earlier dates only."""
    dly = p.groupby(["pg", "game_date"], as_index=False)[["min"] + STAT_COLS].sum().sort_values(["pg", "game_date"])
    cum = dly.groupby("pg")[["min"] + STAT_COLS].cumsum() - dly[["min"] + STAT_COLS]
    out = dly[["pg", "game_date"]].copy()
    for s in STAT_COLS:
        out[s] = cum[s] / cum["min"].replace(0, np.nan)
        out[s] = out[s].fillna(p[s].sum() / p["min"].sum())
    return p[["pg", "game_date"]].merge(out, on=["pg", "game_date"], how="left")[STAT_COLS]


def actual_active(b: pd.DataFrame) -> dict[tuple[str, str], set[str]]:
    return {k: set(v) for k, v in b[b.played == 1].groupby(["game_id", "team"]).player_id}


def apply_absences(f: pd.DataFrame, snaps: dict, active: dict[tuple[str, str], set[str]], only: set | None = None) -> pd.DataFrame:
    """Fill the absence columns of `f` from `active` (who is treated as playing).

    `only` limits the update to a set of (game_id, team) pairs, used to overwrite
    the backtest window with the board-inferred view."""
    cache: dict[tuple[str, str], tuple[dict, dict]] = {}
    keys = list(zip(f.game_id, f.team))
    cols = {k: np.zeros(len(f)) for k in ABS_KEYS + ABS_POS_KEYS}
    have = all(c in f.columns for c in cols)
    mask = np.zeros(len(f), dtype=bool)
    cand_min = {}
    for i, (k, pid, pg) in enumerate(zip(keys, f.player_id, f.pg)):
        if only is not None and k not in only:
            continue
        mask[i] = True
        if k not in cache:
            cands = snaps.get(k, [])
            cache[k] = absence_feats(cands, active.get(k, set()))
            cand_min[k] = {c.pid: c for c in cands}
        team, bypos = cache[k]
        for a in ABS_KEYS:
            cols[a][i] = team[a]
        for a in ABS_POS_KEYS:
            cols[a][i] = bypos[pg][a]
        me = cand_min[k].get(pid)
        if me is not None and me.missed >= 1:  # don't count a returning player as his own competition
            cols["ret_min"][i] -= me.emin
            cols["ret_min_pos"][i] -= me.emin
    f = f.copy()
    for c, v in cols.items():
        if have and only is not None:
            f[c] = np.where(mask, v, f[c].to_numpy())
        else:
            f[c] = v
    return f


def feature_list(f: pd.DataFrame) -> list[str]:
    cols = []
    for h in HALFLIVES:
        cols += [f"n_{h}", f"min_{h}", f"start_{h}"]
        cols += [f"{s}_pm_{h}" for s in ("pts", "reb", "ast", "tpm", "fga", "tpa", "fta", "tov", "oreb", "pf", "stocks")]
    cols += ["gp_total", "gp_season", "min_last", "min_sd", "days_rest", "new_team", "missed_prev", "is_home", "pg_code"]
    cols += ["t_pace", "t_off", "t_deff", "t_rest", "o_pace", "o_off", "o_deff", "o_rest", "exp_pace", "exp_team_pts", "exp_margin", "abs_margin"]
    cols += [f"oa_{s}" for s in STAT_COLS]
    cols += ["min_base"] + [f"rate_base_{s}" for s in STAT_COLS] + [f"base_{s}" for s in STAT_COLS]
    cols += ABS_KEYS + ABS_POS_KEYS
    return [c for c in cols if c in f.columns]
