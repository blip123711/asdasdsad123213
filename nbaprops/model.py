"""The projection model, fitted walk-forward.

For each stat:  mean = baseline * exp(boosted correction)
  * baseline   = shrunk recent minutes x shrunk per-minute rate (features.py)
  * correction = LightGBM (Poisson loss) started from log(baseline), so the
                 trees only have to learn what the baseline misses: absences,
                 opponent, pace, rest, role changes.

"Walk-forward" means the model that prices a game was trained only on games
before its block started; blocks are `config.REFIT_DAYS` long.
"""
from __future__ import annotations

import datetime as dt
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config, dist
from .features import STAT_COLS, feature_list

PARAMS = dict(
    objective="poisson",
    learning_rate=0.03,
    num_leaves=15,
    min_data_in_leaf=150,
    feature_fraction=0.7,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=10.0,
    max_bin=127,
    num_threads=4,
    seed=7,
    verbose=-1,
)
ROUNDS = 250
MIN_PARAMS = {**PARAMS, "objective": "regression"}
TRAIN_MIN_BASE = 8.0   # train on players projected for real minutes
MIN_GAMES = 3


def trainable(f: pd.DataFrame) -> pd.Series:
    return (f.gp_total >= MIN_GAMES) & (f.min_base >= TRAIN_MIN_BASE)


def fit_block(train: pd.DataFrame, feats: list[str]) -> dict:
    X = train[feats]
    models = {}
    for s in STAT_COLS:
        ds = lgb.Dataset(X, label=train[s].to_numpy(float), init_score=np.log(train[f"base_{s}"].to_numpy(float)), free_raw_data=False)
        models[s] = lgb.train(PARAMS, ds, num_boost_round=ROUNDS)
    ds = lgb.Dataset(X, label=train["min"].to_numpy(float), init_score=train["min_base"].to_numpy(float), free_raw_data=False)
    models["min"] = lgb.train(MIN_PARAMS, ds, num_boost_round=ROUNDS)
    return models


def predict_block(models: dict, rows: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=rows.index)
    X = rows[feats]
    for s in STAT_COLS:
        raw = models[s].predict(X, raw_score=True)
        out[f"mu_{s}"] = rows[f"base_{s}"].to_numpy(float) * np.exp(raw)
    out["mu_min"] = rows["min_base"].to_numpy(float) + models["min"].predict(X, raw_score=True)
    return out


def block_starts(first: str, last: str, step: int = config.REFIT_DAYS) -> list[str]:
    d, end, out = dt.date.fromisoformat(first), dt.date.fromisoformat(last), []
    while d <= end:
        out.append(d.isoformat())
        d += dt.timedelta(days=step)
    return out


class WalkForward:
    """Fits one model set per block and remembers them, so the same models can
    price the window again under a different view of who is out."""

    def __init__(self, f: pd.DataFrame, oos_start: str = config.OOS_START, end: str | None = None, quiet: bool = False):
        self.feats = feature_list(f)
        self.blocks: list[tuple[str, str, dict]] = []
        end = end or f.game_date.max()
        starts = block_starts(oos_start, end)
        ok = trainable(f)
        for i, s in enumerate(starts):
            e = starts[i + 1] if i + 1 < len(starts) else "9999-12-31"
            if not ((f.game_date >= s) & (f.game_date < e)).any():
                continue
            train = f[ok & (f.game_date < s)]
            self.blocks.append((s, e, fit_block(train, self.feats)))
            if not quiet:
                print(f"[model] block {s}: trained on {len(train)} player-games", file=sys.stderr, flush=True)

    def predict(self, f: pd.DataFrame) -> pd.DataFrame:
        """Out-of-sample projections for every priceable row of `f` (same index)."""
        parts = []
        priceable = f.min_base.notna() & (f.gp_total >= 1)
        for s, e, models in self.blocks:
            rows = f[priceable & (f.game_date >= s) & (f.game_date < e)]
            if len(rows):
                parts.append(predict_block(models, rows, self.feats))
        return pd.concat(parts).sort_index() if parts else pd.DataFrame()


def drift_factors(f: pd.DataFrame, pred: pd.DataFrame, window: int = 28, prior_rows: int = 400, min_base: float = 12.0) -> pd.DataFrame:
    """League-wide actual/projected ratio per stat over the trailing `window`
    days, using only dates before each day, shrunk toward 1.

    Player averages lag when the whole league's scoring environment moves
    (2026-27 opened ~3-4 points per team below 2025-26). This is the online
    correction for that lag. Returns a frame indexed by ISO date.
    """
    cols = STAT_COLS + ["min"]
    j = f.loc[pred.index]
    keep = j.min_base >= min_base
    d = pd.DataFrame({"game_date": pd.to_datetime(j.game_date[keep]), "n": 1.0})
    for s in cols:
        d[f"y_{s}"] = j.loc[keep, s].to_numpy(float)
        d[f"m_{s}"] = pred.loc[keep, f"mu_{s}"].to_numpy(float)
    daily = d.groupby("game_date").sum().asfreq("D").fillna(0.0)
    # one extra day so the day after the last game also gets a factor
    daily.loc[daily.index.max() + pd.Timedelta(days=1)] = 0.0
    roll = daily.rolling(f"{window}D", closed="left").sum()
    out = pd.DataFrame(index=daily.index.strftime("%Y-%m-%d"))
    for s in cols:
        mean_mu = (roll[f"m_{s}"] / roll["n"].replace(0, np.nan)).fillna(1.0)
        k = prior_rows * mean_mu
        out[s] = ((roll[f"y_{s}"] + k) / (roll[f"m_{s}"] + k)).to_numpy()
    return out.fillna(1.0)


def apply_drift(f: pd.DataFrame, pred: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    out = pred.copy()
    dates = f.loc[pred.index, "game_date"]
    for s in STAT_COLS + ["min"]:
        out[f"mu_{s}"] = pred[f"mu_{s}"] * dates.map(factors[s]).fillna(1.0).to_numpy()
    return out


def fit_dists(f: pd.DataFrame, pred: pd.DataFrame, before: str, min_base: float = 15.0) -> dict[str, dist.StatDist]:
    """Calibrated distribution per stat from out-of-sample projections dated before `before`."""
    j = f.loc[pred.index]
    keep = (j.game_date < before) & (j.min_base >= min_base)
    return {s: dist.fit_stat_dist(j.loc[keep, s].to_numpy(), pred.loc[keep, f"mu_{s}"].to_numpy()) for s in STAT_COLS}
