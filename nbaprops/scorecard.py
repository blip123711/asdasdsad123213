"""The scorecard.

A calibrated model is table stakes. What pays is a model that disagrees with
the market and is right when it does. So the scorecard asks, in order:

  1. Is the model calibrated?                  (reliability vs the market's)
  2. Does it know anything the market doesn't? (the information test)
  3. When it disagrees, who is right?          (win rate by size of disagreement)
  4. Would betting the disagreements have paid? (ROI at real prices)
  5. Did the market move toward the model?     (closing-line value)

Every interval is a bootstrap over games, because props within a game are
correlated and would otherwise look far more certain than they are.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config
from .util import expit, logit

EDGE_BINS = [0.0, 0.02, 0.04, 0.06, 0.08, 0.12, 1.0]
BET_THRESHOLDS = [0.03, 0.05, 0.08]
BREAKEVEN_110 = 110 / 210  # 52.4%
MATERIAL_CLV = 0.005       # closing-line moves smaller than this are not worth a headline


# ------------------------------------------------------------- statistics


def _groups(clusters: pd.Series) -> list[np.ndarray]:
    codes, _ = pd.factorize(clusters.to_numpy())
    order = np.argsort(codes, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(codes[order])) + 1)


def ratio_ci(num, den, clusters: pd.Series, B: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """sum(num)/sum(den) with a 95% interval from resampling whole games."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if den.sum() == 0:
        return (np.nan, np.nan, np.nan)
    gs = _groups(clusters)
    cn = np.array([num[i].sum() for i in gs])
    cd = np.array([den[i].sum() for i in gs])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(gs), size=(B, len(gs)))
    d = cd[pick].sum(axis=1)
    est = cn[pick].sum(axis=1) / np.where(d == 0, np.nan, d)
    lo, hi = np.nanpercentile(est, [2.5, 97.5])
    return float(num.sum() / den.sum()), float(lo), float(hi)


def logit_fit(X: np.ndarray, y: np.ndarray, iters: int = 60, ridge: float = 1e-6) -> np.ndarray:
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = expit(X @ beta)
        w = np.maximum(p * (1 - p), 1e-9)
        H = X.T @ (w[:, None] * X) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p) - ridge * beta)
        beta += step
        if np.abs(step).max() < 1e-9:
            break
    return beta


def calibration(p, y, n_bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"p": np.asarray(p, float), "y": np.asarray(y, float)}).dropna()
    df["bin"] = pd.qcut(df.p, n_bins, duplicates="drop")
    t = df.groupby("bin", observed=True).agg(n=("p", "size"), predicted=("p", "mean"), actual=("y", "mean")).reset_index(drop=True)
    t["gap"] = t.actual - t.predicted
    return t


def prob_metrics(p, y) -> dict:
    p, y = np.asarray(p, float), np.asarray(y, float)
    ok = ~np.isnan(p) & ~np.isnan(y)
    p, y = np.clip(p[ok], 1e-6, 1 - 1e-6), y[ok]
    t = calibration(p, y)
    return {
        "n": int(len(p)),
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "ece": float((t.n * t.gap.abs()).sum() / t.n.sum()),
    }


# ---------------------------------------------------------------- prepare


def prepare(props: pd.DataFrame) -> pd.DataFrame:
    """Add the model's side, outcome, prices and closing-line value to each priced prop."""
    d = props[props.status == "ok"].copy()
    d["y_over"] = np.select([d.result == "over", d.result == "under"], [1.0, 0.0], default=np.nan)
    d["edge"] = d.p_model - d.p_mkt
    over = (d.edge > 0).to_numpy()
    d["side"] = np.where(over, "over", "under")
    d["abs_edge"] = d.edge.abs()
    d["p_model_side"] = np.where(over, d.p_model, 1 - d.p_model)
    d["p_mkt_side"] = np.where(over, d.p_mkt, 1 - d.p_mkt)
    d["won"] = np.where(over, d.y_over, 1 - d.y_over)
    d["price_best"] = np.where(over, d.best_over, d.best_under)
    d["price_avg"] = np.where(over, d.avg_over, d.avg_under)
    for k in ("best", "avg"):
        d[f"profit_{k}"] = np.where(d.won == 1, d[f"price_{k}"] - 1, np.where(d.won == 0, -1.0, 0.0))
    d["p_close_side"] = np.where(over, d.p_close, 1 - d.p_close)
    d["clv"] = d.p_close_side - d.p_mkt_side
    d["ev_at_close"] = d.p_close_side * d.price_best - 1
    d["model_err"] = (d.actual - d.mu).abs()
    d["mkt_err"] = (d.actual - d.mkt_mu).abs()
    return d


# ---------------------------------------------------------------- sections


def information_test(d: pd.DataFrame, B: int = 400, seed: int = 0) -> dict:
    """outcome ~ market + (model - market), in log-odds.

    The coefficient on (model - market) is the share of the model's
    disagreement that is real: 0 = the market already knows everything the
    model knows; 1 = the model is right and the market adds nothing.
    """
    x = d.dropna(subset=["y_over"])
    if len(x) < 200:
        return {"n": int(len(x))}
    lm, delta = logit(x.p_mkt), logit(x.p_model) - logit(x.p_mkt)
    X = np.column_stack([np.ones(len(x)), lm, delta])
    y = x.y_over.to_numpy(float)
    beta = logit_fit(X, y)
    gs = _groups(x.game_id)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(B):
        idx = np.concatenate([gs[i] for i in rng.integers(0, len(gs), len(gs))])
        boots.append(logit_fit(X[idx], y[idx]))
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return {
        "n": int(len(x)),
        "market_coef": float(beta[1]), "market_ci": [float(lo[1]), float(hi[1])],
        "model_coef": float(beta[2]), "model_ci": [float(lo[2]), float(hi[2])],
        "p_model_coef_le_0": float((boots[:, 2] <= 0).mean()),
    }


def _bet_row(x: pd.DataFrame, label: str) -> dict:
    """Summary of a set of props bet on the model's side."""
    r = {"group": label, "n": int(len(x))}
    if len(x) == 0:
        return r
    dec = x.dropna(subset=["won"])
    r["pushes"] = int(len(x) - len(dec))
    r["over_share"] = float((x.side == "over").mean())
    if len(dec):
        r["win_rate"], r["win_lo"], r["win_hi"] = ratio_ci(dec.won, np.ones(len(dec)), dec.game_id)
        r["mkt_says"] = float(dec.p_mkt_side.mean())
        r["model_says"] = float(dec.p_model_side.mean())
    one = np.ones(len(x))
    r["roi_best"], r["roi_best_lo"], r["roi_best_hi"] = ratio_ci(x.profit_best, one, x.game_id)
    r["roi_avg"], r["roi_avg_lo"], r["roi_avg_hi"] = ratio_ci(x.profit_avg, one, x.game_id)
    c = x.dropna(subset=["clv"])
    r["n_clv"] = int(len(c))
    if len(c):
        r["clv"], r["clv_lo"], r["clv_hi"] = ratio_ci(c.clv, np.ones(len(c)), c.game_id)
        r["clv_pos_share"] = float((c.clv > 0).mean())
        r["ev_at_close"] = float(c.ev_at_close.mean())
    return r


def edge_buckets(d: pd.DataFrame) -> pd.DataFrame:
    labels = [f"{a:.0%}-{b:.0%}" if b < 1 else f"{a:.0%}+" for a, b in zip(EDGE_BINS[:-1], EDGE_BINS[1:])]
    k = pd.cut(d.abs_edge, EDGE_BINS, labels=labels, include_lowest=True)
    return pd.DataFrame([_bet_row(d[k == lab], lab) for lab in labels])


def bet_tables(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for thr in BET_THRESHOLDS:
        x = d[d.abs_edge >= thr]
        rows.append({"threshold": thr, **_bet_row(x, "all")})
        for s, xs in x.groupby("stat"):
            rows.append({"threshold": thr, **_bet_row(xs, s)})
        for s, xs in x.groupby("side"):
            rows.append({"threshold": thr, **_bet_row(xs, s)})
    return pd.DataFrame(rows)


def blended(d: pd.DataFrame, burn_in_days: int = 10) -> tuple[pd.DataFrame, dict]:
    """Walk-forward 'how much to trust the model': each day, fit the information
    regression on earlier days of the window only, and price today with it."""
    days = sorted(d.game_date.unique())
    out = d.copy()
    out["p_blend"] = np.nan
    path = {}
    for day in days[burn_in_days:]:
        tr = d[(d.game_date < day)].dropna(subset=["y_over"])
        if len(tr) < 500:
            continue
        X = np.column_stack([np.ones(len(tr)), logit(tr.p_mkt), logit(tr.p_model) - logit(tr.p_mkt)])
        beta = logit_fit(X, tr.y_over.to_numpy(float), ridge=1.0)
        m = out.game_date == day
        Xt = np.column_stack([np.ones(m.sum()), logit(out.loc[m, "p_mkt"]), logit(out.loc[m, "p_model"]) - logit(out.loc[m, "p_mkt"])])
        out.loc[m, "p_blend"] = expit(Xt @ beta)
        path[day] = float(beta[2])
    b = out.dropna(subset=["p_blend"]).copy()
    if b.empty:
        return b, path
    b["edge"] = b.p_blend - b.p_mkt
    over = (b.edge > 0).to_numpy()
    b["side"] = np.where(over, "over", "under")
    b["abs_edge"] = b.edge.abs()
    b["p_model_side"] = np.where(over, b.p_blend, 1 - b.p_blend)
    b["p_mkt_side"] = np.where(over, b.p_mkt, 1 - b.p_mkt)
    b["won"] = np.where(over, b.y_over, 1 - b.y_over)
    b["price_best"] = np.where(over, b.best_over, b.best_under)
    b["price_avg"] = np.where(over, b.avg_over, b.avg_under)
    for k in ("best", "avg"):
        b[f"profit_{k}"] = np.where(b.won == 1, b[f"price_{k}"] - 1, np.where(b.won == 0, -1.0, 0.0))
    b["p_close_side"] = np.where(over, b.p_close, 1 - b.p_close)
    b["clv"] = b.p_close_side - b.p_mkt_side
    b["ev_at_close"] = b.p_close_side * b.price_best - 1
    return b, path


# ------------------------------------------------------------------ report


def _pct(v, digits: int = 1) -> str:
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:.{digits}f}%"


def _signed(v, digits: int = 1) -> str:
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:+.{digits}f}%"


def _md_table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _bet_md(t: pd.DataFrame, first: str) -> str:
    rows = []
    for r in t.to_dict("records"):
        if r["n"] == 0:
            rows.append([r[first] if first in r else r["group"], 0] + ["-"] * 7)
            continue
        rows.append([
            r.get(first, r["group"]), r["n"],
            f"{_pct(r.get('win_rate'))} ({_pct(r.get('win_lo'))} to {_pct(r.get('win_hi'))})",
            _pct(r.get("mkt_says")), _pct(r.get("model_says")),
            f"{_signed(r.get('roi_avg'))} ({_signed(r.get('roi_avg_lo'))} to {_signed(r.get('roi_avg_hi'))})",
            _signed(r.get("roi_best")),
            _signed(r.get("clv"), 2) if r.get("n_clv") else "n/a",
            _pct(r.get("over_share"), 0),
        ])
    return _md_table(
        [first.replace("group", "disagreement"), "props", "model side won (95% range)", "market expected", "model expected",
         "ROI at average price (95% range)", "ROI at best price", "line moved our way", "overs"],
        rows,
    )


def verdict(info: dict, bets: pd.DataFrame, has_close: bool) -> list[str]:
    out = []
    if "model_coef" not in info:
        return ["Not enough settled props to judge."]
    c, (lo, hi) = info["model_coef"], info["model_ci"]
    if lo > 0:
        out.append(f"The model knows something the market does not: about {c:.0%} of its disagreement is real (95% range {lo:.0%} to {hi:.0%}).")
    elif hi < 0:
        out.append(f"When the model disagrees with the market, the market is right and the model is wrong beyond chance (coefficient {c:.2f}, range {lo:.2f} to {hi:.2f}).")
    else:
        out.append(f"No evidence the model knows anything the market doesn't: its disagreement carries a weight of {c:.2f} (95% range {lo:.2f} to {hi:.2f}, which includes zero).")
    main = bets[(bets.threshold == BET_THRESHOLDS[1]) & (bets.group == "all")]
    if len(main) and main.iloc[0]["n"] > 0:
        r = main.iloc[0]
        if r["roi_avg_lo"] > 0:
            out.append(f"Betting every disagreement of {BET_THRESHOLDS[1]:.0%} or more made money at average prices: {_signed(r['roi_avg'])} over {int(r['n'])} bets, and the range excludes zero.")
        elif r["roi_avg_hi"] < 0:
            out.append(f"Betting every disagreement of {BET_THRESHOLDS[1]:.0%} or more lost money at average prices: {_signed(r['roi_avg'])} over {int(r['n'])} bets, and the range excludes zero.")
        else:
            out.append(f"Betting every disagreement of {BET_THRESHOLDS[1]:.0%} or more returned {_signed(r['roi_avg'])} at average prices over {int(r['n'])} bets, which is not distinguishable from zero (range {_signed(r['roi_avg_lo'])} to {_signed(r['roi_avg_hi'])}).")
        if has_close and r.get("n_clv", 0) > 0:
            # a move must be both beyond noise and big enough to matter (half a point of probability)
            if r["clv_lo"] > 0 and r["clv"] >= MATERIAL_CLV:
                out.append(f"The market moved toward the model after bet time (by {_signed(r['clv'], 2)} on average), which is the strongest sign of real edge in a sample this size.")
            elif r["clv_hi"] < 0 and r["clv"] <= -MATERIAL_CLV:
                out.append(f"The market moved away from the model after bet time (by {_signed(r['clv'], 2)} on average): the closing line disagreed with these bets.")
            else:
                out.append(f"The closing line did not move meaningfully for or against these bets ({_signed(r['clv'], 2)} on average).")
    return out


def build(res: dict, start: str = config.START, end: str = config.END, write: bool = True) -> dict:
    props = res["props"]
    d = prepare(props)
    dd = d.dropna(subset=["y_over"])
    has_close = bool(d.p_close.notna().any())

    cal_model, cal_mkt = calibration(dd.p_model, dd.y_over), calibration(dd.p_mkt, dd.y_over)
    m_model, m_mkt = prob_metrics(dd.p_model, dd.y_over), prob_metrics(dd.p_mkt, dd.y_over)
    info = information_test(d)
    buckets = edge_buckets(d)
    bets = bet_tables(d)
    blend, path = blended(d)
    blend_bets = pd.DataFrame([{"threshold": t, **_bet_row(blend[blend.abs_edge >= t], "all")} for t in (0.02, 0.03, 0.05)]) if len(blend) else pd.DataFrame()
    by_stat = []
    for s, x in d.groupby("stat"):
        xs = x.dropna(subset=["y_over"])
        by_stat.append({
            "stat": s, "props": int(len(x)),
            "model_mae": float(x.model_err.mean()), "market_mae": float(x.mkt_err.mean()),
            "model_brier": prob_metrics(xs.p_model, xs.y_over)["brier"], "market_brier": prob_metrics(xs.p_mkt, xs.y_over)["brier"],
            "over_rate": float(xs.y_over.mean()), "market_over": float(xs.p_mkt.mean()), "model_over": float(xs.p_model.mean()),
            "info_coef": information_test(x, B=200).get("model_coef", float("nan")),
        })
    by_stat = pd.DataFrame(by_stat)
    status = props.status.value_counts().to_dict()
    ac = res["absence_check"]
    lines_v = verdict(info, bets, has_close)

    summary = {
        "window": [start, end], "coverage": res["coverage"], "props_by_status": {k: int(v) for k, v in status.items()},
        "props_scored": int(len(d)), "pushes": int(d.y_over.isna().sum()),
        "calibration": {"model": m_model, "market": m_mkt},
        "accuracy": {"model_mae": float(d.model_err.mean()), "market_mae": float(d.mkt_err.mean())},
        "information_test": info, "absence_check": ac, "verdict": lines_v,
        "blend_weight_path": path, "unmatched_names": res["unmatched"],
    }

    md = [f"# NBA props scorecard: {start} to {end}", ""]
    md += ["## Verdict", ""] + [f"- {v}" for v in lines_v] + [""]
    cov = res["coverage"]
    md += ["## What was tested", "",
           f"- {cov['games_with_bet_lines']} of {cov['games_in_window']} games had bet-time lines; {cov['games_with_close_lines']} had closing lines.",
           f"- {len(props)} props on the bet-time board; {len(d)} scored. Left out: {status.get('void', 0)} where the player did not play (bets void), "
           f"{status.get('no_model', 0)} with no model history, {status.get('unmatched', 0)} whose name could not be matched.",
           f"- Books: {', '.join(cov['books'])}.", ""]
    md += ["## 1. Is the model calibrated?", "",
           _md_table(["", "props", "Brier (lower is better)", "log loss", "calibration error"],
                     [["Model", m_model["n"], f"{m_model['brier']:.4f}", f"{m_model['log_loss']:.4f}", _pct(m_model["ece"], 2)],
                      ["Market (no-vig)", m_mkt["n"], f"{m_mkt['brier']:.4f}", f"{m_mkt['log_loss']:.4f}", _pct(m_mkt["ece"], 2)]]), "",
           "When the model says X% for the over, how often did the over hit?", "",
           _md_table(["model said", "props", "over hit", "gap"], [[_pct(r.predicted), int(r.n), _pct(r.actual), _signed(r.gap)] for r in cal_model.itertuples()]), "",
           f"Projection error (average miss): model {d.model_err.mean():.3f}, market {d.mkt_err.mean():.3f}.", ""]
    md += ["## 2. Does the model know anything the market doesn't?", ""]
    if "model_coef" in info:
        md += [f"Weight on the model's disagreement: **{info['model_coef']:.2f}** (95% range {info['model_ci'][0]:.2f} to {info['model_ci'][1]:.2f}). "
               "0 means the market already knows everything the model knows; 1 means the model is right and the market adds nothing.",
               f"Weight on the market: {info['market_coef']:.2f} (range {info['market_ci'][0]:.2f} to {info['market_ci'][1]:.2f}); 1.00 means the market is well calibrated.", ""]
    md += ["By stat:", "",
           _md_table(["stat", "props", "model miss", "market miss", "model Brier", "market Brier", "overs hit", "market expected", "model expected", "disagreement weight"],
                     [[r.stat, r.props, f"{r.model_mae:.3f}", f"{r.market_mae:.3f}", f"{r.model_brier:.4f}", f"{r.market_brier:.4f}",
                       _pct(r.over_rate), _pct(r.market_over), _pct(r.model_over), f"{r.info_coef:.2f}"] for r in by_stat.itertuples()]), ""]
    md += ["## 3. When the model disagrees, who is right?", "",
           "Each prop is bet on the model's side. Disagreement is model probability minus the market's no-vig probability. "
           f"A bet at -110 needs {_pct(BREAKEVEN_110)} to break even.", "", _bet_md(buckets, "group"), ""]
    md += ["## 4. Would betting the disagreements have paid?", ""]
    for thr in BET_THRESHOLDS:
        md += [f"Disagreement of {thr:.0%} or more:", "", _bet_md(bets[bets.threshold == thr], "group"), ""]
    md += ["## 5. Trusting the model only as much as it has earned", "",
           "Each day the disagreement weight is re-estimated from earlier days of this window only, and that day's props are priced with the blend. "
           "This is the version to bet: it shrinks the model toward the market by however much the evidence says.", ""]
    if len(blend_bets):
        md += [f"Days priced this way: {blend.game_date.nunique()}. Weight on first day {list(path.values())[0]:.2f}, last day {list(path.values())[-1]:.2f}.", "",
               _bet_md(blend_bets.assign(group=[f"{t:.0%}+" for t in blend_bets.threshold]), "group"), ""]
    else:
        md += ["Not enough days in the window to run it.", ""]
    md += ["## Checks on the backtest itself", "",
           f"- Who is out, inferred from the bet-time board and graded afterwards: {ac['status_right']} of {ac['rotation_players']} rotation players called correctly "
           f"({_pct(ac['status_right'] / max(ac['rotation_players'], 1))}). Of {ac['new_out_actual']} players who newly sat, the board caught {ac['new_out_caught']}; "
           f"of {ac['called_out']} it called out, {ac['called_out_right']} really sat.",
           f"- League drift factor applied to points over the window: {res['drift'].pts.min():.3f} to {res['drift'].pts.max():.3f}.",
           f"- Names not matched to a box score: {len(res['unmatched'])}" + (f" ({', '.join(res['unmatched'][:12])}{'...' if len(res['unmatched']) > 12 else ''})." if res["unmatched"] else "."), ""]
    text = "\n".join(md)

    if write:
        out = config.scorecard_dir(start, end)
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.md").write_text(text)
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
        d.round(5).to_csv(out / "props_scored.csv", index=False)
        cal_model.assign(source="model").round(5).pipe(lambda a: pd.concat([a, cal_mkt.assign(source="market").round(5)])).to_csv(out / "calibration.csv", index=False)
        buckets.round(5).to_csv(out / "edge_buckets.csv", index=False)
        bets.round(5).to_csv(out / "bets_by_threshold.csv", index=False)
        by_stat.round(5).to_csv(out / "by_stat.csv", index=False)
    return {"summary": summary, "markdown": text, "props": d, "buckets": buckets, "bets": bets, "by_stat": by_stat, "blend": blend}
