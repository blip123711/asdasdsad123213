"""Runs the real pipeline against FAKE markets with a known answer.

Needs the box-score cache (`python -m nbaprops boxscores`); skipped without it.
Takes a couple of minutes because it fits the real models once.
"""
import numpy as np
import pytest

from nbaprops import backtest, config, espn, features, lines, model, scorecard

from synth_market import write_fake_odds

START, END = "2026-11-13", "2026-11-26"


@pytest.fixture(scope="module")
def fitted():
    if not espn.BOX_CSV.exists():
        pytest.skip("box scores not downloaded")
    return backtest.fit_models(end=END, quiet=True)


@pytest.fixture(scope="module")
def world(fitted):
    g, b, f, snaps, wf = fitted
    pred = wf.predict(f)  # sees who actually sat: better informed than the backtest is allowed to be
    pred = model.apply_drift(f, pred, model.drift_factors(f, pred))
    dists = model.fit_dists(f, pred, before=START)
    games = g[(g.game_date >= START) & (g.game_date <= END)]
    win = f.loc[pred.index][lambda x: (x.game_date >= START) & (x.game_date <= END)]
    return games, win, pred.loc[win.index], dists


def _run(kind, world, fitted, tmp_path, monkeypatch):
    games, win, sharp, dists = world
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    monkeypatch.setattr(config, "RAW_ODDS", tmp_path / "data" / "raw_odds")
    monkeypatch.setattr(config, "OUT", tmp_path / "out")
    if kind == "soft":      # a book that just posts trailing averages
        mkt = win[[f"base_{s}" for s in features.STAT_COLS]].rename(columns=lambda c: c.replace("base_", "mu_"))
        close = sharp
    elif kind == "informed":  # a book with the model's own projection plus true injury news
        mkt = close = sharp[[f"mu_{s}" for s in features.STAT_COLS]].copy()
    else:                   # a book that already knows part of the outcome
        mkt = sharp[[f"mu_{s}" for s in features.STAT_COLS]].copy()
        for s in features.STAT_COLS:
            mkt[f"mu_{s}"] = 0.7 * mkt[f"mu_{s}"] + 0.3 * np.maximum(win[s], 0.3)
        close = mkt
    n = write_fake_odds(config.RAW_ODDS, games, win, mkt, close, dists)
    assert n > 1000
    df = lines.build_csv(START, END, config.SNAPSHOTS)
    assert set(df.snapshot) == {"bet", "close"} and df.over_price.notna().all()
    res = backtest.run(START, END, quiet=True, fitted=fitted)
    out = scorecard.build(res, START, END)
    assert (config.scorecard_dir(START, END) / "summary.md").exists()
    return res, out


def test_soft_market_is_detected_as_beatable(world, fitted, tmp_path, monkeypatch, capsys):
    res, out = _run("soft", world, fitted, tmp_path, monkeypatch)
    info = out["summary"]["information_test"]
    bets = out["bets"]
    main = bets[(bets.threshold == 0.05) & (bets.group == "all")].iloc[0]
    with capsys.disabled():
        print("\n\n===== SOFT (beatable) fake market =====\n" + out["markdown"])
    assert res["props"].status.eq("ok").mean() > 0.95
    assert info["model_ci"][0] > 0, "model should carry real information against a naive book"
    assert main.roi_avg > 0 and main.clv > 0


def test_sharp_market_is_detected_as_unbeatable(world, fitted, tmp_path, monkeypatch, capsys):
    res, out = _run("sharp", world, fitted, tmp_path, monkeypatch)
    info = out["summary"]["information_test"]
    bets = out["bets"]
    main = bets[(bets.threshold == 0.05) & (bets.group == "all")].iloc[0]
    with capsys.disabled():
        print("\n\n===== SHARP (unbeatable) fake market =====\n" + "\n".join(out["markdown"].split("\n")[:8]))
        print(f"model weight {info['model_coef']:.2f} {info['model_ci']}, ROI avg {main.roi_avg:+.3f}, n {main.n}")
    assert info["model_ci"][0] <= 0, "model must not be credited with information it does not have"
    assert main.roi_avg < 0
    assert not any("knows something the market does not" in v for v in out["summary"]["verdict"])


def test_better_informed_market_gives_no_false_edge(world, fitted, tmp_path, monkeypatch, capsys):
    """The realistic trap: the book knows who is really out, the model has to infer it.
    Every disagreement is then the model's own error, and the scorecard must not call it edge."""
    res, out = _run("informed", world, fitted, tmp_path, monkeypatch)
    info = out["summary"]["information_test"]
    main = out["bets"][(out["bets"].threshold == 0.03) & (out["bets"].group == "all")].iloc[0]
    with capsys.disabled():
        print("\n\n===== INFORMED fake market (knows true injuries) =====")
        print("\n".join(out["summary"]["verdict"]))
        print(f"model weight {info['model_coef']:.2f} {np.round(info['model_ci'], 2)}, bets at 3%+: {int(main.n)}, ROI avg {main.roi_avg:+.3f} ({main.roi_avg_lo:+.3f} to {main.roi_avg_hi:+.3f})")
    assert info["model_ci"][0] <= 0
    assert main.n == 0 or main.roi_avg_lo < 0
    assert not any("knows something the market does not" in v or "strongest sign" in v for v in out["summary"]["verdict"])
