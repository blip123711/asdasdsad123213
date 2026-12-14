import numpy as np
import pandas as pd
import pytest

from nbaprops import dist, market, util
from nbaprops.features import Cand, absence_feats, infer_active
from nbaprops.scorecard import logit_fit, ratio_ci


def test_odds_maths():
    assert util.american_to_decimal(-110) == pytest.approx(1.9091, abs=1e-4)
    assert util.american_to_decimal(150) == pytest.approx(2.5)
    assert util.devig_over(-110, -110) == pytest.approx(0.5)
    assert util.devig_over(-130, 100) == pytest.approx(0.5306, abs=1e-4)


def test_names():
    assert util.norm_name("Luka Dončić") == "luka doncic"
    assert util.norm_name("Jaime Jaquez Jr.") == "jaime jaquez"
    c = {"nicolas claxton": "1", "pj washington": "2", "jalen williams": "3", "jaylin williams": "4"}
    assert util.match_player("Nic Claxton", c) == "1"
    assert util.match_player("P.J. Washington", c) == "2"
    assert util.match_player("Jalen Williams", c) == "3"
    assert util.match_player("J. Williams", c) is None  # ambiguous: refuse to guess
    assert util.team_nick("Los Angeles Clippers") == util.team_nick("LA Clippers") == "clippers"
    assert util.team_nick("Portland Trail Blazers") == "trail blazers"


def test_distribution_is_coherent():
    d = dist.uncalibrated(1.0, 0.8)
    mu = np.array([4.0, 12.0, 25.0])
    po, pu = d.p_over(mu, 11.5), d.p_under(mu, 11.5)
    assert np.allclose(po + pu, 1.0)                      # half-point line: no push
    assert (np.diff(po) > 0).all()                        # higher mean, more overs
    push = 1 - d.p_over(12.0, 12) - d.p_under(12.0, 12)   # whole-number line: push has mass
    assert 0.02 < push[0] < 0.2
    assert d.implied_mean(11.5, float(po[1])) == pytest.approx(12.0, abs=0.01)
    line = d.book_line(mu)
    assert np.all(np.abs(d.p_over(mu, line) - 0.5) < 0.12)


def test_calibration_map_fixes_a_wrong_shape():
    rng = np.random.default_rng(0)
    mu = rng.uniform(8, 25, 20000)
    y = np.clip(np.round(rng.normal(mu, 0.45 * np.sqrt(mu) * 2)), 0, None)  # symmetric, not NB
    d = dist.fit_stat_dist(y[:15000], mu[:15000])
    u = d.pit(y[15000:], mu[15000:], rng)
    h = np.histogram(u, 10, (0, 1))[0] / 5000
    assert np.abs(h - 0.1).max() < 0.02


def _lines(rows):
    cols = ["snapshot", "game_id", "stat", "player", "book", "line", "over_price", "under_price"]
    df = pd.DataFrame(rows, columns=cols)
    for c, v in {"game_date": "2026-11-13", "event_id": "e", "commence_time": "t", "home": "NY", "away": "BOS", "snap_ts": "t"}.items():
        df[c] = v
    return df


def test_consensus_picks_modal_line_and_best_price():
    c = market.consensus(_lines([
        ["bet", "g", "pts", "A", "b1", 24.5, -110, -110],
        ["bet", "g", "pts", "A", "b2", 24.5, -105, -115],
        ["bet", "g", "pts", "A", "b3", 25.5, 100, -120],
        ["bet", "g", "pts", "A", "b4", 24.5, -120, None],   # one-sided: ignored
    ]))
    r = c.iloc[0]
    assert r.line == 24.5 and r.n_books == 2 and r.n_books_any == 3 and r.n_lines == 2
    assert r.best_over == pytest.approx(util.american_to_decimal(-105)) and r.best_over_book == "b2"
    assert r.best_under == pytest.approx(util.american_to_decimal(-110)) and r.best_under_book == "b1"
    assert r.p_mkt == pytest.approx((0.5 + util.devig_over(-105, -115)) / 2)


def test_board_inference_never_needs_the_result():
    star = Cand("star", "G", 34, 20, 25, 5, 7, 0)
    role = Cand("role", "F", 18, 6, 7, 4, 1, 0)
    hurt = Cand("hurt", "C", 28, 9, 12, 9, 2, 3)
    cands = [star, role, hurt]
    # board up, star missing from it -> treated as out; role player carries forward
    assert infer_active(cands, {"a", "b", "c", "role2"}) == {"role"}
    # star listed -> plays; long-term absentee with a line -> returning
    assert infer_active(cands, {"star", "hurt", "x", "y"}) == {"star", "hurt", "role"}
    # thin board (props not posted yet) -> assume last game's rotation
    assert infer_active(cands, {"x"}) == {"star", "role"}
    team, bypos = absence_feats(cands, {"role"})
    assert team["miss_min_new"] == 34 and team["miss_min_old"] == 28 and team["n_out_new"] == 1
    assert bypos["G"]["miss_min_new_pos"] == 34 and bypos["C"]["miss_min_old_pos"] == 28
    team, _ = absence_feats(cands, {"star", "role", "hurt"})
    assert team["ret_min"] == 28 and team["miss_min_new"] == 0


def test_statistics_helpers():
    rng = np.random.default_rng(0)
    x = rng.normal(size=4000)
    y = (rng.uniform(size=4000) < 1 / (1 + np.exp(-(0.3 + 0.8 * x)))).astype(float)
    b = logit_fit(np.column_stack([np.ones(4000), x]), y)
    assert b[0] == pytest.approx(0.3, abs=0.1) and b[1] == pytest.approx(0.8, abs=0.1)
    est, lo, hi = ratio_ci(y, np.ones(4000), pd.Series(np.arange(4000) // 20))
    assert lo < est < hi and hi - lo < 0.06
