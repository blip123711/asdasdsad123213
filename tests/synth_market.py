"""A FAKE sportsbook, for testing only.

Writes files shaped exactly like Odds API responses into a temp folder, with
lines generated from a market whose skill we control. Because we know the right
answer, this tells us whether the scorecard can tell a beatable market from an
unbeatable one. Nothing here ever touches real line data.
"""
from __future__ import annotations

import json

import numpy as np

from nbaprops import config, features

BOOKS = ["fakebook_a", "fakebook_b", "fakebook_c", "fakebook_d", "fakebook_e"]
STAT_TO_MARKET = {v: k for k, v in config.MARKETS.items()}


def _american(p: float) -> int:
    p = min(max(p, 0.02), 0.98)
    return int(round(-100 * p / (1 - p))) if p >= 0.5 else int(round(100 * (1 - p) / p))


def write_fake_odds(raw_dir, games, f, market_mu, close_mu, dists, seed: int = 0, hold: float = 1.045) -> int:
    """market_mu / close_mu: frames indexed like `f` with columns mu_<stat>."""
    rng = np.random.default_rng(seed)
    n = 0
    for day, gd in games.groupby("game_date"):
        ev = [{"id": f"evt{r.game_id}", "sport_key": "basketball_nba", "commence_time": r.tip_utc,
               "home_team": r.home_name, "away_team": r.away_name} for r in gd.itertuples()]
        p = raw_dir / "events" / f"{day}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"timestamp": f"{day}T14:00:00Z", "data": ev}))
        for r in gd.itertuples():
            rows = f[(f.game_id == r.game_id) & (f.min_base >= 20) & (f.gp_total >= 5)]
            rows = rows[rows.index.isin(market_mu.index)]
            names = rows.player.tolist()
            for snap, mus in (("bet", market_mu), ("close", close_mu)):
                books = []
                for bk in BOOKS:
                    markets = []
                    for s in features.STAT_COLS:
                        outs = []
                        if len(rows):
                            mu = mus.loc[rows.index, f"mu_{s}"].to_numpy(float) * np.exp(rng.normal(0, 0.01, len(rows)))
                            line = dists[s].book_line(mu)
                            po = dists[s].p_over(mu, line)
                            for name, l, q in zip(names, line, po):
                                outs.append({"name": "Over", "description": name, "price": _american(q * hold), "point": float(l)})
                                outs.append({"name": "Under", "description": name, "price": _american((1 - q) * hold), "point": float(l)})
                                n += 1
                        markets.append({"key": STAT_TO_MARKET[s], "last_update": r.tip_utc, "outcomes": outs})
                    books.append({"key": bk, "title": bk, "markets": markets})
                o = raw_dir / snap / f"evt{r.game_id}.json"
                o.parent.mkdir(parents=True, exist_ok=True)
                o.write_text(json.dumps({"timestamp": r.tip_utc, "data": {"id": f"evt{r.game_id}", "bookmakers": books}}))
    return n
