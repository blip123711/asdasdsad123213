"""Small shared helpers: odds maths and name normalisation."""
from __future__ import annotations

import re
import unicodedata

import numpy as np

# ---------------------------------------------------------------- odds maths


def american_to_decimal(a):
    """American odds -> decimal odds (stake included). Works on scalars or arrays."""
    a = np.asarray(a, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(a > 0, 1.0 + a / 100.0, 1.0 + 100.0 / np.abs(a))


def implied_prob(a):
    """American odds -> implied probability, vig included."""
    return 1.0 / american_to_decimal(a)


def devig_over(over_price, under_price):
    """No-vig P(over) from a two-way price pair (multiplicative method)."""
    po, pu = implied_prob(over_price), implied_prob(under_price)
    return po / (po + pu)


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def expit(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


# ------------------------------------------------------------------- names

_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def norm_name(name: str) -> str:
    """'Luka Dončić' -> 'luka doncic', 'Jaime Jaquez Jr.' -> 'jaime jaquez'."""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z ]", "", s.lower().replace("-", " "))
    parts = [p for p in s.split() if p not in _SUFFIXES]
    return " ".join(parts)


def match_player(name: str, candidates: dict[str, str]) -> str | None:
    """Match a sportsbook player name to an id.

    `candidates` maps normalised name -> id for the players in one game, so the
    search space is ~30 names and loose matching is safe.
    """
    n = norm_name(name)
    if n in candidates:
        return candidates[n]
    parts = n.split()
    if not parts:
        return None
    # same last name + same first initial (handles Nic/Nicolas, Herb/Herbert ...)
    hits = [pid for c, pid in candidates.items() if c.split() and c.split()[-1] == parts[-1] and c[0] == n[0]]
    if len(set(hits)) == 1:
        return hits[0]
    # initials squashed differently: 'pj washington' vs 'p j washington'
    squashed = n.replace(" ", "")
    hits = [pid for c, pid in candidates.items() if c.replace(" ", "") == squashed]
    if len(set(hits)) == 1:
        return hits[0]
    return None


_TWO_WORD_NICKS = ("trail blazers",)


def team_nick(full_name: str) -> str:
    """'Los Angeles Clippers' / 'LA Clippers' -> 'clippers'."""
    s = str(full_name).lower().strip()
    for n in _TWO_WORD_NICKS:
        if s.endswith(n):
            return n
    return s.split()[-1]
