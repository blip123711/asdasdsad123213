"""Thin client for The Odds API.

Key handling
------------
The key is never written to disk, logged, or put in an exception message.
  * In the Claude cloud environment the network proxy injects the key, so no
    key is needed here at all.
  * Elsewhere, set ODDS_API_KEY in your shell; it is sent as a request header.

Credits
-------
Every response carries the account's remaining credits; the client tracks them
and refuses a paid call that would take the account below `reserve`.
"""
from __future__ import annotations

import os
import time

import requests

from . import config


class OddsApiError(RuntimeError):
    pass


class OutOfBudget(OddsApiError):
    pass


class OddsClient:
    def __init__(self, reserve: int = config.CREDIT_RESERVE):
        self._key = os.environ.get("ODDS_API_KEY") or None
        self.reserve = reserve
        self.remaining: int | None = None
        self.used: int | None = None
        self.spent_this_run = 0
        self._s = requests.Session()

    # -- internals ---------------------------------------------------------
    def _scrub(self, text: str) -> str:
        return text.replace(self._key, "***") if self._key else text

    def _request(self, path: str, params: dict, tries: int = 4) -> tuple[object, int]:
        headers = {"X-Api-Key": self._key} if self._key else {}
        last = "no response"
        for i in range(tries):
            try:
                r = self._s.get(config.ODDS_HOST + path, params=params, headers=headers, timeout=45)
            except requests.RequestException as e:
                # str(e) can contain the full URL; report only the error type
                last = type(e).__name__
                time.sleep(2 * (i + 1))
                continue
            self._read_quota(r)
            if r.status_code == 200:
                cost = int(float(r.headers.get("x-requests-last", 0) or 0))
                self.spent_this_run += cost
                return r.json(), cost
            try:
                msg = r.json().get("message", "")
            except ValueError:
                msg = ""
            last = self._scrub(f"HTTP {r.status_code} {msg}".strip())
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(3 * (i + 1))
                continue
            break  # 4xx: retrying will not help
        raise OddsApiError(f"Odds API request to {path} failed: {last}")

    def _read_quota(self, r: requests.Response) -> None:
        rem, used = r.headers.get("x-requests-remaining"), r.headers.get("x-requests-used")
        if rem is not None:
            self.remaining = int(float(rem))
        if used is not None:
            self.used = int(float(used))

    def _guard(self, worst_case_cost: int) -> None:
        if self.remaining is None:
            self.check()
        if self.remaining - worst_case_cost < self.reserve:
            raise OutOfBudget(
                f"stopping: {self.remaining} credits left, next call could cost {worst_case_cost}, "
                f"reserve is {self.reserve}"
            )

    # -- free --------------------------------------------------------------
    def check(self) -> int:
        """Validate the key and read credits left. Costs nothing."""
        self._request("/v4/sports", {})
        if self.remaining is None:
            raise OddsApiError("Odds API did not report remaining credits")
        return self.remaining

    # -- paid --------------------------------------------------------------
    def historical_events(self, snapshot_iso: str, commence_from: str, commence_to: str) -> tuple[dict, int]:
        """Events known at `snapshot_iso` that tip in [commence_from, commence_to]. 1 credit."""
        self._guard(1)
        return self._request(
            f"/v4/historical/sports/{config.SPORT}/events",
            {"date": snapshot_iso, "commenceTimeFrom": commence_from, "commenceTimeTo": commence_to, "dateFormat": "iso"},
        )

    def historical_event_odds(self, event_id: str, snapshot_iso: str, markets: list[str], regions: list[str]) -> tuple[dict, int]:
        """Prop odds for one event as of `snapshot_iso`. 10 credits x markets returned x regions."""
        self._guard(10 * len(markets) * len(regions))
        return self._request(
            f"/v4/historical/sports/{config.SPORT}/events/{event_id}/odds",
            {
                "date": snapshot_iso,
                "regions": ",".join(regions),
                "markets": ",".join(markets),
                "oddsFormat": "american",
                "dateFormat": "iso",
            },
        )
