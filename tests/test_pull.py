"""The pull, against a fake Odds API: no network, no credits."""
import pandas as pd
import pytest

from nbaprops import config, lines
from nbaprops.oddsapi import OddsApiError, OddsClient, OutOfBudget

MARKETS = ["player_points", "player_rebounds"]
SNAPS = {"bet": 120, "close": 10}


class FakeClient(OddsClient):
    def __init__(self, credits, fail_on=(), price=None):
        super().__init__(reserve=100)
        self.remaining, self.used = credits, 0
        self.calls, self.fail_on, self.price = [], set(fail_on), price

    def check(self):
        return self.remaining

    def _request(self, path, params, tries=4):
        self.calls.append((path, dict(params)))
        if "/events/" in path:
            eid = path.split("/events/")[1].split("/")[0]
            if eid in self.fail_on:
                raise OddsApiError("Odds API request failed: HTTP 404")
            cost = self.price or 10 * len(params["markets"].split(","))
            body = {"timestamp": params["date"], "data": {"id": eid, "bookmakers": [{"key": "bk", "markets": [
                {"key": "player_points", "last_update": "x", "outcomes": [
                    {"name": "Over", "description": "Some Player", "price": -110, "point": 20.5},
                    {"name": "Under", "description": "Some Player", "price": -110, "point": 20.5}]}]}]}}
        else:
            cost = 1
            body = {"timestamp": params["date"], "data": [
                {"id": "e1", "commence_time": "2026-11-14T00:10:00Z", "home_team": "New York Knicks", "away_team": "Boston Celtics"},
                {"id": "e2", "commence_time": "2026-11-14T03:10:00Z", "home_team": "Los Angeles Clippers", "away_team": "Utah Jazz"},
                {"id": "e3", "commence_time": "2026-11-14T01:10:00Z", "home_team": "Miami Heat", "away_team": "Orlando Magic"}]}
        self.remaining -= cost
        self.spent_this_run += cost
        return body, cost


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    monkeypatch.setattr(config, "RAW_ODDS", tmp_path / "data" / "raw_odds")
    games = pd.DataFrame({
        "game_id": ["1", "2", "3"], "game_date": ["2026-11-13"] * 3, "tip_utc": ["t"] * 3,
        "home": ["NY", "LAC", "MIA"], "away": ["BOS", "UTAH", "ORL"],
        "home_name": ["New York Knicks", "LA Clippers", "Miami Heat"], "away_name": ["Boston Celtics", "Utah Jazz", "Orlando Magic"],
    })
    games["key"] = ["celtics@knicks", "jazz@clippers", "magic@heat"]
    monkeypatch.setattr(lines, "window_games", lambda s, e: games)
    return games


def test_estimate_matches_what_a_pull_spends(world):
    p = lines.plan("2026-11-13", "2026-11-13", MARKETS, SNAPS, ["us"])
    assert p["estimate"] == 1 + 3 * 2 * 20 == 121
    c = FakeClient(10_000)
    st = lines.pull("2026-11-13", "2026-11-13", MARKETS, SNAPS, ["us"], client=c)
    assert st["spent"] == 121 and st["calls"] == 6 and st["stopped"] is None
    # snapshot times are tip minus the offset, and no request ever carries a key
    asked = sorted(pr["date"] for path, pr in c.calls if "/events/e1/" in path)
    assert asked == ["2026-11-13T22:10:00Z", "2026-11-14T00:00:00Z"]
    assert all("apiKey" not in pr for _, pr in c.calls)
    assert lines.plan("2026-11-13", "2026-11-13", MARKETS, SNAPS, ["us"])["estimate"] == 0


def test_rerun_resumes_without_paying_twice(world):
    lines.pull("2026-11-13", "2026-11-13", MARKETS, SNAPS, ["us"], client=FakeClient(10_000))
    c2 = FakeClient(10_000)
    st = lines.pull("2026-11-13", "2026-11-13", MARKETS, SNAPS, ["us"], client=c2)
    assert st["spent"] == 0 and st["calls"] == 0 and st["skipped_cached"] == 6
    df = lines.build_csv("2026-11-13", "2026-11-13", SNAPS)
    assert len(df) == 6 and set(df.game_id) == {"1", "2", "3"} and set(df.snapshot) == {"bet", "close"}
    assert (df.over_price == -110).all() and (df.line == 20.5).all()


def test_stops_at_the_credit_floor_then_resumes(world):
    c = FakeClient(100 + 1 + 20 * 3 + 5)  # enough for the event list and three odds calls
    st = lines.pull("2026-11-13", "2026-11-13", MARKETS, SNAPS, ["us"], client=c)
    assert st["stopped"] and st["calls"] == 3 and c.remaining >= 100
    st2 = lines.pull("2026-11-13", "2026-11-13", MARKETS, SNAPS, ["us"], client=FakeClient(10_000))
    assert st2["calls"] == 3 and st2["skipped_cached"] == 3


def test_one_bad_event_does_not_sink_the_run(world):
    st = lines.pull("2026-11-13", "2026-11-13", MARKETS, SNAPS, ["us"], client=FakeClient(10_000, fail_on={"e2"}))
    assert st["calls"] == 4 and len(st["errors"]) == 2 and st["stopped"] is None
    st2 = lines.pull("2026-11-13", "2026-11-13", MARKETS, SNAPS, ["us"], client=FakeClient(10_000))
    assert st2["calls"] == 2  # only the failed event is retried


def test_aborts_if_a_call_costs_more_than_documented(world):
    st = lines.pull("2026-11-13", "2026-11-13", MARKETS, SNAPS, ["us"], client=FakeClient(10_000, price=400))
    assert st["stopped"] and "more than" in st["stopped"] and st["calls"] == 1  # stops after one, keeps what it paid for


def test_key_never_appears_in_errors(monkeypatch):
    monkeypatch.setenv("ODDS_API_KEY", "SECRETKEY123")
    c = OddsClient()
    assert c._scrub("failed for SECRETKEY123 somewhere") == "failed for *** somewhere"

    class Boom:
        def get(self, url, params=None, headers=None, timeout=None):
            import requests
            raise requests.ConnectionError(f"{url}?apiKey=SECRETKEY123")

    c._s = Boom()
    monkeypatch.setattr("time.sleep", lambda s: None)
    with pytest.raises(OddsApiError) as e:
        c._request("/v4/sports", {})
    assert "SECRETKEY123" not in str(e.value)


def test_fresh_checkout_with_only_the_csv_does_not_pay_again(world):
    import shutil

    lines.pull("2026-11-13", "2026-11-13", MARKETS, SNAPS, ["us"], client=FakeClient(10_000))
    before = lines.build_csv("2026-11-13", "2026-11-13", SNAPS)
    shutil.rmtree(config.RAW_ODDS)  # what a new session sees: the committed CSV, no raw cache
    assert lines.plan("2026-11-13", "2026-11-13", MARKETS, SNAPS, ["us"])["estimate"] == 0
    c = FakeClient(10_000)
    st = lines.pull("2026-11-13", "2026-11-13", MARKETS, SNAPS, ["us"], client=c)
    assert st["spent"] == 0 and c.calls == []
    after = lines.build_csv("2026-11-13", "2026-11-13", SNAPS)
    assert len(after) == len(before) == 6


def test_fresh_checkout_resumes_a_half_finished_pull(world):
    import shutil

    lines.pull("2026-11-13", "2026-11-13", MARKETS, SNAPS, ["us"], client=FakeClient(100 + 1 + 20 * 3 + 5))
    lines.build_csv("2026-11-13", "2026-11-13", SNAPS)
    shutil.rmtree(config.RAW_ODDS)
    p = lines.plan("2026-11-13", "2026-11-13", MARKETS, SNAPS, ["us"])
    assert p["estimate"] == 1 + 3 * 20  # the event list again (1 credit) and the three missing calls
    st = lines.pull("2026-11-13", "2026-11-13", MARKETS, SNAPS, ["us"], client=FakeClient(10_000))
    assert st["calls"] == 3 and st["spent"] == 61
    assert len(lines.build_csv("2026-11-13", "2026-11-13", SNAPS)) == 6


def test_oversized_lines_file_is_gzipped_and_still_resumes(world, monkeypatch):
    lines.pull("2026-11-13", "2026-11-13", MARKETS, SNAPS, ["us"], client=FakeClient(10_000))
    monkeypatch.setattr(config, "MAX_PLAIN_CSV_BYTES", 10)
    lines.build_csv("2026-11-13", "2026-11-13", SNAPS)
    f = config.lines_file("2026-11-13", "2026-11-13")
    assert f.name.endswith(".csv.gz") and not config.lines_path("2026-11-13", "2026-11-13").exists()
    assert len(lines.load_csv("2026-11-13", "2026-11-13")) == 6
    assert lines.plan("2026-11-13", "2026-11-13", MARKETS, SNAPS, ["us"])["estimate"] == 0
