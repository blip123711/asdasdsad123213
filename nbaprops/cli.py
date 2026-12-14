"""Command line:  python -m nbaprops <boxscores|estimate|pull|score>"""
from __future__ import annotations

import argparse

from . import config


def _plan_args(a) -> tuple[list[str], dict[str, int]]:
    markets = a.markets.split(",") if a.markets else list(config.MARKETS)
    bad = [m for m in markets if m not in config.MARKETS]
    if bad:
        raise SystemExit(f"unknown market(s): {', '.join(bad)}. Known: {', '.join(config.MARKETS)}")
    snaps = dict(config.SNAPSHOTS)
    if a.no_close:
        snaps.pop("close", None)
    return markets, snaps


def cmd_boxscores(a) -> int:
    from . import espn

    espn.update()
    return 0


def cmd_estimate(a) -> int:
    from . import espn, lines
    from .oddsapi import OddsClient

    espn.update(quiet=True)
    markets, snaps = _plan_args(a)
    client = OddsClient()
    left = client.check()
    p = lines.plan(a.start, a.end, markets, snaps, config.REGIONS)
    print(f"Odds API key: OK")
    print(f"Credits left: {left:,}   (used this period: {client.used:,})")
    print()
    print(f"Window: {p['start']} to {p['end']}  |  {p['games']} games on {p['game_days']} days")
    print(f"Markets: {', '.join(markets)}")
    print(f"Snapshots: " + ", ".join(f"{k} ({v} min before tip)" for k, v in snaps.items()))
    print(f"Already downloaded: {p['odds_calls_cached']} of {p['games'] * len(snaps)} odds calls")
    print()
    print(f"PULL ESTIMATE: up to {p['estimate']:,} credits")
    print(f"  = {p['event_lists_todo']} event lists x 1  +  {p['odds_calls_todo']} odds calls x {p['credits_per_odds_call']}")
    print(f"  Credits left afterwards: about {left - p['estimate']:,}  (the pull stops itself at {config.CREDIT_RESERVE:,})")
    print("  This is a ceiling: a market a book did not offer, or an empty snapshot, is not charged.")
    if p["estimate"] == 0:
        print("  Nothing left to download.")
    elif left - p["estimate"] < config.CREDIT_RESERVE:
        print()
        print("NOT ENOUGH CREDITS for this plan. Cheaper options:")
    if p["estimate"] > 0:
        print()
        print("Other ways to cut it (full cost for this window):")
        g, d = p["games"], p["game_days"]
        for label, nm, ns in [
            ("4 markets, bet + close", 4, 2), ("3 markets, bet + close", 3, 2),
            ("4 markets, bet only (no closing-line check)", 4, 1), ("2 markets, bet + close", 2, 2),
        ]:
            print(f"  {label:46s} {d + g * ns * nm * 10:>7,}")
    if left <= 1000:
        print()
        print("Credits left are around the free tier (500). The account does not look like it is on the 20K plan yet.")
    return 0


def cmd_pull(a) -> int:
    from . import espn, lines

    espn.update(quiet=True)
    markets, snaps = _plan_args(a)
    st = lines.pull(a.start, a.end, markets, snaps, config.REGIONS)
    df = lines.build_csv(a.start, a.end, snaps)
    print(f"Calls made: {st['calls']}  (already cached: {st['skipped_cached']}, empty: {st['empty']})")
    print(f"Credits spent this run: {st['spent']:,}   Credits left: {st['credits_left']:,}")
    if st["errors"]:
        print(f"Calls that failed and will be retried on the next run ({len(st['errors'])}): " + "; ".join(st["errors"][:8]))
    if st["unmatched_games"]:
        print(f"Games the Odds API did not list ({len(st['unmatched_games'])}): " + "; ".join(st["unmatched_games"]))
    print(f"Wrote {len(df):,} rows to {config.lines_file(a.start, a.end)}")
    if st["stopped"]:
        print(f"STOPPED EARLY: {st['stopped']}")
        return 2
    return 0


def cmd_score(a) -> int:
    from . import backtest, scorecard

    res = backtest.run(a.start, a.end)
    out = scorecard.build(res, a.start, a.end)
    print(out["markdown"])
    print(f"\nFiles written to {config.scorecard_dir(a.start, a.end)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="nbaprops", description=__doc__)
    ap.add_argument("command", choices=["boxscores", "estimate", "pull", "score"])
    ap.add_argument("--start", default=config.START)
    ap.add_argument("--end", default=config.END)
    ap.add_argument("--markets", default="", help="comma-separated Odds API market keys (default: all four)")
    ap.add_argument("--no-close", action="store_true", help="skip the closing snapshot (halves the cost, loses the closing-line check)")
    a = ap.parse_args(argv)
    return {"boxscores": cmd_boxscores, "estimate": cmd_estimate, "pull": cmd_pull, "score": cmd_score}[a.command](a)
