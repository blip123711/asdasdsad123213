# NBA props model and market backtest

A calibrated model is the easy part. The money is in a model that is calibrated,
**disagrees with the market, and is right when it disagrees**. This repo builds a
player-props model and then grades it on exactly that.

## Run it

```bash
bash run_backtest.sh          # dry run: key check, credits left, pull estimate. Spends nothing.
bash run_backtest.sh --go     # downloads the lines (spends credits), then prints the scorecard
```

If `--go` stops partway (network, credit floor), run it again: finished calls are
cached and never repeated. Extra flags pass through:

- `--no-close` skips the closing snapshot (half the cost, no closing-line check)
- `--markets player_points,player_rebounds` limits the markets
- `--start 2026-11-13 --end 2026-12-13` changes the window

Outputs:

- `data/lines_<start>_<end>.csv` every book's line and price at each snapshot (written as `.csv.gz` if it would exceed 40 MB). Commit this file: a later run reads it and never pays again for lines it already holds.
- `out/scorecard_<start>_<end>/summary.md` the scorecard, plus CSVs behind each table

## The API key

Never stored in this repo, never printed, never put in a URL or error message.
In the Claude cloud environment the network injects it. Anywhere else:
`export ODDS_API_KEY=...` in your shell before running.

## What the scorecard asks

1. **Is the model calibrated?** When it says 60%, does it hit 60%? Compared with the market's own no-vig probabilities.
2. **Does it know anything the market doesn't?** A regression of the outcome on the market's probability plus the model's disagreement. The weight on the disagreement is the share of it that is real: 0 means the market already knows everything the model knows.
3. **When it disagrees, who is right?** Win rate of the model's side, by size of disagreement.
4. **Would betting the disagreements have paid?** Return at the average price and at the best price across books.
5. **Did the market move toward the model?** Closing-line value: the bet-time line against the line just before tip. In a one-month sample this is far less noisy than wins and losses.

Every range in the scorecard comes from resampling whole games, because props in
the same game are correlated.

## How the model works

- **Data**: ESPN box scores (free) from the 2024-25 season on.
- **Projection**: a baseline (recent minutes x per-minute rate, shrunk toward the position average) multiplied by a gradient-boosted correction that learns what the baseline misses: teammates out or returning, opponent defence by position, pace, rest, expected margin.
- **League drift**: player averages lag when the whole league's scoring moves, so projections are rescaled by the trailing four-week ratio of actual to projected.
- **Distribution**: negative binomial plus a learned shape correction, so P(over) is calibrated and not just the mean. This matters most for points, which have a fat left tail from early exits and blowouts.

Markets covered: points, rebounds, assists, threes.

## Why the backtest can be trusted

The usual way a props backtest lies is by knowing something at bet time that
nobody knew yet. The rules here:

- The model that prices a game was trained only on earlier games, and every feature is built from earlier games.
- **Who is out** is the big one. The backtest never looks at who actually played. It infers absences from the bet-time prop board: a regular starter with no line posted while his teammates have lines is treated as out. A bettor has that same information.
- Player names are matched to rosters as they stood before the game, so a late scratch cannot leak in through the matching.
- The closing line is used only to grade bets, never as an input.
- Drift, dispersion and calibration are fitted on earlier dates only.

`tests/test_end_to_end.py` runs the whole pipeline against two fake markets with
known answers, one beatable and one not, and checks the scorecard tells them apart.

## Known limits

- One month is a small sample for win/loss results. Read the ranges, and weigh the closing-line section most.
- Board-based absence inference is imperfect; the scorecard reports how often it was right.
- Bets are graded at the consensus line only. Shopping for an off-market line at one book is not modelled.
- No game spreads or totals as inputs yet.

## Layout

```
run_backtest.sh        entry point
nbaprops/espn.py       box scores
nbaprops/features.py   walk-forward features, absence inference
nbaprops/model.py      projection model, league drift
nbaprops/dist.py       calibrated distribution
nbaprops/oddsapi.py    Odds API client with credit guard
nbaprops/lines.py      estimate, pull, flatten lines
nbaprops/market.py     consensus line, no-vig probability, name matching
nbaprops/backtest.py   joins lines to projections with no look-ahead
nbaprops/scorecard.py  the five questions
tests/                 unit tests and the fake-market end-to-end test
```
