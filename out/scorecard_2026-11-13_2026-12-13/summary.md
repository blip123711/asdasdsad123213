# NBA props scorecard: 2026-11-13 to 2026-12-13

## Verdict

- No evidence the model knows anything the market doesn't: its disagreement carries a weight of 0.10 (95% range -0.07 to 0.26, which includes zero).
- Betting every disagreement of 5% or more lost money at average prices: -5.3% over 4275 bets, and the range excludes zero.
- The closing line did not move meaningfully for or against these bets (+0.31% on average).

## What was tested

- 196 of 196 games had bet-time lines; 196 had closing lines.
- 9612 props on the bet-time board; 9333 scored. Left out: 279 where the player did not play (bets void), 0 with no model history, 0 whose name could not be matched.
- Books: betmgm, betonlineag, betrivers, bovada, circasports, draftkings, fanatics, fanduel, williamhill_us.

## 1. Is the model calibrated?

|  | props | Brier (lower is better) | log loss | calibration error |
|---|---|---|---|---|
| Model | 9333 | 0.2505 | 0.6948 | 3.84% |
| Market (no-vig) | 9333 | 0.2460 | 0.6851 | 1.70% |

When the model says X% for the over, how often did the over hit?

| model said | props | over hit | gap |
|---|---|---|---|
| 30.9% | 934 | 41.4% | +10.6% |
| 37.4% | 933 | 46.5% | +9.2% |
| 40.6% | 933 | 44.4% | +3.7% |
| 43.2% | 933 | 45.3% | +2.1% |
| 45.5% | 934 | 48.8% | +3.3% |
| 47.8% | 933 | 48.2% | +0.4% |
| 50.3% | 933 | 51.1% | +0.9% |
| 53.0% | 933 | 54.0% | +1.0% |
| 56.4% | 933 | 54.6% | -1.8% |
| 62.7% | 934 | 57.3% | -5.4% |

Projection error (average miss): model 2.554, market 2.526.

## 2. Does the model know anything the market doesn't?

Weight on the model's disagreement: **0.10** (95% range -0.07 to 0.26). 0 means the market already knows everything the model knows; 1 means the model is right and the market adds nothing.
Weight on the market: 1.09 (range 0.93 to 1.26); 1.00 means the market is well calibrated.

By stat:

| stat | props | model miss | market miss | model Brier | market Brier | overs hit | market expected | model expected | disagreement weight |
|---|---|---|---|---|---|---|---|---|---|
| ast | 2096 | 1.625 | 1.598 | 0.2502 | 0.2449 | 50.9% | 49.2% | 47.0% | 0.12 |
| pts | 2589 | 4.994 | 4.921 | 0.2562 | 0.2495 | 49.1% | 49.9% | 46.9% | 0.03 |
| reb | 2489 | 2.016 | 2.015 | 0.2495 | 0.2469 | 48.7% | 49.1% | 46.5% | 0.21 |
| tpm | 2159 | 1.148 | 1.144 | 0.2450 | 0.2420 | 48.1% | 48.5% | 46.7% | 0.03 |

## 3. When the model disagrees, who is right?

Each prop is bet on the model's side. Disagreement is model probability minus the market's no-vig probability. A bet at -110 needs 52.4% to break even.

| disagreement | props | model side won (95% range) | market expected | model expected | ROI at average price (95% range) | ROI at best price | line moved our way | overs |
|---|---|---|---|---|---|---|---|---|
| 0%-2% | 2222 | 52.6% (50.7% to 54.5%) | 50.3% | 51.3% | -2.4% (-6.1% to +1.1%) | +0.5% | +0.04% | 46% |
| 2%-4% | 1973 | 51.8% (49.8% to 54.0%) | 50.2% | 53.2% | -3.5% (-7.3% to +0.8%) | -0.6% | +0.17% | 42% |
| 4%-6% | 1579 | 51.8% (49.1% to 54.4%) | 50.6% | 55.5% | -4.3% (-9.4% to +0.8%) | -1.6% | +0.34% | 37% |
| 6%-8% | 1214 | 50.4% (47.5% to 53.3%) | 50.6% | 57.5% | -6.8% (-12.2% to -1.2%) | -4.0% | +0.23% | 29% |
| 8%-12% | 1391 | 51.8% (49.0% to 54.4%) | 50.5% | 60.2% | -3.5% (-8.7% to +1.4%) | -0.7% | +0.30% | 24% |
| 12%+ | 954 | 50.9% (47.4% to 54.3%) | 50.2% | 66.3% | -4.7% (-11.1% to +1.7%) | -2.2% | +0.52% | 22% |

## 4. Would betting the disagreements have paid?

Disagreement of 3% or more:

| disagreement | props | model side won (95% range) | market expected | model expected | ROI at average price (95% range) | ROI at best price | line moved our way | overs |
|---|---|---|---|---|---|---|---|---|
| all | 6106 | 51.4% (50.0% to 52.7%) | 50.5% | 58.4% | -4.5% (-7.1% to -2.1%) | -1.8% | +0.33% | 31% |
| ast | 1401 | 51.0% (48.5% to 53.6%) | 50.3% | 58.5% | -5.3% (-9.9% to -0.3%) | -2.5% | +0.18% | 35% |
| pts | 1847 | 50.9% (48.8% to 53.0%) | 50.1% | 59.1% | -4.6% (-8.6% to -0.6%) | -2.0% | +0.30% | 31% |
| reb | 1581 | 52.8% (50.4% to 55.0%) | 50.5% | 58.0% | -2.4% (-6.9% to +1.8%) | +0.5% | +0.43% | 26% |
| tpm | 1277 | 50.9% (48.0% to 53.5%) | 51.2% | 58.0% | -6.3% (-11.9% to -1.1%) | -3.5% | +0.44% | 31% |
| over | 1865 | 49.8% (47.5% to 52.0%) | 49.5% | 56.6% | -5.9% (-10.3% to -1.6%) | -3.1% | +0.36% | 100% |
| under | 4241 | 52.1% (50.5% to 53.7%) | 50.9% | 59.3% | -3.9% (-7.0% to -1.1%) | -1.2% | +0.32% | 0% |

Disagreement of 5% or more:

| disagreement | props | model side won (95% range) | market expected | model expected | ROI at average price (95% range) | ROI at best price | line moved our way | overs |
|---|---|---|---|---|---|---|---|---|
| all | 4275 | 50.9% (49.2% to 52.6%) | 50.4% | 60.1% | -5.3% (-8.5% to -2.2%) | -2.6% | +0.31% | 27% |
| ast | 1002 | 50.5% (47.5% to 53.4%) | 50.3% | 60.1% | -6.3% (-12.1% to -0.8%) | -3.5% | +0.14% | 31% |
| pts | 1398 | 50.4% (47.9% to 52.9%) | 50.1% | 60.7% | -5.6% (-10.3% to -1.1%) | -3.0% | +0.25% | 28% |
| reb | 1063 | 53.2% (50.2% to 56.1%) | 50.4% | 59.6% | -1.2% (-6.8% to +4.2%) | +1.7% | +0.46% | 23% |
| tpm | 812 | 49.5% (45.9% to 53.2%) | 51.2% | 59.5% | -9.0% (-15.6% to -2.3%) | -6.3% | +0.45% | 27% |
| over | 1159 | 49.6% (46.4% to 52.5%) | 49.3% | 58.3% | -6.1% (-12.2% to -0.5%) | -3.2% | +0.40% | 100% |
| under | 3116 | 51.4% (49.5% to 53.4%) | 50.8% | 60.7% | -5.1% (-8.7% to -1.4%) | -2.4% | +0.28% | 0% |

Disagreement of 8% or more:

| disagreement | props | model side won (95% range) | market expected | model expected | ROI at average price (95% range) | ROI at best price | line moved our way | overs |
|---|---|---|---|---|---|---|---|---|
| all | 2345 | 51.4% (49.3% to 53.5%) | 50.4% | 62.7% | -4.0% (-8.0% to -0.1%) | -1.3% | +0.39% | 23% |
| ast | 567 | 51.7% (47.8% to 55.7%) | 50.3% | 62.8% | -3.5% (-11.1% to +4.2%) | -0.7% | +0.17% | 24% |
| pts | 882 | 49.4% (46.1% to 52.8%) | 50.1% | 63.2% | -7.4% (-13.7% to -1.2%) | -4.9% | +0.29% | 24% |
| reb | 550 | 53.5% (49.6% to 57.2%) | 50.6% | 62.4% | -0.6% (-7.7% to +6.4%) | +2.4% | +0.70% | 19% |
| tpm | 346 | 52.9% (48.0% to 57.8%) | 50.9% | 61.7% | -1.7% (-11.0% to +7.5%) | +0.8% | +0.51% | 24% |
| over | 540 | 51.7% (47.3% to 55.8%) | 49.3% | 61.3% | -1.7% (-10.4% to +6.5%) | +1.2% | +0.49% | 100% |
| under | 1805 | 51.4% (48.9% to 53.9%) | 50.7% | 63.1% | -4.7% (-9.3% to -0.1%) | -2.1% | +0.36% | 0% |

## 5. Trusting the model only as much as it has earned

Each day the disagreement weight is re-estimated from earlier days of this window only, and that day's props are priced with the blend. This is the version to bet: it shrinks the model toward the market by however much the evidence says.

Days priced this way: 19. Weight on first day 0.04, last day 0.08.

| disagreement | props | model side won (95% range) | market expected | model expected | ROI at average price (95% range) | ROI at best price | line moved our way | overs |
|---|---|---|---|---|---|---|---|---|
| 2%+ | 108 | 53.7% (45.5% to 61.7%) | 58.3% | 60.7% | -14.2% (-27.9% to -0.8%) | -12.4% | +0.26% | 73% |
| 3%+ | 10 | 40.0% (8.3% to 72.7%) | 57.2% | 60.7% | -38.8% (-89.9% to +23.2%) | -37.8% | -1.68% | 40% |
| 5%+ | 0 | - | - | - | - | - | - | - |

## Checks on the backtest itself

- Who is out, inferred from the bet-time board and graded afterwards: 4335 of 4829 rotation players called correctly (89.8%). Of 336 players who newly sat, the board caught 69; of 107 it called out, 69 really sat.
- League drift factor applied to points over the window: 0.942 to 0.986.
- Names not matched to a box score: 0.
