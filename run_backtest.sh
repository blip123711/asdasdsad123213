#!/usr/bin/env bash
# NBA props backtest.
#
#   bash run_backtest.sh          dry run: checks the Odds API key, prints credits
#                                 left and what the pull would cost. Spends nothing.
#   bash run_backtest.sh --go     downloads the lines (spends credits), then scores.
#                                 Safe to re-run: finished calls are never repeated.
#
# Extra flags are passed through, e.g.  --no-close   or   --markets player_points,player_rebounds
#
# The API key is never read from or written to this repo. In the Claude cloud
# environment the network injects it; elsewhere export ODDS_API_KEY first.
set -euo pipefail
cd "$(dirname "$0")"

python3 -c "import numpy, pandas, requests, scipy, lightgbm" 2>/dev/null || pip install -q -r requirements.txt

if [[ "${1:-}" == "--go" ]]; then
  shift
  python3 -m nbaprops pull "$@"
  python3 -m nbaprops score "$@"
else
  python3 -m nbaprops estimate "$@"
fi
