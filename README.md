# Stock Picker Model

A rule-based quant stock screener and risk-sized budget allocator. It downloads
one year of daily market data and fundamentals from Yahoo Finance, scores the
configured universe, and writes a daily report and CSV. It does not place
trades.

## Run locally

```sh
python -m pip install -r requirements.txt
python scripts/screener.py
python scripts/screener.py --budget 2500 --risk-style Conservative
```

Budget and risk style can also be supplied as positional arguments. Defaults
and risk profiles are in `config.json`. Add current holdings to
`portfolio.csv`; the report flags positions as `HOLD` or `SELL` when the
latest quote reaches the recorded stop loss.

The scanner creates `results/README.md` and `results/daily_scores.csv`.
Stock scores combine trend/momentum (40 points), fundamentals (35), and
risk/valuation (25). ETFs use a separate trend/momentum (55) and
volatility/drawdown/liquidity (45) score, including comparison against SPY.
Missing data receives no points.

The allocation reserves up to 40% for $5–$50 stocks scoring at least 60,
30% for ETFs scoring at least 65, and 30% for higher-priced BUY stocks. A
WATCH / HOLD stock may appear in the accessible sleeve as a research candidate,
not a BUY recommendation. The profile's maximum position count and
per-trade stop-loss risk limit apply across sleeves. Positions use fractional
shares; unallocated sleeve funds remain cash. Stops and allocations are
estimates and assume the broker supports fractional shares.

## Scheduled scans

`.github/workflows/daily_scan.yml` runs twice each weekday and can also be
started manually with a budget and risk profile. The workflow commits changed
files under `results/` using the repository's Actions token.

Market data may be delayed or unavailable. Signals are research output, not
personalized financial advice; verify data and decisions independently.