# Stock Picker Model

A rule-based quant stock and ETF screener. It downloads
one year of daily market data and fundamentals from Yahoo Finance, scores the
configured universe, and writes a daily report and CSV. It does not place
trades.

## Run locally

```sh
python -m pip install -r requirements.txt
python scripts/screener.py
```

No budget inputs are needed. The configured risk profile determines the
ATR stop-loss multiple. Add current holdings to
`portfolio.csv`; the report flags positions as `HOLD` or `SELL` when the
latest quote reaches the recorded stop loss.

The scanner creates `results/README.md`, `results/daily_scores.csv`, and
`results/signals_log.csv`.
Stocks priced $5–$50 use a turnaround model (45 points momentum, 35 growth
catalysts, 20 volatility). More expensive stocks retain the institutional
model (40 trend, 35 fundamentals, 25 risk/valuation). ETFs use a separate
trend/momentum (55) and volatility/drawdown/liquidity (45) score, including
comparison against SPY. Missing metrics earn no points. The report's "AI Score"
is a deterministic rules-based score, not a trained AI model.

The report includes ATR-based risk tags, stops, and illustrative 3–6 month
price scenarios. The targets are not forecasts or guarantees. Unknown data is
identified explicitly; if all market data is unavailable the scan fails
without replacing existing reports.

The report includes fractional-share $100 examples, rounded to four decimal
places, and per-pick descriptions. Stop outcomes are estimates, not guaranteed
maximum losses. BUY and TOP BUY signals are recorded once while open, with
the initial entry, stop, and target frozen. Open signals continue to be tracked
even if removed from the configured universe. Each scan compares the latest
daily close with those levels; it does not detect intraday touches, execute
trades, or account for fees and slippage. Closed signals retain their final
observed close, and a fresh signal may be logged on a later day. Unavailable
quotes leave signals active and performance unavailable; a missing target
cannot trigger a target-hit status.

Portfolio alerts show each held symbol's latest close, stop status, model score,
and return relative to its recorded entry price. A rotation note is shown when
the holding scores below 55 or trails the strongest BUY stock by more than 20
points. It names a higher-scoring BUY when available and includes its
target-to-stop ratio if those prices are available. The report never displays
the portfolio CSV's share count.

## Scheduled scans

`.github/workflows/daily_scan.yml` runs on changes to `main` outside `results/`,
twice each weekday, and on manual dispatch. The fixed UTC cron times correspond
to 8:30 AM and 4:30 PM Eastern during standard time, and 9:30 AM and 5:30 PM
Eastern during daylight saving time.
The workflow commits changed files under `results/` using the repository's
Actions token.

Market data may be delayed or unavailable. Signals are research output, not
personalized financial advice; verify data and decisions independently.