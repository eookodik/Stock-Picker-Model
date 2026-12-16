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
`portfolio.csv`; each scan checks their latest quotes against the recorded
stop and entry prices.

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
the portfolio CSV's share count. It also flags a hard stop when price is at or
below the recorded stop, advises raising the stop to entry after a 20% gain or
reaching halfway to the current scan target, and advises trimming half after a
35% gain or RSI above 78 while up more than 25%. These are manual alerts, not
brokerage orders; stop-loss notifications are marked urgent.

The report leads with illustrative $340 and $330 starter/anchor scenarios.
The low-price slot requires a BUY or TOP BUY, and the ETF slot requires TOP
BUY; otherwise that slot remains cash. Stops can gap and do not guarantee a
maximum loss. A holding that is down more than 25% with a score below 55 is
marked ROTATE / REVIEW unless it has already hit its stop
(`SELL (STOP-LOSS HIT)`).

Optionally set the GitHub Actions secret `NTFY_TOPIC` to an ntfy.sh topic name
to receive notifications for owned stop-loss, break-even, and profit-taking
triggers, rotation alerts, newly closed signals, and low-price stocks changing
from a previously priced non-BUY to BUY. The first scan has no prior BUY-flip
baseline. Notification failures are logged as warnings; reports are still
saved. ntfy.sh is a third-party
service and topic subscribers may see alert contents, including owned tickers.
Use a private, hard-to-guess topic and understand its access controls before
enabling this feature.

## Scheduled scans

`.github/workflows/daily_scan.yml` runs on changes to `main` outside `results/`,
twice each weekday, and on manual dispatch. The fixed UTC cron times correspond
to 8:30 AM and 4:30 PM Eastern during standard time, and 9:30 AM and 5:30 PM
Eastern during daylight saving time.
The workflow commits changed files under `results/` using the repository's
Actions token.

Market data may be delayed or unavailable. Signals are research output, not
personalized financial advice; verify data and decisions independently.