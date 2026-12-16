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

The sector spotlight compares the configured sector ETFs against SPY over
63 aligned trading sessions and selects the sector with the best positive
outperformance, using its strongest ETF as proxy. Sector ETF and stock
membership is defined in `config.json`; the broader Technology, Energy and
Financial Services groups also use the stock's reported sector. The table
includes unscored members and ranks scored members first. The verdict selects
up to two BUY-rated stocks by score and the highest-scoring sector ETF; an
ETF's displayed decision may indicate it is not currently a BUY. No spotlight
is declared when no proxy beats SPY or data is unavailable.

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
and return relative to its recorded entry price. A rotation note is shown only
when the holding is down more than 15% and scores below 55. It names a
higher-scoring, unowned BUY stock when available and includes its
target-to-stop ratio if those prices are available. The report never displays
the portfolio CSV's share count. It also flags a hard stop when price is at or
below the recorded stop, advises raising the stop to entry after a 20% gain or
reaching halfway to the current scan target, and advises trimming half after a
35% gain or RSI above 78 while up more than 25%. These are manual alerts, not
brokerage orders; stop-loss notifications are marked urgent.

The report leads with illustrative $340 and $330 starter/anchor scenarios.
The low-price slot requires a BUY or TOP BUY, and the ETF slot requires TOP
BUY; otherwise that slot remains cash. Stops can gap and do not guarantee a
maximum loss. An eligible laggard is marked ROTATE / REVIEW unless it has
already hit its stop (`SELL (STOP-LOSS HIT)`).

Optionally set the GitHub Actions secret `NTFY_TOPIC` to an ntfy.sh topic name
to receive grouped notifications for owned stop-loss transitions, profit
milestones, and stocks changing from a previously priced non-BUY to BUY at
any price. Rotation and model-signal closures remain in the report, not push
notifications. `results/alert_state.json` records prior statuses, decisions and
profit milestones. Each of +20%, +35%, +75%, +150%, +250%, and +350% is
alerted at most once per reference holding. On a first scan, or a jump across
several milestones, only the highest reached milestone is sent and lower ones
are marked as seen. Hard stops are alerted once per crossing and rearmed after
recovery. Previously priced `daily_scores.csv` decisions seed the first
stock scan; a ticker without a prior quote establishes a baseline.
Missing quotes do not reset state. With no topic configured, scans update
the baseline without queuing new alerts. Failed deliveries are warned about
and queued in the state file for a later scan. A timeout after ntfy accepts a
message can still cause a repeat on retry. ntfy.sh is a third-party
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