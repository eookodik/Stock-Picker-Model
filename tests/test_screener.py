import csv
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import screener


PROFILE = {"stop_loss_atr_mult": 2.0, "min_score_buy": 70}


def frame(price=30.0):
    dates = pd.date_range("2025-01-01", periods=252, freq="B")
    close = pd.Series(np.linspace(price * .8, price, len(dates)) + .2 * np.sin(np.arange(len(dates))), index=dates)
    return pd.DataFrame({"Close": close, "High": close + .2, "Low": close - .2, "Volume": 1_000_000.0})


def alert_state():
    return {"version": 1, "holdings": {}, "low_price": {}, "pending": []}


@patch.dict(screener.os.environ, {"NTFY_TOPIC": ""})
class ScreenerTests(unittest.TestCase):
    def test_readme_starts_with_update_time_and_market_session_status(self):
        during_session = datetime(2026, 12, 22, 14, 45, tzinfo=timezone.utc)
        report = screener.render_readme([], [], [], now=during_session)

        self.assertTrue(report.startswith(
            "# Daily Quant Stock Scan\n\n"
            "Updated: 2026-12-22 14:45 UTC\n"
            "Market session: OPEN (U.S. equities, America/New_York)\n"
        ))
        self.assertEqual(
            screener.market_session_status(datetime(2026, 12, 25, 16, 0, tzinfo=timezone.utc)),
            "CLOSED",
        )
        self.assertEqual(
            screener.market_session_status(datetime(2026, 11, 27, 18, 30, tzinfo=timezone.utc)),
            "CLOSED",
        )
        self.assertEqual(
            screener.market_session_status(datetime(2026, 7, 2, 17, 30, tzinfo=timezone.utc)),
            "CLOSED",
        )
        self.assertEqual(
            screener.market_session_status(datetime(2026, 12, 24, 18, 30, tzinfo=timezone.utc)),
            "CLOSED",
        )

    def test_turnaround_thresholds_volume_rsi_and_missing_data(self):
        data = frame()
        data.iloc[-64:, data.columns.get_loc("Close")] = np.linspace(20, 30, 64)
        data["High"] = data["Close"] + .2
        data["Low"] = data["Close"] - .2
        data.iloc[-1, data.columns.get_loc("Volume")] = 1_250_000
        info = {"shortName": "Growth", "sector": "Tech", "revenueGrowth": .21,
                "earningsQuarterlyGrowth": .1, "freeCashflow": 1}
        with patch.object(screener, "fundamentals_for", return_value=(info, None)), \
             patch.object(screener, "calc_rsi", return_value=60):
            high = screener.score_stock("GROW", data, PROFILE)
        self.assertEqual(high["trend_score"], 45)
        self.assertEqual(high["fundamentals_score"], 35)
        self.assertEqual(high["risk_valuation_score"], 20)
        self.assertEqual(high["score"], 100)
        self.assertIn("1.25x", high["rationale"])
        self.assertIn("year-over-year quarterly earnings growth", high["rationale"])
        for value, expected in ((.20, 12), (.10, 6), (0, 0), (.2001, 18)):
            with self.subTest(value=value), \
                 patch.object(screener, "fundamentals_for", return_value=({"revenueGrowth": value}, None)), \
                 patch.object(screener, "improving_quarterly_earnings", return_value=(None, "unavailable")):
                row = screener.score_stock("GROW", data, PROFILE)
                self.assertEqual(row["fundamentals_score"], expected)
        with patch.object(screener, "fundamentals_for", return_value=(info, None)), \
             patch.object(screener, "calc_rsi", return_value=79):
            hot = screener.score_stock("GROW", data, PROFILE)
        self.assertEqual(hot["trend_score"], 35)
        screener.add_trade_context(hot, data)
        self.assertEqual(hot["decision"], "WATCH")
        self.assertIn("overextended", hot["rationale"])

    def test_earnings_improvement_is_computed_not_assumed(self):
        income = pd.DataFrame([[30, 20, 15]], index=["Net Income"],
                              columns=pd.to_datetime(["2025-09-30", "2025-06-30", "2025-03-31"]))
        with patch.object(screener.yf, "Ticker") as ticker:
            ticker.return_value.quarterly_income_stmt = income
            improving, detail = screener.improving_quarterly_earnings("X")
        self.assertTrue(improving)
        self.assertIn("+50.0%", detail)
        with patch.object(screener, "fundamentals_for", return_value=({}, None)), \
             patch.object(screener, "improving_quarterly_earnings", return_value=(True, "improving quarterly earnings")):
            row = screener.score_stock("X", frame(), PROFILE)
        self.assertEqual(row["fundamentals_score"], 10)

    def test_target_risk_and_no_atr(self):
        data = frame()
        with patch.object(screener, "fundamentals_for", return_value=({}, None)), \
             patch.object(screener, "improving_quarterly_earnings", return_value=(None, "unavailable")):
            row = screener.score_stock("X", data, PROFILE)
        screener.add_trade_context(row, data)
        self.assertEqual(row["risk_level"], "Moderate")
        self.assertGreaterEqual(row["target_price"], row["price"] * 1.25)
        self.assertLessEqual(row["target_price"], row["price"] * 1.40)
        missing = frame().drop(columns=["High", "Low"])
        with patch.object(screener, "fundamentals_for", return_value=({}, None)), \
             patch.object(screener, "improving_quarterly_earnings", return_value=(None, "unavailable")):
            row = screener.score_stock("X", missing, PROFILE)
        screener.add_trade_context(row, missing)
        self.assertEqual(row["risk_level"], "Unknown")
        self.assertIsNone(row["target_price"])
        self.assertIn("ATR unavailable", row["rationale"])

    @patch.object(screener, "fundamentals_for", return_value=({}, None))
    def test_etf_scoring_preserved(self, _info):
        fund = frame(140)
        spy = frame(105)
        spy["Close"] = 100.0
        strong = screener.score_etf("FUND", fund, spy, PROFILE)
        missing = screener.score_etf("FUND", fund, None, PROFILE)
        self.assertEqual(strong["score"] - missing["score"], 11)
        self.assertLessEqual(strong["trend_score"], 55)
        self.assertLessEqual(strong["risk_valuation_score"], 45)
        self.assertIsNone(strong["fundamentals_score"])
        expected = (fund["Close"].iloc[-1] / fund["Close"].iloc[-64] - 1) * 100
        self.assertAlmostEqual(strong["relative_to_spy_pct"], expected)
        self.assertIsNone(missing["relative_to_spy_pct"])

    def test_hot_sector_spotlight_ranks_all_members_and_uses_actual_leader(self):
        names = ["CRWD", "PANW", "FTNT", "ZS", "NET", "OKTA", "S", "CHKP"]
        rows = [
            {"ticker": ticker, "asset_type": "Stock", "name": ticker + " Corp",
             "price": 100, "score": 90 - index * 5 if ticker != "CHKP" else None,
             "decision": "TOP BUY" if index == 0 else "BUY" if index == 1 else "WATCH",
             "stop_loss": 90, "target_price": 130, "rationale": "Strong trend"}
            for index, ticker in enumerate(names)
        ]
        rows += [
            {"ticker": "BUG", "name": "Cyber ETF", "asset_type": "ETF",
             "price": 50, "score": 80, "decision": "BUY", "relative_to_spy_pct": 12},
            {"ticker": "IHAK", "name": "Security ETF", "asset_type": "ETF",
             "price": 60, "score": 90, "decision": "TOP BUY", "relative_to_spy_pct": 10},
            {"ticker": "XLE", "asset_type": "ETF", "price": 80, "score": 85,
             "decision": "BUY", "relative_to_spy_pct": 11},
        ]
        sectors = {
            "Cybersecurity": {"stocks": names, "etfs": ["BUG", "IHAK"]},
            "Energy": {"stocks": [], "etfs": ["XLE"]},
        }
        section = "\n".join(screener.sector_spotlight(rows, sectors))
        self.assertIn("Cybersecurity", section)
        self.assertIn("BUG outperformed SPY by **+12.0 percentage points**", section)
        for ticker in names:
            self.assertIn(f"| {ticker} — {ticker} Corp |", section)
        self.assertLess(section.index("| CRWD —"), section.index("| PANW —"))
        self.assertLess(section.index("| PANW —"), section.index("| CHKP —"))
        self.assertIn("+$30.00 (+30.0%)", section)
        self.assertIn("-$10.00 (-10.0%)", section)
        self.assertIn("**Stock candidates:** CRWD", section)
        self.assertIn("PANW (PANW Corp, score 85, BUY)", section)
        self.assertIn("**Diversified alternative:** IHAK", section)
        for row in rows:
            if row.get("asset_type") == "Stock":
                row["decision"] = "WATCH"
        self.assertIn("None currently rated TOP BUY or BUY",
                      "\n".join(screener.sector_spotlight(rows, sectors)))
        report = screener.render_readme([], [], [], sectors)
        self.assertLess(report.index("Actionable Next Moves"), report.index("Hot Sector Spotlight"))
        self.assertLess(report.index("Hot Sector Spotlight"), report.index("Section 1:"))

        rows[-1]["relative_to_spy_pct"] = 20
        self.assertIn("**Energy** leads", "\n".join(screener.sector_spotlight(rows, sectors)))
        for row in rows:
            if row.get("asset_type") == "ETF":
                row["relative_to_spy_pct"] = -1
        self.assertIn("No configured sector ETF", "\n".join(screener.sector_spotlight(rows, sectors)))

    def test_buy_flips_are_detected_across_price_tiers(self):
        state = alert_state()
        rows = [{"ticker": "HIGH", "asset_type": "Stock", "price": 250, "decision": "WATCH"}]
        self.assertEqual(screener.notification_events(rows, [], {}, [], [], state), [])
        rows[0]["decision"] = "BUY"
        events = screener.notification_events(rows, [], {}, [], [], state)
        self.assertEqual(len(events), 1)
        self.assertIn("HIGH: BUY", events[0]["text"])
        self.assertEqual(screener.notification_events(rows, [], {}, [], [], state), [])

    def test_main_generates_sector_spotlight_from_price_history(self):
        names = ["CRWD", "PANW", "FTNT", "ZS", "NET", "OKTA", "S", "CHKP"]
        config = {
            "risk_style": "Balanced", "risk_profiles": {"Balanced": PROFILE},
            "universe": names, "etfs": ["BUG"],
            "spotlight_sectors": {"Cybersecurity": {"stocks": names, "etfs": ["BUG"]}},
        }
        data = {ticker: frame(30) for ticker in names + ["BUG"]}
        data["SPY"] = frame(100)
        data["SPY"]["Close"] = 100.0
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(config))
            with patch.object(screener, "ROOT", root), \
                 patch.object(screener, "CONFIG_PATH", root / "config.json"), \
                 patch.object(screener, "RESULTS_DIR", root / "results"), \
                 patch.object(screener, "README_PATH", root / "results" / "README.md"), \
                 patch.object(screener, "CSV_PATH", root / "results" / "daily_scores.csv"), \
                 patch.object(screener, "load_price_data", return_value=data), \
                 patch.object(screener, "fundamentals_for", return_value=({"longName": "Example Company"}, None)), \
                 patch.object(screener, "improving_quarterly_earnings", return_value=(None, "unavailable")), \
                 patch.object(screener, "portfolio_tickers", return_value=[]), \
                 patch.object(screener, "portfolio_alerts", return_value=[]):
                screener.main()
            report = (root / "results" / "README.md").read_text()
            spotlight = report.split("## Hot Sector Spotlight", 1)[1].split("## Section 1:", 1)[0]
            self.assertIn("**Cybersecurity** leads", spotlight)
            self.assertIn("BUG outperformed SPY", spotlight)
            for ticker in names:
                self.assertIn(f"| {ticker} — Example Company |", spotlight)

    def test_portfolio_alerts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "portfolio.csv"
            path.write_text("ticker,stop_loss\nFUND,200\nFUND,\nFUND,1\n")
            with patch.object(screener, "PORTFOLIO_PATH", path):
                alerts = screener.portfolio_alerts({"FUND": frame(100)})
        self.assertEqual(
            [row["status"] for row in alerts],
            ["SELL (STOP-LOSS HIT)", "UNKNOWN", "HOLD"],
        )

    def test_portfolio_tiered_triggers_are_reported_and_notified(self):
        holdings = (
            "ticker,entry_price,stop_loss\n"
            "HARD,100,90\n"
            "GAIN,100,90\n"
            "HALFWAY,100,90\n"
            "TARGET,100,90\n"
            "RSI,100,90\n"
            "RSI_EDGE,100,90\n"
            "GAIN_EDGE,100,90\n"
        )
        prices = {
            "HARD": 90, "GAIN": 120, "HALFWAY": 115, "TARGET": 135,
            "RSI": 126, "RSI_EDGE": 125, "GAIN_EDGE": 125,
        }
        rows = [
            {"ticker": "HARD", "asset_type": "Stock", "rsi": 90},
            {"ticker": "GAIN", "asset_type": "Stock", "target_price": 150, "rsi": 50},
            {"ticker": "HALFWAY", "asset_type": "Stock", "target_price": 130, "rsi": 50},
            {"ticker": "TARGET", "asset_type": "Stock", "target_price": 150, "rsi": 50},
            {"ticker": "RSI", "asset_type": "Stock", "target_price": 150, "rsi": 79},
            {"ticker": "RSI_EDGE", "asset_type": "Stock", "target_price": 180, "rsi": 78},
            {"ticker": "GAIN_EDGE", "asset_type": "Stock", "target_price": 180, "rsi": 79},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "portfolio.csv"
            path.write_text(holdings)
            with patch.object(screener, "PORTFOLIO_PATH", path):
                alerts = screener.portfolio_alerts(
                    {ticker: pd.DataFrame({"Close": [price]}) for ticker, price in prices.items()},
                    rows,
                )

        by_ticker = {alert["ticker"]: alert for alert in alerts}
        self.assertEqual(by_ticker["HARD"]["status"], "SELL (STOP-LOSS HIT)")
        self.assertEqual(by_ticker["GAIN"]["status"], "RAISE STOP TO BREAK-EVEN")
        self.assertEqual(by_ticker["HALFWAY"]["status"], "RAISE STOP TO BREAK-EVEN")
        self.assertEqual(by_ticker["TARGET"]["status"], "TRIM 50% (TAKE PROFIT)")
        self.assertEqual(by_ticker["RSI"]["status"], "TRIM 50% (TAKE PROFIT)")
        self.assertEqual(by_ticker["RSI_EDGE"]["status"], "RAISE STOP TO BREAK-EVEN")
        self.assertEqual(by_ticker["GAIN_EDGE"]["status"], "RAISE STOP TO BREAK-EVEN")

        report = screener.render_readme([], alerts, [])
        self.assertLess(report.index("Section 0: Actionable Next Moves"), report.index("Section 1:"))
        for status in screener.PORTFOLIO_TRIGGER_STATUSES:
            self.assertIn(status, report)
        self.assertIn("moving the brokerage stop-loss to entry $100.00", report)
        self.assertIn("Sell half of the position to lock in gains", report)

        events = screener.notification_events([], alerts, {}, [], [], alert_state())
        for status in screener.PORTFOLIO_TRIGGER_STATUSES:
            self.assertTrue(any(status in event["text"] for event in events))
        with patch.object(screener, "urlopen") as post:
            screener.send_notifications("test_topic", events)
        request = post.call_args.args[0]
        self.assertEqual(request.get_header("Priority"), "urgent")
        for status in screener.PORTFOLIO_TRIGGER_STATUSES:
            self.assertIn(status.encode(), request.data)

    def test_main_generates_all_sections_without_arguments(self):
        config = {"risk_style": "Balanced", "risk_profiles": {"Balanced": PROFILE},
                  "universe": ["SMALL", "MID", "BIG", "NOQUOTE", "PENNY"], "etfs": ["FUND", "MISSING"]}
        data = {"SMALL": frame(30), "MID": frame(100), "BIG": frame(300),
                "PENNY": frame(3), "FUND": frame(100), "SPY": frame(90)}
        info = {"shortName": "Example name", "longBusinessSummary": "Example makes useful software. It also sells services.",
                "sector": "Tech", "category": "Growth fund",
                "revenueGrowth": .3, "earningsQuarterlyGrowth": .1, "freeCashflow": 1}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(config))
            with patch.object(screener, "ROOT", root), \
                 patch.object(screener, "CONFIG_PATH", root / "config.json"), \
                 patch.object(screener, "RESULTS_DIR", root / "results"), \
                 patch.object(screener, "README_PATH", root / "results" / "README.md"), \
                 patch.object(screener, "CSV_PATH", root / "results" / "daily_scores.csv"), \
                 patch.object(screener, "load_price_data", return_value=data), \
                 patch.object(screener, "fundamentals_for", return_value=(info, None)), \
                 patch.object(screener, "portfolio_alerts", return_value=[]):
                screener.main()
            report = (root / "results" / "README.md").read_text()
            for value in ("Section 1:", "Section 2:", "Section 3:", "Section 4:", "Section 5:",
                          "SMALL", "MID", "BIG", "FUND", "MISSING", "NOQUOTE", "PENNY",
                          "Why It Scored This Way", "Growth fund", "3–6 Month Target"):
                self.assertIn(value, report)
            self.assertNotIn("Budget Allocation", report)
            self.assertLess(report.index("Low-Price High-Growth"), report.index("Core, Sector & Precious Metals ETFs"))
            self.assertLess(report.index("Core, Sector & Precious Metals ETFs"), report.index("Mid-Level Leaders"))
            self.assertLess(report.index("Mid-Level Leaders"), report.index("High-Dollar Giants"))
            self.assertIn("Example makes useful software.", report)
            self.assertIn("Shares / $100", report)
            with (root / "results" / "daily_scores.csv").open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 7)
            self.assertTrue(all(row["decision"] for row in rows))

    def test_total_market_failure_preserves_existing_reports(self):
        config = {"risk_style": "Balanced", "risk_profiles": {"Balanced": PROFILE},
                  "universe": ["X"], "etfs": []}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(config))
            (root / "results").mkdir()
            (root / "results" / "README.md").write_text("previous report")
            with patch.object(screener, "CONFIG_PATH", root / "config.json"), \
                 patch.object(screener, "RESULTS_DIR", root / "results"), \
                 patch.object(screener, "README_PATH", root / "results" / "README.md"), \
                 patch.object(screener, "load_price_data", return_value={}):
                with self.assertRaisesRegex(RuntimeError, "existing reports were not replaced"):
                    screener.main()
            self.assertEqual((root / "results" / "README.md").read_text(), "previous report")

    def test_fractional_100_dollar_examples_and_names(self):
        shares, gain, loss = screener.example_math(
            {"price": 32, "target_price": 40, "stop_loss": 28}
        )
        self.assertEqual(shares, "3.1250")
        self.assertEqual(gain, "+$25.00 (+25.0%)")
        self.assertEqual(loss, "-$12.50 (-12.5%)")
        self.assertEqual(screener.example_math({"price": 20, "target_price": None, "stop_loss": 18}),
                         ("5.0000", "N/A", "-$10.00 (-10.0%)"))
        with patch.object(screener, "fundamentals_for", return_value=(
            {"longName": "Full Company Name", "shortName": "Short"}, None
        )), patch.object(screener, "improving_quarterly_earnings", return_value=(None, "unavailable")):
            row = screener.score_stock("X", frame(), PROFILE)
        self.assertEqual(row["name"], "Full Company Name")

    def test_signal_lifecycle_and_missing_quotes(self):
        buy = {"ticker": "X", "name": "Example", "tier": "Tier 1",
               "decision": "BUY", "price": 20.0, "stop_loss": 18.0, "target_price": 26.0}
        signals = screener.update_signals([], [buy], {}, "2026-01-01")
        self.assertEqual(len(signals), 1)
        self.assertEqual(signals[0]["entry_price"], "20.0")
        screener.update_signals(signals, [buy], {}, "2026-01-02")
        self.assertEqual(len(signals), 1)
        self.assertEqual(signals[0]["status"], screener.ACTIVE)
        self.assertEqual(signals[0]["current_price"], "")
        self.assertEqual(signals[0]["quote_status"], "Quote unavailable")
        price_data = {"X": pd.DataFrame({"Close": [24.0]})}
        screener.update_signals(signals, [buy], price_data, "2026-01-03")
        self.assertAlmostEqual(float(signals[0]["return_pct"]), 20)
        self.assertAlmostEqual(float(signals[0]["$100_value"]), 120)
        screener.update_signals(signals, [buy], {"X": pd.DataFrame({"Close": [27]})}, "2026-01-04")
        self.assertEqual(signals[0]["status"], "TARGET HIT")
        self.assertEqual(len(signals), 1)
        screener.update_signals(signals, [buy], {"X": pd.DataFrame({"Close": [19]})}, "2026-01-04")
        self.assertEqual(len(signals), 1)
        self.assertEqual(signals[0]["current_price"], "27.0")
        screener.update_signals(signals, [buy], {"X": pd.DataFrame({"Close": [20]})}, "2026-01-05")
        self.assertEqual(len(signals), 2)
        screener.update_signals(signals, [], {"X": pd.DataFrame({"Close": [17]})}, "2026-01-06")
        self.assertEqual(signals[1]["status"], "STOPPED OUT")
        self.assertEqual(signals[0]["status"], "TARGET HIT")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "signals_log.csv"
            screener.write_signals(path, signals)
            self.assertEqual(screener.read_signals(path), signals)

    def test_tracked_ticker_removed_from_universe_is_downloaded(self):
        config = {"risk_style": "Balanced", "risk_profiles": {"Balanced": PROFILE},
                  "universe": ["CURRENT"], "etfs": []}
        signal = {"first_seen_date": "2026-01-01", "ticker": "OLD", "company_name": "Old",
                  "tier": "Tier 1", "entry_price": "10", "stop_loss": "8",
                  "target_price": "12", "current_price": "10", "return_pct": "0",
                  "$100_value": "100", "status": screener.ACTIVE, "closed_date": "",
                  "quote_status": "Latest close"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(config))
            (root / "results").mkdir()
            screener.write_signals(root / "results" / "signals_log.csv", [signal])
            with patch.object(screener, "ROOT", root), \
                 patch.object(screener, "CONFIG_PATH", root / "config.json"), \
                 patch.object(screener, "RESULTS_DIR", root / "results"), \
                 patch.object(screener, "README_PATH", root / "results" / "README.md"), \
                 patch.object(screener, "CSV_PATH", root / "results" / "daily_scores.csv"), \
                 patch.object(screener, "load_price_data", return_value={
                     "CURRENT": frame(), "OLD": pd.DataFrame({"Close": [12.5]})
                 }) as download, \
                 patch.object(screener, "fundamentals_for", return_value=({}, None)), \
                 patch.object(screener, "improving_quarterly_earnings", return_value=(None, "unavailable")), \
                 patch.object(screener, "portfolio_alerts", return_value=[]):
                screener.main()
            self.assertIn("OLD", download.call_args.args[0])
            saved = screener.read_signals(root / "results" / "signals_log.csv")
            self.assertEqual(saved[0]["status"], "TARGET HIT")
            self.assertIn("TARGET HIT", (root / "results" / "README.md").read_text())

    def test_portfolio_ai_score_return_and_rotation_ratio(self):
        holdings = "ticker,entry_date,entry_price,shares,stop_loss,notes\nANF,2026-06-01,79.655,1,165.00,Reference unit\n"
        held = pd.DataFrame({"Close": [185.0]})
        rows = [
            {"ticker": "ANF", "asset_type": "Stock", "score": 65, "decision": "WATCH"},
            {"ticker": "BUY", "asset_type": "Stock", "name": "Replacement Co.",
             "score": 90, "decision": "BUY", "price": 40.0,
             "stop_loss": 36.0, "target_price": 52.0},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "portfolio.csv"
            path.write_text(holdings)
            with patch.object(screener, "PORTFOLIO_PATH", path):
                alerts = screener.portfolio_alerts({"ANF": held}, rows)
        alert = alerts[0]
        self.assertEqual(alert["status"], "HOLD (CORE WINNER)")
        self.assertEqual(alert["ai_score"], 65)
        self.assertAlmostEqual(alert["gain_pct"], (185 / 79.655 - 1) * 100)
        self.assertIsNone(alert["rotation"])
        report = screener.render_readme([], alerts, [])
        self.assertIn("AI Score", report)
        self.assertNotIn("| Shares |", report)

    def test_core_winners_hold_until_another_25_percent_or_overbought_rsi(self):
        holdings = (
            "ticker,entry_date,entry_price,shares,stop_loss,notes\n"
            "ANF,2026-06-01,100,1,50,Reference holding\n"
            "DAL,2026-06-01,100,1,50,Reference holding\n"
            "GE,2026-06-01,100,1,50,Reference holding\n"
            "CMC,2026-06-01,100,1,50,Reference holding\n"
            "OTHER,2026-06-01,100,1,50,Reference holding\n"
        )
        tickers = ("ANF", "DAL", "GE", "CMC", "OTHER")
        rows = [
            {"ticker": ticker, "asset_type": "Stock", "score": 90,
             "target_price": 200, "rsi": 50}
            for ticker in tickers
        ]
        state = {"core_winner_prices": {}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "portfolio.csv"
            path.write_text(holdings)
            with patch.object(screener, "PORTFOLIO_PATH", path):
                initial_prices = {ticker: pd.DataFrame({"Close": [170.0]}) for ticker in tickers}
                alerts = screener.portfolio_alerts(initial_prices, rows, state)
                self.assertEqual(
                    [alert["status"] for alert in alerts[:4]],
                    ["HOLD (CORE WINNER)"] * 4,
                )
                self.assertEqual(alerts[4]["status"], "TRIM 50% (TAKE PROFIT)")

                prices = {ticker: pd.DataFrame({"Close": [212.49]}) for ticker in tickers[:4]}
                prices["OTHER"] = pd.DataFrame({"Close": [170.0]})
                held = screener.portfolio_alerts(prices, rows, state)
                self.assertEqual([alert["status"] for alert in held[:4]],
                                 ["HOLD (CORE WINNER)"] * 4)
                report = screener.render_readme([], held, [])
                for ticker in tickers[:4]:
                    self.assertIn(f"| {ticker} | HOLD (CORE WINNER) |", report)

                prices["ANF"] = pd.DataFrame({"Close": [212.50]})
                prices["DAL"] = pd.DataFrame({"Close": [171.0]})
                by_ticker = {
                    alert["ticker"]: alert
                    for alert in screener.portfolio_alerts(prices, rows, state)
                }
                self.assertEqual(by_ticker["ANF"]["status"], "TRIM 50% (TAKE PROFIT)")
                self.assertEqual(by_ticker["DAL"]["status"], "HOLD (CORE WINNER)")
                rows[2]["rsi"] = 79
                prices["GE"] = pd.DataFrame({"Close": [171.0]})
                by_ticker = {
                    alert["ticker"]: alert
                    for alert in screener.portfolio_alerts(prices, rows, state)
                }
                self.assertEqual(by_ticker["GE"]["status"], "TRIM 50% (TAKE PROFIT)")

    def test_portfolio_below_55_rotates_even_when_gap_is_not_over_20(self):
        rows = [
            {"ticker": "ANF", "asset_type": "Stock", "score": 54, "decision": "WATCH"},
            {"ticker": "BUY", "asset_type": "Stock", "name": "Replacement",
             "score": 70, "decision": "BUY", "price": 40.0,
             "stop_loss": 38.0, "target_price": 44.0},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "portfolio.csv"
            path.write_text("ticker,entry_date,entry_price,shares,stop_loss,notes\nANF,2026-06-01,80,1,60,Reference\n")
            with patch.object(screener, "PORTFOLIO_PATH", path):
                alerts = screener.portfolio_alerts(
                    {"ANF": pd.DataFrame({"Close": [67.0]})}, rows
                )
        self.assertIn("ROTATE / REVIEW", alerts[0]["rotation"])
        self.assertIn("BUY (Replacement, score 70)", alerts[0]["rotation"])
        self.assertIn("2.00:1", alerts[0]["rotation"])

    def test_requested_stocks_and_etfs_are_configured(self):
        config = json.loads(screener.CONFIG_PATH.read_text())
        for ticker in ("ANF", "RUN", "NKE", "GAP", "AAL", "GE", "DAL", "CMC",
                       "CRWD", "PANW", "FTNT", "ZS", "NET", "OKTA", "S", "CHKP"):
            self.assertEqual(config["universe"].count(ticker), 1)
        for ticker in ("CIBR", "HACK", "BUG", "IHAK", "WCBR", "VGT", "PSWD"):
            self.assertEqual(config["etfs"].count(ticker), 1)

    def test_rotation_boundaries_and_no_higher_buy(self):
        buy = {"ticker": "TOP", "score": 75, "decision": "TOP BUY",
               "asset_type": "Stock", "price": 10, "target_price": None, "stop_loss": 9}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "portfolio.csv"
            path.write_text("ticker,entry_price,stop_loss\nHELD,100,50\nTOP,10,5\nFUND,10,5\n")
            with patch.object(screener, "PORTFOLIO_PATH", path):
                for score, expected in [(55, False), (54, True), (56, False), (None, False)]:
                    with self.subTest(score=score):
                        rows = [{"ticker": "HELD", "score": score, "decision": "WATCH"}, buy,
                                {"ticker": "FUND", "score": 99, "decision": "BUY", "asset_type": "Stock"},
                                {"ticker": "NEXT", "score": 70, "decision": "BUY", "asset_type": "Stock"}]
                        alert = screener.portfolio_alerts({"HELD": pd.DataFrame({"Close": [84]}),
                                                           "TOP": frame(10), "FUND": frame(10)}, rows)[0]
                        self.assertEqual(alert["rotation"] is not None, expected)
                        if expected:
                            self.assertIn("NEXT", alert["rotation"])
                            self.assertNotIn("TOP", alert["rotation"])
                            self.assertNotIn("FUND", alert["rotation"])
                            self.assertIn("ratio unavailable", alert["rotation"])
                alert = screener.portfolio_alerts(
                    {"HELD": pd.DataFrame({"Close": [84]}), "TOP": frame(10), "FUND": frame(10)},
                    [{"ticker": "HELD", "score": 54, "decision": "WATCH"}, buy]
                )[0]
                self.assertIn("No higher-scoring BUY replacement", alert["rotation"])

    def test_main_passes_scores_to_portfolio_report(self):
        config = {"risk_style": "Balanced", "risk_profiles": {"Balanced": PROFILE},
                  "universe": ["HELD", "TOP"], "etfs": []}
        data = {"HELD": frame(30), "TOP": frame(40)}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(config))
            (root / "portfolio.csv").write_text(
                "ticker,entry_date,entry_price,shares,stop_loss,notes\n"
                "HELD,2026-06-01,40,1,5,Reference unit\n"
                "CELH,2026-12-16,34.50,1,29.79,Reference holding\n"
                "SCHD,2026-12-16,33.14,1,32.24,Reference holding\n"
            )
            def score(symbol, _frame, _profile):
                return {"ticker": symbol, "asset_type": "Stock", "name": symbol,
                        "sector_category": "Tech", "score": 40 if symbol == "HELD" else 85,
                        "price": 30 if symbol == "HELD" else 40, "stop_loss": 25,
                        "target_price": 50, "rsi": 50, "sma50_distance_pct": 0,
                        "tier": "Tier 1", "notes": "", "rationale": "Test"}
            with patch.object(screener, "ROOT", root), \
                 patch.object(screener, "CONFIG_PATH", root / "config.json"), \
                 patch.object(screener, "PORTFOLIO_PATH", root / "portfolio.csv"), \
                 patch.object(screener, "RESULTS_DIR", root / "results"), \
                 patch.object(screener, "README_PATH", root / "results" / "README.md"), \
                 patch.object(screener, "CSV_PATH", root / "results" / "daily_scores.csv"), \
                 patch.object(screener, "load_price_data", return_value={
                     **data, "CELH": frame(40), "SCHD": frame(33.14)
                 }) as download, \
                 patch.object(screener, "score_stock", side_effect=score):
                screener.main()
            report = (root / "results" / "README.md").read_text()
            self.assertIn("| HELD | ROTATE / REVIEW | 40", report)
            self.assertIn("ROTATE / REVIEW: TOP", report)
            self.assertIn("CELH", download.call_args.args[0])
            self.assertIn("SCHD", download.call_args.args[0])

    def test_reference_portfolio_rows(self):
        with screener.PORTFOLIO_PATH.open(newline="") as file:
            rows = {row["ticker"]: row for row in csv.DictReader(file)}
        expected = {
            "ANF": ("79.66", "165.48"), "RUN": ("10.86", "5.80"),
            "NKE": ("79.43", "30.00"), "GAP": ("21.65", "18.00"),
            "AAL": ("11.54", "10.50"), "GE": ("74.42", "295.00"),
            "DAL": ("24.53", "72.00"), "CMC": ("31.67", "48.00"),
            "CELH": ("34.50", "29.79"), "SCHD": ("33.14", "32.24"),
        }
        self.assertEqual(set(rows), set(expected))
        for ticker, (cost, stop) in expected.items():
            row = rows[ticker]
            self.assertEqual((row["entry_price"], row["stop_loss"]), (cost, stop))
            expected_date = "2026-12-16" if ticker in ("CELH", "SCHD") else "2026-06-01"
            self.assertEqual((row["entry_date"], row["shares"], row["notes"]),
                             (expected_date, "1", "Reference holding"))

    def test_action_plan_ranks_and_marks_owned(self):
        def candidate(ticker, kind, score, decision, price, owned=False):
            return {"ticker": ticker, "name": ticker + " Inc", "asset_type": kind,
                    "score": score, "decision": decision, "price": price,
                    "stop_loss": price * .9, "target_price": price * 1.3,
                    "risk_level": "High", "sector_category": "Tech", "owned": owned,
                    "rationale": "price is above its average", "notes": ""}
        rows = [candidate("LOW", "Stock", 80, "BUY", 20, True),
                candidate("GIANT", "Stock", 99, "TOP BUY", 300),
                candidate("ETF", "ETF", 90, "TOP BUY", 100),
                candidate("WATCH", "Stock", 69, "WATCH", 15)]
        alerts = [{"ticker": "LOW", "status": "HOLD", "gain_pct": 5, "rotation": None,
                   "ai_score": 80, "details": "Latest price $20."}]
        report = screener.render_readme(rows, alerts, [])
        self.assertLess(report.index("Action Plan"), report.index("Section 1:"))
        self.assertIn("entry $20.00, stop $18.00, target $26.00", report)
        self.assertIn("~$340 (17.0000 shares): +$102.00 target / -$34.00 stop", report)
        self.assertIn("$100 (5.0000 shares): +$30.00 (+30.0%) / -$10.00 (-10.0%)", report)
        self.assertIn("~$330 (3.3000 shares): +$99.00 target / -$33.00 stop", report)
        self.assertIn("**[OWNED] LOW — LOW Inc**", report)
        self.assertIn("Watch WATCH", report)
        self.assertIn("HOLD winners: LOW", report)
        self.assertNotIn("GIANT — GIANT Inc; entry", report)
        empty = "\n".join(screener.action_plan([], []))
        self.assertIn("No qualifying low-price BUY", empty)
        self.assertIn("No ETF TOP BUY", empty)

    def test_laggard_status_boundaries_and_sell_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "portfolio.csv"
            path.write_text("ticker,entry_price,stop_loss\nX,100,50\n")
            top = {"ticker": "BUY", "score": 80, "decision": "BUY",
                   "asset_type": "Stock", "price": 20, "stop_loss": 18, "target_price": 26}
            with patch.object(screener, "PORTFOLIO_PATH", path):
                for price, score, expected in [(84.99, 54, "ROTATE / REVIEW"), (85, 54, "HOLD"),
                                       (84, 55, "HOLD"), (110, 40, "HOLD"),
                                       (49, 54, "SELL (STOP-LOSS HIT)")]:
                    with self.subTest(price=price, score=score):
                        rows = [{"ticker": "X", "score": score, "decision": "WATCH"}, top]
                        alert = screener.portfolio_alerts({"X": pd.DataFrame({"Close": [price]})}, rows)[0]
                        self.assertEqual(alert["status"], expected)
                        if expected == "ROTATE / REVIEW":
                            self.assertIn("BUY", alert["rotation"])

    def test_notifications_detect_only_transitions_and_post(self):
        before = [{"ticker": "OLD", "first_seen_date": "2026-01-01", "entry_price": "10",
                   "status": screener.ACTIVE}]
        after = [{**before[0], "status": "TARGET HIT", "current_price": "14"}]
        rows = [
            {"ticker": "NEW", "asset_type": "Stock", "price": 20, "decision": "BUY"},
            {"ticker": "SAME", "asset_type": "Stock", "price": 20, "decision": "BUY"},
            {"ticker": "FIRST", "asset_type": "Stock", "price": 20, "decision": "BUY"},
        ]
        alerts = [{"ticker": "OWN", "status": "SELL", "details": "Price $5.00.",
                   "rotation": None}]
        state = alert_state()
        events = screener.notification_events(rows, alerts, {"NEW": "WATCH", "SAME": "BUY"}, before, after, state)
        self.assertEqual(len(events), 2)
        self.assertTrue(any("OWN" in event["text"] and "SELL" in event["text"] for event in events))
        self.assertFalse(any("OLD" in event["text"] for event in events))
        self.assertTrue(any("NEW" in event["text"] for event in events))
        self.assertEqual(screener.notification_events(rows, alerts, {}, after, after, state), [])
        with patch.object(screener, "urlopen") as post:
            screener.send_notifications("", events)
            post.assert_not_called()
            screener.send_notifications("test_topic", events + [
                {"section": "📈 NEW BUY", "text": "NEXT: BUY at $10.00"}
            ])
            request = post.call_args.args[0]
            self.assertEqual(request.full_url, "https://ntfy.sh/test_topic")
            self.assertEqual(request.get_method(), "POST")
            message = request.data.decode()
            self.assertIn("🚨 STOP-LOSS\n• OWN", message)
            self.assertIn("\n\n📈 NEW BUY\n• NEW", message)
            self.assertIn("\n\n• NEXT: BUY", message)
            with self.assertRaises(ValueError):
                screener.send_notifications("../invalid", events)

    def test_notification_covers_rotate_and_stop_and_delivery_failure(self):
        before = [{"ticker": "OLD", "first_seen_date": "2026-01-01",
                   "entry_price": "10", "status": screener.ACTIVE}]
        after = [{**before[0], "status": "STOPPED OUT", "current_price": "8"}]
        alerts = [{"ticker": "OWN", "status": "ROTATE / REVIEW",
                   "rotation": "ROTATE / REVIEW: BUY", "details": "Price $7."}]
        events = screener.notification_events([], alerts, {}, before, after, alert_state())
        self.assertEqual(events, [])
        with patch.object(screener, "urlopen", side_effect=screener.URLError("offline")), \
             patch("builtins.print") as warning:
            screener.send_notifications("test_topic", [{"section": "🚨 STOP-LOSS", "text": "OWN: stop hit"}])
        self.assertIn("delivery failed", warning.call_args.args[0])

    def test_missing_previous_quote_is_not_a_buy_flip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.csv"
            path.write_text("ticker,decision,price\nMISSING,AVOID,\nREAL,WATCH,10\n")
            previous = screener.previous_decisions(path)
        rows = [{"ticker": ticker, "asset_type": "Stock", "price": 12, "decision": "BUY"}
                for ticker in ("MISSING", "REAL")]
        events = screener.notification_events(rows, [], previous, [], [], alert_state())
        self.assertEqual(len(events), 1)
        self.assertIn("REAL", events[0]["text"])

    def test_milestones_are_once_per_level_even_after_dips_or_missing_quotes(self):
        state = alert_state()

        def scan(gain, status):
            alert = {"ticker": "X", "entry_date": "2026-01-01", "entry_price": 100,
                     "status": status, "gain_pct": gain, "details": "Price.", "rotation": None}
            return screener.notification_events([], [alert], {}, [], [], state)

        self.assertEqual(scan(10, "HOLD"), [])
        self.assertIn("+20%", scan(20, "RAISE STOP TO BREAK-EVEN")[0]["text"])
        self.assertEqual(scan(20, "RAISE STOP TO BREAK-EVEN"), [])
        self.assertIn("+35%", scan(35, "TRIM 50% (TAKE PROFIT)")[0]["text"])
        self.assertEqual(scan(None, "UNKNOWN"), [])
        self.assertEqual(scan(35, "TRIM 50% (TAKE PROFIT)"), [])
        self.assertIn("+150%", scan(160, "TRIM 50% (TAKE PROFIT)")[0]["text"])
        self.assertEqual(scan(75, "TRIM 50% (TAKE PROFIT)"), [])
        self.assertIn("+250%", scan(250, "TRIM 50% (TAKE PROFIT)")[0]["text"])
        self.assertIn("+350%", scan(350, "TRIM 50% (TAKE PROFIT)")[0]["text"])
        self.assertEqual(scan(360, "TRIM 50% (TAKE PROFIT)"), [])
        self.assertEqual(state["holdings"]["X|2026-01-01|100"]["milestones"],
                         list(screener.PROFIT_MILESTONES))

    def test_initial_milestone_and_hard_stop_rearm(self):
        state = alert_state()
        alert = {"ticker": "X", "entry_price": 100, "gain_pct": 260,
                 "status": "TRIM 50% (TAKE PROFIT)", "details": "Price.", "rotation": None}
        events = screener.notification_events([], [alert], {}, [], [], state)
        self.assertEqual(len(events), 1)
        self.assertIn("+250%", events[0]["text"])
        alert.update(status="SELL (STOP-LOSS HIT)", gain_pct=-20)
        self.assertEqual(len(screener.notification_events([], [alert], {}, [], [], state)), 1)
        self.assertEqual(screener.notification_events([], [alert], {}, [], [], state), [])
        alert["status"] = "UNKNOWN"
        self.assertEqual(screener.notification_events([], [alert], {}, [], [], state), [])
        alert["status"] = "SELL (STOP-LOSS HIT)"
        self.assertEqual(screener.notification_events([], [alert], {}, [], [], state), [])
        alert.update(status="HOLD", gain_pct=-10)
        screener.notification_events([], [alert], {}, [], [], state)
        alert.update(status="SELL (STOP-LOSS HIT)", gain_pct=-20)
        self.assertEqual(len(screener.notification_events([], [alert], {}, [], [], state)), 1)

    def test_decisions_survive_missing_data_and_state_roundtrip(self):
        state = alert_state()
        row = {"ticker": "X", "asset_type": "Stock", "price": 20, "decision": "WATCH"}
        self.assertEqual(screener.notification_events([row], [], {}, [], [], state), [])
        row.update(price=None, decision="AVOID")
        self.assertEqual(screener.notification_events([row], [], {}, [], [], state), [])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "alert_state.json"
            screener.write_alert_state(path, state)
            state = screener.read_alert_state(path)
            row.update(price=20, decision="BUY")
            self.assertEqual(len(screener.notification_events([row], [], {}, [], [], state)), 1)
            self.assertEqual(screener.notification_events([row], [], {}, [], [], state), [])
            path.write_text('{"version": 1, "holdings": {"X": {}}, "low_price": {}, "pending": []}')
            with self.assertRaisesRegex(ValueError, "invalid alert-state"):
                screener.read_alert_state(path)

    def test_failed_delivery_is_queued_and_retried_without_duplicate(self):
        config = {"risk_style": "Balanced", "risk_profiles": {"Balanced": PROFILE},
                  "universe": ["X"], "etfs": []}
        alert = {"ticker": "OWN", "entry_price": 100, "status": "SELL (STOP-LOSS HIT)",
                 "gain_pct": -20, "ai_score": 40, "rotation": None,
                 "details": "Price $80."}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(config))
            (root / "results").mkdir()
            old_state = alert_state()
            old_state["pending"] = [
                {"section": "🔄 ROTATE LAGGARD", "text": "OWN: ROTATE / REVIEW"},
                {"section": "🚨 STOP-LOSS", "text": "Signal OLD: STOPPED OUT"},
            ]
            screener.write_alert_state(root / "results" / "alert_state.json", old_state)
            with patch.dict(screener.os.environ, {"NTFY_TOPIC": "test_topic"}), \
                 patch.object(screener, "ROOT", root), \
                 patch.object(screener, "CONFIG_PATH", root / "config.json"), \
                 patch.object(screener, "RESULTS_DIR", root / "results"), \
                 patch.object(screener, "README_PATH", root / "results" / "README.md"), \
                 patch.object(screener, "CSV_PATH", root / "results" / "daily_scores.csv"), \
                 patch.object(screener, "portfolio_tickers", return_value=[]), \
                 patch.object(screener, "load_price_data", return_value={"X": frame()}), \
                 patch.object(screener, "fundamentals_for", return_value=({}, None)), \
                 patch.object(screener, "improving_quarterly_earnings", return_value=(None, "unavailable")), \
                 patch.object(screener, "portfolio_alerts", return_value=[alert]), \
                 patch.object(screener, "urlopen") as post:
                post.side_effect = screener.URLError("offline")
                screener.main()
                path = root / "results" / "alert_state.json"
                self.assertEqual(len(screener.read_alert_state(path)["pending"]), 1)
                post.side_effect = None
                screener.main()
                self.assertEqual(screener.read_alert_state(path)["pending"], [])
                self.assertEqual(post.call_count, 2)
                with patch("builtins.print") as output:
                    screener.main()
                self.assertEqual(post.call_count, 2)
                output.assert_any_call("No new alert transitions")


if __name__ == "__main__":
    unittest.main()
