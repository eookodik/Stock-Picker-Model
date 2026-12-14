import csv
import json
import tempfile
import unittest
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


class ScreenerTests(unittest.TestCase):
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

    def test_portfolio_alerts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "portfolio.csv"
            path.write_text("ticker,stop_loss\nFUND,200\nFUND,\nFUND,1\n")
            with patch.object(screener, "PORTFOLIO_PATH", path):
                alerts = screener.portfolio_alerts({"FUND": frame(100)})
        self.assertEqual([row["status"] for row in alerts], ["SELL", "UNKNOWN", "HOLD"])

    def test_main_generates_all_sections_without_arguments(self):
        config = {"risk_style": "Balanced", "risk_profiles": {"Balanced": PROFILE},
                  "universe": ["SMALL", "MID", "BIG", "NOQUOTE", "PENNY"], "etfs": ["FUND", "MISSING"]}
        data = {"SMALL": frame(30), "MID": frame(100), "BIG": frame(300),
                "PENNY": frame(3), "FUND": frame(100), "SPY": frame(90)}
        info = {"shortName": "Example name", "sector": "Tech", "category": "Growth fund",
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


if __name__ == "__main__":
    unittest.main()
