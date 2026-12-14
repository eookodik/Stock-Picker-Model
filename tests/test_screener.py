import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import screener


PROFILE = {
    "max_positions": 4,
    "risk_per_trade_pct": 0.025,
    "stop_loss_atr_mult": 2.0,
    "min_score_buy": 70,
}


def frame(end, volume=2_000_000):
    dates = pd.date_range("2025-01-01", periods=252, freq="B")
    close = pd.Series(np.linspace(100, end, len(dates)) + np.sin(np.arange(len(dates))), index=dates)
    return pd.DataFrame({
        "Close": close,
        "High": close + 1,
        "Low": close - 1,
        "Volume": volume,
    })


def candidate(ticker, price, score, signal="BUY", asset_type="Stock"):
    return {
        "ticker": ticker, "price": price, "score": score,
        "recommendation": signal, "asset_type": asset_type,
        "stop_loss": price * 0.9, "notes": "", "grade": "LEAN",
        "rationale": "Test rationale.",
    }


class ScreenerTests(unittest.TestCase):
    @patch.object(screener, "fundamentals_for", return_value=({}, None))
    def test_etf_uses_price_factors_not_corporate_earnings(self, _info):
        strong = screener.score_etf("FUND", frame(140), frame(105), PROFILE)
        weak = screener.score_etf("FUND", frame(140), frame(180), PROFILE)
        missing = screener.score_etf("FUND", frame(140), None, PROFILE)
        self.assertEqual(strong["score"] - weak["score"], 11)
        self.assertEqual(strong["score"] - missing["score"], 11)
        self.assertGreaterEqual(strong["score"], 65)
        self.assertLessEqual(strong["trend_score"], 55)
        self.assertLessEqual(strong["risk_valuation_score"], 45)
        self.assertIsNone(strong["fundamentals_score"])
        self.assertIn("comparison with SPY unavailable", missing["rationale"])

    @patch.object(screener, "fundamentals_for", return_value=({"shortName": "Example", "sector": "Tech", "revenueGrowth": 0.2, "earningsGrowth": -0.1, "trailingPE": 25}, None))
    def test_stock_rationale_and_overextension(self, _info):
        prices = frame(150)
        prices.loc[prices.index[-20:], "Close"] = np.linspace(145, 190, 20)
        prices["High"] = prices["Close"] + 1
        prices["Low"] = prices["Close"] - 1
        scored = screener.score_stock("EX", prices, PROFILE)
        self.assertEqual(scored["name"], "Example")
        self.assertIn("revenue growth is +20.0%", scored["rationale"])
        self.assertIn("earnings growth is -10.0%", scored["rationale"])
        self.assertIn("trailing P/E is 25.0", scored["rationale"])
        self.assertNotEqual(scored["recommendation"], "BUY")
        self.assertIn("overextension penalty", scored["rationale"])

    def test_sleeves_respect_caps_and_rank_at_both_budgets(self):
        for budget in (200, 1000):
            with self.subTest(budget=budget):
                rows = [
                    candidate("GROW", 20, 72, "WATCH / HOLD"),
                    candidate("GROW2", 30, 65),
                    candidate("LOW", 10, 59),
                    candidate("ETF", 500, 70, asset_type="ETF"),
                    candidate("ETF2", 100, 64, asset_type="ETF"),
                    candidate("MEGA", 800, 95),
                    candidate("MEGA2", 900, 85),
                ]
                allocations = screener.allocate(rows, budget, PROFILE)
                self.assertEqual({row["ticker"] for row in allocations}, {"GROW", "GROW2", "ETF", "MEGA"})
                for key, _, fraction in screener.SLEEVES:
                    sleeve = [row for row in allocations if row["sleeve"] == key]
                    self.assertLessEqual(sum(row["shares"] * row["price"] for row in sleeve), budget * fraction + 1e-8)
                    for row in sleeve:
                        self.assertLessEqual(row["shares"] * (row["price"] - row["stop_loss"]), budget * PROFILE["risk_per_trade_pct"] + 1e-8)
                self.assertLessEqual(sum(row["allocation_dollars"] for row in allocations), budget)
                self.assertTrue(all(row["shares"] > 0 for row in allocations))

    def test_empty_sleeves_and_position_limit_do_not_shift_budgets(self):
        rows = [candidate("MEGA", 1000, 95), candidate("MEGA2", 900, 90)]
        allocations = screener.allocate(rows, 200, {**PROFILE, "max_positions": 3})
        self.assertEqual(len(allocations), 2)
        self.assertLessEqual(sum(row["shares"] * row["price"] for row in allocations), 60)
        report = screener.render_readme(rows, allocations, [], 200, "Balanced", PROFILE)
        self.assertIn("Sleeve A", report)
        self.assertIn("Sleeve B", report)
        self.assertIn("remaining cash", report)

    def test_empty_quote_and_portfolio_stop(self):
        etf = screener.score_etf("FUND", None, None, PROFILE)
        self.assertEqual(etf["asset_type"], "ETF")
        self.assertIsNone(etf["price"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "portfolio.csv"
            with path.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["ticker", "stop_loss"])
                writer.writerows([["FUND", 200], ["FUND", ""], ["FUND", 50]])
            with patch.object(screener, "PORTFOLIO_PATH", path):
                alerts = screener.portfolio_alerts({"FUND": frame(100)})
        self.assertEqual([row["status"] for row in alerts], ["SELL", "UNKNOWN", "HOLD"])

    def test_end_to_end_report_and_csv_with_market_data(self):
        config = {
            "budget": 1000, "risk_style": "Balanced",
            "risk_profiles": {"Balanced": PROFILE},
            "universe": ["SMALL", "BIG"], "etfs": ["FUND"],
        }
        small = frame(140) * 0.2
        small["Volume"] = 2_000_000
        data = {"SMALL": small, "BIG": frame(140), "FUND": frame(140), "SPY": frame(105)}
        info = {
            "shortName": "Example name", "sector": "Technology", "category": "Growth fund",
            "grossMargins": .4, "profitMargins": .2, "revenueGrowth": .1,
            "earningsGrowth": .2, "returnOnEquity": .2, "debtToEquity": 50,
            "beta": 1, "trailingPE": 20, "averageVolume": 2_000_000,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(config))
            for budget in (200, 1000):
                with patch.object(screener, "ROOT", root), \
                     patch.object(screener, "CONFIG_PATH", root / "config.json"), \
                     patch.object(screener, "RESULTS_DIR", root / "results"), \
                     patch.object(screener, "README_PATH", root / "results" / "README.md"), \
                     patch.object(screener, "CSV_PATH", root / "results" / "daily_scores.csv"), \
                     patch.object(screener, "load_price_data", return_value=data) as download, \
                     patch.object(screener, "fundamentals_for", return_value=(info, None)), \
                     patch.object(screener, "portfolio_alerts", return_value=[]), \
                     patch.object(sys, "argv", ["screener.py", str(budget), "Balanced"]):
                    screener.main()
                self.assertIn("SPY", download.call_args.args[0])
                report = (root / "results" / "README.md").read_text()
                self.assertIn(f"Budget: ${budget:,.2f}", report)
                self.assertIn("Example name", report)
                self.assertIn("Growth fund", report)
                self.assertIn("Why It Scored This Way", report)
                self.assertNotIn("Market data unavailable", report)
                with (root / "results" / "daily_scores.csv").open() as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual({row["ticker"] for row in rows}, {"SMALL", "BIG", "FUND"})
                fund = next(row for row in rows if row["ticker"] == "FUND")
                self.assertEqual(fund["asset_type"], "ETF")
                self.assertEqual(fund["sleeve"], "B")
                self.assertGreater(float(fund["shares"]), 0)


if __name__ == "__main__":
    unittest.main()
