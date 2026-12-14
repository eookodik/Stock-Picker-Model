#!/usr/bin/env python3
"""Rule-based stock screener and risk-sized budget allocator."""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.json"
PORTFOLIO_PATH = ROOT / "portfolio.csv"
RESULTS_DIR = ROOT / "results"
README_PATH = RESULTS_DIR / "README.md"
CSV_PATH = RESULTS_DIR / "daily_scores.csv"


def parse_args(config: dict[str, Any]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("budget_arg", nargs="?", type=float)
    parser.add_argument(
        "risk_style_arg",
        nargs="?",
        choices=tuple(config["risk_profiles"]),
    )
    parser.add_argument("--budget", dest="budget_option", type=float)
    parser.add_argument(
        "--risk-style",
        dest="risk_style_option",
        choices=tuple(config["risk_profiles"]),
    )
    parsed = parser.parse_args()
    args = argparse.Namespace(
        budget=(
            parsed.budget_option
            if parsed.budget_option is not None
            else parsed.budget_arg
            if parsed.budget_arg is not None
            else config["budget"]
        ),
        risk_style=(
            parsed.risk_style_option
            or parsed.risk_style_arg
            or config["risk_style"]
        ),
    )
    if not math.isfinite(args.budget) or args.budget <= 0:
        parser.error("--budget must be a positive finite number")
    return args


def load_price_data(tickers: list[str]) -> dict[str, pd.DataFrame]:
    try:
        downloaded = yf.download(
            tickers=tickers,
            period="1y",
            interval="1d",
            auto_adjust=True,
            group_by="ticker",
            progress=False,
            threads=True,
        )
    except Exception as exc:
        print(f"Warning: price download failed: {exc}")
        return {}

    if downloaded.empty:
        print("Warning: price download returned no data.")
        return {}

    frames: dict[str, pd.DataFrame] = {}
    for symbol in tickers:
        try:
            if isinstance(downloaded.columns, pd.MultiIndex):
                if symbol in downloaded.columns.get_level_values(0):
                    frame = downloaded[symbol]
                elif symbol in downloaded.columns.get_level_values(1):
                    frame = downloaded.xs(symbol, axis=1, level=1)
                else:
                    continue
            elif len(tickers) == 1:
                frame = downloaded
            else:
                continue
            frame = frame.dropna(how="all")
            if not frame.empty:
                frames[symbol] = frame
        except (KeyError, ValueError):
            continue
    return frames


def get_column(frame: pd.DataFrame, name: str) -> pd.Series | None:
    for column in frame.columns:
        if str(column).lower() == name.lower():
            return frame[column]
    return None


def number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def calc_rsi(close: pd.Series) -> float | None:
    changes = close.diff()
    gains = changes.clip(lower=0).rolling(14, min_periods=14).mean()
    losses = -changes.clip(upper=0).rolling(14, min_periods=14).mean()
    latest_gain = number(gains.iloc[-1])
    latest_loss = number(losses.iloc[-1])
    if latest_gain is None or latest_loss is None:
        return None
    if latest_loss == 0:
        return 100.0 if latest_gain > 0 else 50.0
    return 100 - 100 / (1 + latest_gain / latest_loss)


def calc_atr(frame: pd.DataFrame, close: pd.Series) -> float | None:
    high = get_column(frame, "High")
    low = get_column(frame, "Low")
    if high is None or low is None:
        return None
    previous_close = close.shift(1)
    true_range = pd.concat(
        [(high - low), (high - previous_close).abs(), (low - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    return number(true_range.rolling(14, min_periods=14).mean().iloc[-1])


def fundamentals_for(symbol: str) -> tuple[dict[str, Any], str | None]:
    try:
        info = yf.Ticker(symbol).info
        if not isinstance(info, dict):
            return {}, "fundamentals unavailable"
        return info, None
    except Exception as exc:
        return {}, f"fundamentals unavailable ({exc})"


def score_stock(
    symbol: str,
    frame: pd.DataFrame | None,
    profile: dict[str, Any],
) -> dict[str, Any]:
    notes: list[str] = []
    if frame is None:
        return {
            "ticker": symbol,
            "score": 0,
            "trend_score": 0,
            "fundamentals_score": 0,
            "risk_valuation_score": 0,
            "price": None,
            "tier": "No quote",
            "rsi": None,
            "sma50_distance_pct": None,
            "stop_loss": None,
            "recommendation": "AVOID",
            "grade": "PASS",
            "notes": "No daily price data available.",
        }

    close = get_column(frame, "Close")
    if close is None:
        return {
            "ticker": symbol,
            "score": 0,
            "trend_score": 0,
            "fundamentals_score": 0,
            "risk_valuation_score": 0,
            "price": None,
            "tier": "No quote",
            "rsi": None,
            "sma50_distance_pct": None,
            "stop_loss": None,
            "recommendation": "AVOID",
            "grade": "PASS",
            "notes": "Closing-price data unavailable.",
        }
    close = close.dropna()
    if close.empty:
        return {
            "ticker": symbol,
            "score": 0,
            "trend_score": 0,
            "fundamentals_score": 0,
            "risk_valuation_score": 0,
            "price": None,
            "tier": "No quote",
            "rsi": None,
            "sma50_distance_pct": None,
            "stop_loss": None,
            "recommendation": "AVOID",
            "grade": "PASS",
            "notes": "Closing-price data unavailable.",
        }

    price = float(close.iloc[-1])
    sma20 = number(close.rolling(20, min_periods=20).mean().iloc[-1])
    sma50 = number(close.rolling(50, min_periods=50).mean().iloc[-1])
    sma200 = number(close.rolling(200, min_periods=200).mean().iloc[-1])
    rsi = calc_rsi(close)
    sma50_distance = (price / sma50 - 1) * 100 if sma50 else None
    trend = 0
    trend += 10 if sma20 and price > sma20 else 0
    trend += 10 if sma50 and price > sma50 else 0
    trend += 8 if sma200 and price > sma200 else 0
    trend += 7 if len(close) >= 64 and price > float(close.iloc[-64]) else 0
    trend += 5 if len(close) >= 22 and price > float(close.iloc[-22]) else 0
    overextended = False
    if rsi is not None and rsi > 75:
        trend -= 10
        overextended = True
        notes.append("RSI above 75; overextension penalty applied.")
    if sma50_distance is not None and sma50_distance > 18:
        trend -= 10
        overextended = True
        notes.append("More than 18% above 50-day SMA; overextension penalty applied.")
    trend = max(0, min(40, trend))

    info, info_warning = fundamentals_for(symbol)
    if info_warning:
        notes.append(info_warning)
    fundamentals = 0
    fundamentals += 7 if (number(info.get("grossMargins")) or 0) > 0 else 0
    fundamentals += 7 if (number(info.get("profitMargins")) or 0) > 0 else 0
    fundamentals += 7 if (number(info.get("revenueGrowth")) or 0) > 0 else 0
    fundamentals += 7 if (number(info.get("returnOnEquity")) or 0) > 0 else 0
    debt_to_equity = number(info.get("debtToEquity"))
    if debt_to_equity is not None:
        fundamentals += 7 if debt_to_equity <= 100 else 3 if debt_to_equity <= 200 else 0

    risk_valuation = 0
    daily_returns = close.pct_change().dropna()
    volatility = number(daily_returns.std() * np.sqrt(252)) if not daily_returns.empty else None
    if volatility is not None:
        risk_valuation += 10 if volatility <= 0.35 else 7 if volatility <= 0.50 else 4 if volatility <= 0.70 else 0
    beta = number(info.get("beta"))
    if beta is not None:
        risk_valuation += 5 if beta <= 1.3 else 3 if beta <= 1.8 else 1
    pe_ratio = number(info.get("trailingPE"))
    if pe_ratio is not None and pe_ratio > 0:
        risk_valuation += 5 if pe_ratio <= 30 else 3 if pe_ratio <= 50 else 1
    average_volume = number(info.get("averageVolume"))
    if average_volume is not None:
        risk_valuation += (
            5 if average_volume >= 1_000_000 else 3 if average_volume >= 250_000 else 1
        )

    score = max(0, min(100, trend + fundamentals + risk_valuation))
    if price <= 50:
        tier = "Tier 1: Accessible ($5-$50)"
    elif price <= 200:
        tier = "Tier 2: Mid-Price ($50-$200)"
    else:
        tier = "Tier 3: High-Price ($200+)"
    if price < 5:
        notes.append("Below the requested $5 minimum price; not eligible for allocation.")

    atr = calc_atr(frame, close)
    if atr is None or atr <= 0:
        atr = price * 0.05
        notes.append("ATR unavailable; stop distance uses a 5% price fallback.")
    stop_loss = max(0.01, price - atr * profile["stop_loss_atr_mult"])

    min_score = profile["min_score_buy"]
    if score >= 85:
        grade = "TOP PRIORITY"
    elif score >= 75:
        grade = "STRONG LEAN"
    elif score >= 60:
        grade = "LEAN"
    else:
        grade = "PASS"
    if score >= min_score and not overextended and price >= 5:
        recommendation = "BUY"
    elif score >= 50:
        recommendation = "WATCH / HOLD"
    else:
        recommendation = "AVOID"
    return {
        "ticker": symbol,
        "score": score,
        "trend_score": trend,
        "fundamentals_score": fundamentals,
        "risk_valuation_score": risk_valuation,
        "price": price,
        "tier": tier,
        "rsi": rsi,
        "sma50_distance_pct": sma50_distance,
        "stop_loss": stop_loss,
        "recommendation": recommendation,
        "grade": grade,
        "notes": "; ".join(notes) if notes else "",
        "volatility": volatility,
    }


def allocate(
    rows: list[dict[str, Any]], budget: float, profile: dict[str, Any]
) -> list[dict[str, Any]]:
    eligible = sorted(
        (
            row for row in rows
            if row["recommendation"] == "BUY"
            and row["price"] is not None
            and row["price"] >= 5
            and row["stop_loss"] is not None
        ),
        key=lambda row: row["score"],
        reverse=True,
    )[: profile["max_positions"]]
    slot_budget = budget / profile["max_positions"]
    for row in eligible:
        stop_distance = max(row["price"] - row["stop_loss"], row["price"] * 0.001)
        risk_budget = budget * profile["risk_per_trade_pct"]
        risk_shares = risk_budget / stop_distance
        shares = min(risk_shares, slot_budget / row["price"])
        row["shares"] = math.floor(shares * 10_000) / 10_000
        row["allocation_dollars"] = round(row["shares"] * row["price"], 2)
    for row in rows:
        row.setdefault("shares", 0.0)
        row.setdefault("allocation_dollars", 0.0)
    return eligible


def portfolio_alerts(
    price_data: dict[str, pd.DataFrame],
) -> list[dict[str, Any]]:
    alerts: list[dict[str, Any]] = []
    if not PORTFOLIO_PATH.exists():
        return alerts
    try:
        with PORTFOLIO_PATH.open(newline="", encoding="utf-8") as file:
            holdings = csv.DictReader(file)
            for holding in holdings:
                symbol = (holding.get("ticker") or "").strip().upper()
                if not symbol:
                    continue
                stop_loss = number(holding.get("stop_loss"))
                frame = price_data.get(symbol)
                current_price: float | None = None
                if frame is not None:
                    close = get_column(frame, "Close")
                    if close is not None and not close.dropna().empty:
                        current_price = float(close.dropna().iloc[-1])
                if current_price is None:
                    try:
                        quote = yf.Ticker(symbol).history(period="5d", auto_adjust=True)
                        close = get_column(quote, "Close") if not quote.empty else None
                        if close is not None and not close.dropna().empty:
                            current_price = float(close.dropna().iloc[-1])
                    except Exception:
                        current_price = None
                if current_price is None:
                    status = "UNKNOWN"
                    details = "Latest price unavailable."
                elif stop_loss is not None and current_price <= stop_loss:
                    status = "SELL"
                    details = f"Price ${current_price:.2f} is at/below stop ${stop_loss:.2f}."
                else:
                    status = "HOLD"
                    details = f"Latest price ${current_price:.2f}."
                    if stop_loss is not None:
                        details += f" Stop ${stop_loss:.2f}."
                alerts.append(
                    {"ticker": symbol, "status": status, "details": details}
                )
    except (OSError, csv.Error) as exc:
        print(f"Warning: could not read {PORTFOLIO_PATH}: {exc}")
    return alerts


def format_price(value: Any) -> str:
    return f"${value:,.2f}" if value is not None else "N/A"


def render_readme(
    rows: list[dict[str, Any]],
    allocations: list[dict[str, Any]],
    alerts: list[dict[str, Any]],
    budget: float,
    risk_style: str,
    profile: dict[str, Any],
) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Daily Quant Stock Scan",
        "",
        f"Generated: {now}",
        f"Budget: ${budget:,.2f} | Risk style: {risk_style} | Buy score threshold: {profile['min_score_buy']}",
        "",
        "> Rule-based screening output for research, not personalized financial advice. Quotes and fundamentals may be delayed or incomplete; verify independently before making investment decisions.",
        "",
        "## Portfolio allocation",
        "",
        "| Ticker | Score | Price | Stop | Shares (fractional) | Dollars |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    if allocations:
        for row in allocations:
            lines.append(
                f"| {row['ticker']} | {row['score']} | {format_price(row['price'])} | "
                f"{format_price(row['stop_loss'])} | {row['shares']:.4f} | "
                f"${row['allocation_dollars']:,.2f} |"
            )
        total = sum(row["allocation_dollars"] for row in allocations)
        lines.extend(["", f"Allocated: **${total:,.2f}** of ${budget:,.2f}."])
    else:
        lines.append("| No qualifying BUY candidates | | | | | |")
        lines.extend(["", "No qualifying BUY candidates met the score, price, and extension rules."])

    lines.extend(["", "## Portfolio alerts", ""])
    if alerts:
        lines.extend(["| Ticker | Alert | Details |", "| --- | --- | --- |"])
        lines.extend(
            f"| {alert['ticker']} | {alert['status']} | {alert['details']} |"
            for alert in alerts
        )
    else:
        lines.append("No holdings found in `portfolio.csv`.")

    tier_names = [
        "Tier 1: Accessible ($5-$50)",
        "Tier 2: Mid-Price ($50-$200)",
        "Tier 3: High-Price ($200+)",
    ]
    for tier in tier_names:
        lines.extend(
            [
                "",
                f"## {tier}",
                "",
                "| Ticker | Score | Grade | Signal | Price | Trend / 40 | Fundamentals / 35 | Risk / 25 | RSI | 50D SMA distance | Notes |",
                "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        tier_rows = sorted(
            (row for row in rows if row["tier"] == tier),
            key=lambda row: row["score"],
            reverse=True,
        )
        if not tier_rows:
            lines.append("| No stocks in this price tier | | | | | | | | | | |")
        for row in tier_rows:
            rsi = f"{row['rsi']:.1f}" if row.get("rsi") is not None else "N/A"
            distance = (
                f"{row['sma50_distance_pct']:+.1f}%"
                if row.get("sma50_distance_pct") is not None
                else "N/A"
            )
            note = row["notes"].replace("|", "\\|") or "-"
            lines.append(
                f"| {row['ticker']} | {row['score']} | {row['grade']} | "
                f"{row['recommendation']} | {format_price(row['price'])} | "
                f"{row['trend_score']} | {row['fundamentals_score']} | "
                f"{row['risk_valuation_score']} | {rsi} | {distance} | {note} |"
            )
    unpriced = [row for row in rows if row["tier"] == "No quote"]
    lines.extend(["", "## Unpriced / unavailable quotes", ""])
    if unpriced:
        lines.extend(["| Ticker | Signal | Details |", "| --- | --- | --- |"])
        lines.extend(
            f"| {row['ticker']} | {row['recommendation']} | {row['notes']} |"
            for row in unpriced
        )
        lines.append("")
        lines.append("These symbols could not be assigned to a price tier because a current quote was unavailable.")
    else:
        lines.append("All universe symbols with available quotes are shown in the price tiers above.")
    lines.extend(
        [
            "",
            "## Scoring",
            "",
            "Trend/Momentum (40): price vs. 20/50/200-day averages and 1-/3-month momentum; 10-point penalties for RSI above 75 and for price more than 18% above the 50-day average. Fundamentals (35): gross margin, profit margin, revenue growth, return on equity, and debt/equity. Risk/Valuation (25): annualized historical volatility, beta, trailing P/E, and average volume. Missing fundamentals do not earn points; unavailable quotes receive a zero score.",
            "",
            "The allocator limits each position by both the profile's per-trade risk budget (based on ATR stop distance) and an equal budget slot, and only allocates to BUY signals. Fractional shares are estimates.",
            "",
        ]
    )
    return "\n".join(lines)


def write_csv(rows: list[dict[str, Any]]) -> None:
    columns = [
        "ticker",
        "score",
        "grade",
        "recommendation",
        "trend_score",
        "fundamentals_score",
        "risk_valuation_score",
        "price",
        "tier",
        "rsi",
        "sma50_distance_pct",
        "stop_loss",
        "shares",
        "allocation_dollars",
        "notes",
    ]
    with CSV_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=columns, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["score"], reverse=True))


def main() -> None:
    with CONFIG_PATH.open(encoding="utf-8") as file:
        config = json.load(file)
    args = parse_args(config)
    profile = config["risk_profiles"][args.risk_style]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    price_data = load_price_data(config["universe"])
    rows = [
        score_stock(symbol, price_data.get(symbol), profile)
        for symbol in config["universe"]
    ]
    allocations = allocate(rows, args.budget, profile)
    alerts = portfolio_alerts(price_data)
    README_PATH.write_text(
        render_readme(rows, allocations, alerts, args.budget, args.risk_style, profile),
        encoding="utf-8",
    )
    write_csv(rows)
    print(f"Wrote {README_PATH.relative_to(ROOT)} and {CSV_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
