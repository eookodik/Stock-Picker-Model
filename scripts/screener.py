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
SLEEVES = (
    ("A", "Accessible Growth", 0.40),
    ("B", "Core & Sector ETFs", 0.30),
    ("C", "Mid/Large-Cap Leaders", 0.30),
)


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


def describe_growth(label: str, value: float | None) -> str:
    if value is None:
        return f"{label} growth unavailable"
    return f"{label} growth is {value * 100:+.1f}%"


def stop_for(frame: pd.DataFrame, close: pd.Series, price: float, profile: dict[str, Any]) -> tuple[float, str]:
    atr = calc_atr(frame, close)
    if atr is None or atr <= 0:
        return max(0.01, price - price * 0.05 * profile["stop_loss_atr_mult"]), (
            "ATR unavailable; stop distance uses a 5% price fallback."
        )
    return max(0.01, price - atr * profile["stop_loss_atr_mult"]), ""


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
    if not math.isfinite(price) or price <= 0:
        return score_stock(symbol, None, profile)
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

    stop_loss, stop_note = stop_for(frame, close, price, profile)
    if stop_note:
        notes.append(stop_note)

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
    if sma50 is None:
        trend_reason = "50-day trend unavailable"
    elif price > sma50:
        trend_reason = "price is above its 50-day average"
    else:
        trend_reason = "price is below its 50-day average, weakening its trend score"
    valuation_reason = (
        f"trailing P/E is {pe_ratio:.1f}"
        if pe_ratio is not None and pe_ratio > 0
        else "a positive trailing P/E is unavailable"
    )
    rationale = "; ".join([
        trend_reason,
        describe_growth("revenue", number(info.get("revenueGrowth"))),
        describe_growth("earnings", number(info.get("earningsGrowth"))),
        valuation_reason,
        *notes,
    ]) + "."
    return {
        "ticker": symbol,
        "asset_type": "Stock",
        "name": info.get("shortName") or symbol,
        "sector_category": info.get("sector") or "Unknown",
        "rationale": rationale,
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


def score_etf(
    symbol: str,
    frame: pd.DataFrame | None,
    benchmark: pd.DataFrame | None,
    profile: dict[str, Any],
) -> dict[str, Any]:
    close = get_column(frame, "Close") if frame is not None else None
    close = close.dropna() if close is not None else None
    if close is None or close.empty or number(close.iloc[-1]) is None or close.iloc[-1] <= 0:
        row = score_stock(symbol, None, profile)
        row.update(asset_type="ETF", name=symbol, sector_category="Unknown",
                   rationale="Price data unavailable; the fund cannot be scored.")
        return row

    price = float(close.iloc[-1])
    info, warning = fundamentals_for(symbol)
    sma50 = number(close.rolling(50, min_periods=50).mean().iloc[-1])
    sma200 = number(close.rolling(200, min_periods=200).mean().iloc[-1])
    rsi = calc_rsi(close)
    atr = calc_atr(frame, close)
    atr_pct = atr / price * 100 if atr is not None and atr > 0 else None
    high = get_column(frame, "High")
    high52 = number(high.dropna().max()) if high is not None and not high.dropna().empty else None
    distance_high = (price / high52 - 1) * 100 if high52 and high52 > 0 else None
    volume = get_column(frame, "Volume")
    avg_volume = number(volume.dropna().tail(20).mean()) if volume is not None and not volume.dropna().empty else None
    benchmark_close = get_column(benchmark, "Close") if benchmark is not None else None
    relative = None
    if benchmark_close is not None:
        aligned = pd.concat([close.rename("fund"), benchmark_close.rename("spy")], axis=1).dropna()
        if len(aligned) >= 64:
            start = aligned.iloc[-64]
            end = aligned.iloc[-1]
            if start["fund"] > 0 and start["spy"] > 0:
                relative = (end["fund"] / start["fund"] - end["spy"] / start["spy"]) * 100

    trend = 0
    trend += 12 if sma200 is not None and price > sma200 else 0
    trend += 12 if sma50 is not None and price > sma50 else 0
    trend += 10 if sma50 is not None and sma200 is not None and sma50 > sma200 else 0
    trend += 10 if rsi is not None and 45 <= rsi <= 68 else 0
    trend += 11 if relative is not None and relative > 0 else 0
    stability = 0
    if atr_pct is not None:
        stability += 15 if atr_pct <= 2 else 10 if atr_pct <= 3.5 else 5 if atr_pct <= 5 else 0
    if distance_high is not None:
        stability += 15 if distance_high >= -10 else 10 if distance_high >= -20 else 5 if distance_high >= -30 else 0
    if avg_volume is not None:
        stability += 15 if avg_volume >= 1_000_000 else 10 if avg_volume >= 250_000 else 5 if avg_volume > 0 else 0
    score = trend + stability
    stop_loss, stop_note = stop_for(frame, close, price, profile)
    notes = [note for note in (warning, stop_note) if note]
    reasons = [
        ("price is above" if price > sma50 else "price is below") + " its 50-day average"
        if sma50 is not None else "50-day trend unavailable",
        ("50-day average is above the 200-day average" if sma50 > sma200
         else "50-day average is below the 200-day average")
        if sma50 is not None and sma200 is not None else "200-day trend unavailable",
        f"RSI is {rsi:.1f}" + (" (healthy range)" if 45 <= rsi <= 68 else " (outside the healthy range)")
        if rsi is not None else "RSI unavailable",
        f"3-month return versus SPY is {relative:+.1f} percentage points"
        if relative is not None else "3-month comparison with SPY unavailable",
        f"ATR is {atr_pct:.1f}% of price" if atr_pct is not None else "ATR unavailable",
        f"price is {distance_high:.1f}% from its 52-week high"
        if distance_high is not None else "52-week high unavailable",
        f"20-day average volume is {avg_volume:,.0f} shares"
        if avg_volume is not None else "volume unavailable",
    ]
    return {
        "ticker": symbol,
        "asset_type": "ETF",
        "name": info.get("shortName") or symbol,
        "sector_category": info.get("category") or "Unknown",
        "score": score,
        "trend_score": trend,
        "fundamentals_score": None,
        "risk_valuation_score": stability,
        "price": price,
        "tier": "ETF",
        "rsi": rsi,
        "sma50_distance_pct": (price / sma50 - 1) * 100 if sma50 else None,
        "stop_loss": stop_loss,
        "recommendation": "BUY" if score >= 65 else "WATCH / HOLD" if score >= 50 else "AVOID",
        "grade": "TOP PRIORITY" if score >= 85 else "STRONG LEAN" if score >= 75 else "LEAN" if score >= 60 else "PASS",
        "notes": "; ".join(notes),
        "rationale": "; ".join(reasons + notes) + ".",
    }


def allocate(
    rows: list[dict[str, Any]], budget: float, profile: dict[str, Any]
) -> list[dict[str, Any]]:
    for row in rows:
        row.update(shares=0.0, allocation_dollars=0.0, sleeve="")
    candidates: dict[str, list[dict[str, Any]]] = {key: [] for key, _, _ in SLEEVES}
    for row in rows:
        price = row.get("price")
        stop = row.get("stop_loss")
        if price is None or stop is None or price <= 0 or price <= stop:
            continue
        if row.get("asset_type") == "ETF":
            key = "B" if row["score"] >= 65 else None
        elif 5 <= price <= 50 and row["score"] >= 60 and row["recommendation"] in ("BUY", "WATCH / HOLD"):
            key = "A"
        elif price > 50 and row["recommendation"] == "BUY":
            key = "C"
        else:
            key = None
        if key:
            candidates[key].append(row)
    for candidates_in_sleeve in candidates.values():
        candidates_in_sleeve.sort(key=lambda row: (-row["score"], row["ticker"]))

    selected: dict[str, list[dict[str, Any]]] = {key: [] for key, _, _ in SLEEVES}
    slots = profile["max_positions"]
    for position in range(2):
        for key, _, _ in SLEEVES:
            if slots and len(candidates[key]) > position:
                selected[key].append(candidates[key][position])
                slots -= 1
    allocations = []
    for key, _, fraction in SLEEVES:
        picks = selected[key]
        if not picks:
            continue
        slot_budget = budget * fraction / len(picks)
        for row in picks:
            stop_distance = row["price"] - row["stop_loss"]
            risk_shares = budget * profile["risk_per_trade_pct"] / stop_distance
            shares = min(risk_shares, slot_budget / row["price"])
            row["shares"] = math.floor(shares * 10_000) / 10_000
            row["allocation_dollars"] = math.floor(row["shares"] * row["price"] * 100) / 100
            row["sleeve"] = key
            allocations.append(row)
    return allocations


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
                elif stop_loss is None or stop_loss <= 0:
                    status = "UNKNOWN"
                    details = f"Latest price ${current_price:.2f}; valid stop loss unavailable."
                elif current_price <= stop_loss:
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
        "",
        f"Budget: ${budget:,.2f} | Risk style: {risk_style} | Buy score threshold: {profile['min_score_buy']}",
        "",
        "> Rule-based screening output for research, not personalized financial advice. Quotes and fundamentals may be delayed or incomplete; verify independently before making investment decisions.",
        "",
        "## 1. Budget Allocation by Sleeve",
        "",
        "Sleeve budgets are ceilings, not guaranteed investments. The profile's maximum positions and risk per trade apply across all sleeves; unused funds remain cash. Fractional shares require broker support. A WATCH / HOLD stock in Sleeve A is a research candidate, not a BUY signal.",
        "",
    ]
    if not any(row.get("price") is not None for row in rows):
        lines.extend([
            "> **Market data unavailable:** no symbols could be priced. The scores and signals below do not represent a completed market scan.",
            "",
        ])
    for key, name, fraction in SLEEVES:
        picks = [row for row in allocations if row["sleeve"] == key]
        lines.extend([
            f"### Sleeve {key} — {name} ({fraction:.0%}; up to ${budget * fraction:,.2f})",
            "",
        ])
        if not picks:
            lines.extend(["No qualifying candidate or available position slot; this sleeve remains in cash.", ""])
            continue
        lines.extend([
            "| Ticker | Signal | Score | Price | Stop | Shares (fractional) | Dollars |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for row in picks:
            lines.append(
                f"| {row['ticker']} | {row['recommendation']} | {row['score']} | {format_price(row['price'])} | "
                f"{format_price(row['stop_loss'])} | {row['shares']:.4f} | "
                f"${row['allocation_dollars']:,.2f} |"
            )
        lines.extend(["", f"Sleeve allocated: ${sum(row['allocation_dollars'] for row in picks):,.2f}.", ""])
    total = sum(row["allocation_dollars"] for row in allocations)
    lines.extend([f"Total allocated: **${total:,.2f}** of ${budget:,.2f}; remaining cash: ${budget - total:,.2f}.",
                  "", "## 2. Active Portfolio HOLD / SELL Check", ""])
    if alerts:
        lines.extend(["| Ticker | Alert | Details |", "| --- | --- | --- |"])
        lines.extend(
            f"| {alert['ticker']} | {alert['status']} | {alert['details']} |"
            for alert in alerts
        )
    else:
        lines.append("No holdings found in `portfolio.csv`.")

    sections = [
        ("3. Top Tier 1 ($5–$50) Picks with Rationales",
         [row for row in rows if row.get("asset_type", "Stock") == "Stock" and row.get("price") is not None and 5 <= row["price"] <= 50]),
        ("4. Top ETF Picks with Rationales",
         [row for row in rows if row.get("asset_type") == "ETF" and row.get("price") is not None]),
        ("5. Tier 2 & Tier 3 Leaders with Rationales",
         [row for row in rows if row.get("asset_type", "Stock") == "Stock" and row.get("price") is not None and row["price"] > 50]),
    ]
    for heading, section_rows in sections:
        lines.extend(["", f"## {heading}", "",
                      "| Ticker | Company / Fund | Sector / Category | Price | Score | Grade | Signal | Why It Scored This Way |",
                      "| --- | --- | --- | ---: | ---: | --- | --- | --- |"])
        if not section_rows:
            lines.append("| No available quotes | | | | | | | |")
        for row in sorted(section_rows, key=lambda row: (-row["score"], row["ticker"])):
            name = str(row.get("name") or row["ticker"]).replace("|", "\\|").replace("\n", " ")
            category = str(row.get("sector_category") or "Unknown").replace("|", "\\|").replace("\n", " ")
            rationale = str(row.get("rationale") or row["notes"]).replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {row['ticker']} | {name} | {category} | {format_price(row['price'])} | "
                f"{row['score']} | {row['grade']} | {row['recommendation']} | {rationale} |"
            )
    excluded = [row for row in rows if row.get("price") is None or
                (row.get("asset_type", "Stock") == "Stock" and row["price"] < 5)]
    lines.extend(["", "## Unavailable quotes and stocks below $5", ""])
    if excluded:
        lines.extend(["| Ticker | Signal | Details |", "| --- | --- | --- |"])
        lines.extend(
            f"| {row['ticker']} | {row['recommendation']} | {row['notes'].replace('|', '/')} |"
            for row in excluded
        )
    else:
        lines.append("None.")
    lines.extend(
        [
            "",
            "## Scoring",
            "",
            "Stocks: trend/momentum (40), fundamentals (35), and risk/valuation (25). Trend loses 10 points each for RSI above 75 and price more than 18% above the 50-day average; overextended stocks are not BUY signals. Earnings growth is context only, not a scored factor. Missing data earns no points.",
            "",
            "ETFs: trend/momentum (55) awards 12 points each for price above the 200-day and 50-day averages, 10 for the 50-day average above the 200-day average, 10 for RSI 45–68, and 11 for outperforming SPY over 63 trading sessions. Stability (45) awards up to 15 points each for ATR as a percentage of price, distance from the one-year high, and 20-day average volume. Missing metrics earn no points; corporate earnings are not scored.",
            "",
            "Sleeves select up to two eligible candidates each: stocks at $5–$50 with score at least 60 and BUY or WATCH / HOLD; ETFs with score at least 65; and stocks above $50 with BUY signals. One position per eligible sleeve is selected first, then a second in sleeve order if profile position limits allow. Each position is capped by its sleeve's equal slot and the profile's ATR-stop risk budget. Below-$5 stocks are not eligible. Returns and stops are estimates, not guarantees.",
            "",
        ]
    )
    return "\n".join(lines)


def write_csv(rows: list[dict[str, Any]]) -> None:
    columns = [
        "ticker",
        "asset_type",
        "name",
        "sector_category",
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
        "sleeve",
        "rationale",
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

    stocks = list(dict.fromkeys(config["universe"]))
    etfs = list(dict.fromkeys(config["etfs"]))
    overlap = set(stocks) & set(etfs)
    if overlap:
        raise ValueError(f"Tickers cannot be both stocks and ETFs: {', '.join(sorted(overlap))}")
    price_data = load_price_data(list(dict.fromkeys(stocks + etfs + ["SPY"])))
    rows = [
        score_stock(symbol, price_data.get(symbol), profile)
        for symbol in stocks
    ]
    for row in rows:
        row.setdefault("asset_type", "Stock")
        row.setdefault("name", row["ticker"])
        row.setdefault("sector_category", "Unknown")
        row.setdefault("rationale", row["notes"])
    rows.extend(
        score_etf(symbol, price_data.get(symbol), price_data.get("SPY"), profile)
        for symbol in etfs
    )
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
