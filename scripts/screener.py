#!/usr/bin/env python3
"""Rule-based stock and ETF screener."""

from __future__ import annotations

import csv
import json
import math
import os
import re
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.json"
PORTFOLIO_PATH = ROOT / "portfolio.csv"
RESULTS_DIR = ROOT / "results"
README_PATH = RESULTS_DIR / "README.md"
CSV_PATH = RESULTS_DIR / "daily_scores.csv"
US_EASTERN = ZoneInfo("America/New_York")


def _observed_fixed_holiday(day: date) -> date:
    if day.weekday() == 5:
        return day - timedelta(days=1)
    if day.weekday() == 6:
        return day + timedelta(days=1)
    return day


def _nth_weekday(year: int, month: int, weekday: int, occurrence: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (occurrence - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    last = date(year, month + 1, 1) - timedelta(days=1) if month < 12 else date(year, 12, 31)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _easter_sunday(year: int) -> date:
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = (h + l - 7 * m + 114) % 31 + 1
    return date(year, month, day)


def _us_market_holidays(year: int) -> set[date]:
    holidays: set[date] = set()
    for holiday_year in (year - 1, year, year + 1):
        fixed_days = [
            date(holiday_year, 1, 1),
            date(holiday_year, 7, 4),
            date(holiday_year, 12, 25),
        ]
        if holiday_year >= 2022:
            fixed_days.append(date(holiday_year, 6, 19))
        holidays.update(_observed_fixed_holiday(day) for day in fixed_days)
        holidays.update({
            _nth_weekday(holiday_year, 1, 0, 3),
            _nth_weekday(holiday_year, 2, 0, 3),
            _last_weekday(holiday_year, 5, 0),
            _nth_weekday(holiday_year, 9, 0, 1),
            _nth_weekday(holiday_year, 11, 3, 4),
            _easter_sunday(holiday_year) - timedelta(days=2),
        })
    return {day for day in holidays if day.year == year}


def market_session_status(now: datetime) -> str:
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("Market session checks require a timezone-aware datetime.")
    market_now = now.astimezone(US_EASTERN)
    day = market_now.date()
    holidays = _us_market_holidays(day.year)
    if day.weekday() >= 5 or day in holidays:
        return "CLOSED"

    early_closes = {_nth_weekday(day.year, 11, 3, 4) + timedelta(days=1)}
    for holiday in (date(day.year, 7, 4), date(day.year, 12, 25)):
        early_close = holiday - timedelta(days=1)
        while early_close.weekday() >= 5 or early_close in holidays:
            early_close -= timedelta(days=1)
        early_closes.add(early_close)
    close_time = time(13) if day in early_closes else time(16)
    return "OPEN" if time(9, 30) <= market_now.time().replace(tzinfo=None) < close_time else "CLOSED"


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


def identity(info: dict[str, Any], symbol: str) -> dict[str, str]:
    description = info.get("longBusinessSummary")
    return {
        "name": info.get("longName") or info.get("shortName") or symbol,
        "description": description.strip() if isinstance(description, str) else "",
    }


def stop_for(frame: pd.DataFrame, close: pd.Series, price: float, profile: dict[str, Any]) -> tuple[float, str]:
    atr = calc_atr(frame, close)
    if atr is None or atr <= 0:
        return max(0.01, price - price * 0.05 * profile["stop_loss_atr_mult"]), (
            "ATR unavailable; stop distance uses a 5% price fallback."
        )
    return max(0.01, price - atr * profile["stop_loss_atr_mult"]), ""


def improving_quarterly_earnings(symbol: str) -> tuple[bool | None, str]:
    try:
        income = yf.Ticker(symbol).quarterly_income_stmt
        if income is None or income.empty or "Net Income" not in income.index:
            return None, "quarterly net-income history unavailable"
        values = income.loc["Net Income"].sort_index(ascending=False).dropna()
        if len(values) < 3:
            return None, "fewer than three quarterly net-income observations"
        latest, previous, older = (number(value) for value in values.iloc[:3])
        if latest is None or previous is None or older is None or previous == 0 or older == 0:
            return None, "quarterly earnings growth cannot be compared"
        latest_growth = (latest - previous) / abs(previous)
        previous_growth = (previous - older) / abs(older)
        return latest_growth > previous_growth, (
            f"quarterly net-income growth {latest_growth:+.1%} versus {previous_growth:+.1%} in the preceding quarter"
        )
    except Exception as exc:
        return None, f"quarterly net-income history unavailable ({exc})"


def score_turnaround(
    symbol: str, frame: pd.DataFrame, close: pd.Series, profile: dict[str, Any]
) -> dict[str, Any]:
    price = float(close.iloc[-1])
    sma50 = number(close.rolling(50, min_periods=50).mean().iloc[-1])
    sma200 = number(close.rolling(200, min_periods=200).mean().iloc[-1])
    rsi = calc_rsi(close)
    trend = 0
    reasons = []
    if sma50 is None:
        reasons.append("50-day average unavailable")
    elif price >= sma50:
        trend += 12
        reasons.append("price is holding above its 50-day average (+12)")
    else:
        reasons.append("price is below its 50-day average (+0)")
    if sma200 is None:
        reasons.append("200-day average unavailable")
    elif price >= sma200 or (sma50 is not None and sma50 > sma200):
        trend += 10
        reasons.append("price is above the 200-day average or the 50-day average exceeds it (+10)")
    else:
        reasons.append("long-term trend is weak (+0)")
    if len(close) >= 64 and close.iloc[-22] > 0 and close.iloc[-64] > 0:
        one = price / float(close.iloc[-22]) - 1
        three = price / float(close.iloc[-64]) - 1
        points = 10 if one >= 0.05 and three >= 0.10 else 0
        trend += points
        reasons.append(f"1-month and 3-month returns are {one:+.1%} and {three:+.1%} (+{points})")
    else:
        reasons.append("1-month/3-month momentum unavailable")
    volume = get_column(frame, "Volume")
    if volume is not None and len(volume) >= 21:
        prior_volume = volume.iloc[-21:-1]
        prior = number(prior_volume.mean()) if prior_volume.notna().all() else None
        latest = number(volume.iloc[-1])
        if prior is not None and prior > 0 and latest is not None and latest >= 0:
            ratio = latest / prior
            points = 8 if ratio >= 1.25 else 0
            trend += points
            reasons.append(f"latest volume is {ratio:.2f}x the previous 20-day average (+{points})")
        else:
            reasons.append("volume comparison unavailable")
    else:
        reasons.append("volume comparison unavailable")
    if rsi is None:
        reasons.append("RSI unavailable")
    elif 45 <= rsi <= 70:
        trend += 5
        reasons.append(f"RSI {rsi:.1f} is healthy (+5)")
    elif rsi > 78:
        trend = max(0, trend - 5)
        reasons.append(f"RSI {rsi:.1f} is overextended (up to -5)")
    else:
        reasons.append(f"RSI {rsi:.1f} is outside the healthy range (+0)")

    info, warning = fundamentals_for(symbol)
    if warning:
        reasons.append(warning)
    revenue = number(info.get("revenueGrowth"))
    revenue_points = 18 if revenue is not None and revenue > .20 else 12 if revenue is not None and revenue > .10 else 6 if revenue is not None and revenue > 0 else 0
    growth = revenue_points
    reasons.append(f"{describe_growth('revenue', revenue)} (+{revenue_points})")
    earnings = number(info.get("earningsQuarterlyGrowth"))
    if earnings is not None and earnings > 0:
        growth += 10
        reasons.append(f"year-over-year quarterly earnings growth is {earnings:+.1%} (+10)")
    else:
        improving, detail = improving_quarterly_earnings(symbol)
        if improving:
            growth += 10
        reasons.append(f"{detail} ({'+10' if improving else '+0'})")
        if earnings is not None:
            reasons.append(f"year-over-year quarterly earnings growth is {earnings:+.1%}")
    fcf = number(info.get("freeCashflow"))
    margin = number(info.get("grossMargins"))
    if (fcf is not None and fcf > 0) or (margin is not None and margin > .40):
        growth += 7
        reasons.append(f"free cash flow {'is positive' if fcf is not None and fcf > 0 else 'is not positive or unavailable'}; gross margin {f'{margin:.1%}' if margin is not None else 'unavailable'} (+7)")
    else:
        reasons.append("positive free cash flow or gross margin above 40% not observed (+0)")
    atr = calc_atr(frame, close)
    atr_pct = atr / price * 100 if atr is not None and atr > 0 else None
    risk_points = 0 if atr_pct is None else 20 if atr_pct <= 2 else 14 if atr_pct <= 5 else 7
    reasons.append(f"ATR is {atr_pct:.1f}% of price (+{risk_points})" if atr_pct is not None else "ATR unavailable (+0)")
    stop, stop_note = stop_for(frame, close, price, profile)
    if stop_note:
        reasons.append(stop_note)
    return {
        "ticker": symbol, "asset_type": "Stock",
        **identity(info, symbol),
        "sector_category": info.get("sector") or "Unknown",
        "score": trend + growth + risk_points, "trend_score": trend,
        "fundamentals_score": growth, "risk_valuation_score": risk_points,
        "price": price, "tier": "Tier 1: Accessible ($5-$50)",
        "rsi": rsi, "sma50_distance_pct": (price / sma50 - 1) * 100 if sma50 else None,
        "stop_loss": stop, "notes": stop_note,
        "rationale": "; ".join(reasons) + ".",
    }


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
    if 5 <= price <= 50:
        return score_turnaround(symbol, frame, close, profile)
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
        notes.append("Below the requested $5 minimum screening price.")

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
        **identity(info, symbol),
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
        **identity(info, symbol),
        "sector_category": info.get("category") or "Unknown",
        "score": score,
        "trend_score": trend,
        "fundamentals_score": None,
        "risk_valuation_score": stability,
        "price": price,
        "tier": "ETF",
        "rsi": rsi,
        "relative_to_spy_pct": relative,
        "sma50_distance_pct": (price / sma50 - 1) * 100 if sma50 else None,
        "stop_loss": stop_loss,
        "recommendation": "BUY" if score >= 65 else "WATCH / HOLD" if score >= 50 else "AVOID",
        "grade": "TOP PRIORITY" if score >= 85 else "STRONG LEAN" if score >= 75 else "LEAN" if score >= 60 else "PASS",
        "notes": "; ".join(notes),
        "rationale": "; ".join(reasons + notes) + ".",
    }


def add_trade_context(row: dict[str, Any], frame: pd.DataFrame | None) -> None:
    price = row.get("price")
    row["score_rationale"] = row.get("rationale") or row.get("notes", "")
    row["risk_level"] = "Unknown"
    row["target_price"] = None
    row["decision"] = "AVOID"
    if price is None or frame is None:
        row["score"] = None
        return
    close = get_column(frame, "Close")
    if close is None or close.dropna().empty:
        return
    close = close.dropna()
    atr = calc_atr(frame, close)
    if atr is not None and atr > 0:
        atr_pct = atr / price * 100
        row["risk_level"] = "Moderate" if atr_pct <= 2 else "High" if atr_pct <= 5 else "Aggressive"
        sma50 = number(close.rolling(50, min_periods=50).mean().iloc[-1])
        if sma50 is not None:
            upside = min(40.0, 25.0 + 2 * atr_pct + (5 if price > sma50 else 0))
            row["target_price"] = price * (1 + upside / 100)
            row["rationale"] += f" Illustrative 3–6 month target is {upside:.1f}% above entry, based on ATR and 50-day trend."
        else:
            row["rationale"] += " Target unavailable without a 50-day average."
    else:
        row["rationale"] += " Risk and target unavailable without ATR."
    score = row["score"]
    row["decision"] = "TOP BUY" if score >= 85 else "BUY" if score >= 70 else "WATCH" if score >= 50 else "AVOID"
    if row.get("asset_type") == "Stock" and price < 5:
        row["decision"] = "AVOID"
        row["rationale"] += " Below the $5 screening floor; decision is AVOID."
    if (row.get("rsi") is not None and row["rsi"] > 78) or (
        row.get("asset_type") == "Stock"
        and row.get("sma50_distance_pct") is not None
        and row["sma50_distance_pct"] > 18
    ):
        if row["decision"] in ("TOP BUY", "BUY"):
            row["decision"] = "WATCH"
            row["rationale"] += " Overextended entry: decision capped at WATCH."


SIGNAL_COLUMNS = [
    "first_seen_date", "ticker", "company_name", "tier", "entry_price",
    "stop_loss", "target_price", "current_price", "return_pct", "$100_value",
    "status", "closed_date", "quote_status",
]
ACTIVE = "ACTIVE - ON TRACK"
TERMINAL_STATUSES = {"TARGET HIT", "STOPPED OUT"}


def read_signals(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or not set(SIGNAL_COLUMNS).issubset(reader.fieldnames):
            raise ValueError(f"{path} has an invalid signal log header")
        signals = list(reader)
    for signal in signals:
        entry = number(signal.get("entry_price"))
        stop = number(signal.get("stop_loss"))
        target = number(signal.get("target_price"))
        if (not signal.get("ticker") or not signal.get("first_seen_date")
                or entry is None or entry <= 0 or stop is None or not 0 < stop < entry
                or (signal.get("target_price") and (target is None or target <= entry))
                or signal.get("status") not in TERMINAL_STATUSES | {ACTIVE}):
            raise ValueError(f"Invalid signal log entry for {signal.get('ticker')!r} in {path}")
    return signals


def latest_price(frame: pd.DataFrame | None) -> float | None:
    if frame is None:
        return None
    close = get_column(frame, "Close")
    if close is None or close.dropna().empty:
        return None
    value = number(close.dropna().iloc[-1])
    return value if value is not None and value > 0 else None


def update_signals(
    signals: list[dict[str, str]], rows: list[dict[str, Any]],
    price_data: dict[str, pd.DataFrame], today: str,
) -> list[dict[str, str]]:
    closed_today = set()
    for signal in signals:
        if signal["status"] in TERMINAL_STATUSES:
            if signal["closed_date"] == today:
                closed_today.add(signal["ticker"])
            continue
        current = latest_price(price_data.get(signal["ticker"]))
        if current is None:
            signal.update(current_price="", return_pct="", **{"$100_value": ""},
                          quote_status="Quote unavailable")
            continue
        entry = float(signal["entry_price"])
        stop = float(signal["stop_loss"])
        target = number(signal["target_price"])
        signal.update(
            current_price=str(current),
            return_pct=str((current / entry - 1) * 100),
            **{"$100_value": str(100 * current / entry)},
            quote_status="Latest close",
        )
        if current <= stop:
            signal.update(status="STOPPED OUT", closed_date=today)
            closed_today.add(signal["ticker"])
        elif target is not None and current >= target:
            signal.update(status="TARGET HIT", closed_date=today)
            closed_today.add(signal["ticker"])

    open_tickers = {signal["ticker"] for signal in signals if signal["status"] == ACTIVE}
    for row in rows:
        ticker = row["ticker"]
        entry = number(row.get("price"))
        stop = number(row.get("stop_loss"))
        target = number(row.get("target_price"))
        if (row["decision"] not in ("BUY", "TOP BUY") or ticker in open_tickers
                or ticker in closed_today or entry is None or entry <= 0
                or stop is None or not 0 < stop < entry
                or (target is not None and target <= entry)):
            continue
        signals.append({
            "first_seen_date": today, "ticker": ticker,
            "company_name": row.get("name") or ticker, "tier": row["tier"],
            "entry_price": str(entry), "stop_loss": str(stop),
            "target_price": str(target) if target is not None else "",
            "current_price": str(entry), "return_pct": "0.0", "$100_value": "100.0",
            "status": ACTIVE, "closed_date": "", "quote_status": "Latest close",
        })
        open_tickers.add(ticker)
    return signals


def write_signals(path: Path, signals: list[dict[str, str]]) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SIGNAL_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(signals)
    temporary.replace(path)


def previous_decisions(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or not {"ticker", "decision"}.issubset(reader.fieldnames):
            raise ValueError(f"{path} has an invalid scores header")
        return {
            row["ticker"]: row["decision"] for row in reader
            if number(row.get("price")) is not None and number(row.get("price")) > 0
        }


def portfolio_tickers() -> list[str]:
    if not PORTFOLIO_PATH.exists():
        return []
    try:
        with PORTFOLIO_PATH.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if not reader.fieldnames or "ticker" not in reader.fieldnames:
                print(f"Warning: {PORTFOLIO_PATH} has no ticker column.")
                return []
            return list(dict.fromkeys(
                symbol for row in reader
                if (symbol := (row.get("ticker") or "").strip().upper())
            ))
    except (OSError, csv.Error) as exc:
        print(f"Warning: could not read {PORTFOLIO_PATH}: {exc}")
        return []


PORTFOLIO_TRIGGER_STATUSES = (
    "SELL (STOP-LOSS HIT)",
    "RAISE STOP TO BREAK-EVEN",
    "TRIM 50% (TAKE PROFIT)",
)
PROFIT_MILESTONES = (20, 35, 75, 150, 250, 350)


def read_alert_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "version": 1, "holdings": {}, "low_price": {}, "pending": [],
            "core_winner_prices": {},
        }
    with path.open(encoding="utf-8") as file:
        state = json.load(file)
    if (not isinstance(state, dict) or state.get("version") != 1
            or not isinstance(state.get("holdings"), dict)
            or not isinstance(state.get("low_price"), dict)
            or not isinstance(state.get("pending"), list)
            or ("core_winner_prices" in state and not isinstance(state["core_winner_prices"], dict))
            or any(not isinstance(key, str) or number(value) is None or number(value) <= 0
                   for key, value in state.get("core_winner_prices", {}).items())
            or any(not isinstance(value, dict) or not isinstance(value.get("status"), str)
                   or not isinstance(value.get("milestones"), list)
                   or any(level not in PROFIT_MILESTONES for level in value["milestones"])
                   for value in state["holdings"].values())
            or any(not isinstance(value, str) for value in state["low_price"].values())
            or any(not isinstance(value, dict) or not isinstance(value.get("section"), str)
                   or not isinstance(value.get("text"), str) for value in state["pending"])):
        raise ValueError(f"{path} has an invalid alert-state format")
    state.setdefault("core_winner_prices", {})
    return state


def write_alert_state(path: Path, state: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def notification_events(
    rows: list[dict[str, Any]], alerts: list[dict[str, Any]],
    prior: dict[str, str], before: list[dict[str, str]], after: list[dict[str, str]],
    state: dict[str, Any],
) -> list[dict[str, str]]:
    events: list[dict[str, str]] = []
    for alert in alerts:
        ticker = alert["ticker"]
        key = f"{ticker}|{alert.get('entry_date', '')}|{alert.get('entry_price', '')}"
        previous = state["holdings"].get(key, {})
        status = alert["status"]
        if status == "UNKNOWN":
            continue
        if status in ("SELL", "SELL (STOP-LOSS HIT)") and previous.get("status") not in ("SELL", "SELL (STOP-LOSS HIT)"):
            events.append({"section": "🚨 STOP-LOSS", "text": f"{ticker}: {status} — {alert['details'].split(' AI score ')[0]}"})
        milestones = previous.get("milestones", [])
        gain = number(alert.get("gain_pct"))
        eligible = [level for level in PROFIT_MILESTONES if gain is not None and gain + 1e-9 >= level]
        unannounced = [level for level in eligible if level not in milestones]
        if unannounced and status in ("TRIM 50% (TAKE PROFIT)", "RAISE STOP TO BREAK-EVEN"):
            milestone = max(unannounced)
            action = "RAISE STOP TO BREAK-EVEN" if milestone == 20 else "TRIM 50% (TAKE PROFIT)"
            events.append({"section": "💰 PROFIT MILESTONE",
                           "text": f"{ticker}: +{milestone}% milestone — {action} (current {gain:+.1f}%)"})
            milestones = sorted(set(milestones) | set(eligible))
        state["holdings"][key] = {"status": status, "milestones": milestones}
    for row in rows:
        price = number(row.get("price"))
        if (row.get("asset_type") != "Stock" or price is None or price <= 0
                or row.get("decision") not in ("BUY", "TOP BUY", "WATCH", "AVOID")):
            continue
        previous = state["low_price"].get(row["ticker"], prior.get(row["ticker"]))
        decision = row.get("decision")
        if decision in ("BUY", "TOP BUY") and previous is not None and previous not in ("BUY", "TOP BUY"):
            events.append({"section": "📈 NEW BUY",
                           "text": f"{row['ticker']}: {decision} at ${price:.2f}"})
        state["low_price"][row["ticker"]] = decision
    return events


def send_notifications(topic: str, events: list[dict[str, str]]) -> bool:
    if not topic or not events:
        return False
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", topic):
        raise ValueError("NTFY_TOPIC must contain only letters, numbers, underscores or hyphens (1–64 characters)")
    sections: dict[str, list[str]] = {}
    for event in events:
        sections.setdefault(event["section"], []).append(f"• {event['text']}")
    message = "\n\n".join(f"{section}\n" + "\n\n".join(items) for section, items in sections.items())
    request = Request(
        f"https://ntfy.sh/{topic}", data=message.encode("utf-8"),
        headers={"Content-Type": "text/plain; charset=utf-8"}, method="POST",
    )
    if any(event["section"] == "🚨 STOP-LOSS" for event in events):
        request.add_header("Priority", "urgent")
    try:
        with urlopen(request, timeout=15) as response:
            response.read()
        return True
    except (URLError, OSError) as exc:
        print(f"Warning: ntfy notification delivery failed ({type(exc).__name__}).")
        return False


def portfolio_alerts(
    price_data: dict[str, pd.DataFrame],
    rows: list[dict[str, Any]] | None = None,
    alert_state: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    alerts: list[dict[str, Any]] = []
    stock_scores = {
        row["ticker"]: row
        for row in rows or []
        if row.get("asset_type", "Stock") == "Stock"
    }
    scan_rows = {row["ticker"]: row for row in rows or []}
    core_winner_prices = (
        alert_state.setdefault("core_winner_prices", {}) if alert_state is not None else {}
    )
    core_winners = {"ANF", "DAL", "GE", "CMC"}
    owned = set(portfolio_tickers())
    top_buys = sorted(
        (
            row for row in stock_scores.values()
            if row.get("decision") in ("BUY", "TOP BUY")
            and number(row.get("score")) is not None
            and row["ticker"] not in owned
        ),
        key=lambda row: (-row["score"], row["ticker"]),
    )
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
                entry_price = number(holding.get("entry_price"))
                scan_row = scan_rows.get(symbol)
                ai_score = scan_row.get("score") if scan_row else None
                frame = price_data.get(symbol)
                current_price = latest_price(frame)
                if current_price is None:
                    try:
                        quote = yf.Ticker(symbol).history(period="5d", auto_adjust=True)
                        current_price = latest_price(quote)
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
                gain_pct = (
                    (current_price / entry_price - 1) * 100
                    if current_price is not None and entry_price is not None and entry_price > 0
                    else None
                )
                rsi = number(scan_row.get("rsi")) if scan_row else None
                if rsi is None and frame is not None:
                    close = get_column(frame, "Close")
                    if close is not None:
                        rsi = calc_rsi(close.dropna())
                if (status == "HOLD" and current_price is not None and entry_price is not None
                        and entry_price > 0
                        and current_price < entry_price * 0.85
                        and ai_score is not None and ai_score < 55):
                    status = "ROTATE / REVIEW"
                detail_parts = [details, f"AI score {ai_score}" if ai_score is not None else "AI score unavailable"]
                if gain_pct is not None:
                    detail_parts.append(f"return vs. ${entry_price:.3f} entry {gain_pct:+.1f}%")
                rotate = None
                if status == "ROTATE / REVIEW":
                    replacement = next(
                        (candidate for candidate in top_buys
                         if candidate["ticker"] != symbol and candidate["score"] > ai_score),
                        None,
                    )
                    if replacement is not None:
                        entry = number(replacement.get("price"))
                        target = number(replacement.get("target_price"))
                        stop = number(replacement.get("stop_loss"))
                        ratio = (
                            (target - entry) / (entry - stop)
                            if entry is not None and target is not None and stop is not None
                            and target > entry > stop else None
                        )
                        ratio_text = f"{ratio:.2f}:1" if ratio is not None else "unavailable"
                        rotate = (
                            f"ROTATE / REVIEW: {replacement['ticker']} "
                            f"({replacement.get('name') or replacement['ticker']}, score "
                            f"{replacement['score']}) is a higher-scoring BUY; target/stop "
                            f"upside/downside ratio {ratio_text}."
                        )
                    else:
                        rotate = "ROTATE / REVIEW: No higher-scoring BUY replacement is available."
                    detail_parts.append(rotate)
                trigger_status = None
                if current_price is not None and stop_loss is not None and current_price <= stop_loss:
                    trigger_status = "SELL (STOP-LOSS HIT)"
                elif gain_pct is not None and entry_price is not None:
                    holding_key = (
                        f"{symbol}|{(holding.get('entry_date') or '').strip()}|"
                        f"{entry_price}"
                    )
                    core_anchor = number(core_winner_prices.get(holding_key))
                    core_winner = symbol in core_winners and (gain_pct > 60 or core_anchor is not None)
                    if symbol in core_winners and gain_pct > 60 and core_anchor is None:
                        core_anchor = current_price
                        core_winner_prices[holding_key] = core_anchor
                    if core_winner and (
                        (current_price is not None and core_anchor is not None
                         and current_price >= core_anchor * 1.25)
                        or (rsi is not None and rsi > 78)
                    ):
                        trigger_status = "TRIM 50% (TAKE PROFIT)"
                    elif core_winner:
                        trigger_status = "HOLD (CORE WINNER)"
                    target_price = number(scan_row.get("target_price")) if scan_row else None
                    halfway_to_target = (
                        target_price is not None and target_price > entry_price
                        and current_price is not None
                        and current_price >= entry_price + (target_price - entry_price) * 0.5
                    )
                    if trigger_status is None and (
                        current_price is not None
                        and (
                            current_price >= entry_price * 1.35
                            or (rsi is not None and rsi > 78 and current_price > entry_price * 1.25)
                        )
                    ):
                        trigger_status = "TRIM 50% (TAKE PROFIT)"
                    elif trigger_status is None and (
                        (current_price is not None and current_price >= entry_price * 1.20)
                        or halfway_to_target
                    ):
                        trigger_status = "RAISE STOP TO BREAK-EVEN"
                if trigger_status:
                    status = trigger_status
                    if trigger_status == "SELL (STOP-LOSS HIT)":
                        detail_parts.insert(0, f"URGENT: Price ${current_price:.2f} is at/below stop ${stop_loss:.2f}.")
                    elif trigger_status == "RAISE STOP TO BREAK-EVEN":
                        detail_parts.insert(0, f"Consider moving the brokerage stop-loss to entry ${entry_price:.2f}; gaps and slippage can still cause losses.")
                    else:
                        detail_parts.insert(0, "Sell half of the position to lock in gains and let the rest ride.")
                alerts.append({
                    "ticker": symbol,
                    "entry_date": (holding.get("entry_date") or "").strip(),
                    "status": status,
                    "details": " ".join(detail_parts),
                    "ai_score": ai_score,
                    "gain_pct": gain_pct,
                    "rotation": rotate,
                    "entry_price": entry_price,
                })
    except (OSError, csv.Error) as exc:
        print(f"Warning: could not read {PORTFOLIO_PATH}: {exc}")
    return alerts


def format_price(value: Any) -> str:
    return f"${value:,.2f}" if value is not None else "N/A"


def example_math(row: dict[str, Any]) -> tuple[str, str, str]:
    price = number(row.get("price"))
    if price is None or price <= 0:
        return "N/A", "N/A", "N/A"
    shares = round(100 / price, 4)

    def outcome(value: Any) -> str:
        level = number(value)
        if level is None:
            return "N/A"
        change = shares * (level - price)
        sign = "+" if change >= 0 else "-"
        return f"{sign}${abs(change):.2f} ({change:+.1f}%)"

    return f"{shares:.4f}", outcome(row.get("target_price")), outcome(row.get("stop_loss"))


def report_row(row: dict[str, Any]) -> str:
    def safe(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    shares, profit, loss = example_math(row)
    label = f"{'[OWNED] ' if row.get('owned') else ''}{safe(row['ticker'])} — {safe(row.get('name') or row['ticker'])}"
    return (
        f"| **{label}** | "
        f"{safe(row.get('sector_category') or 'Unknown')} | "
        f"{row['score'] if row['score'] is not None else 'N/A'} | {row['decision']} | "
        f"{row['risk_level']} | {format_price(row['price'])} | {format_price(row.get('stop_loss'))} | "
        f"{format_price(row['target_price'])} | {shares} | {profit} | {loss} |"
    )


def insight(row: dict[str, Any]) -> str:
    name = str(row.get("name") or row["ticker"]).replace("|", "\\|").replace("\n", " ")
    description = row.get("description", "").strip()
    if description:
        business = re.split(r"(?<=[.!?])\s+", description.replace("\n", " "), maxsplit=1)[0].rstrip(".!?")
    elif row.get("sector_category") and row["sector_category"] != "Unknown":
        business = (f"is an ETF in the {row['sector_category']} category"
                    if row.get("asset_type") == "ETF"
                    else f"operates in the {row['sector_category']} sector")
        business = f"{name} {business}"
    else:
        business = f"Business or fund description for {name} is unavailable"
    rationale = str(row.get("score_rationale") or row.get("rationale") or row.get("notes") or "Scoring details unavailable")
    factors = [part.strip().rstrip(".") for part in rationale.split(";") if part.strip()]
    # Prefer the directly observed trend and growth/benchmark context.
    selected = factors[:1]
    for factor in factors[1:]:
        if any(term in factor.lower() for term in ("revenue growth", "versus spy", "overextend", "penalty")):
            selected.append(factor)
        if len(selected) == 3:
            break
    drivers = "; ".join(selected) or "Scoring details unavailable"
    target = row.get("target_price")
    stop = row.get("stop_loss")
    outlook = (f"The illustrative target is {format_price(target)}"
               if target is not None else "An illustrative target is unavailable")
    risk = (f"the stop is {format_price(stop)} and risk is {row['risk_level']}"
            if stop is not None else "the stop and risk assessment may be unavailable")
    owned = "[OWNED] " if row.get("owned") else ""
    return f"- **{owned}{row['ticker']} — {name}:** {business}. {drivers[0].upper() + drivers[1:]}. {outlook}; {risk}."


def action_plan(rows: list[dict[str, Any]], alerts: list[dict[str, Any]]) -> list[str]:
    def rank(row: dict[str, Any]) -> tuple[float, str]:
        return (-(number(row.get("score")) or 0), row["ticker"])

    def example(row: dict[str, Any], dollars: int) -> str:
        entry = number(row.get("price"))
        stop = number(row.get("stop_loss"))
        target = number(row.get("target_price"))
        if entry is None or entry <= 0 or stop is None or target is None or not 0 < stop < entry < target:
            return f"{row['ticker']}: entry, stop or target unavailable; no trade estimate."
        shares = math.floor(dollars / entry * 10_000) / 10_000
        prefix = "[OWNED] " if row.get("owned") else ""
        unit_shares, unit_gain, unit_loss = example_math(row)
        return (
            f"{prefix}{row['ticker']} — {row.get('name') or row['ticker']}; "
            f"entry ${entry:.2f}, stop ${stop:.2f}, target ${target:.2f}; "
            f"~${dollars} ({shares:.4f} shares): +${shares * (target-entry):.2f} target / "
            f"-${shares * (entry-stop):.2f} stop; $100 ({unit_shares} shares): "
            f"{unit_gain} / {unit_loss}."
        )

    stock = sorted((r for r in rows if r.get("asset_type") == "Stock"
                    and number(r.get("price")) is not None and 5 <= r["price"] <= 50
                    and r.get("decision") in ("BUY", "TOP BUY")), key=rank)
    etfs = sorted((r for r in rows if r.get("asset_type") == "ETF"
                   and r.get("decision") == "TOP BUY"), key=rank)
    watch = sorted((r for r in rows if r.get("asset_type") == "Stock"
                    and r.get("decision") == "WATCH" and number(r.get("score")) is not None), key=rank)
    watch_text = (
        f"Watch {'[OWNED] ' if watch[0].get('owned') else ''}{watch[0]['ticker']} (score {watch[0]['score']}); needs BUY signal"
        + (" and overextension to clear" if (watch[0].get("rsi") is not None
             and watch[0]["rsi"] > 78) or (watch[0].get("sma50_distance_pct") is not None
             and watch[0]["sma50_distance_pct"] > 18) else "") + "."
        if watch else "No WATCH stock available."
    )
    winners = [a["ticker"] for a in alerts if a["status"] == "HOLD"
               and a.get("gain_pct") is not None and a["gain_pct"] > 0]
    rotations = [a["ticker"] for a in alerts if a["status"] == "ROTATE / REVIEW"
                 or a.get("rotation")]
    sells = [a["ticker"] for a in alerts
             if a["status"] in ("SELL", "SELL (STOP-LOSS HIT)")]
    trigger_actions = [
        f"[OWNED] {alert['ticker']}: {alert['status']} — "
        f"{alert['details'].split(' AI score ')[0]}"
        for alert in alerts if alert["status"] in PORTFOLIO_TRIGGER_STATUSES
    ]
    owned_text = (
        f" [OWNED] HOLD winners: {', '.join(winners) or 'none'};"
        f" ROTATE / REVIEW: {', '.join(rotations) or 'none'};"
        f" SELL: {', '.join(sells) or 'none'}."
    )
    actions = [
        "## Section 0: Actionable Next Moves",
        "",
        "### Step 1 → Step 2 → Step 3 Action Plan",
        "",
        "| Step | Illustrative action |",
        "| --- | --- |",
        f"| 1. Low-price BUY | {example(stock[0], 340) if stock else 'No qualifying low-price BUY; keep this slot in cash.'} |",
        f"| 2. ETF TOP BUY | {example(etfs[0], 330) if etfs else 'No ETF TOP BUY; keep this slot in cash.'} |",
        f"| 3. Watchlist & owned holdings | {watch_text}{owned_text} |",
        "",
        "Illustrative scenarios only, not orders or guaranteed returns; stops can slip or gap. "
        "Slot shares are rounded down to four decimals and ignore fees.",
        "",
    ]
    if trigger_actions:
        actions.extend(["**Holding exit/trim triggers:**", *[f"- {action}" for action in trigger_actions], ""])
    return actions


def sector_spotlight(
    rows: list[dict[str, Any]], sectors: dict[str, Any],
) -> list[str]:
    lines = ["## Hot Sector Spotlight & Leaders to Invest In", ""]
    etfs = {row["ticker"]: row for row in rows if row.get("asset_type") == "ETF"}
    candidates = []
    for sector, definition in sectors.items():
        for ticker in definition["etfs"]:
            row = etfs.get(ticker)
            relative = number(row.get("relative_to_spy_pct")) if row else None
            if relative is not None and relative > 0:
                candidates.append((relative, sector, ticker))
    if not candidates:
        return lines + [
            "No configured sector ETF has sufficient data to show positive 3-month outperformance versus SPY.",
            "",
        ]

    relative, sector, proxy = sorted(candidates, key=lambda item: (-item[0], item[1], item[2]))[0]
    definition = sectors[sector]
    lines.extend([
        f"**{sector}** leads the configured sectors: {proxy} outperformed SPY by "
        f"**{relative:+.1f} percentage points** over 63 trading sessions.",
        "",
        "| Ticker — Company | Price | AI Score | Decision | Entry | Stop-Loss | 3–6 Month Target | $100 Target Profit | $100 Stop Loss | Setup Rationale |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    stock_symbols = set(definition.get("stocks", []))
    categories = set(definition.get("categories", []))
    leaders = [
        row for row in rows
        if row.get("asset_type", "Stock") == "Stock"
        and (row["ticker"] in stock_symbols or row.get("sector_category") in categories)
    ]
    leaders.sort(key=lambda row: (
        -(number(row.get("score")) if number(row.get("score")) is not None else -1),
        row["ticker"],
    ))
    for row in leaders:
        _, profit, loss = example_math(row)
        name = str(row.get("name") or row["ticker"]).replace("|", "\\|").replace("\n", " ")
        rationale = str(row.get("score_rationale") or row.get("rationale") or row.get("notes")
                        or "Scoring details unavailable").replace("|", "\\|").replace("\n", " ")
        score = number(row.get("score"))
        score_text = f"{score:g}" if score is not None else "N/A"
        lines.append(
            f"| {row['ticker']} — {name} | {format_price(number(row.get('price')))} | "
            f"{score_text} | {row.get('decision', 'AVOID')} | {format_price(number(row.get('price')))} | "
            f"{format_price(number(row.get('stop_loss')))} | {format_price(number(row.get('target_price')))} | "
            f"{profit} | {loss} | {rationale} |"
        )
    if not leaders:
        lines.append("| No tracked stocks in this sector | | | | | | | | | |")
    lines.extend(["", "### Which Ones to Invest In", ""])
    buys = [row for row in leaders if row.get("decision") in ("TOP BUY", "BUY")
            and number(row.get("score")) is not None and number(row.get("price")) is not None]
    if buys:
        names = ", ".join(
            f"{row['ticker']} ({row.get('name') or row['ticker']}, score {row['score']}, {row['decision']})"
            for row in buys[:2]
        )
        lines.append(
            f"**Stock candidates:** {names}. These are the highest-scoring eligible BUY-rated "
            "stocks in the tracked sector; see their setup rationale above. "
            "Tied scores are ordered by ticker."
        )
    else:
        lines.append("**Stock candidates:** None currently rated TOP BUY or BUY; wait for a qualifying setup.")
    sector_funds = [
        etfs[ticker] for ticker in definition["etfs"]
        if ticker in etfs and number(etfs[ticker].get("score")) is not None
        and number(etfs[ticker].get("price")) is not None
    ]
    sector_funds.sort(key=lambda row: (-number(row["score"]), row["ticker"]))
    if sector_funds:
        fund = sector_funds[0]
        lines.append(
            f"**Diversified alternative:** {fund['ticker']} ({fund.get('name') or fund['ticker']}), "
            f"the highest-scoring configured sector ETF (score {fund['score']}, {fund['decision']})."
        )
    else:
        lines.append("**Diversified alternative:** No scored sector ETF is available.")
    return lines + [""]


def render_readme(
    rows: list[dict[str, Any]],
    alerts: list[dict[str, Any]],
    signals: list[dict[str, str]],
    sectors: dict[str, Any] | None = None,
    now: datetime | None = None,
) -> str:
    now = now or datetime.now(timezone.utc)
    lines = [
        "# Daily Quant Stock Scan",
        "",
        f"Updated: {now.strftime('%Y-%m-%d %H:%M UTC')}",
        f"Market session: {market_session_status(now)} (U.S. equities, America/New_York)",
        "",
        "> Rule-based screening for research, not personalized financial advice. Prices may be delayed; stops and targets are estimates, not guarantees. Verify data independently.",
        "",
    ]
    if not any(row.get("price") is not None for row in rows):
        lines.extend([
            "> **Market data unavailable:** no symbols could be priced. The scores and signals below do not represent a completed market scan.",
            "",
        ])
    lines.extend(action_plan(rows, alerts))
    lines.extend(sector_spotlight(rows, sectors or {}))
    sections = [
        ("Section 1: Low-Price High-Growth ($5 – $50 / share) — 3–6 Month Turnaround & Breakout Picks",
         [row for row in rows if row.get("asset_type", "Stock") == "Stock" and row.get("price") is not None and 5 <= row["price"] <= 50]),
        ("Section 2: Core, Sector & Precious Metals ETFs",
         [row for row in rows if row.get("asset_type") == "ETF"]),
        ("Section 3: Mid-Level Leaders ($50 – $200 / share)",
         [row for row in rows if row.get("asset_type", "Stock") == "Stock" and row.get("price") is not None and 50 < row["price"] <= 200]),
        ("Section 4: High-Dollar Giants ($200+ / share)",
         [row for row in rows if row.get("asset_type", "Stock") == "Stock" and row.get("price") is not None and row["price"] > 200]),
    ]
    for heading, section_rows in sections:
        lines.extend(["", f"## {heading}", "",
                      "| Ticker — Company / Fund | Sector / Category | Score | Decision | Risk | Entry | Stop | 3–6 Month Target | Shares / $100 | Target profit / $100 | Stop loss / $100 |",
                      "| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        if not section_rows:
            lines.append("| No available quotes | | | | | | | | | |")
        ranked = sorted(section_rows, key=lambda row: (-(row["score"] if row["score"] is not None else -1), row["ticker"]))
        for row in ranked:
            lines.append(report_row(row))
        lines.extend(["", "### Detailed Stock Insights & Outlook — Why It Scored This Way", ""])
        for row in ranked:
            lines.append(insight(row))
        if not ranked:
            lines.append("No ranked picks in this section.")
    lines.extend([
        "", "## Section 5: Tracked Performance (BUY Signal History & `portfolio.csv`)",
        "", "### Model Signal Track Record", "",
        "Signals use the last available daily close, not intraday highs/lows or actual trades. "
        "Open signals with unavailable quotes remain active and show N/A. Closed signals retain their closing values; "
        "a new signal can be logged on a later day.",
        "",
    ])
    if signals:
        lines.extend([
            "| First seen (UTC) | Ticker — Company / Fund | Tier | Entry | Stop | Target | Latest close | Return | $100 value | Status |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ])
        for signal in reversed(signals):
            change = number(signal["return_pct"])
            lines.append(
                f"| {signal['first_seen_date']} | {signal['ticker']} — {signal['company_name'].replace('|', '/')} | "
                f"{signal['tier'].replace('|', '/')} | {format_price(number(signal['entry_price']))} | "
                f"{format_price(number(signal['stop_loss']))} | {format_price(number(signal['target_price']))} | "
                f"{format_price(number(signal['current_price']))} | "
                f"{f'{change:+.1f}%' if change is not None else 'N/A'} | "
                f"{format_price(number(signal['$100_value']))} | {signal['status']}"
                f"{' (quote unavailable)' if signal['quote_status'] == 'Quote unavailable' else ''} |"
            )
    else:
        lines.append("No BUY signals logged yet.")
    lines.extend(["", "### Portfolio HOLD / SELL / PROFIT-TAKING Alerts", ""])
    if alerts:
        lines.extend([
            "| Ticker | Alert | AI Score | Return vs. Entry | Latest Price / Stop | Rotation Alert |",
            "| --- | --- | ---: | ---: | --- | --- |",
        ])
        for alert in alerts:
            gain = alert.get("gain_pct")
            lines.append(
                f"| {alert['ticker']} | {alert['status']} | "
                f"{alert.get('ai_score') if alert.get('ai_score') is not None else 'N/A'} | "
                f"{f'{gain:+.1f}%' if gain is not None else 'N/A'} | "
                f"{alert['details'].split(' AI score ')[0]} | "
                f"{alert.get('rotation') or '—'} |"
            )
    else:
        lines.append("No holdings found in `portfolio.csv`.")
    excluded = [row for row in rows if row.get("asset_type", "Stock") == "Stock" and
                (row.get("price") is None or row["price"] < 5)]
    lines.extend(["", "## Unavailable quotes and stocks below $5", ""])
    if excluded:
        lines.extend([
            "| Ticker — Company | Sector | Score | Decision | Risk | Entry | Stop | Target | Shares / $100 | Target profit / $100 | Stop loss / $100 |",
            "| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        lines.extend(report_row(row) for row in excluded)
    else:
        lines.append("None.")
    lines.extend(
        [
            "",
            "## Scoring",
            "",
            "The $100 examples use fractional shares rounded to four decimals and the unrounded entry, stop and target prices. Percentages use $100 as the denominator; rounding can leave cash uninvested or require slightly more than $100. They exclude fees, taxes and slippage. Stop losses are estimates, not maximum guaranteed losses: gaps can result in larger losses.",
            "",
            "Low-price stocks: momentum (45), growth catalysts (35), and ATR-based volatility (20). Strong momentum means at least +5% over 21 sessions and +10% over 63 sessions. Revenue growth thresholds are strictly greater than 0%, 10%, and 20%. Earnings receive 10 points for positive year-over-year quarterly growth or improving quarter-over-quarter net-income growth; missing data earns no points. Volume is compared with the prior 20 sessions. RSI above 78 subtracts up to 5 momentum points.",
            "",
            "Mid/high-price stocks retain the institutional model: trend (40), fundamentals (35), risk/valuation (25).",
            "",
            "ETFs: trend/momentum (55) awards 12 points each for price above the 200-day and 50-day averages, 10 for the 50-day average above the 200-day average, 10 for RSI 45–68, and 11 for outperforming SPY over 63 trading sessions. Stability (45) awards up to 15 points each for ATR as a percentage of price, distance from the one-year high, and 20-day average volume. Missing metrics earn no points; corporate earnings are not scored.",
            "",
            "Decision thresholds: TOP BUY ≥85, BUY ≥70, WATCH ≥50, otherwise AVOID; overextended entries are capped at WATCH and stocks below $5 are AVOID. Risk uses 14-day ATR as a percentage of price: Moderate ≤2%, High ≤5%, otherwise Aggressive. Entry is the last close, stop uses the configured ATR multiple, and the illustrative target adds 25% plus twice ATR% and 5% if above the 50-day average, capped at 40%. Targets are scenarios, not forecasts; no target or risk label is invented when data is missing.",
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
        "decision",
        "risk_level",
        "trend_score",
        "fundamentals_score",
        "risk_valuation_score",
        "price",
        "tier",
        "rsi",
        "sma50_distance_pct",
        "stop_loss",
        "target_price",
        "rationale",
        "notes",
    ]
    with CSV_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=columns, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["score"] if row["score"] is not None else -1, reverse=True))


def main() -> None:
    with CONFIG_PATH.open(encoding="utf-8") as file:
        config = json.load(file)
    profile = config["risk_profiles"][config["risk_style"]]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    stocks = list(dict.fromkeys(config["universe"]))
    etfs = list(dict.fromkeys(config["etfs"]))
    overlap = set(stocks) & set(etfs)
    if overlap:
        raise ValueError(f"Tickers cannot be both stocks and ETFs: {', '.join(sorted(overlap))}")
    signals_path = RESULTS_DIR / "signals_log.csv"
    alert_state_path = RESULTS_DIR / "alert_state.json"
    alert_state = read_alert_state(alert_state_path)
    alert_state["pending"] = [
        event for event in alert_state["pending"]
        if event["section"] in ("🚨 STOP-LOSS", "💰 PROFIT MILESTONE", "📈 NEW LOW-PRICE BUY", "📈 NEW BUY")
        and not event["text"].startswith("Signal ")
    ]
    signals = read_signals(signals_path)
    before_signals = [signal.copy() for signal in signals]
    prior = previous_decisions(CSV_PATH)
    tracked = [signal["ticker"] for signal in signals if signal["status"] == ACTIVE]
    price_data = load_price_data(
        list(dict.fromkeys(stocks + etfs + tracked + portfolio_tickers() + ["SPY"]))
    )
    if not any(
        (close := get_column(price_data[symbol], "Close")) is not None
        and not close.dropna().empty
        and (price := number(close.dropna().iloc[-1])) is not None
        and price > 0
        for symbol in stocks + etfs if symbol in price_data
    ):
        raise RuntimeError("No market data available for the configured universe; existing reports were not replaced.")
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
    for row in rows:
        if row.get("price") is None:
            info, warning = fundamentals_for(row["ticker"])
            row.update(identity(info, row["ticker"]))
            row["sector_category"] = (
                info.get("category") if row["asset_type"] == "ETF" else info.get("sector")
            ) or "Unknown"
            if warning:
                row["rationale"] += f" {warning}."
        add_trade_context(row, price_data.get(row["ticker"]))
    signals = update_signals(signals, rows, price_data, datetime.now(timezone.utc).date().isoformat())
    alerts = portfolio_alerts(price_data, rows, alert_state)
    owned = {alert["ticker"] for alert in alerts}
    for row in rows:
        row["owned"] = row["ticker"] in owned
    events = notification_events(rows, alerts, prior, before_signals, signals, alert_state)
    README_PATH.write_text(
        render_readme(rows, alerts, signals, config.get("spotlight_sectors", {})),
        encoding="utf-8",
    )
    write_csv(rows)
    write_signals(signals_path, signals)
    topic = os.environ.get("NTFY_TOPIC", "")
    if topic:
        alert_state["pending"].extend(events)
    write_alert_state(alert_state_path, alert_state)
    if topic and alert_state["pending"]:
        if send_notifications(topic, alert_state["pending"]):
            alert_state["pending"] = []
            write_alert_state(alert_state_path, alert_state)
    elif not events:
        print("No new alert transitions")
    print(f"Wrote {README_PATH.relative_to(ROOT)} and {CSV_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
