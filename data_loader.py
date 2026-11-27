"""Data loading utilities: Yahoo Finance, CSV uploads, and offline synthetic sample data."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from market_rules import normalize_ticker


REQUIRED_COLS = ["open", "high", "low", "close", "volume"]


def standardize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names, parse DatetimeIndex, sort chronologically, and drop bad rows."""
    if df is None or df.empty:
        raise ValueError("Input DataFrame is empty.")

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [str(c[0]).strip().lower() for c in out.columns]
    else:
        out.columns = [str(c).strip().lower() for c in out.columns]

    # Map common aliases
    col_map = {}
    for col in out.columns:
        if col in ("date", "datetime", "timestamp", "time"):
            col_map[col] = "date"
        elif col in ("adj close", "adj_close"):
            continue
        elif col in ("vol", "volume"):
            col_map[col] = "volume"
    out = out.rename(columns=col_map)

    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"], errors="coerce")
        out = out.dropna(subset=["date"]).set_index("date")
    else:
        out.index = pd.to_datetime(out.index, errors="coerce")
        out = out[~out.index.isna()]

    # Strip timezone for clean daily alignment
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_localize(None)
    out.index = out.index.normalize()
    out.index.name = "date"

    missing = [c for c in REQUIRED_COLS if c not in out.columns]
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {missing}")

    out = out[REQUIRED_COLS].apply(pd.to_numeric, errors="coerce")
    out = out.dropna(subset=["open", "high", "low", "close"])
    out["volume"] = out["volume"].fillna(0.0)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out[out["close"] > 0]
    return out


def fetch_yfinance_data(
    tickers: List[str],
    start: str,
    end: str,
    market: str = "HKEX",
) -> Tuple[Dict[str, pd.DataFrame], List[str]]:
    """Fetch daily OHLCV from Yahoo Finance. Returns (data_dict, errors)."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError(
            "yfinance is not installed. Run `pip install yfinance` or use CSV / Demo mode."
        ) from exc

    data: Dict[str, pd.DataFrame] = {}
    errors: List[str] = []

    for raw_t in tickers:
        norm = normalize_ticker(raw_t, market)
        if not norm:
            continue
        try:
            df = yf.download(
                norm,
                start=start,
                end=end,
                interval="1d",
                auto_adjust=True,
                progress=False,
            )
            if df is None or df.empty:
                errors.append(f"{norm}: no data returned")
                continue
            data[norm] = standardize_ohlcv(df)
        except Exception as exc:
            errors.append(f"{norm}: {exc}")

    return data, errors


def fetch_benchmark(market: str, start: str, end: str) -> Optional[pd.DataFrame]:
    """Fetch default benchmark (^HSI for HKEX, SPY for US)."""
    sym = "^HSI" if market.upper() == "HKEX" else "SPY"
    data, _ = fetch_yfinance_data([sym], start=start, end=end, market="US")
    return data.get(sym)


def generate_demo_data(
    market: str = "HKEX",
    days: int = 520,
    seed: int = 42,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """Generate realistic multi-ticker synthetic daily OHLCV with trends, pullbacks, and gaps."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2026-11-20", periods=days)

    if market.upper() == "HKEX":
        specs = [
            ("0700.HK", 320.0, 0.00055, 0.019),
            ("1810.HK", 16.5, 0.00080, 0.025),
            ("0669.HK", 88.0, 0.00045, 0.021),
            ("9988.HK", 78.0, 0.00040, 0.023),
        ]
    else:
        specs = [
            ("NVDA", 95.0, 0.00095, 0.026),
            ("AAPL", 185.0, 0.00045, 0.015),
            ("MSFT", 390.0, 0.00050, 0.016),
            ("META", 470.0, 0.00065, 0.022),
        ]

    # Common market factor (benchmark)
    bench_ret = rng.normal(0.00035, 0.011, size=days)
    # Inject cyclical swing waves
    wave = 0.0025 * np.sin(np.linspace(0, 12 * np.pi, days))
    bench_ret = bench_ret + wave
    bench_close = 20000.0 * np.exp(np.cumsum(bench_ret)) if market.upper() == "HKEX" else 500.0 * np.exp(np.cumsum(bench_ret))
    bench_open = bench_close * np.exp(rng.normal(0.0, 0.004, size=days))
    bench_high = np.maximum(bench_open, bench_close) * (1.0 + np.abs(rng.normal(0.004, 0.003, size=days)))
    bench_low = np.minimum(bench_open, bench_close) * (1.0 - np.abs(rng.normal(0.004, 0.003, size=days)))
    bench_df = pd.DataFrame(
        {
            "open": bench_open,
            "high": bench_high,
            "low": bench_low,
            "close": bench_close,
            "volume": rng.integers(80_000_000, 180_000_000, size=days).astype(float),
        },
        index=dates,
    )
    bench_df.index.name = "date"

    data: Dict[str, pd.DataFrame] = {}
    for idx, (ticker, start_px, drift, vol) in enumerate(specs):
        stock_wave = 0.003 * np.sin(np.linspace(idx, (10 + idx) * np.pi, days))
        idio = rng.normal(drift, vol, size=days) + 0.55 * bench_ret + stock_wave
        close = start_px * np.exp(np.cumsum(idio))
        overnight_gap = rng.normal(0.0, vol * 0.35, size=days)
        open_px = np.roll(close, 1) * np.exp(overnight_gap)
        open_px[0] = start_px
        intraday_hi = np.abs(rng.normal(vol * 0.6, vol * 0.3, size=days))
        intraday_lo = np.abs(rng.normal(vol * 0.6, vol * 0.3, size=days))
        high = np.maximum(open_px, close) * (1.0 + intraday_hi)
        low = np.minimum(open_px, close) * (1.0 - intraday_lo)
        base_vol = 15_000_000 if market.upper() == "HKEX" else 25_000_000
        # Volume expands on big moves
        vol_mult = 1.0 + 18.0 * np.abs(idio)
        volume = base_vol * vol_mult * rng.uniform(0.7, 1.4, size=days)

        df = pd.DataFrame(
            {
                "open": np.round(open_px, 3),
                "high": np.round(high, 3),
                "low": np.round(low, 3),
                "close": np.round(close, 3),
                "volume": np.round(volume, 0),
            },
            index=dates,
        )
        df.index.name = "date"
        data[ticker] = df

    return data, bench_df
