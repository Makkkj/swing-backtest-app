"""Causal technical indicators and built-in swing-trading strategies (zero look-ahead)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Causal Indicator Helpers
# ---------------------------------------------------------------------------

def calc_ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def calc_sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).mean()


def calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def calc_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def add_core_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Attach standard indicator columns used by strategies and chart overlays."""
    out = df.copy()
    out["ema10"] = calc_ema(out["close"], 10)
    out["ema20"] = calc_ema(out["close"], 20)
    out["sma50"] = calc_sma(out["close"], 50)
    out["sma200"] = calc_sma(out["close"], 200)
    out["rsi14"] = calc_rsi(out["close"], 14)
    out["rsi2"] = calc_rsi(out["close"], 2)
    out["atr14"] = calc_atr(out["close"].to_frame().assign(high=out["high"], low=out["low"]), 14)
    out["vol_sma20"] = calc_sma(out["volume"], 20)
    out["vol_ratio"] = out["volume"] / out["vol_sma20"].replace(0.0, np.nan)
    return out


# ---------------------------------------------------------------------------
# Strategy Implementations (all signals computed strictly at bar t close)
# ---------------------------------------------------------------------------

def strategy_ema20_pullback(df: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
    """Setup A: 20 EMA Trend Pullback in an established uptrend."""
    out = add_core_indicators(df)
    ema_fast = int(params.get("ema_fast", 20))
    sma_trend = int(params.get("sma_trend", 50))
    rsi_min = float(params.get("rsi_min", 40.0))
    rsi_max = float(params.get("rsi_max", 56.0))
    pullback_pct = float(params.get("pullback_pct", 0.025))
    atr_stop_mult = float(params.get("atr_stop_mult", 1.5))

    ema_f = calc_ema(out["close"], ema_fast)
    sma_t = calc_sma(out["close"], sma_trend)
    out["ema_fast"] = ema_f
    out["sma_trend"] = sma_t

    uptrend = (ema_f > sma_t) & (sma_t > sma_t.shift(5)) & (out["close"] > sma_t)
    near_ema = (out["low"] <= ema_f * (1.0 + pullback_pct)) & (out["close"] >= ema_f * 0.97)
    rsi_zone = (out["rsi14"] >= rsi_min) & (out["rsi14"] <= rsi_max) & (out["rsi14"] > out["rsi14"].shift(1))
    bullish_candle = (out["close"] > out["open"]) | (out["close"] > out["high"].shift(1))

    signal = (uptrend & near_ema & rsi_zone & bullish_candle).fillna(False)
    swing_low = out["low"].rolling(5, min_periods=1).min()
    atr_stop = out["close"] - atr_stop_mult * out["atr14"]
    stop_price = np.minimum(swing_low * 0.995, atr_stop)

    out["entry_signal"] = signal.astype(int)
    out["exit_signal"] = 0
    out["stop_price"] = stop_price
    out["setup_tag"] = np.where(signal, "EMA20_PULLBACK", "")
    return out


def strategy_vcp_breakout(df: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
    """Setup B: Volatility Contraction Breakout (Momentum Continuation)."""
    out = add_core_indicators(df)
    pivot_window = int(params.get("pivot_window", 20))
    vol_mult = float(params.get("vol_mult", 1.5))
    contraction_ratio = float(params.get("contraction_ratio", 0.90))
    rsi_min = float(params.get("rsi_min", 55.0))
    rsi_max = float(params.get("rsi_max", 75.0))
    atr_stop_mult = float(params.get("atr_stop_mult", 1.5))

    prior_high = out["high"].shift(1).rolling(pivot_window, min_periods=pivot_window).max()
    short_atr = calc_atr(out, 5)
    long_atr = calc_atr(out, 20)
    contracted = (short_atr.shift(1) <= long_atr.shift(1) * contraction_ratio)

    trend_ok = (out["close"] > out["sma50"]) & (out["ema20"] > out["sma50"])
    breakout = out["close"] > prior_high
    vol_surge = out["vol_ratio"] >= vol_mult
    rsi_ok = (out["rsi14"] >= rsi_min) & (out["rsi14"] <= rsi_max)

    signal = (trend_ok & contracted & breakout & vol_surge & rsi_ok).fillna(False)
    base_low = out["low"].rolling(10, min_periods=1).min()
    atr_stop = out["close"] - atr_stop_mult * out["atr14"]
    stop_price = np.maximum(base_low * 0.995, atr_stop)

    out["entry_signal"] = signal.astype(int)
    out["exit_signal"] = 0
    out["stop_price"] = stop_price
    out["setup_tag"] = np.where(signal, "VCP_BREAKOUT", "")
    return out


def strategy_donchian_breakout(df: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
    """Classic N-day Donchian Channel Breakout with trend filter."""
    out = add_core_indicators(df)
    entry_window = int(params.get("entry_window", 20))
    exit_window = int(params.get("exit_window", 10))
    vol_mult = float(params.get("vol_mult", 1.1))
    atr_stop_mult = float(params.get("atr_stop_mult", 2.0))

    high_n = out["high"].shift(1).rolling(entry_window, min_periods=entry_window).max()
    low_exit = out["low"].shift(1).rolling(exit_window, min_periods=exit_window).min()

    signal = (
        (out["close"] > high_n)
        & (out["close"] > out["sma50"])
        & (out["vol_ratio"] >= vol_mult)
    ).fillna(False)
    exit_sig = (out["close"] < low_exit).fillna(False)

    out["entry_signal"] = signal.astype(int)
    out["exit_signal"] = exit_sig.astype(int)
    out["stop_price"] = out["close"] - atr_stop_mult * out["atr14"]
    out["setup_tag"] = np.where(signal, f"DONCHIAN_{entry_window}", "")
    return out


def strategy_rsi2_mean_reversion(df: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
    """Short-term Swing Mean Reversion: RSI(2) oversold above 200 SMA."""
    out = add_core_indicators(df)
    rsi_entry = float(params.get("rsi_entry", 12.0))
    rsi_exit = float(params.get("rsi_exit", 70.0))
    atr_stop_mult = float(params.get("atr_stop_mult", 2.0))

    sma5 = calc_sma(out["close"], 5)
    signal = ((out["close"] > out["sma200"]) & (out["rsi2"] <= rsi_entry)).fillna(False)
    exit_sig = ((out["rsi2"] >= rsi_exit) | (out["close"] > sma5)).fillna(False)

    out["entry_signal"] = signal.astype(int)
    out["exit_signal"] = exit_sig.astype(int)
    out["stop_price"] = out["close"] - atr_stop_mult * out["atr14"]
    out["setup_tag"] = np.where(signal, "RSI2_MEAN_REV", "")
    return out


def strategy_macd_ema_trend(df: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
    """MACD bullish crossover aligned with 50 EMA trend."""
    out = add_core_indicators(df)
    fast = int(params.get("macd_fast", 12))
    slow = int(params.get("macd_slow", 26))
    sig = int(params.get("macd_signal", 9))
    atr_stop_mult = float(params.get("atr_stop_mult", 1.8))

    macd = calc_ema(out["close"], fast) - calc_ema(out["close"], slow)
    macd_sig = calc_ema(macd, sig)
    cross_up = (macd > macd_sig) & (macd.shift(1) <= macd_sig.shift(1))
    cross_dn = (macd < macd_sig) & (macd.shift(1) >= macd_sig.shift(1))

    signal = (cross_up & (out["close"] > out["sma50"])).fillna(False)

    out["entry_signal"] = signal.astype(int)
    out["exit_signal"] = cross_dn.fillna(False).astype(int)
    out["stop_price"] = out["close"] - atr_stop_mult * out["atr14"]
    out["setup_tag"] = np.where(signal, "MACD_TREND", "")
    return out


@dataclass
class StrategySpec:
    key: str
    name: str
    description: str
    fn: Callable[[pd.DataFrame, Dict[str, Any]], pd.DataFrame]
    default_params: Dict[str, Any]
    sweep_candidates: Dict[str, List[Any]]


STRATEGIES: Dict[str, StrategySpec] = {
    "ema20_pullback": StrategySpec(
        key="ema20_pullback",
        name="20 EMA Trend Pullback (Setup A)",
        description="Pullback to rising 20 EMA above 50 SMA with RSI cooling and bullish reversal.",
        fn=strategy_ema20_pullback,
        default_params={
            "ema_fast": 20,
            "sma_trend": 50,
            "rsi_min": 40.0,
            "rsi_max": 56.0,
            "pullback_pct": 0.025,
            "atr_stop_mult": 1.5,
        },
        sweep_candidates={
            "ema_fast": [15, 20, 25],
            "atr_stop_mult": [1.2, 1.5, 2.0],
            "rsi_max": [52.0, 56.0, 60.0],
        },
    ),
    "vcp_breakout": StrategySpec(
        key="vcp_breakout",
        name="Volatility Contraction Breakout (Setup B)",
        description="Tight volatility contraction followed by high-volume breakout above N-day pivot.",
        fn=strategy_vcp_breakout,
        default_params={
            "pivot_window": 20,
            "vol_mult": 1.5,
            "contraction_ratio": 0.90,
            "rsi_min": 55.0,
            "rsi_max": 75.0,
            "atr_stop_mult": 1.5,
        },
        sweep_candidates={
            "pivot_window": [15, 20, 30],
            "vol_mult": [1.2, 1.5, 1.8],
            "atr_stop_mult": [1.2, 1.5, 2.0],
        },
    ),
    "donchian_breakout": StrategySpec(
        key="donchian_breakout",
        name="Donchian Channel Breakout",
        description="Trend-following breakout above N-day high with M-day channel exit.",
        fn=strategy_donchian_breakout,
        default_params={
            "entry_window": 20,
            "exit_window": 10,
            "vol_mult": 1.1,
            "atr_stop_mult": 2.0,
        },
        sweep_candidates={
            "entry_window": [15, 20, 30, 40],
            "exit_window": [7, 10, 15],
            "atr_stop_mult": [1.5, 2.0, 2.5],
        },
    ),
    "rsi2_mean_reversion": StrategySpec(
        key="rsi2_mean_reversion",
        name="RSI(2) Mean Reversion",
        description="Buy sharp short-term pullbacks (RSI2 oversold) in stocks above 200 SMA.",
        fn=strategy_rsi2_mean_reversion,
        default_params={
            "rsi_entry": 12.0,
            "rsi_exit": 70.0,
            "atr_stop_mult": 2.0,
        },
        sweep_candidates={
            "rsi_entry": [8.0, 12.0, 16.0],
            "rsi_exit": [65.0, 70.0, 80.0],
            "atr_stop_mult": [1.5, 2.0, 2.5],
        },
    ),
    "macd_ema_trend": StrategySpec(
        key="macd_ema_trend",
        name="MACD + 50 SMA Trend Swing",
        description="MACD bullish crossover filtered by price above 50-day SMA.",
        fn=strategy_macd_ema_trend,
        default_params={
            "macd_fast": 12,
            "macd_slow": 26,
            "macd_signal": 9,
            "atr_stop_mult": 1.8,
        },
        sweep_candidates={
            "macd_fast": [8, 12, 16],
            "macd_slow": [21, 26, 30],
            "atr_stop_mult": [1.5, 1.8, 2.2],
        },
    ),
}
