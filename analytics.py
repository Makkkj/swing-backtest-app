"""Performance analytics, Red-Flag audit, IS/OOS parameter sweep, and Monte Carlo stress test."""

from __future__ import annotations

import itertools
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from engine import BacktestConfig, BacktestResult, SwingBacktestEngine
from market_rules import MarketConfig


def compute_metrics(result: BacktestResult) -> Dict[str, Any]:
    """Compute portfolio and trade-level performance metrics."""
    eq = result.equity_curve
    trades = result.trades
    init_cap = float(result.backtest_config.initial_capital)

    if eq.empty:
        return {}

    final_eq = float(eq["equity"].iloc[-1])
    net_pnl = final_eq - init_cap
    net_return_pct = (net_pnl / init_cap) * 100.0 if init_cap > 0 else 0.0

    days = max(1, (eq.index[-1] - eq.index[0]).days)
    years = days / 365.25
    cagr_pct = ((final_eq / init_cap) ** (1.0 / years) - 1.0) * 100.0 if (years > 0 and final_eq > 0) else 0.0

    daily_ret = eq["equity"].pct_change().dropna()
    ann_vol_pct = float(daily_ret.std() * np.sqrt(252) * 100.0) if len(daily_ret) > 1 else 0.0
    sharpe = float((daily_ret.mean() / daily_ret.std()) * np.sqrt(252)) if (len(daily_ret) > 1 and daily_ret.std() > 0) else 0.0

    downside = daily_ret[daily_ret < 0]
    sortino = float((daily_ret.mean() / downside.std()) * np.sqrt(252)) if (len(downside) > 1 and downside.std() > 0) else 0.0

    max_dd_pct = float(eq["drawdown_pct"].min() * 100.0)
    calmar = float(cagr_pct / abs(max_dd_pct)) if max_dd_pct < 0 else 0.0

    # Max drawdown duration in trading days
    in_dd = eq["drawdown_pct"] < 0
    dd_groups = (~in_dd).cumsum()
    max_dd_days = int(in_dd.groupby(dd_groups).sum().max()) if in_dd.any() else 0

    n_trades = len(trades)
    if n_trades == 0:
        return {
            "initial_capital": init_cap,
            "final_equity": final_eq,
            "gross_pnl": 0.0,
            "net_pnl": net_pnl,
            "net_return_pct": net_return_pct,
            "cagr_pct": cagr_pct,
            "ann_vol_pct": ann_vol_pct,
            "sharpe": sharpe,
            "sortino": sortino,
            "calmar": calmar,
            "max_dd_pct": max_dd_pct,
            "max_dd_days": max_dd_days,
            "trade_count": 0,
            "win_rate_pct": 0.0,
            "payoff_ratio": 0.0,
            "breakeven_win_rate_pct": 0.0,
            "win_rate_edge_pct": 0.0,
            "profit_factor": 0.0,
            "expectancy_r": 0.0,
            "avg_r_net": 0.0,
            "avg_hold_days": 0.0,
            "total_fees": 0.0,
            "total_stamp_duty": 0.0,
            "total_slippage": 0.0,
            "cost_drag_pct": 0.0,
            "max_consec_losses": 0,
        }

    gross_pnl = float(trades["gross_pnl"].sum())
    total_fees = float(trades["total_fees"].sum())
    total_stamp = float(trades["stamp_duty"].sum())
    total_slip = float(trades["slippage_cost"].sum())

    wins = trades[trades["net_pnl"] > 0]
    losses = trades[trades["net_pnl"] <= 0]
    win_rate_pct = (len(wins) / n_trades) * 100.0
    gross_wins = float(wins["net_pnl"].sum()) if not wins.empty else 0.0
    gross_losses = abs(float(losses["net_pnl"].sum())) if not losses.empty else 0.0
    profit_factor = (gross_wins / gross_losses) if gross_losses > 0 else (float("inf") if gross_wins > 0 else 0.0)
    avg_win_net = (gross_wins / len(wins)) if len(wins) > 0 else 0.0
    avg_loss_net = (gross_losses / len(losses)) if len(losses) > 0 else 0.0
    payoff_ratio = (avg_win_net / avg_loss_net) if avg_loss_net > 0 else 0.0
    breakeven_win_rate_pct = (avg_loss_net / (avg_win_net + avg_loss_net)) * 100.0 if (avg_win_net + avg_loss_net) > 0 else 0.0
    win_rate_edge_pct = (win_rate_pct - breakeven_win_rate_pct) if breakeven_win_rate_pct > 0 else 0.0

    avg_r_net = float(trades["r_multiple_net"].mean())
    avg_hold_days = float(trades["holding_days"].mean())
    cost_drag_pct = (total_fees / gross_pnl) * 100.0 if gross_pnl > 0 else 0.0

    # Max consecutive losses
    is_loss = (trades["net_pnl"] <= 0).astype(int)
    loss_streaks = is_loss.groupby((is_loss != is_loss.shift()).cumsum()).sum()
    max_consec_losses = int(loss_streaks[is_loss.groupby((is_loss != is_loss.shift()).cumsum()).first() == 1].max()) if (is_loss == 1).any() else 0

    return {
        "initial_capital": round(init_cap, 2),
        "final_equity": round(final_eq, 2),
        "gross_pnl": round(gross_pnl, 2),
        "net_pnl": round(net_pnl, 2),
        "net_return_pct": round(net_return_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "ann_vol_pct": round(ann_vol_pct, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "calmar": round(calmar, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "max_dd_days": max_dd_days,
        "trade_count": n_trades,
        "win_rate_pct": round(win_rate_pct, 2),
        "payoff_ratio": round(payoff_ratio, 2),
        "breakeven_win_rate_pct": round(breakeven_win_rate_pct, 2),
        "win_rate_edge_pct": round(win_rate_edge_pct, 2),
        "profit_factor": round(profit_factor, 2) if np.isfinite(profit_factor) else 999.0,
        "expectancy_r": round(avg_r_net, 3),
        "avg_r_net": round(avg_r_net, 3),
        "avg_hold_days": round(avg_hold_days, 1),
        "total_fees": round(total_fees, 2),
        "total_stamp_duty": round(total_stamp, 2),
        "total_slippage": round(total_slip, 2),
        "cost_drag_pct": round(cost_drag_pct, 2),
        "max_consec_losses": max_consec_losses,
    }


def run_red_flag_audit(result: BacktestResult, metrics: Dict[str, Any]) -> List[Dict[str, str]]:
    """Audit backtest realism and statistical fragility."""
    flags: List[Dict[str, str]] = []
    n = metrics.get("trade_count", 0)
    trades = result.trades

    if n < 30:
        flags.append(
            {
                "severity": "HIGH",
                "title": "Small Sample Size",
                "detail": f"Only {n} trade legs executed (< 30). Results are statistically noisy; widen date range or ticker universe.",
            }
        )

    gross_pnl = metrics.get("gross_pnl", 0.0)
    total_fees = metrics.get("total_fees", 0.0)
    if gross_pnl > 0 and (total_fees / gross_pnl) > 0.35:
        flags.append(
            {
                "severity": "HIGH",
                "title": "High Transaction Cost Drag",
                "detail": f"Fees ({total_fees:,.0f}) consume {(total_fees / gross_pnl) * 100:.1f}% of gross profits (> 35%). Check HK stamp duty or trade frequency.",
            }
        )

    if n > 0:
        avg_friction_r = float((trades["r_multiple_gross"] - trades["r_multiple_net"]).mean())
        if avg_friction_r > 0.25:
            flags.append(
                {
                    "severity": "MEDIUM",
                    "title": "Stop Size Too Tight vs. Friction",
                    "detail": f"Average round-trip fees consume {avg_friction_r:.2f}R per trade (> 0.25R). Widen ATR stop or avoid low-priced/high-friction setups.",
                }
            )

        net_pnl = float(trades["net_pnl"].sum())
        if net_pnl > 0 and n >= 5:
            top3 = float(trades["net_pnl"].nlargest(3).sum())
            if top3 / net_pnl > 0.65:
                flags.append(
                    {
                        "severity": "MEDIUM",
                        "title": "Outlier Concentration",
                        "detail": f"Top 3 trades account for {(top3 / net_pnl) * 100:.1f}% of total net profit (> 65%).",
                    }
                )

    zero_lot = result.skipped_counts.get("zero_lot", 0)
    total_signals = n + sum(result.skipped_counts.values())
    if total_signals > 0 and (zero_lot / total_signals) > 0.20:
        flags.append(
            {
                "severity": "MEDIUM",
                "title": "Board-Lot Capital Constraint",
                "detail": f"{zero_lot} signals ({(zero_lot / total_signals) * 100:.1f}%) were skipped because 1 board lot exceeded risk/position limits.",
            }
        )

    if not flags:
        flags.append(
            {
                "severity": "PASS",
                "title": "No Major Structural Red Flags",
                "detail": "Sample size, transaction cost drag, friction-to-R ratio, and lot sizing look healthy.",
            }
        )
    return flags


def monthly_returns_table(equity_curve: pd.DataFrame) -> pd.DataFrame:
    """Return Year x Month percentage return matrix."""
    if equity_curve.empty:
        return pd.DataFrame()
    monthly_eq = equity_curve["equity"].resample("ME").last()
    monthly_ret = monthly_eq.pct_change().dropna() * 100.0
    if monthly_ret.empty:
        return pd.DataFrame()
    df = monthly_ret.to_frame("ret")
    df["Year"] = df.index.year
    df["Month"] = df.index.month
    piv = df.pivot(index="Year", columns="Month", values="ret")
    month_names = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
                   7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}
    piv = piv.rename(columns=month_names)
    return piv.round(2)


def split_is_oos(
    data_dict: Dict[str, pd.DataFrame],
    is_fraction: float = 0.70,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], pd.Timestamp]:
    """Chronologically split multi-ticker dictionary into In-Sample and Out-of-Sample slices."""
    all_dates = sorted({d for df in data_dict.values() for d in df.index})
    split_idx = max(1, min(len(all_dates) - 2, int(len(all_dates) * is_fraction)))
    split_date = all_dates[split_idx]

    is_data = {t: df[df.index <= split_date].copy() for t, df in data_dict.items() if len(df[df.index <= split_date]) > 20}
    oos_data = {t: df[df.index > split_date].copy() for t, df in data_dict.items() if len(df[df.index > split_date]) > 10}
    return is_data, oos_data, split_date


def run_parameter_sweep(
    data_dict: Dict[str, pd.DataFrame],
    market_config: MarketConfig,
    bt_config: BacktestConfig,
    strategy_key: str,
    base_params: Dict[str, Any],
    param_grid: Dict[str, List[Any]],
    benchmark_df: Optional[pd.DataFrame] = None,
    is_fraction: float = 0.70,
) -> Tuple[pd.DataFrame, Optional[Dict[str, Any]]]:
    """Grid-search parameters on In-Sample (70%) and validate the winner on Out-of-Sample (30%)."""
    is_data, oos_data, split_date = split_is_oos(data_dict, is_fraction=is_fraction)
    keys = list(param_grid.keys())
    combos = list(itertools.product(*[param_grid[k] for k in keys]))

    engine = SwingBacktestEngine(market_config, bt_config)
    rows: List[Dict[str, Any]] = []

    for values in combos:
        params = dict(base_params)
        for k, v in zip(keys, values):
            params[k] = v
        try:
            res = engine.run(is_data, strategy_key, params, benchmark_df=benchmark_df)
            m = compute_metrics(res)
            row = {k: v for k, v in zip(keys, values)}
            row.update(
                {
                    "is_net_return_pct": m.get("net_return_pct", 0.0),
                    "is_sharpe": m.get("sharpe", 0.0),
                    "is_max_dd_pct": m.get("max_dd_pct", 0.0),
                    "is_profit_factor": m.get("profit_factor", 0.0),
                    "is_trades": m.get("trade_count", 0),
                }
            )
            rows.append(row)
        except Exception:
            continue

    sweep_df = pd.DataFrame(rows)
    if sweep_df.empty:
        return sweep_df, None

    sweep_df = sweep_df.sort_values(by=["is_sharpe", "is_net_return_pct"], ascending=False).reset_index(drop=True)
    best_row = sweep_df.iloc[0]
    best_params = dict(base_params)
    for k in keys:
        best_params[k] = best_row[k]

    oos_summary = None
    if oos_data:
        oos_res = engine.run(oos_data, strategy_key, best_params, benchmark_df=benchmark_df)
        oos_m = compute_metrics(oos_res)
        oos_summary = {
            "split_date": str(split_date.date()),
            "best_params": best_params,
            "is_metrics": best_row.to_dict(),
            "oos_metrics": oos_m,
        }

    return sweep_df, oos_summary


def run_monte_carlo(
    trades: pd.DataFrame,
    initial_capital: float,
    risk_per_trade_pct: float = 0.01,
    n_sims: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Bootstrap trade R-multiples to estimate terminal equity and drawdown distributions."""
    if trades.empty:
        return {}

    rng = np.random.default_rng(seed)
    r_vals = trades["r_multiple_net"].to_numpy(dtype=float)
    n_trades = len(r_vals)

    # Sample indices: (n_sims, n_trades)
    idx = rng.integers(0, n_trades, size=(n_sims, n_trades))
    sampled_r = r_vals[idx]
    step_mult = np.clip(1.0 + sampled_r * risk_per_trade_pct, 0.01, None)

    paths = np.empty((n_sims, n_trades + 1), dtype=float)
    paths[:, 0] = initial_capital
    paths[:, 1:] = initial_capital * np.cumprod(step_mult, axis=1)

    running_max = np.maximum.accumulate(paths, axis=1)
    dd_paths = (paths - running_max) / running_max
    max_dds = dd_paths.min(axis=1) * 100.0
    terminal = paths[:, -1]

    return {
        "paths": paths,
        "terminal_p5": float(np.percentile(terminal, 5)),
        "terminal_p50": float(np.percentile(terminal, 50)),
        "terminal_p95": float(np.percentile(terminal, 95)),
        "max_dd_p50": float(np.percentile(max_dds, 50)),
        "max_dd_p95_worst": float(np.percentile(max_dds, 5)),  # 5th percentile is deeper negative DD
        "prob_profit_pct": float((terminal > initial_capital).mean() * 100.0),
        "max_dds": max_dds,
        "terminal": terminal,
    }
