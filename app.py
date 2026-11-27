"""Streamlit Local Swing-Trade Backtester for HKEX (Default) & US Equities."""

from __future__ import annotations

import json
from datetime import date, timedelta
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from analytics import (
    compute_metrics,
    monthly_returns_table,
    run_monte_carlo,
    run_parameter_sweep,
    run_red_flag_audit,
)
from data_loader import (
    fetch_benchmark,
    fetch_yfinance_data,
    generate_demo_data,
    standardize_ohlcv,
)
from engine import BacktestConfig, SwingBacktestEngine
from market_rules import DEFAULT_HKEX_LOT_SIZES, MarketConfig, normalize_ticker
from strategies import STRATEGIES


st.set_page_config(
    page_title="HKEX & US Swing Backtest Lab",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("HKEX & US Swing-Trade Backtest Lab")
st.caption(
    "Leak-free multi-ticker swing backtester with HKEX board lots, stamp duty & statutory levies, "
    "scaled T1/T2 + trailing exits, IS/OOS parameter sweeps, and Monte Carlo stress testing."
)

# ---------------------------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("1. Market & Data Source")
    market = st.selectbox("Market Rules", ["HKEX", "US"], index=0)
    data_source = st.radio(
        "Data Source",
        ["Yahoo Finance (Live)", "Offline Demo Data", "Upload CSV(s)"],
        index=0,
    )

    default_tickers = "0700.HK, 1810.HK, 0669.HK, 9988.HK" if market == "HKEX" else "NVDA, AAPL, MSFT, META"
    uploaded_files = None
    if data_source == "Yahoo Finance (Live)":
        tickers_input = st.text_input("Tickers (comma-separated)", value=default_tickers)
        col_d1, col_d2 = st.columns(2)
        start_date = col_d1.date_input("Start Date", value=date.today() - timedelta(days=365 * 3))
        end_date = col_d2.date_input("End Date", value=date.today())
        load_bench = st.checkbox(
            f"Load Benchmark ({'^HSI' if market == 'HKEX' else 'SPY'})", value=True
        )
    elif data_source == "Upload CSV(s)":
        uploaded_files = st.file_uploader(
            "Upload daily OHLCV CSV file(s)",
            type=["csv"],
            accept_multiple_files=True,
        )
        load_bench = False
    else:
        demo_days = st.slider("Demo Trading Days", 250, 1000, 520, step=50)
        demo_seed = st.number_input("Demo Random Seed", min_value=1, max_value=9999, value=42)
        load_bench = True

    st.divider()
    st.header("2. Strategy Setup")
    strat_keys = list(STRATEGIES.keys())
    strat_key = st.selectbox(
        "Strategy",
        strat_keys,
        format_func=lambda k: STRATEGIES[k].name,
    )
    strat_spec = STRATEGIES[strat_key]
    st.caption(strat_spec.description)

    strat_params: Dict[str, Any] = {}
    with st.expander("Strategy Parameters", expanded=True):
        for p_name, p_default in strat_spec.default_params.items():
            if isinstance(p_default, int):
                strat_params[p_name] = st.number_input(
                    p_name, value=p_default, step=1, key=f"param_{strat_key}_{p_name}"
                )
            else:
                strat_params[p_name] = st.number_input(
                    p_name, value=float(p_default), step=0.05, format="%.3f", key=f"param_{strat_key}_{p_name}"
                )

    st.divider()
    st.header("3. Portfolio, Risk & Exits")
    default_cap = 500_000.0 if market == "HKEX" else 100_000.0
    initial_capital = st.number_input(
        f"Starting Capital ({'HKD' if market == 'HKEX' else 'USD'})",
        min_value=10_000.0,
        value=default_cap,
        step=10_000.0,
    )
    c1, c2 = st.columns(2)
    risk_pct = c1.number_input("Risk / Trade (%)", min_value=0.1, max_value=5.0, value=1.0, step=0.25) / 100.0
    max_pos_pct = c2.number_input("Max Pos (%)", min_value=5.0, max_value=100.0, value=25.0, step=5.0) / 100.0
    c3, c4 = st.columns(2)
    max_open_pos = c3.number_input("Max Open Pos", min_value=1, max_value=20, value=5, step=1)
    max_gap_up_pct = c4.number_input("Max Gap-Up (%)", min_value=0.0, max_value=20.0, value=3.5, step=0.5) / 100.0

    with st.expander("Scaled Targets, Trailing & Time Stops", expanded=False):
        t1_r = st.number_input("T1 Partial Target (R, 0=off)", min_value=0.0, max_value=10.0, value=1.5, step=0.25)
        t1_frac = st.slider("T1 Exit Fraction", 0.1, 1.0, 0.5, step=0.1)
        move_be = st.checkbox("Move Stop to Breakeven at T1", value=True)
        t2_r = st.number_input("T2 Final Target (R, 0=off)", min_value=0.0, max_value=20.0, value=3.0, step=0.5)
        trailing_mode = st.selectbox("Trailing Stop", ["ema10", "ema20", "atr", "none"], index=0)
        trailing_atr_mult = st.number_input("ATR Trailing Mult", min_value=0.5, max_value=5.0, value=2.0, step=0.25)
        trailing_after_t1 = st.checkbox("Trail Only After T1 Hit", value=True)
        time_stop_days = st.number_input("Time Stop (Days, 0=off)", min_value=0, max_value=60, value=7, step=1)
        time_stop_min_r = st.number_input("Time Stop Min Progress (R)", min_value=0.0, max_value=2.0, value=0.5, step=0.1)
        max_hold_days = st.number_input("Max Hold Days (0=off)", min_value=0, max_value=180, value=30, step=5)
        use_strat_exit = st.checkbox("Honor Strategy Exit Signals", value=True)

    with st.expander("Regime Filter & Drawdown Halt", expanded=False):
        use_regime = st.checkbox("Enable Benchmark > 50 EMA Filter", value=False)
        bear_scale = st.slider("Bearish Regime Risk Scale (0=Skip)", 0.0, 1.0, 0.0, step=0.25)
        dd_halt = st.number_input("Portfolio DD Halt (%, 0=off)", min_value=0.0, max_value=50.0, value=0.0, step=2.0) / 100.0

    with st.expander("Transaction Costs & Board Lots", expanded=False):
        slippage_bps = st.number_input("Slippage (bps / side)", min_value=0.0, max_value=50.0, value=5.0 if market == "HKEX" else 3.0, step=1.0)
        if market == "HKEX":
            hk_stamp = st.number_input("HK Stamp Duty (%)", min_value=0.0, max_value=0.5, value=0.10, step=0.01) / 100.0
            hk_comm = st.number_input("Broker Commission (%)", min_value=0.0, max_value=0.5, value=0.03, step=0.01) / 100.0
            hk_plat = st.number_input("Platform Fee (HK$/order)", min_value=0.0, max_value=100.0, value=15.0, step=1.0)
            default_lot = st.number_input("Fallback Board Lot", min_value=1, max_value=10000, value=100, step=50)
            lot_override_str = st.text_input("Custom Lot Overrides (e.g. 1810.HK:200, 0669.HK:500)", value="")
        else:
            us_comm = st.number_input("US Commission ($/share)", min_value=0.0, max_value=0.05, value=0.0049, step=0.001, format="%.4f")
            us_plat = st.number_input("US Platform Fee ($/share)", min_value=0.0, max_value=0.05, value=0.005, step=0.001, format="%.4f")

    run_btn = st.button("Run Backtest", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Build Config Objects
# ---------------------------------------------------------------------------
if market == "HKEX":
    lot_map = dict(DEFAULT_HKEX_LOT_SIZES)
    if lot_override_str.strip():
        for pair in lot_override_str.split(","):
            if ":" in pair:
                k, v = pair.split(":", 1)
                try:
                    lot_map[normalize_ticker(k, "HKEX")] = int(v.strip())
                except ValueError:
                    pass
    mkt_cfg = MarketConfig.hkex_default(
        slippage_bps=slippage_bps,
        hk_stamp_duty_rate=hk_stamp,
        hk_commission_rate=hk_comm,
        hk_platform_fee=hk_plat,
        default_lot_size=int(default_lot),
        lot_sizes=lot_map,
    )
else:
    mkt_cfg = MarketConfig.us_default(
        slippage_bps=slippage_bps,
        us_commission_per_share=us_comm,
        us_platform_fee_per_share=us_plat,
    )

bt_cfg = BacktestConfig(
    initial_capital=float(initial_capital),
    risk_per_trade_pct=risk_pct,
    max_position_pct=max_pos_pct,
    max_open_positions=int(max_open_pos),
    max_gap_up_pct=max_gap_up_pct,
    t1_r_multiple=float(t1_r),
    t1_exit_fraction=float(t1_frac),
    move_stop_to_be_at_t1=move_be,
    t2_r_multiple=float(t2_r),
    trailing_mode=trailing_mode,
    trailing_atr_mult=float(trailing_atr_mult),
    trailing_after_t1_only=trailing_after_t1,
    time_stop_days=int(time_stop_days),
    time_stop_min_r=float(time_stop_min_r),
    max_hold_days=int(max_hold_days),
    use_strategy_exit_signal=use_strat_exit,
    use_regime_filter=use_regime,
    bearish_risk_scale=float(bear_scale),
    max_drawdown_halt_pct=float(dd_halt),
)


# ---------------------------------------------------------------------------
# Load Data & Execute Backtest
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, ttl=900)
def cached_yf_fetch(tickers: List[str], start: str, end: str, mkt: str):
    return fetch_yfinance_data(tickers, start, end, mkt)


@st.cache_data(show_spinner=False, ttl=900)
def cached_bench_fetch(mkt: str, start: str, end: str):
    return fetch_benchmark(mkt, start, end)


if run_btn or "last_result" not in st.session_state:
    data_dict: Dict[str, pd.DataFrame] = {}
    bench_df = None
    load_errors: List[str] = []

    if data_source == "Offline Demo Data":
        data_dict, bench_df = generate_demo_data(market=market, days=int(demo_days), seed=int(demo_seed))
    elif data_source == "Upload CSV(s)":
        if uploaded_files:
            for uf in uploaded_files:
                try:
                    raw = pd.read_csv(uf)
                    t_name = normalize_ticker(uf.name.rsplit(".", 1)[0], market)
                    data_dict[t_name] = standardize_ohlcv(raw)
                except Exception as exc:
                    load_errors.append(f"{uf.name}: {exc}")
        else:
            st.info("Upload one or more daily OHLCV CSV files in the sidebar, or switch to Yahoo Finance / Offline Demo Data.")
            st.stop()
    else:
        raw_tickers = [t.strip() for t in tickers_input.split(",") if t.strip()]
        with st.spinner("Downloading daily OHLCV from Yahoo Finance..."):
            try:
                data_dict, load_errors = cached_yf_fetch(raw_tickers, str(start_date), str(end_date), market)
                if load_bench:
                    bench_df = cached_bench_fetch(market, str(start_date), str(end_date))
            except Exception as exc:
                st.error(f"Yahoo Finance download failed: {exc}. Try switching to Offline Demo Data or CSV Upload.")
                st.stop()

    if load_errors:
        st.warning("Some tickers could not be loaded: " + " | ".join(load_errors))

    if not data_dict:
        st.error("No valid OHLCV data available to backtest.")
        st.stop()

    engine = SwingBacktestEngine(mkt_cfg, bt_cfg)
    result = engine.run(data_dict, strat_key, strat_params, benchmark_df=bench_df)
    metrics = compute_metrics(result)
    flags = run_red_flag_audit(result, metrics)

    st.session_state["last_result"] = result
    st.session_state["last_metrics"] = metrics
    st.session_state["last_flags"] = flags
    st.session_state["last_data"] = data_dict
    st.session_state["last_bench"] = bench_df

result = st.session_state["last_result"]
metrics = st.session_state["last_metrics"]
flags = st.session_state["last_flags"]
data_dict = st.session_state["last_data"]
bench_df = st.session_state["last_bench"]
ccy = result.market_config.currency

# ---------------------------------------------------------------------------
# Main Dashboard Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "Overview & Equity",
        "Trade Chart Inspector",
        "Trade Log & Export",
        "Monthly & Cost Analytics",
        "Parameter Sweep (IS/OOS)",
        "Monte Carlo Stress Test",
    ]
)

# --- TAB 1: Overview & Equity ---
with tab1:
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Net Return", f"{metrics['net_return_pct']:.2f}%", f"{metrics['net_pnl']:+,.0f} {ccy}")
    k2.metric("CAGR", f"{metrics['cagr_pct']:.2f}%", f"Sharpe {metrics['sharpe']:.2f}")
    k3.metric("Max Drawdown", f"{metrics['max_dd_pct']:.2f}%", f"{metrics['max_dd_days']} trading days")
    be_wr = metrics.get("breakeven_win_rate_pct", 0.0)
    wr_edge = metrics.get("win_rate_edge_pct", 0.0)
    k4.metric("Win Rate", f"{metrics['win_rate_pct']:.1f}%", f"BE {be_wr:.1f}% ({wr_edge:+.1f}%)" if be_wr > 0 else f"{metrics['trade_count']} legs")
    k5.metric("Profit Factor", f"{metrics['profit_factor']:.2f}", f"Exp {metrics['expectancy_r']:+.2f}R")
    k6.metric("Total Fees", f"{metrics['total_fees']:,.0f} {ccy}", f"Stamp {metrics['total_stamp_duty']:,.0f}")

    # Equity + Benchmark + Drawdown chart
    eq = result.equity_curve
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.72, 0.28],
        subplot_titles=("Portfolio Equity Curve vs. Benchmark", "Drawdown (%)"),
    )
    fig.add_trace(
        go.Scatter(x=eq.index, y=eq["equity"], name="Strategy Net Equity", line=dict(color="#1f77b4", width=2.2)),
        row=1,
        col=1,
    )
    if bench_df is not None and not bench_df.empty:
        aligned_b = bench_df["close"].reindex(eq.index).ffill().bfill()
        if not aligned_b.isna().all() and aligned_b.iloc[0] > 0:
            bench_eq = (aligned_b / aligned_b.iloc[0]) * result.backtest_config.initial_capital
            fig.add_trace(
                go.Scatter(
                    x=eq.index,
                    y=bench_eq,
                    name=f"Benchmark Buy & Hold ({'^HSI' if result.market_config.market == 'HKEX' else 'SPY'})",
                    line=dict(color="#888888", width=1.6, dash="dash"),
                ),
                row=1,
                col=1,
            )
    fig.add_trace(
        go.Scatter(
            x=eq.index,
            y=eq["drawdown_pct"] * 100.0,
            name="Drawdown %",
            fill="tozeroy",
            line=dict(color="#d62728", width=1.2),
        ),
        row=2,
        col=1,
    )
    fig.update_layout(height=540, margin=dict(l=20, r=20, t=40, b=20), hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    # Gross vs Net + Red-Flag Audit
    col_g, col_f = st.columns([1, 1.4])
    with col_g:
        st.subheader("Gross vs. Net Summary")
        summary_df = pd.DataFrame(
            [
                ("Gross PnL", f"{metrics['gross_pnl']:+,.2f} {ccy}"),
                ("Total Fees & Levies", f"-{metrics['total_fees']:,.2f} {ccy}"),
                ("Stamp Duty Paid", f"{metrics['total_stamp_duty']:,.2f} {ccy}"),
                ("Estimated Slippage", f"{metrics['total_slippage']:,.2f} {ccy}"),
                ("Net PnL", f"{metrics['net_pnl']:+,.2f} {ccy}"),
                ("Cost Drag (% of Gross)", f"{metrics['cost_drag_pct']:.1f}%"),
                ("Payoff Ratio (Avg Win / Loss)", f"{metrics.get('payoff_ratio', 0.0):.2f}x"),
                ("Net Breakeven Win Rate", f"{be_wr:.1f}% (Edge {wr_edge:+.1f}%)"),
                ("Sortino / Calmar", f"{metrics['sortino']:.2f} / {metrics['calmar']:.2f}"),
                ("Avg Hold / Max Consec Losses", f"{metrics['avg_hold_days']:.1f}d / {metrics['max_consec_losses']}"),
            ],
            columns=["Metric", "Value"],
        )
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    with col_f:
        st.subheader("Red-Flag Audit")
        for fl in flags:
            sev = fl["severity"]
            if sev == "HIGH":
                st.error(f"**{fl['title']}**: {fl['detail']}")
            elif sev == "MEDIUM":
                st.warning(f"**{fl['title']}**: {fl['detail']}")
            else:
                st.success(f"**{fl['title']}**: {fl['detail']}")

        st.caption("Skipped Signals Breakdown: " + ", ".join(f"{k}={v}" for k, v in result.skipped_counts.items()))

# --- TAB 2: Trade Chart Inspector ---
with tab2:
    selected_ticker = st.selectbox("Select Ticker to Inspect", sorted(result.enriched_data.keys()))
    t_df = result.enriched_data[selected_ticker]
    t_trades = result.trades[result.trades["ticker"] == selected_ticker] if not result.trades.empty else pd.DataFrame()

    cfig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.78, 0.22]
    )
    cfig.add_trace(
        go.Candlestick(
            x=t_df.index,
            open=t_df["open"],
            high=t_df["high"],
            low=t_df["low"],
            close=t_df["close"],
            name=selected_ticker,
        ),
        row=1,
        col=1,
    )
    cfig.add_trace(go.Scatter(x=t_df.index, y=t_df["ema20"], name="EMA 20", line=dict(color="#ff7f0e", width=1.4)), row=1, col=1)
    cfig.add_trace(go.Scatter(x=t_df.index, y=t_df["sma50"], name="SMA 50", line=dict(color="#2ca02c", width=1.4)), row=1, col=1)

    if not t_trades.empty:
        cfig.add_trace(
            go.Scatter(
                x=t_trades["entry_date"],
                y=t_trades["entry_price"],
                mode="markers",
                name="Entry",
                marker=dict(symbol="triangle-up", size=12, color="#00cc96"),
                text=t_trades["setup_tag"],
            ),
            row=1,
            col=1,
        )
        cfig.add_trace(
            go.Scatter(
                x=t_trades["exit_date"],
                y=t_trades["exit_price"],
                mode="markers",
                name="Exit",
                marker=dict(symbol="triangle-down", size=12, color="#ef553b"),
                text=t_trades["exit_reason"] + " (" + t_trades["r_multiple_net"].astype(str) + "R)",
            ),
            row=1,
            col=1,
        )

    cfig.add_trace(go.Bar(x=t_df.index, y=t_df["volume"], name="Volume", marker_color="#636efa", opacity=0.5), row=2, col=1)
    cfig.update_layout(height=600, xaxis_rangeslider_visible=False, margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(cfig, use_container_width=True)

    if not t_trades.empty:
        st.dataframe(t_trades, use_container_width=True, hide_index=True)
    else:
        st.info(f"No executed trades for {selected_ticker} under current parameters.")

# --- TAB 3: Trade Log & Export ---
with tab3:
    trades_df = result.trades
    if trades_df.empty:
        st.info("No trades were executed in this backtest.")
    else:
        col_ex1, col_ex2, col_ex3 = st.columns(3)
        col_ex1.download_button(
            "Download Trade Log (CSV)",
            data=trades_df.to_csv(index=False).encode("utf-8"),
            file_name=f"swing_trades_{market}_{strat_key}.csv",
            mime="text/csv",
            use_container_width=True,
        )
        col_ex2.download_button(
            "Download Equity Curve (CSV)",
            data=result.equity_curve.to_csv().encode("utf-8"),
            file_name=f"swing_equity_{market}_{strat_key}.csv",
            mime="text/csv",
            use_container_width=True,
        )
        col_ex3.download_button(
            "Download Metrics Summary (JSON)",
            data=json.dumps(metrics, indent=2).encode("utf-8"),
            file_name=f"swing_summary_{market}_{strat_key}.json",
            mime="application/json",
            use_container_width=True,
        )

        # Exit reason breakdown
        reason_counts = trades_df.groupby("exit_reason").agg(
            legs=("net_pnl", "count"),
            net_pnl=("net_pnl", "sum"),
            avg_r=("r_multiple_net", "mean"),
        ).reset_index()
        st.subheader("Exit Reason Breakdown")
        st.dataframe(reason_counts, use_container_width=True, hide_index=True)

        st.subheader("Full Trade Log")
        st.dataframe(trades_df, use_container_width=True, hide_index=True)

# --- TAB 4: Monthly & Cost Analytics ---
with tab4:
    monthly = monthly_returns_table(result.equity_curve)
    if not monthly.empty:
        st.subheader("Monthly Returns Heatmap (%)")
        hfig = go.Figure(
            data=go.Heatmap(
                z=monthly.values,
                x=monthly.columns.tolist(),
                y=[str(y) for y in monthly.index.tolist()],
                colorscale="RdYlGn",
                zmid=0,
                text=np.where(np.isnan(monthly.values), "", np.round(monthly.values, 1).astype(str) + "%"),
                texttemplate="%{text}",
            )
        )
        hfig.update_layout(height=320, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(hfig, use_container_width=True)

    if not result.trades.empty:
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("R-Multiple Distribution (Net)")
            rfig = go.Figure(data=[go.Histogram(x=result.trades["r_multiple_net"], nbinsx=25, marker_color="#1f77b4")])
            rfig.update_layout(xaxis_title="Net R-Multiple", yaxis_title="Trade Legs", height=320)
            st.plotly_chart(rfig, use_container_width=True)
        with col_b:
            st.subheader(f"Transaction Cost Breakdown ({ccy})")
            cost_totals = {
                "Stamp Duty": float(result.trades["stamp_duty"].sum()),
                "Exchange/Reg Levies": float(result.trades["exchange_levies"].sum()),
                "CCASS Settlement": float(result.trades["settlement_fee"].sum()),
                "Commission": float(result.trades["commission"].sum()),
                "Platform Fee": float(result.trades["platform_fee"].sum()),
                "Est. Slippage": float(result.trades["slippage_cost"].sum()),
            }
            bfig = go.Figure(data=[go.Bar(x=list(cost_totals.keys()), y=list(cost_totals.values()), marker_color="#ff7f0e")])
            bfig.update_layout(yaxis_title=ccy, height=320)
            st.plotly_chart(bfig, use_container_width=True)

# --- TAB 5: Parameter Sweep (IS/OOS) ---
with tab5:
    st.subheader("In-Sample (70%) Grid Search & Out-of-Sample (30%) Validation")
    st.caption(
        "Sweeps candidate parameters chronologically on the first 70% of trading days, then tests the top-Sharpe configuration untouched on the final 30%."
    )
    is_frac = st.slider("In-Sample Split Fraction", 0.50, 0.85, 0.70, step=0.05)
    sweep_btn = st.button("Run Parameter Sweep", type="secondary")

    if sweep_btn:
        with st.spinner("Running In-Sample parameter sweep & Out-of-Sample check..."):
            sweep_df, oos_summary = run_parameter_sweep(
                data_dict=data_dict,
                market_config=mkt_cfg,
                bt_config=bt_cfg,
                strategy_key=strat_key,
                base_params=strat_params,
                param_grid=strat_spec.sweep_candidates,
                benchmark_df=bench_df,
                is_fraction=is_frac,
            )
        if sweep_df.empty:
            st.warning("Sweep produced no valid runs.")
        else:
            st.dataframe(sweep_df, use_container_width=True, hide_index=True)
            if oos_summary:
                st.subheader(f"Out-of-Sample Validation (After {oos_summary['split_date']})")
                oos_m = oos_summary["oos_metrics"]
                oc1, oc2, oc3, oc4 = st.columns(4)
                oc1.metric("OOS Net Return", f"{oos_m.get('net_return_pct', 0):.2f}%")
                oc2.metric("OOS Sharpe", f"{oos_m.get('sharpe', 0):.2f}")
                oc3.metric("OOS Max DD", f"{oos_m.get('max_dd_pct', 0):.2f}%")
                oc4.metric("OOS Trades", f"{oos_m.get('trade_count', 0)}")
                if oos_m.get("net_return_pct", 0) < 0:
                    st.warning("Out-of-Sample net return is negative — beware of parameter overfitting.")

# --- TAB 6: Monte Carlo Stress Test ---
with tab6:
    st.subheader("Bootstrap Monte Carlo Stress Test")
    if result.trades.empty:
        st.info("Run a backtest with executed trades to enable Monte Carlo resampling.")
    else:
        n_sims = st.slider("Number of Simulations", 200, 2000, 500, step=100)
        mc = run_monte_carlo(
            result.trades,
            initial_capital=result.backtest_config.initial_capital,
            risk_per_trade_pct=result.backtest_config.risk_per_trade_pct,
            n_sims=int(n_sims),
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Median Terminal Equity", f"{mc['terminal_p50']:,.0f} {ccy}")
        m2.metric("5th Pct (Worst Case)", f"{mc['terminal_p5']:,.0f} {ccy}")
        m3.metric("95th Pct Max DD", f"{mc['max_dd_p95_worst']:.1f}%")
        m4.metric("Prob. of Profit", f"{mc['prob_profit_pct']:.1f}%")

        # Fan chart of percentiles
        paths = mc["paths"]
        x_steps = list(range(paths.shape[1]))
        p5 = np.percentile(paths, 5, axis=0)
        p25 = np.percentile(paths, 25, axis=0)
        p50 = np.percentile(paths, 50, axis=0)
        p75 = np.percentile(paths, 75, axis=0)
        p95 = np.percentile(paths, 95, axis=0)

        mc_fig = go.Figure()
        mc_fig.add_trace(go.Scatter(x=x_steps, y=p95, name="95th Pct", line=dict(width=0.5, color="#2ca02c")))
        mc_fig.add_trace(go.Scatter(x=x_steps, y=p5, name="5th Pct", fill="tonexty", fillcolor="rgba(44,160,44,0.12)", line=dict(width=0.5, color="#d62728")))
        mc_fig.add_trace(go.Scatter(x=x_steps, y=p75, name="75th Pct", line=dict(width=0.5, color="#1f77b4")))
        mc_fig.add_trace(go.Scatter(x=x_steps, y=p25, name="25th Pct", fill="tonexty", fillcolor="rgba(31,119,180,0.18)", line=dict(width=0.5, color="#1f77b4")))
        mc_fig.add_trace(go.Scatter(x=x_steps, y=p50, name="Median", line=dict(width=2.5, color="#1f77b4")))
        mc_fig.update_layout(
            xaxis_title="Trade Leg Sequence",
            yaxis_title=f"Simulated Equity ({ccy})",
            height=420,
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(mc_fig, use_container_width=True)
