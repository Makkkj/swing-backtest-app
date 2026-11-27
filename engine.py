"""Leak-free multi-ticker swing-trading backtest engine for HKEX and US equities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from market_rules import MarketConfig
from strategies import STRATEGIES, calc_ema


@dataclass
class BacktestConfig:
    """Risk, execution, exit, and portfolio parameters for swing backtesting."""

    initial_capital: float = 500_000.0
    risk_per_trade_pct: float = 0.01          # 1.0% equity risked per trade
    max_position_pct: float = 0.25            # Max 25% of equity per single position
    max_open_positions: int = 5
    max_gap_up_pct: float = 0.035             # Skip entry if t+1 open gaps > 3.5% above signal close

    # Scaled exits & stop management
    t1_r_multiple: float = 1.5                # Partial take-profit at 1.5R (0 to disable)
    t1_exit_fraction: float = 0.50            # Sell 50% at T1
    move_stop_to_be_at_t1: bool = True        # Move stop to breakeven after T1 fills
    t2_r_multiple: float = 3.0                # Final target at 3.0R (0 to disable)

    # Trailing stop & time stop
    trailing_mode: str = "ema10"              # "none", "ema10", "ema20", "atr"
    trailing_atr_mult: float = 2.0
    trailing_after_t1_only: bool = True       # Activate trailing stop only after T1 is hit
    time_stop_days: int = 7                   # Exit if < time_stop_min_r after N trading days (0 disables)
    time_stop_min_r: float = 0.5
    max_hold_days: int = 30                   # Hard max holding days (0 disables)
    use_strategy_exit_signal: bool = True

    # Regime filter & drawdown circuit breaker
    use_regime_filter: bool = False           # Require benchmark close > benchmark 50 EMA
    bearish_risk_scale: float = 0.0           # 0.0 = skip entries in bear regime; 0.5 = half risk
    max_drawdown_halt_pct: float = 0.0        # Pause new entries if portfolio DD > threshold (0 disables)


@dataclass
class Position:
    ticker: str
    setup_tag: str
    entry_date: pd.Timestamp
    entry_price: float
    initial_shares: int
    remaining_shares: int
    initial_stop: float
    current_stop: float
    risk_per_share: float
    t1_price: Optional[float]
    t2_price: Optional[float]
    t1_hit: bool = False
    entry_cost_total: float = 0.0
    entry_stamp: float = 0.0
    entry_levies: float = 0.0
    entry_settlement: float = 0.0
    entry_commission: float = 0.0
    entry_platform: float = 0.0
    entry_slippage_cost: float = 0.0
    bars_held: int = 0
    highest_close: float = 0.0
    highest_high: float = 0.0


@dataclass
class TradeRecord:
    ticker: str
    setup_tag: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    holding_days: int
    shares: int
    entry_price: float
    exit_price: float
    initial_stop: float
    risk_per_share: float
    gross_pnl: float
    total_fees: float
    stamp_duty: float
    exchange_levies: float
    settlement_fee: float
    commission: float
    platform_fee: float
    slippage_cost: float
    net_pnl: float
    r_multiple_gross: float
    r_multiple_net: float
    return_pct: float
    exit_reason: str


@dataclass
class BacktestResult:
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    skipped_counts: Dict[str, int]
    market_config: MarketConfig
    backtest_config: BacktestConfig
    strategy_key: str
    strategy_params: Dict[str, Any]
    enriched_data: Dict[str, pd.DataFrame] = field(default_factory=dict)


class SwingBacktestEngine:
    """Portfolio-level daily swing backtester enforcing zero look-ahead and HKEX/US realism."""

    def __init__(self, market_config: MarketConfig, bt_config: BacktestConfig):
        self.mkt = market_config
        self.cfg = bt_config

    def run(
        self,
        data_dict: Dict[str, pd.DataFrame],
        strategy_key: str,
        strategy_params: Optional[Dict[str, Any]] = None,
        benchmark_df: Optional[pd.DataFrame] = None,
    ) -> BacktestResult:
        if strategy_key not in STRATEGIES:
            raise ValueError(f"Unknown strategy: {strategy_key}")
        if not data_dict:
            raise ValueError("No ticker data provided.")

        spec = STRATEGIES[strategy_key]
        params = dict(spec.default_params)
        if strategy_params:
            params.update(strategy_params)

        # 1. Pre-compute signals independently per ticker (strictly causal)
        enriched: Dict[str, pd.DataFrame] = {}
        all_dates_set = set()
        for ticker, raw_df in data_dict.items():
            sig_df = spec.fn(raw_df, params)
            enriched[ticker] = sig_df
            all_dates_set.update(sig_df.index.tolist())

        all_dates = sorted(all_dates_set)
        if len(all_dates) < 2:
            raise ValueError("Need at least 2 trading days to run a backtest.")

        # 2. Optional benchmark regime series (strictly causal: evaluated at day t-1 close for day t open)
        bench_bullish: Dict[pd.Timestamp, bool] = {}
        if benchmark_df is not None and not benchmark_df.empty:
            b = benchmark_df.copy().sort_index()
            b["ema50"] = calc_ema(b["close"], 50)
            b["is_bull"] = (b["close"] > b["ema50"]).shift(1, fill_value=True)
            bench_bullish = b["is_bull"].to_dict()

        # 3. Portfolio simulation loop
        cash = float(self.cfg.initial_capital)
        positions: Dict[str, Position] = {}
        pending_entries: Dict[str, Dict[str, Any]] = {}
        pending_exits: set[str] = set()
        trades: List[TradeRecord] = []
        skipped: Dict[str, int] = {
            "zero_lot": 0,
            "gap_up": 0,
            "gap_below_stop": 0,
            "max_positions": 0,
            "insufficient_cash": 0,
            "regime_filter": 0,
            "drawdown_halt": 0,
        }

        equity_rows: List[Dict[str, Any]] = []
        peak_equity = float(self.cfg.initial_capital)
        last_known_close: Dict[str, float] = {}

        for dt_idx, dt in enumerate(all_dates):
            # Gather today's bars
            bars_today: Dict[str, pd.Series] = {}
            for ticker, df in enriched.items():
                if dt in df.index:
                    bars_today[ticker] = df.loc[dt]

            # Step A: Execute pending strategy-signal exits at today's open
            for ticker in list(pending_exits):
                if ticker in positions and ticker in bars_today:
                    pos = positions[ticker]
                    bar = bars_today[ticker]
                    raw_open = float(bar["open"])
                    fill_px = self.mkt.apply_slippage(raw_open, "SELL")
                    cash += self._close_position_leg(
                        pos=pos,
                        shares_to_close=pos.remaining_shares,
                        exit_date=dt,
                        raw_exit_px=raw_open,
                        fill_exit_px=fill_px,
                        reason="SIGNAL_EXIT",
                        trades=trades,
                    )
                    del positions[ticker]
                    pending_exits.discard(ticker)

            # Step B: Execute pending entries from day t-1 signals at today's open
            current_equity_open = cash + sum(
                pos.remaining_shares * float(bars_today[t]["open"] if t in bars_today else last_known_close.get(t, pos.entry_price))
                for t, pos in positions.items()
            )
            current_dd = (peak_equity - current_equity_open) / peak_equity if peak_equity > 0 else 0.0

            for ticker in list(pending_entries.keys()):
                order = pending_entries.pop(ticker)
                if ticker in positions or ticker not in bars_today:
                    continue

                if len(positions) >= self.cfg.max_open_positions:
                    skipped["max_positions"] += 1
                    continue

                if self.cfg.max_drawdown_halt_pct > 0 and current_dd >= self.cfg.max_drawdown_halt_pct:
                    skipped["drawdown_halt"] += 1
                    continue

                # Regime filter check
                risk_scale = 1.0
                if self.cfg.use_regime_filter and bench_bullish:
                    is_bull = bench_bullish.get(dt, True)
                    if not is_bull:
                        if self.cfg.bearish_risk_scale <= 0:
                            skipped["regime_filter"] += 1
                            continue
                        risk_scale = self.cfg.bearish_risk_scale

                bar = bars_today[ticker]
                raw_open = float(bar["open"])
                sig_close = float(order["signal_close"])
                stop_px = float(order["stop_price"])

                # Overnight gap-up chase protection
                if self.cfg.max_gap_up_pct > 0 and sig_close > 0:
                    gap_pct = (raw_open - sig_close) / sig_close
                    if gap_pct > self.cfg.max_gap_up_pct:
                        skipped["gap_up"] += 1
                        continue

                # Gap already below stop-loss -> invalid setup
                if raw_open <= stop_px or np.isnan(stop_px):
                    skipped["gap_below_stop"] += 1
                    continue

                fill_entry = self.mkt.apply_slippage(raw_open, "BUY")
                risk_per_share = fill_entry - stop_px
                if risk_per_share <= 0:
                    skipped["gap_below_stop"] += 1
                    continue

                # Position sizing: min(risk-based, max_position_pct, available cash)
                risk_budget = current_equity_open * self.cfg.risk_per_trade_pct * risk_scale
                shares_by_risk = risk_budget / risk_per_share
                shares_by_cap = (current_equity_open * self.cfg.max_position_pct) / fill_entry
                # Leave 1% buffer for buy-side transaction costs
                shares_by_cash = (cash * 0.99) / fill_entry

                raw_shares = min(shares_by_risk, shares_by_cap, shares_by_cash)
                sized_shares = self.mkt.floor_to_lot(raw_shares, ticker)

                if sized_shares <= 0:
                    if shares_by_cash < self.mkt.get_lot_size(ticker):
                        skipped["insufficient_cash"] += 1
                    else:
                        skipped["zero_lot"] += 1
                    continue

                notional = sized_shares * fill_entry
                cost_bd = self.mkt.calc_side_cost(notional, sized_shares, "BUY")
                total_outlay = notional + cost_bd.total
                if total_outlay > cash:
                    # Try reducing by 1 lot
                    lot = self.mkt.get_lot_size(ticker)
                    sized_shares = max(0, sized_shares - lot)
                    if sized_shares <= 0:
                        skipped["insufficient_cash"] += 1
                        continue
                    notional = sized_shares * fill_entry
                    cost_bd = self.mkt.calc_side_cost(notional, sized_shares, "BUY")
                    total_outlay = notional + cost_bd.total
                    if total_outlay > cash:
                        skipped["insufficient_cash"] += 1
                        continue

                cash -= total_outlay
                slip_cost = (fill_entry - raw_open) * sized_shares
                t1_px = fill_entry + self.cfg.t1_r_multiple * risk_per_share if self.cfg.t1_r_multiple > 0 else None
                t2_px = fill_entry + self.cfg.t2_r_multiple * risk_per_share if self.cfg.t2_r_multiple > 0 else None

                positions[ticker] = Position(
                    ticker=ticker,
                    setup_tag=order["setup_tag"],
                    entry_date=dt,
                    entry_price=fill_entry,
                    initial_shares=sized_shares,
                    remaining_shares=sized_shares,
                    initial_stop=stop_px,
                    current_stop=stop_px,
                    risk_per_share=risk_per_share,
                    t1_price=t1_px,
                    t2_price=t2_px,
                    entry_cost_total=cost_bd.total,
                    entry_stamp=cost_bd.stamp_duty,
                    entry_levies=cost_bd.exchange_levies,
                    entry_settlement=cost_bd.settlement_fee,
                    entry_commission=cost_bd.commission,
                    entry_platform=cost_bd.platform_fee,
                    entry_slippage_cost=slip_cost,
                    bars_held=0,
                    highest_close=fill_entry,
                    highest_high=fill_entry,
                )

            # Step C: Manage open positions during today's bar (conservative: SL checked before TP)
            for ticker in list(positions.keys()):
                if ticker not in bars_today:
                    continue
                pos = positions[ticker]
                bar = bars_today[ticker]
                b_open = float(bar["open"])
                b_high = float(bar["high"])
                b_low = float(bar["low"])
                b_close = float(bar["close"])
                pos.bars_held += 1
                pos.highest_high = max(pos.highest_high, b_high)
                pos.highest_close = max(pos.highest_close, b_close)

                # 1. Stop-Loss check (gap-through uses bar open)
                if b_low <= pos.current_stop:
                    raw_exit = min(b_open, pos.current_stop)
                    fill_exit = self.mkt.apply_slippage(raw_exit, "SELL")
                    reason = "BREAKEVEN_SL" if (pos.t1_hit and abs(pos.current_stop - pos.entry_price) < 1e-6) else (
                        "TRAILING_STOP" if pos.current_stop > pos.initial_stop else "STOP_LOSS"
                    )
                    cash += self._close_position_leg(
                        pos=pos,
                        shares_to_close=pos.remaining_shares,
                        exit_date=dt,
                        raw_exit_px=raw_exit,
                        fill_exit_px=fill_exit,
                        reason=reason,
                        trades=trades,
                    )
                    del positions[ticker]
                    pending_exits.discard(ticker)
                    continue

                # 2. Target 1 partial exit check
                if not pos.t1_hit and pos.t1_price is not None and b_high >= pos.t1_price:
                    raw_t1_shares = pos.remaining_shares * self.cfg.t1_exit_fraction
                    t1_shares = self.mkt.floor_to_lot(raw_t1_shares, ticker)
                    # Only take partial if at least 1 lot can be sold AND at least 1 lot remains (or full exit if t2 disabled)
                    if t1_shares > 0 and (t1_shares < pos.remaining_shares or pos.t2_price is None):
                        raw_exit = max(b_open, pos.t1_price) if b_open > pos.t1_price else pos.t1_price
                        fill_exit = self.mkt.apply_slippage(raw_exit, "SELL")
                        cash += self._close_position_leg(
                            pos=pos,
                            shares_to_close=t1_shares,
                            exit_date=dt,
                            raw_exit_px=raw_exit,
                            fill_exit_px=fill_exit,
                            reason="T1_PARTIAL",
                            trades=trades,
                        )
                        pos.remaining_shares -= t1_shares
                        pos.t1_hit = True
                        if self.cfg.move_stop_to_be_at_t1:
                            pos.current_stop = max(pos.current_stop, pos.entry_price)
                        if pos.remaining_shares <= 0:
                            del positions[ticker]
                            pending_exits.discard(ticker)
                            continue
                    else:
                        # Single-lot position: mark T1 reached and move stop to BE
                        pos.t1_hit = True
                        if self.cfg.move_stop_to_be_at_t1:
                            pos.current_stop = max(pos.current_stop, pos.entry_price)

                # 3. Target 2 full exit check
                if pos.t2_price is not None and b_high >= pos.t2_price:
                    raw_exit = max(b_open, pos.t2_price) if b_open > pos.t2_price else pos.t2_price
                    fill_exit = self.mkt.apply_slippage(raw_exit, "SELL")
                    cash += self._close_position_leg(
                        pos=pos,
                        shares_to_close=pos.remaining_shares,
                        exit_date=dt,
                        raw_exit_px=raw_exit,
                        fill_exit_px=fill_exit,
                        reason="T2_TARGET",
                        trades=trades,
                    )
                    del positions[ticker]
                    pending_exits.discard(ticker)
                    continue

                # 4. Time stop & max holding days (evaluated at close)
                current_r = (b_close - pos.entry_price) / pos.risk_per_share
                if self.cfg.time_stop_days > 0 and pos.bars_held >= self.cfg.time_stop_days and not pos.t1_hit and current_r < self.cfg.time_stop_min_r:
                    fill_exit = self.mkt.apply_slippage(b_close, "SELL")
                    cash += self._close_position_leg(
                        pos=pos,
                        shares_to_close=pos.remaining_shares,
                        exit_date=dt,
                        raw_exit_px=b_close,
                        fill_exit_px=fill_exit,
                        reason="TIME_STOP",
                        trades=trades,
                    )
                    del positions[ticker]
                    pending_exits.discard(ticker)
                    continue

                if self.cfg.max_hold_days > 0 and pos.bars_held >= self.cfg.max_hold_days:
                    fill_exit = self.mkt.apply_slippage(b_close, "SELL")
                    cash += self._close_position_leg(
                        pos=pos,
                        shares_to_close=pos.remaining_shares,
                        exit_date=dt,
                        raw_exit_px=b_close,
                        fill_exit_px=fill_exit,
                        reason="MAX_HOLD",
                        trades=trades,
                    )
                    del positions[ticker]
                    pending_exits.discard(ticker)
                    continue

                # 5. Update trailing stop for tomorrow's session (strictly causal)
                can_trail = (not self.cfg.trailing_after_t1_only) or pos.t1_hit
                if can_trail and self.cfg.trailing_mode != "none":
                    if self.cfg.trailing_mode == "ema10" and not np.isnan(bar.get("ema10", np.nan)):
                        pos.current_stop = max(pos.current_stop, float(bar["ema10"]))
                    elif self.cfg.trailing_mode == "ema20" and not np.isnan(bar.get("ema20", np.nan)):
                        pos.current_stop = max(pos.current_stop, float(bar["ema20"]))
                    elif self.cfg.trailing_mode == "atr" and not np.isnan(bar.get("atr14", np.nan)):
                        atr_trail = pos.highest_high - self.cfg.trailing_atr_mult * float(bar["atr14"])
                        pos.current_stop = max(pos.current_stop, atr_trail)

                # 6. Queue strategy exit signal for tomorrow's open
                if self.cfg.use_strategy_exit_signal and int(bar.get("exit_signal", 0)) == 1:
                    pending_exits.add(ticker)

            # Step D: Scan for new entry signals at today's close (to execute tomorrow open)
            if dt_idx < len(all_dates) - 1:
                for ticker, bar in bars_today.items():
                    last_known_close[ticker] = float(bar["close"])
                    if ticker in positions:
                        continue
                    if int(bar.get("entry_signal", 0)) == 1:
                        pending_entries[ticker] = {
                            "signal_close": float(bar["close"]),
                            "stop_price": float(bar["stop_price"]),
                            "setup_tag": str(bar.get("setup_tag", strategy_key)),
                        }
            else:
                for ticker, bar in bars_today.items():
                    last_known_close[ticker] = float(bar["close"])

            # Step E: Mark-to-market end-of-day equity
            pos_val = sum(
                pos.remaining_shares * last_known_close.get(t, pos.entry_price)
                for t, pos in positions.items()
            )
            total_eq = cash + pos_val
            peak_equity = max(peak_equity, total_eq)
            dd_pct = (total_eq - peak_equity) / peak_equity if peak_equity > 0 else 0.0
            equity_rows.append(
                {
                    "date": dt,
                    "equity": total_eq,
                    "cash": cash,
                    "positions_value": pos_val,
                    "open_positions": len(positions),
                    "drawdown_pct": dd_pct,
                }
            )

        # Close any open positions at final bar close for complete trade accounting
        final_dt = all_dates[-1]
        for ticker in list(positions.keys()):
            pos = positions[ticker]
            px = last_known_close.get(ticker, pos.entry_price)
            fill_exit = self.mkt.apply_slippage(px, "SELL")
            cash += self._close_position_leg(
                pos=pos,
                shares_to_close=pos.remaining_shares,
                exit_date=final_dt,
                raw_exit_px=px,
                fill_exit_px=fill_exit,
                reason="END_OF_DATA",
                trades=trades,
            )
            del positions[ticker]

        if equity_rows:
            equity_rows[-1]["equity"] = cash
            equity_rows[-1]["cash"] = cash
            equity_rows[-1]["positions_value"] = 0.0
            equity_rows[-1]["open_positions"] = 0

        eq_df = pd.DataFrame(equity_rows).set_index("date")
        trades_df = pd.DataFrame([t.__dict__ for t in trades])

        return BacktestResult(
            equity_curve=eq_df,
            trades=trades_df,
            skipped_counts=skipped,
            market_config=self.mkt,
            backtest_config=self.cfg,
            strategy_key=strategy_key,
            strategy_params=params,
            enriched_data=enriched,
        )

    def _close_position_leg(
        self,
        pos: Position,
        shares_to_close: int,
        exit_date: pd.Timestamp,
        raw_exit_px: float,
        fill_exit_px: float,
        reason: str,
        trades: List[TradeRecord],
    ) -> float:
        """Close full or partial shares, allocate entry costs pro-rata, and record trade."""
        notional_exit = shares_to_close * fill_exit_px
        exit_cost = self.mkt.calc_side_cost(notional_exit, shares_to_close, "SELL")
        exit_slip = (raw_exit_px - fill_exit_px) * shares_to_close

        frac = shares_to_close / pos.initial_shares
        alloc_entry_cost = pos.entry_cost_total * frac
        alloc_stamp = pos.entry_stamp * frac + exit_cost.stamp_duty
        alloc_levies = pos.entry_levies * frac + exit_cost.exchange_levies
        alloc_settle = pos.entry_settlement * frac + exit_cost.settlement_fee
        alloc_comm = pos.entry_commission * frac + exit_cost.commission
        alloc_plat = pos.entry_platform * frac + exit_cost.platform_fee
        alloc_slip = pos.entry_slippage_cost * frac + exit_slip

        gross_pnl = (fill_exit_px - pos.entry_price) * shares_to_close
        total_fees = alloc_entry_cost + exit_cost.total
        net_pnl = gross_pnl - total_fees

        initial_risk_dollars = pos.risk_per_share * shares_to_close
        r_gross = gross_pnl / initial_risk_dollars if initial_risk_dollars > 0 else 0.0
        r_net = net_pnl / initial_risk_dollars if initial_risk_dollars > 0 else 0.0
        ret_pct = (fill_exit_px - pos.entry_price) / pos.entry_price if pos.entry_price > 0 else 0.0

        trades.append(
            TradeRecord(
                ticker=pos.ticker,
                setup_tag=pos.setup_tag,
                entry_date=pos.entry_date,
                exit_date=exit_date,
                holding_days=pos.bars_held,
                shares=shares_to_close,
                entry_price=round(pos.entry_price, 4),
                exit_price=round(fill_exit_px, 4),
                initial_stop=round(pos.initial_stop, 4),
                risk_per_share=round(pos.risk_per_share, 4),
                gross_pnl=round(gross_pnl, 2),
                total_fees=round(total_fees, 2),
                stamp_duty=round(alloc_stamp, 2),
                exchange_levies=round(alloc_levies, 2),
                settlement_fee=round(alloc_settle, 2),
                commission=round(alloc_comm, 2),
                platform_fee=round(alloc_plat, 2),
                slippage_cost=round(alloc_slip, 2),
                net_pnl=round(net_pnl, 2),
                r_multiple_gross=round(r_gross, 3),
                r_multiple_net=round(r_net, 3),
                return_pct=round(ret_pct * 100.0, 2),
                exit_reason=reason,
            )
        )

        return notional_exit - exit_cost.total
