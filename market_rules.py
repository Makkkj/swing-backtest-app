"""Market-specific execution rules, board-lot sizing, and transaction costs for HKEX and US equities."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict


# Common HKEX board-lot sizes (shares per lot)
DEFAULT_HKEX_LOT_SIZES: Dict[str, int] = {
    "0005.HK": 400,   # HSBC Holdings
    "0011.HK": 100,   # Hang Seng Bank
    "0175.HK": 1000,  # Geely Auto
    "0241.HK": 2000,  # Ali Health
    "0388.HK": 100,   # HKEX
    "0669.HK": 500,   # Techtronic Industries
    "0700.HK": 100,   # Tencent
    "0883.HK": 1000,  # CNOOC
    "0939.HK": 1000,  # CCB
    "0941.HK": 500,   # China Mobile
    "0981.HK": 500,   # SMIC
    "1024.HK": 100,   # Kuaishou
    "1211.HK": 500,   # BYD
    "1299.HK": 200,   # AIA
    "1398.HK": 1000,  # ICBC
    "1810.HK": 200,   # Xiaomi
    "2015.HK": 100,   # Li Auto
    "2020.HK": 200,   # ANTA Sports
    "2318.HK": 500,   # Ping An
    "2382.HK": 100,   # Sunny Optical
    "2628.HK": 1000,  # China Life
    "3690.HK": 100,   # Meituan
    "9618.HK": 50,    # JD.com
    "9868.HK": 100,   # XPeng
    "9880.HK": 50,    # UBTech Robotics
    "9888.HK": 50,    # Baidu
    "9988.HK": 100,   # Alibaba
    "9999.HK": 100,   # NetEase
}


@dataclass
class CostBreakdown:
    """Itemized one-way transaction cost components."""

    stamp_duty: float = 0.0
    exchange_levies: float = 0.0
    settlement_fee: float = 0.0
    commission: float = 0.0
    platform_fee: float = 0.0

    @property
    def total(self) -> float:
        return (
            self.stamp_duty
            + self.exchange_levies
            + self.settlement_fee
            + self.commission
            + self.platform_fee
        )


@dataclass
class MarketConfig:
    """Configuration for HKEX or US market rules and fee schedules."""

    market: str = "HKEX"  # "HKEX" or "US"
    currency: str = "HKD"
    default_lot_size: int = 100
    lot_sizes: Dict[str, int] = field(default_factory=lambda: dict(DEFAULT_HKEX_LOT_SIZES))
    slippage_bps: float = 5.0  # One-way adverse slippage in basis points
    allow_short: bool = False

    # HKEX statutory & broker defaults
    hk_stamp_duty_rate: float = 0.0010        # 0.10% rounded up to nearest HK$1
    hk_trading_fee_rate: float = 0.0000565    # 0.00565%
    hk_sfc_levy_rate: float = 0.000027        # 0.0027%
    hk_afrc_levy_rate: float = 0.0000015      # 0.00015%
    hk_ccass_rate: float = 0.00002            # 0.002% (min HK$2, max HK$100)
    hk_ccass_min: float = 2.0
    hk_ccass_max: float = 100.0
    hk_commission_rate: float = 0.0003        # 0.03%
    hk_commission_min: float = 3.0
    hk_platform_fee: float = 15.0             # Per order (e.g., Futubull HK$15)

    # US broker & regulatory defaults
    us_commission_per_share: float = 0.0049   # e.g., Futubull/IBKR tiered
    us_commission_min: float = 0.99
    us_commission_max_pct: float = 0.01       # Max 1% of notional
    us_platform_fee_per_share: float = 0.005
    us_platform_fee_min: float = 1.00
    us_sec_fee_rate: float = 0.0000278        # Sell-side only
    us_taf_per_share: float = 0.000166        # Sell-side only, max $8.30
    us_taf_max: float = 8.30

    @classmethod
    def hkex_default(cls, **overrides) -> "MarketConfig":
        cfg = cls(market="HKEX", currency="HKD", default_lot_size=100, allow_short=False)
        for k, v in overrides.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg

    @classmethod
    def us_default(cls, **overrides) -> "MarketConfig":
        cfg = cls(
            market="US",
            currency="USD",
            default_lot_size=1,
            lot_sizes={},
            slippage_bps=3.0,
            allow_short=False,
        )
        for k, v in overrides.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg

    def get_lot_size(self, ticker: str) -> int:
        if self.market.upper() == "US":
            return 1
        norm = normalize_ticker(ticker, "HKEX")
        return int(self.lot_sizes.get(norm, self.default_lot_size))

    def floor_to_lot(self, raw_shares: float, ticker: str) -> int:
        lot = self.get_lot_size(ticker)
        if raw_shares <= 0 or lot <= 0:
            return 0
        return int(math.floor(raw_shares / lot) * lot)

    def apply_slippage(self, price: float, side: str) -> float:
        """Apply adverse slippage. side='BUY' increases fill price; side='SELL' decreases it."""
        factor = self.slippage_bps / 10000.0
        if side.upper() == "BUY":
            return price * (1.0 + factor)
        return price * (1.0 - factor)

    def calc_side_cost(self, notional: float, shares: int, side: str) -> CostBreakdown:
        """Calculate itemized one-way transaction costs for HKEX or US."""
        if notional <= 0 or shares <= 0:
            return CostBreakdown()

        mkt = self.market.upper()
        if mkt == "HKEX":
            stamp = float(math.ceil(notional * self.hk_stamp_duty_rate)) if self.hk_stamp_duty_rate > 0 else 0.0
            levies = notional * (self.hk_trading_fee_rate + self.hk_sfc_levy_rate + self.hk_afrc_levy_rate)
            ccass = min(max(notional * self.hk_ccass_rate, self.hk_ccass_min), self.hk_ccass_max) if self.hk_ccass_rate > 0 else 0.0
            comm = max(notional * self.hk_commission_rate, self.hk_commission_min) if self.hk_commission_rate > 0 else 0.0
            plat = self.hk_platform_fee
            return CostBreakdown(
                stamp_duty=stamp,
                exchange_levies=levies,
                settlement_fee=ccass,
                commission=comm,
                platform_fee=plat,
            )

        # US market rules
        raw_comm = shares * self.us_commission_per_share
        comm = min(max(raw_comm, self.us_commission_min), notional * self.us_commission_max_pct) if self.us_commission_per_share > 0 else 0.0
        raw_plat = shares * self.us_platform_fee_per_share
        plat = min(max(raw_plat, self.us_platform_fee_min), notional * self.us_commission_max_pct) if self.us_platform_fee_per_share > 0 else 0.0

        levies = 0.0
        if side.upper() == "SELL":
            sec_fee = notional * self.us_sec_fee_rate
            taf_fee = min(shares * self.us_taf_per_share, self.us_taf_max)
            levies = sec_fee + taf_fee

        return CostBreakdown(
            stamp_duty=0.0,
            exchange_levies=levies,
            settlement_fee=0.0,
            commission=comm,
            platform_fee=plat,
        )


def normalize_ticker(ticker: str, market: str = "HKEX") -> str:
    """Normalize ticker string (e.g., '700' -> '0700.HK' for HKEX, 'aapl' -> 'AAPL' for US)."""
    t = ticker.strip().upper()
    if market.upper() == "HKEX":
        if t.endswith(".HK"):
            code = t[:-3]
            if code.isdigit():
                return f"{int(code):04d}.HK"
            return t
        if t.isdigit():
            return f"{int(t):04d}.HK"
        return t
    return t


def hkex_tick_size(price: float) -> float:
    """Return official HKEX minimum price spread (tick size) for equities."""
    if price < 0.25:
        return 0.001
    if price < 0.50:
        return 0.005
    if price < 10.0:
        return 0.01
    if price < 20.0:
        return 0.02
    if price < 100.0:
        return 0.05
    if price < 200.0:
        return 0.10
    if price < 500.0:
        return 0.20
    if price < 1000.0:
        return 0.50
    if price < 2000.0:
        return 1.00
    if price < 5000.0:
        return 2.00
    return 5.00
