"""Options overlay selection, sizing, and lifecycle management (no QC dependency)."""

from AlgorithmImports import *
# Options overlay selection, sizing, and lifecycle management.

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class OptionQuote:
    symbol: Symbol
    right: str          # "put" or "call"
    strike: float
    dte: int
    bid: float
    ask: float
    delta: float | None
    iv: float | None

    @property
    def mid(self) -> float:
        if self.bid > 0 and self.ask > 0:
            return 0.5 * (self.bid + self.ask)
        return max(self.bid, self.ask, 0.0)

    @property
    def spread_pct(self) -> float:
        m = self.mid
        if m <= 0 or self.ask <= 0:
            return 1.0
        return (self.ask - self.bid) / m


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_delta(
    spot: float,
    strike: float,
    dte: int,
    rate: float,
    iv: float,
    right: str,
) -> float:
    """Black-Scholes delta fallback when chain Greeks are missing or zero."""
    t = max(dte, 1) / 365.0
    sigma = max(iv, 0.05)
    d1 = (math.log(max(spot, 1e-6) / max(strike, 1e-6)) + (rate + 0.5 * sigma * sigma) * t) / (
        sigma * math.sqrt(t)
    )
    nd1 = _norm_cdf(d1)
    return nd1 if right == "call" else nd1 - 1.0


def effective_delta(q: OptionQuote, spot: float, rate: float = 0.03) -> float:
    if q.delta is not None and abs(q.delta) > 1e-4:
        return float(q.delta)
    iv = q.iv if (q.iv is not None and q.iv > 0.02) else 0.20
    return bs_delta(spot, q.strike, q.dte, rate, iv, q.right)


def pick_contract_by_delta(
    quotes: list[OptionQuote],
    right: str,
    target_delta: float,
    min_dte: int,
    max_dte: int,
    spot: float,
    rate: float = 0.03,
    max_spread_pct: float = 0.25,
    exact_dte: int | None = None,
) -> OptionQuote | None:
    """Pick the most liquid contract in the DTE window closest to target_delta."""
    candidates = [
        q for q in quotes
        if q.right == right
        and q.mid > 0.05
        and q.spread_pct <= max_spread_pct
        and (q.dte == exact_dte if exact_dte is not None else min_dte <= q.dte <= max_dte)
    ]
    if not candidates:
        return None

    target_dte = 0.5 * (min_dte + max_dte) if exact_dte is None else exact_dte
    return min(
        candidates,
        key=lambda q: (
            abs(effective_delta(q, spot, rate) - target_delta)
            + 0.001 * abs(q.dte - target_dte)
        ),
    )


def plan_tail_hedge(
    quotes: list[OptionQuote],
    spot: float,
    equity_notional: float,
    portfolio_equity: float,
    crash_prob: float | None,
    base_rate: float | None,
    vix_z: float | None,
    rate: float = 0.03,
    annual_budget_pct: float = 0.02,
    base_coverage: float = 0.25,
    max_coverage: float = 0.80,
) -> dict | None:
    """Design a SPY put or put-spread hedge sized to equity sleeve notional and premium budget."""
    if spot <= 0 or equity_notional <= 0 or portfolio_equity <= 0:
        return None

    # Scale hedge coverage up smoothly when calibrated crash probability exceeds base rate.
    coverage = base_coverage
    if crash_prob is not None and base_rate is not None and base_rate > 0:
        ratio = max(0.0, crash_prob / base_rate - 1.0)
        coverage = min(max_coverage, base_coverage + 0.35 * ratio)

    long_put = pick_contract_by_delta(
        quotes, right="put", target_delta=-0.25, min_dte=45, max_dte=75, spot=spot, rate=rate
    )
    if long_put is None:
        return None

    # Switch to a put spread when VIX is elevated to cap skew/vega cost.
    short_put = None
    if vix_z is not None and vix_z > 0.5:
        short_put = pick_contract_by_delta(
            quotes,
            right="put",
            target_delta=-0.10,
            min_dte=45,
            max_dte=75,
            spot=spot,
            rate=rate,
            exact_dte=long_put.dte,
        )
        if short_put is not None and short_put.strike >= long_put.strike:
            short_put = None

    net_debit = long_put.mid - (short_put.mid if short_put is not None else 0.0)
    if net_debit <= 0.05:
        return None

    # Size by target equity notional coverage, capped by annualized hedge budget.
    notional_contracts = int((equity_notional * coverage) // (100.0 * spot))
    period_budget = portfolio_equity * annual_budget_pct * (long_put.dte / 365.0)
    budget_contracts = int(period_budget // (100.0 * net_debit))
    qty = min(notional_contracts, budget_contracts)

    if qty <= 0:
        return None

    return {
        "long_put": long_put,
        "short_put": short_put,
        "qty": qty,
        "coverage": coverage,
        "net_debit": net_debit,
    }


def should_close_tail_hedge(
    dte: int,
    long_delta: float,
    unrealized_pnl_pct: float,
) -> tuple[bool, str]:
    """Monetize crash gains early or roll before peak theta decay."""
    if dte <= 21:
        return True, "roll_dte"
    if abs(long_delta) >= 0.55 or unrealized_pnl_pct >= 1.00:
        return True, "monetize_gain"
    return False, ""


def plan_covered_call(
    quotes: list[OptionQuote],
    spot: float,
    shares_held: int,
    trend_score: float,
    vrp: float | None,
    crash_prob: float | None,
    base_rate: float | None,
    rate: float = 0.03,
) -> dict | None:
    """Write strictly covered OTM calls when VRP is rich and trend is not breaking out."""
    max_contracts = int(shares_held // 100)
    if max_contracts <= 0 or spot <= 0:
        return None

    # Gate 1: Only sell vol when implied vol exceeds realized vol by >= 1.5 vol points.
    if vrp is None or vrp < 0.015:
        return None

    # Gate 2: Avoid capping strong breakouts (>0.85) or writing in weak/choppy downtrends (<0.25).
    if trend_score < 0.25 or trend_score > 0.85:
        return None

    # Gate 3: Pause short calls when crash probability is elevated.
    if crash_prob is not None and base_rate is not None and crash_prob > 1.25 * base_rate:
        return None

    call = pick_contract_by_delta(
        quotes, right="call", target_delta=0.18, min_dte=25, max_dte=45, spot=spot, rate=rate
    )
    if call is None:
        return None

    # Write on 50% of shares in stronger uptrends, 100% in sideways-to-moderate trends.
    write_ratio = 0.50 if trend_score > 0.65 else 1.00
    qty = max(1, int(max_contracts * write_ratio))
    qty = min(qty, max_contracts)

    return {"short_call": call, "qty": qty}


def should_close_covered_call(
    dte: int,
    unrealized_pnl_pct: float,
    trend_score: float,
) -> tuple[bool, str]:
    """Take profits early, avoid pin/assignment risk, or lift cap on strong breakouts."""
    if dte <= 10:
        return True, "roll_dte"
    if unrealized_pnl_pct >= 0.70:
        return True, "take_profit"
    if trend_score > 0.90:
        return True, "breakout_lift"
    return False, ""