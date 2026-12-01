from AlgorithmImports import *
# Risk-defined SPY put credit spread overlay for positive-carry VRP harvesting.

from dataclasses import dataclass
import math
import numpy as np
import pandas as pd

TRADING_DAYS = 252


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
        if self.bid > 0.0 and self.ask > 0.0:
            return 0.5 * (self.bid + self.ask)
        return max(self.bid, self.ask, 0.0)

    @property
    def spread_pct(self) -> float:
        m = self.mid
        if m <= 0.0 or self.ask <= 0.0:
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
    t = max(dte, 1) / 365.0
    sigma = max(iv, 0.05)
    d1 = (
        math.log(max(spot, 1e-6) / max(strike, 1e-6))
        + (rate + 0.5 * sigma * sigma) * t
    ) / (sigma * math.sqrt(t))
    nd1 = _norm_cdf(d1)
    return nd1 if right == "call" else nd1 - 1.0


def effective_delta(q: OptionQuote, spot: float, rate: float = 0.03) -> float:
    if q.delta is not None and abs(q.delta) > 1e-4:
        return float(q.delta)
    iv = q.iv if (q.iv is not None and q.iv > 0.02) else 0.18
    return bs_delta(spot, q.strike, q.dte, rate, iv, q.right)


def pick_contract_by_delta(
    quotes: list[OptionQuote],
    right: str,
    target_delta: float,
    min_dte: int,
    max_dte: int,
    spot: float,
    rate: float = 0.03,
    max_spread_pct: float = 0.20,
    exact_dte: int | None = None,
) -> OptionQuote | None:
    """Pick the closest-delta liquid contract inside the DTE window."""
    candidates = [
        q for q in quotes
        if q.right == right
        and q.mid > 0.05
        and q.spread_pct <= max_spread_pct
        and (q.dte == exact_dte if exact_dte is not None else min_dte <= q.dte <= max_dte)
    ]
    if not candidates:
        return None

    target_dte = 0.5 * (min_dte + max_dte) if exact_dte is None else float(exact_dte)
    return min(
        candidates,
        key=lambda q: (
            abs(effective_delta(q, spot, rate) - target_delta)
            + 0.001 * abs(float(q.dte) - target_dte)
        ),
    )


def compute_vrp_regime(spx: pd.Series, vix: pd.Series) -> dict:
    """Compute trend, VRP (VIX/100 - 21d realized vol), and VIX spike guard."""
    out = {
        "above_ma100": False,
        "vrp": None,
        "vix": None,
        "vix_chg5": None,
    }
    s = spx.dropna()
    v = vix.dropna()
    if len(s) < 105 or len(v) < 10:
        return out

    last_spx = float(s.iloc[-1])
    ma100 = float(s.iloc[-100:].mean())
    r = np.log(s).diff().dropna()
    if len(r) < 21:
        return out

    vol21 = float(r.iloc[-21:].std()) * math.sqrt(TRADING_DAYS)
    vix_now = float(v.iloc[-1])
    vix_5 = float(v.iloc[-6]) if len(v) >= 6 else vix_now

    out["above_ma100"] = last_spx > ma100
    out["vrp"] = (vix_now / 100.0) - vol21
    out["vix"] = vix_now
    out["vix_chg5"] = math.log(max(vix_now, 1e-6) / max(vix_5, 1e-6))
    return out


def plan_put_credit_spread(
    quotes: list[OptionQuote],
    spot: float,
    portfolio_equity: float,
    regime: dict,
    rate: float = 0.03,
    max_loss_pct: float = 0.08,
    min_vrp: float = 0.02,
    max_vix: float = 30.0,
    max_vix_chg5: float = 0.25,
    min_credit_to_width: float = 0.12,
) -> dict | None:
    """Build a 30-45 DTE -25d/-10d SPY put credit spread when trend is up and VRP is rich."""
    if spot <= 0.0 or portfolio_equity <= 0.0 or not quotes:
        return None

    vrp = regime.get("vrp")
    vix = regime.get("vix")
    vix_chg5 = regime.get("vix_chg5")

    # Entry gates: uptrend + rich VRP + calm VIX (do not step in front of vol spikes).
    if not regime.get("above_ma100", False):
        return None
    if vrp is None or float(vrp) < min_vrp:
        return None
    if vix is None or float(vix) > max_vix:
        return None
    if vix_chg5 is None or float(vix_chg5) > max_vix_chg5:
        return None

    short_put = pick_contract_by_delta(
        quotes,
        right="put",
        target_delta=-0.25,
        min_dte=30,
        max_dte=45,
        spot=spot,
        rate=rate,
    )
    if short_put is None:
        return None

    long_put = pick_contract_by_delta(
        quotes,
        right="put",
        target_delta=-0.10,
        min_dte=30,
        max_dte=45,
        spot=spot,
        rate=rate,
        exact_dte=short_put.dte,
    )
    if long_put is None or long_put.strike >= short_put.strike:
        return None

    width = short_put.strike - long_put.strike
    net_credit = short_put.mid - long_put.mid
    if width <= 0.0 or net_credit <= 0.20:
        return None
    if (net_credit / width) < min_credit_to_width:
        return None

    max_loss_per_contract = (width - net_credit) * 100.0
    if max_loss_per_contract <= 0.0:
        return None

    qty = int((portfolio_equity * max_loss_pct) // max_loss_per_contract)
    if qty <= 0:
        return None

    return {
        "short_put": short_put,
        "long_put": long_put,
        "qty": qty,
        "net_credit": net_credit,
        "width": width,
    }


def should_close_put_credit_spread(
    dte: int,
    pnl_pct: float,
    above_ma100: bool,
) -> tuple[bool, str]:
    """Take profit at 50% credit, exit before gamma week, stop at -1.5x credit, or cut on breakdown."""
    if pnl_pct >= 0.50:
        return True, "take_profit"
    if dte <= 14:
        return True, "exit_dte"
    if pnl_pct <= -1.50:
        return True, "stop_loss"
    if (not above_ma100) and pnl_pct < 0.0:
        return True, "trend_break"
    return False, ""