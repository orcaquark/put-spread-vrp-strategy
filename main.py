from AlgorithmImports import *
from datetime import date, datetime, timedelta
import numpy as np
import pandas as pd

from signals import trend_signal, log_returns
from risk import (
    ewma_cov,
    shrink_to_diag,
    class_budgets,
    erc_weights,
    compute_vol_scale,
    risk_budget_weights,
)
from options_overlay import (
    OptionQuote,
    compute_vrp_regime,
    plan_put_credit_spread,
    should_close_put_credit_spread,
)

# =================================================================================================
# Configuration — Phase 1 (Bounded ERC + Fast Daily Risk Cut) + Option A (SPY VRP Put Spreads)
# =================================================================================================

START_CASH = 10_000_000
HIST_START = datetime(2005, 1, 1)

ASSET_CLASS = {
    "SPY": "equity",
    "QQQ": "equity",
    "IWM": "equity",
    "EFA": "equity",
    "EEM": "equity",
    "VNQ": "equity",
    "TLT": "bond",
    "GLD": "commodity",
}
RISK_TICKERS = list(ASSET_CLASS.keys())
CASH_TICKER = "BIL"
OPTION_TICKER = "SPY"

CLASS_BUDGET = {"equity": 0.65, "bond": 0.20, "commodity": 0.15}

# ----- Signal ------------------------------------------------------------------------------------
TSMOM_LOOKBACKS = (21, 63, 126, 252)
MA_WINDOWS = (50, 100, 200)
W_TSMOM = 0.5
USE_TILT = True
TILT_LOOKBACK = 126
TILT_SKIP = 21

# ----- Risk (Phase 1) ----------------------------------------------------------------------------
TARGET_VOL = 0.15
MIN_REF_VOL = 0.10                      # Prevents ultra-quiet vol from over-levering equities
MAX_K = 1.75                            # Hard cap on vol multiplier k
MAX_EQUITY_GROSS = 1.05                 # Caps equity beta around ~1.0
MAX_GROSS = 1.75
MAX_ASSET = 0.60
COV_WINDOW = 252
LAMBDA_FAST = 0.90
LAMBDA_SLOW = 0.97
COV_SHRINK = 0.20
FAST_DERISK_RATIO = 0.80                # Trigger immediate intraday cut if k drops >= 20%

# ----- Option A: VRP Put Credit Spread Sleeve ----------------------------------------------------
USE_VRP_SPREADS = False                  # Toggle False vs True on 2012-2019 for clean ablation
VRP_MAX_LOSS_PCT = 0.08                 # 8% max portfolio loss at expiration if breached
VRP_MIN = 0.02                          # Require VIX/100 - 21d realized vol >= 2.0 vol pts
VRP_MAX_VIX = 30.0
VRP_MAX_VIX_CHG5 = 0.25

# ----- Execution ---------------------------------------------------------------------------------
BAND = 0.03
CASH_BUFFER = 0.02
CHARGE_FINANCING = True
FINANCING_SPREAD = 0.005
TBILL_RATE_BY_YEAR = {
    2008: 0.014, 2009: 0.0015, 2010: 0.0014, 2011: 0.0005, 2012: 0.0009,
    2013: 0.0006, 2014: 0.0003, 2015: 0.0005, 2016: 0.0032, 2017: 0.0093,
    2018: 0.0194, 2019: 0.0206, 2020: 0.0037, 2021: 0.0004, 2022: 0.020,
    2023: 0.051, 2024: 0.050, 2025: 0.042, 2026: 0.037,
}
TBILL_RATE_DEFAULT = 0.03


class MultiAssetTrendVRP(QCAlgorithm):

    def initialize(self):
        start = date.fromisoformat(self.get_parameter("start", "2012-01-03"))
        end = date.fromisoformat(self.get_parameter("end", "2019-12-31"))
        self.end_day = end

        self.set_start_date(start.year, start.month, start.day)
        self.set_end_date(end.year, end.month, end.day)
        self.set_cash(START_CASH)

        self.tickers = RISK_TICKERS + [CASH_TICKER]
        self.sym: dict[str, Symbol] = {}

        for t in self.tickers:
            res = Resolution.MINUTE if t == OPTION_TICKER else Resolution.HOUR
            eq = self.add_equity(t, res)
            eq.set_leverage(2.0)
            if t == OPTION_TICKER:
                eq.set_data_normalization_mode(DataNormalizationMode.RAW)
            self.sym[t] = eq.symbol

        # Standard monthly SPY options only for high liquidity, capacity, and speed.
        opt = self.add_option(OPTION_TICKER, Resolution.MINUTE)
        opt.set_filter(lambda u: u.strikes(-20, 5).expiration(10, 55))
        opt.price_model = OptionPriceModels.black_scholes()
        self.opt_sym = opt.symbol

        self.vix = self.add_index("VIX", Resolution.DAILY).symbol
        self.set_benchmark("SPY")

        self.col_to_ticker: dict[object, str] = {
            self.vix: "VIX",
            self.vix.value: "VIX",
            str(self.vix.id): "VIX",
        }
        for t, s in self.sym.items():
            self.col_to_ticker[s] = t
            self.col_to_ticker[s.value] = t
            self.col_to_ticker[str(s.id)] = t

        self.px: pd.DataFrame | None = None
        self.latest_chain = None
        self.close_cache_day: date | None = None
        self.today_close: datetime | None = None

        self.rebal_due = True
        self.last_rebal_k: float | None = None
        self.fast_cuts = 0

        # Active VRP put credit spread state.
        self.active_spread: dict | None = None
        self.vrp_trades = 0
        self.vrp_wins = 0
        self.vrp_pnl_usd = 0.0

        self.equity_hist: list[float] = []
        self.gross_hist: list[float] = []
        self.traded_value = 0.0
        self.financing_paid = 0.0
        self.last_log_qtr: tuple[int, int] | None = None

        spy = self.sym[OPTION_TICKER]

        # Mark weekly rebalance due on the last trading day of each week (handles holiday Thursdays).
        self.schedule.on(
            self.date_rules.week_end(spy),
            self.time_rules.after_market_open(spy, 5),
            self._mark_rebal_due,
        )
        # Daily step 10 minutes before actual market close (safe on 13:00 ET holiday half-days).
        self.schedule.on(
            self.date_rules.every_day(spy),
            self.time_rules.before_market_close(spy, 10),
            self.daily_step,
        )
        self.schedule.on(
            self.date_rules.every_day(spy),
            self.time_rules.before_market_close(spy, 2),
            self.charge_financing,
        )

    def _mark_rebal_due(self):
        self.rebal_due = True

    # =============================================================================================
    # Data & Option Chain Caching
    # =============================================================================================

    def on_data(self, slice: Slice):
        today = self.time.date()
        if self.close_cache_day != today:
            spy_sym = self.sym[OPTION_TICKER]
            self.today_close = self.securities[spy_sym].exchange.hours.get_next_market_close(
                self.time, False
            )
            self.close_cache_day = today

        if self.today_close is not None:
            to_close = self.today_close - self.time
            if timedelta(0) <= to_close <= timedelta(minutes=25):
                chain = slice.option_chains.get(self.opt_sym)
                if chain is not None and len(chain) > 0:
                    self.latest_chain = chain

    def _closes(self, hist) -> pd.DataFrame:
        if hist is None or len(hist) == 0:
            return pd.DataFrame()
        c = hist["close"].unstack(level=0)
        c.columns = [self.col_to_ticker.get(x, str(x)) for x in c.columns]
        c.index = pd.DatetimeIndex(pd.to_datetime(c.index).normalize())
        return c.groupby(level=0).last().sort_index()

    def _update_prices(self, today: date):
        eq_syms = list(self.sym.values())

        if self.px is None:
            eq_hist = self.history(
                eq_syms, HIST_START, self.time, Resolution.DAILY,
                data_normalization_mode=DataNormalizationMode.ADJUSTED,
            )
            vix_hist = self.history([self.vix], HIST_START, self.time, Resolution.DAILY)
            self.px = self._closes(eq_hist).join(self._closes(vix_hist), how="outer").sort_index()
        else:
            eq_new = self.history(
                eq_syms, timedelta(days=14), Resolution.DAILY,
                data_normalization_mode=DataNormalizationMode.ADJUSTED,
            )
            vix_new = self.history([self.vix], timedelta(days=14), Resolution.DAILY)
            new = self._closes(eq_new).join(self._closes(vix_new), how="outer")
            self.px = pd.concat([self.px, new]).groupby(level=0).last().sort_index()

        # Strictly completed ADJUSTED daily closes (no RAW intraday splice).
        self.px = self.px[self.px.index < pd.Timestamp(today)]

    def _chain_quotes(self) -> list[OptionQuote]:
        chain = self.latest_chain
        if chain is None:
            return []

        quotes: list[OptionQuote] = []
        today = self.time.date()
        for c in chain:
            dte = (c.expiry.date() - today).days
            if dte <= 0:
                continue
            delta = float(c.greeks.delta) if (c.greeks is not None and c.greeks.delta != 0) else None
            iv = float(c.implied_volatility) if c.implied_volatility > 0 else None
            quotes.append(
                OptionQuote(
                    symbol=c.symbol,
                    right="put" if c.right == OptionRight.PUT else "call",
                    strike=float(c.strike),
                    dte=dte,
                    bid=float(c.bid_price),
                    ask=float(c.ask_price),
                    delta=delta,
                    iv=iv,
                )
            )
        return quotes

    # =============================================================================================
    # Risk & Portfolio Construction
    # =============================================================================================

    def _compute_cov_state(self, px: pd.DataFrame):
        risk_px = px[[t for t in RISK_TICKERS if t in px.columns]].ffill(limit=5)
        if len(risk_px) < 300:
            return None

        rets = log_returns(risk_px)
        win = rets.tail(COV_WINDOW)
        valid = list(win.columns[win.notna().all()])
        if len(valid) < 3:
            return None

        cov_fast = ewma_cov(win[valid], LAMBDA_FAST)
        cov_slow = ewma_cov(win[valid], LAMBDA_SLOW)
        if cov_fast is None or cov_slow is None:
            return None

        cov_fast = shrink_to_diag(cov_fast, COV_SHRINK)
        cov_slow = shrink_to_diag(cov_slow, COV_SHRINK)
        budgets = class_budgets(valid, ASSET_CLASS, CLASS_BUDGET)
        return risk_px, valid, cov_fast, cov_slow, budgets

    def _execute_spot_targets(self, targets: dict[str, float], equity: float, force: bool = False):
        current_weights = {
            t: float(self.portfolio[self.sym[t]].holdings_value) / equity
            for t in self.tickers
        }
        current_gross = sum((current_weights[t] for t in RISK_TICKERS), 0.0)
        target_gross = sum((targets[t] for t in RISK_TICKERS), 0.0)
        gross_breach = abs(current_gross - target_gross) > BAND or current_gross > MAX_GROSS

        moves = []
        for t, target in targets.items():
            cur = current_weights[t]
            if (
                force
                or gross_breach
                or abs(target - cur) > BAND
                or (target == 0.0 and cur > 0.005)
            ):
                if abs(target - cur) > 0.005:
                    moves.append((target - cur, t, target))

        # Sells first so freed margin is available before purchases.
        for _, t, target in sorted(moves, key=lambda x: x[0]):
            self.set_holdings(self.sym[t], target)

    def _weekly_rebalance(self, state, equity: float):
        risk_px, valid, cov_fast, cov_slow, budgets = state
        sig = trend_signal(
            risk_px[valid],
            w_tsmom=W_TSMOM,
            lookbacks=TSMOM_LOOKBACKS,
            ma_windows=MA_WINDOWS,
            use_tilt=USE_TILT,
            tilt_lookback=TILT_LOOKBACK,
            tilt_skip=TILT_SKIP,
        )
        w, info = risk_budget_weights(
            signal=sig,
            budgets=budgets,
            cov_fast=cov_fast,
            cov_slow=cov_slow,
            asset_class=ASSET_CLASS,
            target_vol=TARGET_VOL,
            max_gross=MAX_GROSS,
            max_asset=MAX_ASSET,
            min_ref_vol=MIN_REF_VOL,
            max_k=MAX_K,
            max_equity_gross=MAX_EQUITY_GROSS,
        )
        w = w.reindex(RISK_TICKERS).fillna(0.0)
        target_gross = sum((float(w[t]) for t in RISK_TICKERS), 0.0)

        targets = {t: float(w[t]) for t in RISK_TICKERS}
        targets[CASH_TICKER] = max(0.0, 1.0 - target_gross - CASH_BUFFER)

        self._execute_spot_targets(targets, equity, force=False)
        self.last_rebal_k = float(info["k"])
        return target_gross, float(info["k"])

    def _daily_fast_risk_check(self, state, equity: float):
        """Immediately de-lever on intra-week volatility spikes without waiting for Friday."""
        _, valid, cov_fast, cov_slow, budgets = state
        ref = erc_weights(cov_slow.loc[valid, valid], budgets.reindex(valid).fillna(0.0))
        k_now, _ = compute_vol_scale(
            ref,
            cov_fast.loc[valid, valid],
            cov_slow.loc[valid, valid],
            target_vol=TARGET_VOL,
            min_ref_vol=MIN_REF_VOL,
            max_k=MAX_K,
        )

        current_weights = {
            t: float(self.portfolio[self.sym[t]].holdings_value) / equity
            for t in RISK_TICKERS
        }
        current_gross = sum(current_weights.values(), 0.0)

        if (
            self.last_rebal_k is not None
            and self.last_rebal_k > 0.0
            and k_now > 0.0
            and k_now < FAST_DERISK_RATIO * self.last_rebal_k
            and current_gross > 0.10
        ):
            scale = k_now / self.last_rebal_k
            targets = {t: max(0.0, current_weights[t] * scale) for t in RISK_TICKERS}
            new_gross = sum(targets.values(), 0.0)
            targets[CASH_TICKER] = max(0.0, 1.0 - new_gross - CASH_BUFFER)

            self._execute_spot_targets(targets, equity, force=True)
            self.last_rebal_k = k_now
            self.fast_cuts += 1
            self.log(
                f"{self.time.date()} fast_derisk scale={scale:.2f} "
                f"k={k_now:.2f} gross={current_gross:.2f}->{new_gross:.2f}"
            )
            return new_gross, k_now

        return current_gross, k_now

    # =============================================================================================
    # Option A: Risk-Defined SPY Put Credit Spread Management
    # =============================================================================================

    def _close_active_spread(self, reason: str, pnl_usd: float, pnl_pct: float):
        if self.active_spread is None:
            return
        short_sym = self.active_spread["short"]
        long_sym = self.active_spread["long"]

        # Buy back the short put FIRST so we are never momentarily naked short.
        if self.portfolio[short_sym].invested:
            self.liquidate(short_sym)
        if self.portfolio[long_sym].invested:
            self.liquidate(long_sym)

        self.vrp_trades += 1
        if pnl_usd > 0.0:
            self.vrp_wins += 1
        self.vrp_pnl_usd += pnl_usd
        self.active_spread = None

    def _manage_vrp_spread(self, px: pd.DataFrame, equity: float, rate: float):
        if not USE_VRP_SPREADS or "SPY" not in px.columns or "VIX" not in px.columns:
            return

        regime = compute_vrp_regime(px["SPY"], px["VIX"])
        spot = float(self.securities[self.sym[OPTION_TICKER]].price)
        if spot <= 0.0:
            return

        # 1. Monitor existing spread daily.
        if self.active_spread is not None:
            short_sym = self.active_spread["short"]
            long_sym = self.active_spread["long"]
            short_h = self.portfolio[short_sym]
            long_h = self.portfolio[long_sym]

            if (not short_h.invested) and (not long_h.invested):
                self.active_spread = None
            elif not short_h.invested:
                self.liquidate(long_sym)
                self.active_spread = None
            else:
                dte = (short_sym.id.date.date() - self.time.date()).days
                cur_cost = float(short_h.price) - (float(long_h.price) if long_h.invested else 0.0)
                entry_credit = max(float(self.active_spread["entry_credit"]), 0.05)
                qty = int(self.active_spread["qty"])
                pnl_pct = (entry_credit - cur_cost) / entry_credit
                pnl_usd = (entry_credit - cur_cost) * 100.0 * qty

                close, reason = should_close_put_credit_spread(
                    dte=dte,
                    pnl_pct=pnl_pct,
                    above_ma100=bool(regime["above_ma100"]),
                )
                if close:
                    self._close_active_spread(reason, pnl_usd, pnl_pct)

        # 2. Open new spread if flat and VRP/trend/VIX gates pass.
        if self.active_spread is None:
            quotes = self._chain_quotes()
            plan = plan_put_credit_spread(
                quotes=quotes,
                spot=spot,
                portfolio_equity=equity,
                regime=regime,
                rate=rate,
                max_loss_pct=VRP_MAX_LOSS_PCT,
                min_vrp=VRP_MIN,
                max_vix=VRP_MAX_VIX,
                max_vix_chg5=VRP_MAX_VIX_CHG5,
            )
            if plan is not None:
                qty = int(plan["qty"])
                long_sym = plan["long_put"].symbol
                short_sym = plan["short_put"].symbol

                # Buy protective wing FIRST so LEAN recognizes defined-risk spread margin.
                self.market_order(long_sym, qty)
                self.market_order(short_sym, -qty)

                self.active_spread = {
                    "short": short_sym,
                    "long": long_sym,
                    "qty": qty,
                    "entry_credit": float(plan["net_credit"]),
                }

    # =============================================================================================
    # Daily Step
    # =============================================================================================

    def daily_step(self):
        today = self.time.date()
        if today > self.end_day:
            self.quit("Date is past the configured backtest end.")
            return

        self._update_prices(today)
        if self.px is None:
            return

        equity = float(self.portfolio.total_portfolio_value)
        if equity <= 0.0:
            return
        self.equity_hist.append(equity)

        state = self._compute_cov_state(self.px)
        if state is None:
            return

        if self.rebal_due:
            gross, k_val = self._weekly_rebalance(state, equity)
            self.rebal_due = False
        else:
            gross, k_val = self._daily_fast_risk_check(state, equity)

        rate = TBILL_RATE_BY_YEAR.get(today.year, TBILL_RATE_DEFAULT)
        self._manage_vrp_spread(self.px, equity, rate)

        self.gross_hist.append(gross)
        self.plot("Portfolio Exposure", "spot_gross", gross)
        self.plot("Risk Engine", "vol_scale_k", k_val)
        self.plot("VRP Sleeve", "active_spread", 1.0 if self.active_spread is not None else 0.0)

        # Quarterly logging keeps full 8-year runs comfortably under QC's 10KB log limit.
        qtr = (today.year, (today.month - 1) // 3 + 1)
        if qtr != self.last_log_qtr:
            self.last_log_qtr = qtr
            self.log(
                f"{today} eq=${equity:,.0f} gross={gross:.2f} k={k_val:.2f} "
                f"vrp_trades={self.vrp_trades} vrp_pnl=${self.vrp_pnl_usd:,.0f}"
            )

    # =============================================================================================
    # Financing & Diagnostics
    # =============================================================================================

    def charge_financing(self):
        if not CHARGE_FINANCING:
            return
        equity = float(self.portfolio.total_portfolio_value)
        longs = sum(
            (max(0.0, float(self.portfolio[s].holdings_value)) for s in self.sym.values()),
            0.0,
        )
        borrowed = max(0.0, longs - equity)
        if borrowed <= 0.0:
            return
        rate = TBILL_RATE_BY_YEAR.get(self.time.year, TBILL_RATE_DEFAULT) + FINANCING_SPREAD
        cost = borrowed * rate / 252.0
        self.portfolio.cash_book["USD"].add_amount(-cost)
        self.financing_paid += cost

    def on_order_event(self, order_event):
        if order_event.status in (OrderStatus.INVALID, OrderStatus.CANCELED):
            self.log(
                f"order {order_event.status} {order_event.symbol} "
                f"qty={order_event.quantity} {order_event.message}"
            )
            return
        if order_event.status == OrderStatus.FILLED:
            mult = 100.0 if order_event.symbol.security_type == SecurityType.OPTION else 1.0
            self.traded_value += abs(
                float(order_event.fill_price) * float(order_event.fill_quantity) * mult
            )

    def on_end_of_algorithm(self):
        years = max((self.end_day - self.start_date.date()).days / 365.25, 1e-9)
        mean_equity = float(np.mean(self.equity_hist)) if self.equity_hist else float(START_CASH)
        win_rate = (self.vrp_wins / self.vrp_trades) if self.vrp_trades > 0 else 0.0

        self.log(
            f"config: target_vol={TARGET_VOL} min_ref_vol={MIN_REF_VOL} max_k={MAX_K} "
            f"max_eq={MAX_EQUITY_GROSS} vrp_spreads={USE_VRP_SPREADS} max_loss={VRP_MAX_LOSS_PCT}"
        )
        if self.gross_hist:
            self.log(
                f"mean_gross={float(np.mean(self.gross_hist)):.2f} "
                f"max_gross={float(np.max(self.gross_hist)):.2f} "
                f"fast_cuts={self.fast_cuts} "
                f"turnover_per_year={self.traded_value / mean_equity / years:.2f}"
            )
        self.log(
            f"vrp_summary: trades={self.vrp_trades} win_rate={win_rate:.1%} "
            f"realized_pnl=${self.vrp_pnl_usd:,.0f} financing=${self.financing_paid:,.0f}"
        )