from AlgorithmImports import *
from datetime import date, datetime, timedelta
import numpy as np
import pandas as pd

from signals import trend_signal, log_returns
from risk import ewma_cov, shrink_to_diag, class_budgets, risk_budget_weights
from ml_overlay import CrashModel, evaluate_predictions
from options_overlay import (
    OptionQuote,
    effective_delta,
    plan_tail_hedge,
    should_close_tail_hedge,
    plan_covered_call,
    should_close_covered_call,
)

# =================================================================================================
# Configuration
# =================================================================================================

START_CASH = 10_000_000
HIST_START = datetime(2002, 8, 1)

RISK_TICKERS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ", "TLT", "IEF", "GLD", "DBC"]
CASH_TICKER = "BIL"
HEDGE_TICKER = "SPY"
CALL_TICKERS = ("SPY", "QQQ")
OPTION_TICKERS = ("SPY", "QQQ")

ASSET_CLASS = {
    "SPY": "equity", "QQQ": "equity", "IWM": "equity",
    "EFA": "equity", "EEM": "equity", "VNQ": "equity",
    "TLT": "bond", "IEF": "bond",
    "GLD": "commodity", "DBC": "commodity",
}
CLASS_BUDGET = {"equity": 0.50, "bond": 0.25, "commodity": 0.25}

# ----- Signal ------------------------------------------------------------------------------------
TSMOM_LOOKBACKS = (21, 63, 126, 252)
MA_WINDOWS = (50, 100, 200)
W_TSMOM = 0.5
USE_TILT = True
TILT_LOOKBACK = 126
TILT_SKIP = 21

# ----- Risk --------------------------------------------------------------------------------------
TARGET_VOL = 0.15
MAX_GROSS = 1.75
MAX_ASSET = 0.60
COV_WINDOW = 252
LAMBDA_FAST = 0.90
LAMBDA_SLOW = 0.97
COV_SHRINK = 0.20

# ----- ML Overlay --------------------------------------------------------------------------------
USE_ML = True
ML_KIND = "logit"
ML_HORIZON = 21
ML_THRESHOLD = -0.05
ML_MIN_OBS = 1000
ML_REFIT_DAYS = 28
ML_ALPHA = 0.40
ML_M_MIN = 0.50

# ----- Options Overlay ---------------------------------------------------------------------------
USE_TAIL_HEDGE = True
USE_COVERED_CALLS = True
HEDGE_ANNUAL_BUDGET = 0.02

# ----- Execution ---------------------------------------------------------------------------------
BAND = 0.03
CASH_BUFFER = 0.02                      # Extra buffer for option debits/margin
CHARGE_FINANCING = True
FINANCING_SPREAD = 0.005
TBILL_RATE_BY_YEAR = {
    2008: 0.014, 2009: 0.0015, 2010: 0.0014, 2011: 0.0005, 2012: 0.0009,
    2013: 0.0006, 2014: 0.0003, 2015: 0.0005, 2016: 0.0032, 2017: 0.0093,
    2018: 0.0194, 2019: 0.0206, 2020: 0.0037, 2021: 0.0004, 2022: 0.020,
    2023: 0.051, 2024: 0.050, 2025: 0.042, 2026: 0.037,
}
TBILL_RATE_DEFAULT = 0.03


class MultiAssetTrendOptions(QCAlgorithm):

    def initialize(self):
        # Note: QC historical US equity option data starts ~2010-01-01.
        start = date.fromisoformat(self.get_parameter("start", "2012-01-03"))
        end = date.fromisoformat(self.get_parameter("end", "2019-12-31"))
        self.end_day = end

        self.set_start_date(start.year, start.month, start.day)
        self.set_end_date(end.year, end.month, end.day)
        self.set_cash(START_CASH)

        self.tickers = RISK_TICKERS + [CASH_TICKER]
        self.sym = {}
        self.opt_sym = {}
        self.latest_chains = {}

        for t in self.tickers:
            res = Resolution.MINUTE if t in OPTION_TICKERS else Resolution.HOUR
            eq = self.add_equity(t, res)
            eq.set_leverage(2.0)
            # Option underlyings MUST use RAW normalization so strikes match prices.
            if t in OPTION_TICKERS:
                eq.set_data_normalization_mode(DataNormalizationMode.RAW)
            self.sym[t] = eq.symbol

        for t in OPTION_TICKERS:
            opt = self.add_option(t, Resolution.MINUTE)
            opt.set_filter(lambda u: u.include_weeklys().strikes(-20, 20).expiration(7, 80))
            opt.price_model = OptionPriceModels.black_scholes()
            self.opt_sym[t] = opt.symbol

        self.vix = self.add_index("VIX", Resolution.MINUTE).symbol
        self.col_to_ticker = {
            self.vix: "VIX",
            self.vix.value: "VIX",
            str(self.vix.id): "VIX",
        }
        for t, s in self.sym.items():
            self.col_to_ticker[s] = t
            self.col_to_ticker[s.value] = t
            self.col_to_ticker[str(s.id)] = t
        self.set_benchmark("SPY")

        self.px = None
        self.crash = CrashModel(
            horizon=ML_HORIZON,
            threshold=ML_THRESHOLD,
            kind=ML_KIND,
            min_obs=ML_MIN_OBS,
            alpha=ML_ALPHA,
            m_min=ML_M_MIN,
        )
        self.last_fit = None
        self.fit_ok = False
        self.pred_log = {}

        # Track active option structures.
        self.active_hedge = None            # {"long": Symbol, "short": Symbol | None, "entry_debit": float}
        self.active_calls = {}              # {ticker: {"symbol": Symbol, "entry_credit": float}}

        self.equity_hist = []
        self.gross_hist = []
        self.mult_hist = []
        self.traded_value = 0.0
        self.financing_paid = 0.0
        self.last_log_month = None

        spy = self.sym["SPY"]
        self.schedule.on(
            self.date_rules.every_day(spy),
            self.time_rules.at(15, 50),
            self.rebalance,
        )
        self.schedule.on(
            self.date_rules.every_day(spy),
            self.time_rules.at(15, 58),
            self.charge_financing,
        )

    # =============================================================================================
    # Data & Option Chain Caching
    # =============================================================================================

    def on_data(self, slice: Slice):
        # Cache chains only near the 15:50 rebalance window to keep backtests fast.
        if self.time.hour == 15 and 35 <= self.time.minute <= 55:
            for t, osym in self.opt_sym.items():
                chain = slice.option_chains.get(osym)
                if chain is not None and len(chain) > 0:
                    self.latest_chains[t] = chain

    def _closes(self, hist):
        if hist is None or len(hist) == 0:
            return pd.DataFrame()
        c = hist["close"].unstack(level=0)
        c.columns = [self.col_to_ticker.get(x, str(x)) for x in c.columns]
        c.index = pd.DatetimeIndex(pd.to_datetime(c.index).normalize())
        return c.groupby(level=0).last().sort_index()

    def _update_prices(self, today):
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

        # Keep completed sessions, then append today's 15:50 intraday snapshot.
        self.px = self.px[self.px.index < pd.Timestamp(today)]

        snap = {}
        for t, s in self.sym.items():
            px_now = float(self.securities[s].price)
            if px_now > 0:
                snap[t] = px_now

        vix_now = float(self.securities[self.vix].price)
        if vix_now > 0:
            snap["VIX"] = vix_now

        if snap:
            today_df = pd.DataFrame([snap], index=[pd.Timestamp(today)])
            self.px = pd.concat([self.px, today_df]).groupby(level=0).last().sort_index()

    def _chain_quotes(self, ticker: str) -> list[OptionQuote]:
        chain = self.latest_chains.get(ticker)
        if chain is None:
            return []

        quotes = []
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
    # Portfolio Construction & Regime
    # =============================================================================================

    def _target_weights(self, px):
        risk_px = px[[t for t in RISK_TICKERS if t in px.columns]].ffill(limit=5)
        if len(risk_px) < 300:
            return None, None, None

        rets = log_returns(risk_px)
        win = rets.tail(COV_WINDOW)
        valid = list(win.columns[win.notna().all()])
        if len(valid) < 3:
            return None, None, None

        sig = trend_signal(
            risk_px[valid],
            w_tsmom=W_TSMOM,
            lookbacks=TSMOM_LOOKBACKS,
            ma_windows=MA_WINDOWS,
            use_tilt=USE_TILT,
            tilt_lookback=TILT_LOOKBACK,
            tilt_skip=TILT_SKIP,
        )

        cov_fast = ewma_cov(win[valid], LAMBDA_FAST)
        cov_slow = ewma_cov(win[valid], LAMBDA_SLOW)
        if cov_fast is None or cov_slow is None:
            return None, None, None

        cov_fast = shrink_to_diag(cov_fast, COV_SHRINK)
        cov_slow = shrink_to_diag(cov_slow, COV_SHRINK)
        budgets = class_budgets(valid, ASSET_CLASS, CLASS_BUDGET)

        w, info = risk_budget_weights(
            signal=sig,
            budgets=budgets,
            cov_fast=cov_fast,
            cov_slow=cov_slow,
            target_vol=TARGET_VOL,
            max_gross=MAX_GROSS,
            max_asset=MAX_ASSET,
        )
        return w.reindex(RISK_TICKERS).fillna(0.0), sig.reindex(RISK_TICKERS).fillna(0.0), info

    def _ml_regime(self, px, today):
        regime = {"p": None, "vrp": None, "vix_z": None}
        if "SPY" not in px.columns or "VIX" not in px.columns:
            return 1.0, regime

        spx = px["SPY"].dropna()
        vix = px["VIX"].ffill()
        tlt = px["TLT"] if "TLT" in px.columns else None

        if USE_ML:
            due = self.last_fit is None or (today - self.last_fit).days >= ML_REFIT_DAYS
            if due:
                self.fit_ok = self.crash.fit(spx, vix, tlt)
                self.last_fit = today
                if self.fit_ok:
                    self.log(
                        f"ml refit {today} n={self.crash.n_train} "
                        f"base_rate={self.crash.base_rate:.3f} "
                        f"cal_auc={self.crash.train_auc:.3f}"
                    )

        regime = self.crash.predict_regime(spx, vix, tlt)

        # Log OOS prediction under the exact signal date (synced to 15:50 today).
        if USE_ML and self.fit_ok and regime["p"] is not None:
            self.pred_log[px.index[-1]] = regime["p"]
            return self.crash.scale_equity(regime["p"]), regime

        return 1.0, regime

    # =============================================================================================
    # Options Management
    # =============================================================================================

    def _manage_tail_hedge(self, equity_notional: float, portfolio_equity: float, regime: dict, rate: float):
        if not USE_TAIL_HEDGE:
            return

        quotes = self._chain_quotes(HEDGE_TICKER)
        spot = float(self.securities[self.sym[HEDGE_TICKER]].price)
        if spot <= 0:
            return

        # 1. Inspect existing hedge.
        if self.active_hedge is not None:
            long_sym = self.active_hedge["long"]
            short_sym = self.active_hedge["short"]
            long_holding = self.portfolio[long_sym]

            if not long_holding.invested:
                if short_sym is not None and self.portfolio[short_sym].invested:
                    self.liquidate(short_sym)
                self.active_hedge = None
            else:
                q_map = {q.symbol: q for q in quotes}
                dte = (long_sym.id.date.date() - self.time.date()).days
                long_q = q_map.get(long_sym)
                long_delta = effective_delta(long_q, spot, rate) if long_q else -0.25

                cur_val = float(long_holding.price)
                if short_sym is not None and self.portfolio[short_sym].invested:
                    cur_val -= float(self.portfolio[short_sym].price)

                entry_debit = max(self.active_hedge["entry_debit"], 0.05)
                pnl_pct = (cur_val - entry_debit) / entry_debit

                close, reason = should_close_tail_hedge(dte, long_delta, pnl_pct)
                if close or equity_notional <= 0:
                    if short_sym is not None and self.portfolio[short_sym].invested:
                        self.liquidate(short_sym)
                    self.liquidate(long_sym)
                    self.log(f"{self.time.date()} close tail hedge ({reason}) pnl={pnl_pct:.1%}")
                    self.active_hedge = None

        # 2. Open new hedge if none active and equity sleeve is invested.
        if self.active_hedge is None and quotes and equity_notional > 0:
            plan = plan_tail_hedge(
                quotes=quotes,
                spot=spot,
                equity_notional=equity_notional,
                portfolio_equity=portfolio_equity,
                crash_prob=regime["p"],
                base_rate=self.crash.base_rate,
                vix_z=regime["vix_z"],
                rate=rate,
                annual_budget_pct=HEDGE_ANNUAL_BUDGET,
            )
            if plan is not None:
                qty = plan["qty"]
                self.market_order(plan["long_put"].symbol, qty)
                short_sym = None
                if plan["short_put"] is not None:
                    short_sym = plan["short_put"].symbol
                    self.market_order(short_sym, -qty)

                self.active_hedge = {
                    "long": plan["long_put"].symbol,
                    "short": short_sym,
                    "entry_debit": plan["net_debit"],
                }

    def _manage_covered_calls(self, sig: pd.Series, regime: dict, rate: float):
        if not USE_COVERED_CALLS:
            return

        for t in CALL_TICKERS:
            spot = float(self.securities[self.sym[t]].price)
            shares = int(self.portfolio[self.sym[t]].quantity)
            trend_score = float(sig.get(t, 0.0))

            # 1. Manage existing short call.
            active = self.active_calls.get(t)
            if active is not None:
                csym = active["symbol"]
                holding = self.portfolio[csym]
                if not holding.invested:
                    self.active_calls.pop(t, None)
                else:
                    dte = (csym.id.date.date() - self.time.date()).days
                    entry_credit = max(active["entry_credit"], 0.05)
                    pnl_pct = (entry_credit - float(holding.price)) / entry_credit
                    close, reason = should_close_covered_call(dte, pnl_pct, trend_score)

                    # Also close if spot shares were sold down below covered quantity.
                    short_contracts = abs(int(holding.quantity))
                    if close or shares < short_contracts * 100:
                        self.liquidate(csym)
                        self.active_calls.pop(t, None)

            # 2. Open new covered call if gated conditions pass.
            if t not in self.active_calls and shares >= 100 and spot > 0:
                quotes = self._chain_quotes(t)
                plan = plan_covered_call(
                    quotes=quotes,
                    spot=spot,
                    shares_held=shares,
                    trend_score=trend_score,
                    vrp=regime["vrp"],
                    crash_prob=regime["p"],
                    base_rate=self.crash.base_rate,
                    rate=rate,
                )
                if plan is not None:
                    csym = plan["short_call"].symbol
                    self.market_order(csym, -plan["qty"])
                    self.active_calls[t] = {
                        "symbol": csym,
                        "entry_credit": plan["short_call"].mid,
                    }

    def _option_equity_delta_notional(self, rate: float) -> float:
        """Estimate net dollar delta of all open equity options."""
        total = 0.0
        for h in self.portfolio.values():
            if not h.invested or h.symbol.security_type != SecurityType.OPTION:
                continue
            u_ticker = h.symbol.underlying.value
            if u_ticker not in self.sym:
                continue
            spot = float(self.securities[self.sym[u_ticker]].price)
            q_map = {q.symbol: q for q in self._chain_quotes(u_ticker)}
            q = q_map.get(h.symbol)
            d = effective_delta(q, spot, rate) if q is not None else 0.0
            total += float(h.quantity) * 100.0 * spot * d
        return total

    # =============================================================================================
    # Rebalance
    # =============================================================================================

    def rebalance(self):
        today = self.time.date()
        if today > self.end_day:
            self.quit("Date is past the configured backtest end.")
            return

        self._update_prices(today)
        w, sig, info = self._target_weights(self.px)
        if w is None:
            return

        m_eq, regime = self._ml_regime(self.px, today)

        # Apply ML de-risking ONLY to equities; keep bond & commodity hedges intact.
        for t in RISK_TICKERS:
            if ASSET_CLASS[t] == "equity":
                w[t] = w[t] * m_eq

        equity = float(self.portfolio.total_portfolio_value)
        if equity <= 0:
            return

        self.equity_hist.append(equity)
        target_gross = float(w.sum())
        targets = {t: float(w[t]) for t in RISK_TICKERS}
        targets[CASH_TICKER] = max(0.0, 1.0 - target_gross - CASH_BUFFER)

        current_weights = {
            t: float(self.portfolio[self.sym[t]].holdings_value) / equity
            for t in self.tickers
        }
        current_gross = sum(current_weights[t] for t in RISK_TICKERS)

        # Portfolio-level gross exposure trigger prevents silent leverage drift across bands.
        gross_breach = abs(current_gross - target_gross) > BAND or current_gross > MAX_GROSS

        moves = []
        for t, target in targets.items():
            cur = current_weights[t]
            if (
                gross_breach
                or abs(target - cur) > BAND
                or (target == 0.0 and cur > 0.005)
            ):
                if abs(target - cur) > 0.005:
                    moves.append((target - cur, t, target))

        # Sells first to free margin before buys.
        for _, t, target in sorted(moves, key=lambda x: x[0]):
            self.set_holdings(self.sym[t], target)

        # Manage options overlays after spot equity targets are set.
        rate = TBILL_RATE_BY_YEAR.get(today.year, TBILL_RATE_DEFAULT)
        equity_notional = equity * sum(targets[t] for t in RISK_TICKERS if ASSET_CLASS[t] == "equity")
        self._manage_tail_hedge(equity_notional, equity, regime, rate)
        self._manage_covered_calls(sig, regime, rate)

        opt_delta_wt = self._option_equity_delta_notional(rate) / equity
        net_eq_wt = (equity_notional / equity) + opt_delta_wt

        self.gross_hist.append(target_gross)
        self.mult_hist.append(m_eq)

        self.plot("Portfolio Exposure", "spot_gross", target_gross)
        self.plot("Portfolio Exposure", "net_equity_delta", net_eq_wt)
        self.plot("Model Signals", "ml_eq_mult", m_eq)
        self.plot("Model Signals", "ml_crash_prob", regime["p"] or 0.0)
        self.plot("Model Signals", "vol_scale_k", info["k"])

        month = (today.year, today.month)
        if month != self.last_log_month:
            self.last_log_month = month
            p_str = "na" if regime["p"] is None else f"{regime['p']:.3f}"
            self.log(
                f"{today} gross={target_gross:.2f} net_eq_delta={net_eq_wt:.2f} "
                f"ml_eq={m_eq:.2f} p={p_str} k={info['k']:.2f}"
            )

    # =============================================================================================
    # Financing & Diagnostics
    # =============================================================================================

    def charge_financing(self):
        if not CHARGE_FINANCING:
            return
        equity = float(self.portfolio.total_portfolio_value)
        longs = sum(
            max(0.0, float(self.portfolio[s].holdings_value)) for s in self.sym.values()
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

        self.log(
            f"config: target_vol={TARGET_VOL} max_gross={MAX_GROSS} "
            f"ml={USE_ML}/{ML_KIND} hedge={USE_TAIL_HEDGE} calls={USE_COVERED_CALLS}"
        )
        if self.gross_hist:
            self.log(
                f"mean_gross={np.mean(self.gross_hist):.2f} "
                f"max_gross={np.max(self.gross_hist):.2f} "
                f"mean_ml_eq_mult={np.mean(self.mult_hist):.3f} "
                f"turnover_per_year={self.traded_value / mean_equity / years:.2f}"
            )
        self.log(f"financing_paid_usd={self.financing_paid:,.0f}")

        if self.pred_log and self.crash.base_rate is not None and self.px is not None:
            preds = pd.Series(self.pred_log).sort_index()
            report = evaluate_predictions(
                preds, self.px["SPY"].dropna(), ML_HORIZON, ML_THRESHOLD, self.crash.base_rate
            )
            self.log(f"ml out-of-sample: {report}")