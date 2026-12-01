from AlgorithmImports import *
# Covariance estimation, correlation-aware ERC risk budgeting, and bounded vol targeting.

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def ewma_cov(returns: pd.DataFrame, lam: float, min_obs: int = 60) -> pd.DataFrame | None:
    """Annualized zero-mean EWMA covariance on the common (no-NaN) sample."""
    x = returns.dropna(how="any")
    if len(x) < min_obs:
        return None

    n = len(x)
    w = lam ** np.arange(n - 1, -1, -1, dtype=float)
    w /= w.sum()
    xv = x.to_numpy(dtype=float)
    cov = (xv * w[:, None]).T @ xv * TRADING_DAYS
    return pd.DataFrame(cov, index=x.columns, columns=x.columns)


def shrink_to_diag(cov: pd.DataFrame, delta: float = 0.2) -> pd.DataFrame:
    """Shrink off-diagonal covariance toward zero by a constant factor."""
    diag = np.diag(np.diag(cov.to_numpy()))
    out = (1.0 - delta) * cov.to_numpy() + delta * diag
    return pd.DataFrame(out, index=cov.index, columns=cov.columns)


def portfolio_vol(w: pd.Series, cov: pd.DataFrame) -> float:
    v = w.reindex(cov.index).fillna(0.0).to_numpy(dtype=float)
    return float(np.sqrt(max(float(v @ cov.to_numpy() @ v), 0.0)))


def class_budgets(
    tickers: list[str],
    asset_class: dict[str, str],
    class_budget: dict[str, float],
) -> pd.Series:
    """Equal risk-budget split inside each asset class; sums to 1."""
    mapped = {
        t: asset_class[t]
        for t in tickers
        if t in asset_class and asset_class[t] in class_budget
    }
    counts: dict[str, int] = {}
    for cls in mapped.values():
        counts[cls] = counts.get(cls, 0) + 1

    raw: dict[str, float] = {
        t: class_budget[mapped[t]] / counts[mapped[t]] if t in mapped else 0.0
        for t in tickers
    }
    total = sum(raw.values(), 0.0)
    if total > 0.0:
        raw = {t: v / total for t, v in raw.items()}

    return pd.Series(raw, dtype=float)


def erc_weights(
    cov: pd.DataFrame,
    budgets: pd.Series,
    max_iter: int = 200,
    tol: float = 1e-8,
) -> pd.Series:
    """Solve Equal Risk Contribution weights via cyclical coordinate descent."""
    idx = list(cov.index)
    b = budgets.reindex(idx).fillna(0.0).to_numpy(dtype=float)
    active = b > 0

    if not np.any(active):
        return pd.Series(0.0, index=idx)

    b_act = b[active]
    b_act = b_act / float(b_act.sum())
    sigma = cov.to_numpy(dtype=float)[np.ix_(active, active)]
    n = len(b_act)

    diag = np.maximum(np.diag(sigma), 1e-12)
    w = b_act / np.sqrt(diag)
    w /= float(w.sum())

    for _ in range(max_iter):
        w_prev = w.copy()
        for i in range(n):
            a_i = max(float(sigma[i, i]), 1e-12)
            b_i = float(b_act[i])
            c_i = float(sigma[i] @ w - sigma[i, i] * w[i])
            disc = max(c_i * c_i + 4.0 * a_i * b_i, 0.0)
            w[i] = (-c_i + float(np.sqrt(disc))) / (2.0 * a_i)

        w /= max(float(w.sum()), 1e-12)
        if float(np.max(np.abs(w - w_prev))) < tol:
            break

    out = pd.Series(0.0, index=idx)
    out.iloc[np.where(active)[0]] = w
    return out


def compute_vol_scale(
    ref: pd.Series,
    cov_fast: pd.DataFrame,
    cov_slow: pd.DataFrame,
    target_vol: float,
    min_ref_vol: float = 0.10,
    max_k: float = 1.75,
) -> tuple[float, float]:
    """Return bounded volatility scale k and realized reference vol."""
    ref_vol = max(portfolio_vol(ref, cov_fast), portfolio_vol(ref, cov_slow))
    if ref_vol <= 0.0:
        return 0.0, 0.0
    eff_vol = max(ref_vol, min_ref_vol)
    k = min(target_vol / eff_vol, max_k)
    return float(k), float(ref_vol)


def risk_budget_weights(
    signal: pd.Series,
    budgets: pd.Series,
    cov_fast: pd.DataFrame,
    cov_slow: pd.DataFrame,
    asset_class: dict[str, str],
    target_vol: float,
    max_gross: float,
    max_asset: float,
    min_ref_vol: float = 0.10,
    max_k: float = 1.75,
    max_equity_gross: float = 1.05,
) -> tuple[pd.Series, dict]:
    """Return correlation-aware ERC long-only weights with bounded equity beta."""
    idx = [
        t for t in signal.index
        if t in cov_fast.index and t in cov_slow.index
        and np.isfinite(float(cov_slow.loc[t, t])) and float(cov_slow.loc[t, t]) > 0.0
    ]
    zero = pd.Series(0.0, index=signal.index)

    if not idx:
        return zero, {"k": 0.0, "ref_vol": 0.0, "gross": 0.0}

    ref = erc_weights(cov_slow.loc[idx, idx], budgets.reindex(idx).fillna(0.0))
    k, ref_vol = compute_vol_scale(
        ref,
        cov_fast.loc[idx, idx],
        cov_slow.loc[idx, idx],
        target_vol=target_vol,
        min_ref_vol=min_ref_vol,
        max_k=max_k,
    )

    if k <= 0.0:
        return zero, {"k": 0.0, "ref_vol": 0.0, "gross": 0.0}

    w = (k * signal[idx] * ref).clip(lower=0.0, upper=max_asset)

    # Cap total equity notional so low-vol regimes cannot inflate equity beta > ~1.05.
    eq_idx = [t for t in idx if asset_class.get(t) == "equity"]
    eq_gross = sum((float(w[t]) for t in eq_idx), 0.0)
    if eq_gross > max_equity_gross and eq_gross > 0.0:
        scale_eq = max_equity_gross / eq_gross
        for t in eq_idx:
            w[t] = float(w[t]) * scale_eq

    gross = sum((float(w[t]) for t in idx), 0.0)
    if gross > max_gross and gross > 0.0:
        w = w * (max_gross / gross)
        gross = max_gross

    out = zero.copy()
    out.loc[w.index] = w
    return out, {"k": float(k), "ref_vol": float(ref_vol), "gross": float(gross)}