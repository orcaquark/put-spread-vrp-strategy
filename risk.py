"""Covariance estimation and correlation-aware ERC risk-budgeted weight construction."""

from AlgorithmImports import *
# Covariance estimation and correlation-aware ERC risk-budgeted weight construction.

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
    counts: dict[str, int] = {}
    for t in tickers:
        counts[asset_class[t]] = counts.get(asset_class[t], 0) + 1

    raw = pd.Series(
        {t: class_budget[asset_class[t]] / counts[asset_class[t]] for t in tickers},
        dtype=float,
    )
    total = raw.sum()
    return raw / total if total > 0 else raw


def erc_weights(
    cov: pd.DataFrame,
    budgets: pd.Series,
    max_iter: int = 200,
    tol: float = 1e-8,
) -> pd.Series:
    """Solve risk-budgeting weights where RC_i = w_i * (Cov @ w)_i / (w^T Cov w) = b_i.

    Uses Spinu / cyclical coordinate descent on the strictly convex objective
    0.5 * w^T Cov w - sum(b_i * ln(w_i)). Zero external solver dependencies.
    """
    idx = list(cov.index)
    b = budgets.reindex(idx).fillna(0.0).to_numpy(dtype=float)
    active = b > 0

    if not np.any(active):
        return pd.Series(0.0, index=idx)

    b_act = b[active]
    b_act = b_act / b_act.sum()
    sigma = cov.to_numpy(dtype=float)[np.ix_(active, active)]
    n = len(b_act)

    # Initialize from inverse volatility.
    diag = np.maximum(np.diag(sigma), 1e-12)
    w = b_act / np.sqrt(diag)
    w /= w.sum()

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


def risk_budget_weights(
    signal: pd.Series,
    budgets: pd.Series,
    cov_fast: pd.DataFrame,
    cov_slow: pd.DataFrame,
    target_vol: float,
    max_gross: float,
    max_asset: float,
) -> tuple[pd.Series, dict]:
    """Return correlation-aware ERC long-only weights scaled to target vol."""
    idx = [
        t for t in signal.index
        if t in cov_fast.index and t in cov_slow.index
        and np.isfinite(cov_slow.loc[t, t]) and cov_slow.loc[t, t] > 0
    ]
    zero = pd.Series(0.0, index=signal.index)

    if not idx:
        return zero, {"k": 0.0, "ref_vol": 0.0, "gross": 0.0}

    ref = erc_weights(cov_slow.loc[idx, idx], budgets.reindex(idx).fillna(0.0))
    ref_vol = max(
        portfolio_vol(ref, cov_fast.loc[idx, idx]),
        portfolio_vol(ref, cov_slow.loc[idx, idx]),
    )

    if ref_vol <= 0:
        return zero, {"k": 0.0, "ref_vol": 0.0, "gross": 0.0}

    k = target_vol / ref_vol
    w = (k * signal[idx] * ref).clip(lower=0.0, upper=max_asset)
    gross = float(w.sum())

    if gross > max_gross:
        w = w * (max_gross / gross)
        gross = max_gross

    out = zero.copy()
    out.loc[w.index] = w
    return out, {"k": float(k), "ref_vol": float(ref_vol), "gross": gross}