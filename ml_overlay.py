"""Calibrated crash-probability and volatility-regime overlay."""

from AlgorithmImports import *
# Calibrated crash-probability and volatility-regime overlay.

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TRADING_DAYS = 252
FEATURE_TAIL = 330


def _unique(s: pd.Series) -> pd.Series:
    s = s.dropna()
    return s[~s.index.duplicated(keep="last")].sort_index()


def _logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)


def build_features(
    spx: pd.Series,
    vix: pd.Series,
    tlt: pd.Series | None = None,
) -> pd.DataFrame:
    spx = _unique(spx)
    idx = spx.index
    v = _unique(vix).reindex(idx).ffill()
    r = np.log(spx).diff()

    f = pd.DataFrame(index=idx)
    for n in (5, 21, 63, 126):
        f[f"r{n}"] = np.log(spx / spx.shift(n))

    f["dist200"] = np.log(spx / spx.rolling(200).mean())

    vol21 = r.rolling(21).std() * np.sqrt(TRADING_DAYS)
    vol126 = r.rolling(126).std() * np.sqrt(TRADING_DAYS)
    f["vol21"] = np.log(vol21)
    f["volratio"] = np.log(vol21 / vol126)
    f["dd252"] = spx / spx.rolling(252).max() - 1.0

    f["vix"] = np.log(v)
    f["vix_chg5"] = np.log(v / v.shift(5))
    f["vix_z"] = (v - v.rolling(252).mean()) / v.rolling(252).std()
    f["vrp"] = v / 100.0 - vol21

    if tlt is not None:
        t = _unique(tlt).reindex(idx).ffill()
        rt = np.log(t).diff()
        f["tlt21"] = np.log(t / t.shift(21))
        f["sbcorr"] = r.rolling(63).corr(rt)

    return f.replace([np.inf, -np.inf], np.nan)


def build_labels(spx: pd.Series, horizon: int, threshold: float) -> pd.Series:
    spx = _unique(spx)
    fwd = spx.shift(-horizon) / spx - 1.0
    y = (fwd <= threshold).astype(float)
    y[fwd.isna()] = np.nan
    return y


class CrashModel:
    def __init__(
        self,
        horizon: int = 21,
        threshold: float = -0.05,
        kind: str = "logit",
        min_obs: int = 1000,
        alpha: float = 0.4,       # Softer than 0.5 since options now carry tail convexity
        m_min: float = 0.50,      # Applied to equities only; higher floor avoids post-crash whipsaw
        sample_stride: int = 5,   # Weekly subsampling reduces 21-day overlap autocorrelation
    ) -> None:
        assert kind in ("logit", "gbm", "blend")
        self.horizon = horizon
        self.threshold = threshold
        self.kind = kind
        self.min_obs = min_obs
        self.alpha = alpha
        self.m_min = m_min
        self.sample_stride = max(1, sample_stride)

        self.models: list = []
        self.calibrator = None
        self.cols: list[str] | None = None
        self.base_rate: float | None = None
        self.n_train = 0
        self.train_auc: float | None = None

    def _make_models(self) -> list:
        models = []
        if self.kind in ("logit", "blend"):
            models.append(
                make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=0.2, max_iter=1000),
                )
            )
        if self.kind in ("gbm", "blend"):
            models.append(
                HistGradientBoostingClassifier(
                    max_depth=3,
                    learning_rate=0.05,
                    max_iter=100,
                    min_samples_leaf=40,
                    l2_regularization=3.0,
                    random_state=0,
                )
            )
        return models

    def _raw_proba(self, models: list, xv: np.ndarray) -> np.ndarray:
        return np.mean([m.predict_proba(xv)[:, 1] for m in models], axis=0)

    def _calibrated_proba(self, xv: np.ndarray) -> np.ndarray:
        raw = self._raw_proba(self.models, xv)
        if self.calibrator is None:
            return raw
        return self.calibrator.predict_proba(_logit(raw))[:, 1]

    def fit(
        self,
        spx: pd.Series,
        vix: pd.Series,
        tlt: pd.Series | None = None,
    ) -> bool:
        final_models = self._make_models()
        x = build_features(spx, vix, tlt)
        y = build_labels(spx, self.horizon, self.threshold)
        data = x.join(y.rename("y")).dropna()

        if len(data) < self.min_obs or data["y"].nunique() < 2:
            return False

        cols = [c for c in data.columns if c != "y"]
        xv_all = data[cols].to_numpy(dtype=float)
        yv_all = data["y"].to_numpy(dtype=float)

        # Purged expanding-window out-of-fold predictions for Platt calibration.
        n = len(data)
        n_splits = 4
        edges = np.linspace(int(n * 0.4), n, n_splits + 1, dtype=int)
        oof_p, oof_y = [], []

        for k in range(n_splits):
            val_start, val_end = edges[k], edges[k + 1]
            tr_end = val_start - self.horizon
            if tr_end < 200 or val_end <= val_start:
                continue

            tr_idx = np.arange(0, tr_end, self.sample_stride)
            y_tr = yv_all[tr_idx]
            if len(np.unique(y_tr)) < 2:
                continue

            fold_models = self._make_models()
            for m in fold_models:
                m.fit(xv_all[tr_idx], y_tr)

            p_val = self._raw_proba(fold_models, xv_all[val_start:val_end])
            oof_p.append(p_val)
            oof_y.append(yv_all[val_start:val_end])

        calibrator = None
        if oof_p:
            cal_x = _logit(np.concatenate(oof_p))
            cal_y = np.concatenate(oof_y)
            if len(cal_y) >= 150 and len(np.unique(cal_y)) == 2:
                cand = LogisticRegression(C=1.0, max_iter=500)
                cand.fit(cal_x, cal_y)
                # Guard against negative slope inverting model probabilities.
                if float(cand.coef_[0, 0]) > 0.0:
                    calibrator = cand

        # Fit final base models on strided full training history.
        full_idx = np.arange(0, n, self.sample_stride)
        if len(np.unique(yv_all[full_idx])) < 2:
            full_idx = np.arange(0, n)

        for m in final_models:
            m.fit(xv_all[full_idx], yv_all[full_idx])

        self.models = final_models
        self.calibrator = calibrator
        self.cols = cols
        self.base_rate = float(yv_all.mean())
        self.n_train = int(len(full_idx))

        p_in = self._calibrated_proba(xv_all)
        self.train_auc = float(roc_auc_score(yv_all, p_in))
        return True

    def predict_regime(
        self,
        spx: pd.Series,
        vix: pd.Series,
        tlt: pd.Series | None = None,
    ) -> dict:
        """Return calibrated crash probability plus VRP and VIX z-score."""
        out = {"p": None, "vrp": None, "vix_z": None}
        tail = spx.dropna().tail(FEATURE_TAIL)
        x = build_features(tail, vix, tlt)
        if x.empty:
            return out

        last = x.iloc[-1]
        if pd.notna(last.get("vrp")):
            out["vrp"] = float(last["vrp"])
        if pd.notna(last.get("vix_z")):
            out["vix_z"] = float(last["vix_z"])

        if not self.models or self.cols is None:
            return out

        row = last.reindex(self.cols)
        if row.isna().any():
            return out

        out["p"] = float(self._calibrated_proba(row.to_numpy(dtype=float).reshape(1, -1))[0])
        return out

    def scale_equity(self, p: float | None) -> float:
        """Equity-only de-risking multiplier; bonds and commodities remain unscaled."""
        if p is None or self.base_rate is None or p <= 0:
            return 1.0
        return float(np.clip((self.base_rate / p) ** self.alpha, self.m_min, 1.0))


def evaluate_predictions(
    preds: pd.Series,
    spx: pd.Series,
    horizon: int,
    threshold: float,
    base_rate: float,
) -> dict | None:
    y = build_labels(spx, horizon, threshold)
    d = pd.concat([preds.rename("p"), y.rename("y")], axis=1).dropna()

    if len(d) < 100 or d["y"].nunique() < 2:
        return None

    brier = float(np.mean((d["p"] - d["y"]) ** 2))
    brier_base = float(np.mean((base_rate - d["y"]) ** 2))

    return {
        "n": int(len(d)),
        "crash_rate": float(d["y"].mean()),
        "auc": float(roc_auc_score(d["y"], d["p"])),
        "brier_skill": float(1.0 - brier / brier_base),
    }