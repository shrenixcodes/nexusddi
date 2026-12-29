"""Calibration (Platt / temperature scaling), metrics, and bootstrap CIs."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

EPS = 1e-7


def logit_from_prob(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def binary_metrics(y_true, y_prob, threshold: float) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    pred = (y_prob >= float(threshold)).astype(np.int64)
    return {
        "n": int(len(y_true)),
        "pos_rate": float(y_true.mean()) if len(y_true) else float("nan"),
        "threshold": float(threshold),
        "auroc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan"),
        "auprc": float(average_precision_score(y_true, y_prob)) if len(y_true) else float("nan"),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "brier": float(np.mean((y_prob - y_true) ** 2)) if len(y_true) else float("nan"),
        "nll": float(
            -np.mean(
                y_true * np.log(np.clip(y_prob, EPS, 1.0 - EPS))
                + (1 - y_true) * np.log(np.clip(1.0 - y_prob, EPS, 1.0 - EPS))
            )
        ) if len(y_true) else float("nan"),
    }


def bootstrap_ci(
    y_true,
    y_prob,
    *,
    threshold: float,
    n_boot: int = 500,
    seed: int = 42,
    metrics: tuple[str, ...] = ("auroc", "auprc", "f1", "precision", "recall"),
) -> dict[str, dict[str, float]]:
    """Stratified bootstrap 95% CIs, resampling positives/negatives separately."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    values: dict[str, list[float]] = {m: [] for m in metrics}
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return {
            m: {"point": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan"), "n_boot": 0}
            for m in metrics
        }
    point_pred = (y_prob >= float(threshold)).astype(np.int64)
    points = {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, point_pred, zero_division=0)),
        "precision": float(precision_score(y_true, point_pred, zero_division=0)),
        "recall": float(recall_score(y_true, point_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, point_pred)),
    }
    for _ in range(int(n_boot)):
        idx = np.concatenate(
            [
                rng.choice(pos_idx, size=len(pos_idx), replace=True),
                rng.choice(neg_idx, size=len(neg_idx), replace=True),
            ]
        )
        yb, pb = y_true[idx], y_prob[idx]
        pred_b = (pb >= float(threshold)).astype(np.int64)
        for m in metrics:
            if m == "auroc":
                values[m].append(float(roc_auc_score(yb, pb)))
            elif m == "auprc":
                values[m].append(float(average_precision_score(yb, pb)))
            elif m == "f1":
                values[m].append(float(f1_score(yb, pred_b, zero_division=0)))
            elif m == "precision":
                values[m].append(float(precision_score(yb, pred_b, zero_division=0)))
            elif m == "recall":
                values[m].append(float(recall_score(yb, pred_b, zero_division=0)))
            elif m == "accuracy":
                values[m].append(float(accuracy_score(yb, pred_b)))
    out: dict[str, dict[str, float]] = {}
    for m in metrics:
        arr = np.asarray(values[m], dtype=np.float64)
        out[m] = {
            "point": points[m],
            "ci_lower": float(np.nanpercentile(arr, 2.5)),
            "ci_upper": float(np.nanpercentile(arr, 97.5)),
            "bootstrap_mean": float(np.nanmean(arr)),
            "n_boot": int(n_boot),
        }
    return out


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    """Single-parameter temperature scaling minimizing NLL."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)

    def nll(log_t: float) -> float:
        t = np.exp(log_t)
        p = sigmoid(z / t)
        return float(-np.mean(y * np.log(np.clip(p, EPS, 1 - EPS)) + (1 - y) * np.log(np.clip(1 - p, EPS, 1 - EPS))))

    res = minimize_scalar(nll, bounds=(-4.0, 4.0), method="bounded")
    t = float(np.exp(res.x))
    return {"temperature": t, "nll": float(res.fun), "success": bool(res.success)}


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    return sigmoid(np.asarray(logits, dtype=np.float64) / float(temperature))


def fit_platt(logits: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    """Two-parameter Platt scaling: sigmoid(a * logit + b)."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)

    def nll(params):
        a, b = params
        p = sigmoid(a * z + b)
        p = np.clip(p, EPS, 1 - EPS)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    from scipy.optimize import minimize

    opt = minimize(nll, x0=np.array([1.0, 0.0]), method="L-BFGS-B")
    a, b = float(opt.x[0]), float(opt.x[1])
    return {"a": a, "b": b, "nll": float(opt.fun), "success": bool(opt.success)}


def apply_platt(logits: np.ndarray, a: float, b: float) -> np.ndarray:
    return sigmoid(float(a) * np.asarray(logits, dtype=np.float64) + float(b))


def raw_threshold_equivalent(calibration: dict, target_prob: float = 0.5) -> float:
    """Map a calibrated probability cut back to the original-score probability cut."""
    target_logit = float(np.log(target_prob / (1.0 - target_prob)))
    if "temperature" in calibration:
        # sigmoid(z/T) >= p  <=>  z >= T * logit(p)  <=> raw_prob >= sigmoid(T*logit(p))
        return float(sigmoid(target_logit * float(calibration["temperature"])))
    if "a" in calibration and "b" in calibration:
        a, b = float(calibration["a"]), float(calibration["b"])
        if abs(a) < 1e-12:
            return 0.5
        # sigmoid(a*z + b) >= p  <=>  z >= (logit(p)-b)/a
        z_cut = (target_logit - b) / a
        return float(sigmoid(z_cut))
    return 0.5


def best_f1_threshold(y_true, y_prob, lo: float = 0.02, hi: float = 0.98, n: int = 193) -> tuple[float, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    # Candidate thresholds from quantiles + uniform grid for efficiency
    cand = np.unique(np.concatenate([np.linspace(lo, hi, n), np.quantile(y_prob, np.linspace(0.01, 0.99, min(99, max(2, len(y_prob)))))]))
    best_t, best_f1 = 0.5, -1.0
    for t in cand:
        f1 = float(f1_score(y_true, (y_prob >= t).astype(np.int64), zero_division=0))
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t, best_f1
