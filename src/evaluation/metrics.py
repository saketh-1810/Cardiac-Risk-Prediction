"""Multi-label evaluation: AUROC, PR-AUC, F1 threshold tuning, and ECE calibration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from src.config import SUPERCLASSES


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Expected Calibration Error (ECE) and reliability bin statistics."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)

    bin_confs = np.zeros(n_bins, dtype=np.float64)
    bin_accs = np.zeros(n_bins, dtype=np.float64)
    bin_counts = np.zeros(n_bins, dtype=np.int64)

    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        if b == n_bins - 1:
            mask = (y_prob >= bins[b]) & (y_prob <= bins[b + 1])
        else:
            mask = (y_prob >= bins[b]) & (y_prob < bins[b + 1])
        count = int(np.sum(mask))
        bin_counts[b] = count
        if count > 0:
            conf = float(np.mean(y_prob[mask]))
            acc = float(np.mean(y_true[mask]))
            bin_confs[b] = conf
            bin_accs[b] = acc
            ece += (count / max(n, 1)) * abs(acc - conf)

    return float(ece), bin_confs, bin_accs, bin_counts


def tune_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    grid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Find per-class probability thresholds maximizing F1 on validation predictions."""
    if grid is None:
        grid = np.linspace(0.10, 0.90, 17)

    num_classes = y_true.shape[1]
    best_thresholds = np.full(num_classes, 0.5, dtype=np.float32)

    for c in range(num_classes):
        best_f1 = -1.0
        best_t = 0.5
        yt = y_true[:, c].astype(int)
        if len(np.unique(yt)) < 2:
            continue
        for t in grid:
            yp = (y_prob[:, c] >= t).astype(int)
            score = f1_score(yt, yp, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_t = float(t)
        best_thresholds[c] = best_t

    return best_thresholds


def evaluate_multilabel(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute macro/weighted AUROC, PR-AUC, F1, and ECE across all 5 superclasses."""
    if thresholds is None:
        thresholds = np.full(len(SUPERCLASSES), 0.5, dtype=np.float32)

    supports = y_true.sum(axis=0).astype(np.float64)
    total_support = float(np.sum(supports)) + 1e-9

    per_class: dict[str, dict[str, Any]] = {}
    aurocs, praucs, f1s, eces, valid_weights = [], [], [], [], []

    for c_idx, cls_name in enumerate(SUPERCLASSES):
        yt = y_true[:, c_idx].astype(int)
        yp = y_prob[:, c_idx].astype(np.float64)
        pred_bin = (yp >= thresholds[c_idx]).astype(int)

        has_both = len(np.unique(yt)) == 2
        auroc = float(roc_auc_score(yt, yp)) if has_both else float("nan")
        prauc = float(average_precision_score(yt, yp)) if has_both else float("nan")
        f1 = float(f1_score(yt, pred_bin, zero_division=0))
        ece, bin_confs, bin_accs, bin_counts = compute_ece(yt, yp, n_bins=n_bins)

        per_class[cls_name] = {
            "auroc": auroc,
            "prauc": prauc,
            "f1": f1,
            "threshold": float(thresholds[c_idx]),
            "ece": ece,
            "support": int(supports[c_idx]),
            "reliability": {
                "bin_confs": bin_confs.tolist(),
                "bin_accs": bin_accs.tolist(),
                "bin_counts": bin_counts.tolist(),
            },
        }
        if has_both:
            aurocs.append(auroc)
            praucs.append(prauc)
            valid_weights.append(supports[c_idx])
        f1s.append(f1)
        eces.append(ece)

    w_arr = np.asarray(valid_weights, dtype=np.float64)
    w_norm = w_arr / (np.sum(w_arr) + 1e-9)

    return {
        "macro_auroc": float(np.mean(aurocs)) if aurocs else float("nan"),
        "weighted_auroc": float(np.sum(np.asarray(aurocs) * w_norm)) if aurocs else float("nan"),
        "macro_prauc": float(np.mean(praucs)) if praucs else float("nan"),
        "weighted_prauc": float(np.sum(np.asarray(praucs) * w_norm)) if praucs else float("nan"),
        "macro_f1": float(np.mean(f1s)),
        "weighted_f1": float(np.sum(np.asarray(f1s) * (supports / total_support))),
        "macro_ece": float(np.mean(eces)),
        "per_class": per_class,
    }


def save_reliability_diagram(
    metrics_by_model: dict[str, dict[str, Any]],
    out_path: Path,
) -> Path:
    """Plot and save reliability diagrams comparing models across the 5 superclasses."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, len(SUPERCLASSES), figsize=(18, 3.8), sharey=True)
    for idx, cls_name in enumerate(SUPERCLASSES):
        ax = axes[idx]
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect")
        for model_name, metrics in metrics_by_model.items():
            rel = metrics["per_class"][cls_name]["reliability"]
            confs = np.asarray(rel["bin_confs"])
            accs = np.asarray(rel["bin_accs"])
            counts = np.asarray(rel["bin_counts"])
            mask = counts > 0
            ece_val = metrics["per_class"][cls_name]["ece"]
            ax.plot(confs[mask], accs[mask], marker="o", linewidth=1.8, label=f"{model_name} (ECE={ece_val:.3f})")

        ax.set_title(cls_name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Confidence")
        if idx == 0:
            ax.set_ylabel("Empirical Accuracy")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, loc="upper left")

    fig.suptitle("Reliability Diagrams Across PTB-XL Superclasses", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
