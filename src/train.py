"""End-to-end training, calibration, and evaluation pipeline for PTB-XL."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import ARTIFACTS_DIR, DATA_DIR, DEFAULT_FS, RANDOM_SEED, SUPERCLASSES
from src.data.download import load_ptbxl_data, verify_ptbxl_dataset
from src.data.preprocessing import preprocess_signals
from src.data.splits import make_strat_fold_splits
from src.data.synthetic import generate_synthetic_dataset
from src.evaluation.metrics import evaluate_multilabel, save_reliability_diagram, tune_thresholds
from src.features.extract import extract_feature_matrix
from src.models.baseline import TabularECGBaseline
from src.models.resnet1d import ECGResNet1D

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def set_seed(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _predict_resnet_probs(model: ECGResNet1D, signals: np.ndarray, device: str, batch_size: int = 128) -> np.ndarray:
    model.eval()
    probs_list = []
    with torch.no_grad():
        for start in range(0, len(signals), batch_size):
            xb = torch.from_numpy(signals[start : start + batch_size]).to(device)
            logits = model(xb)
            probs_list.append(torch.sigmoid(logits).cpu().numpy())
    return np.vstack(probs_list)


def _compute_embedding_stats(model: ECGResNet1D, signals: np.ndarray, device: str, batch_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    embs = []
    with torch.no_grad():
        for start in range(0, len(signals), batch_size):
            xb = torch.from_numpy(signals[start : start + batch_size]).to(device)
            emb, _ = model.forward_features(xb)
            embs.append(emb.cpu().numpy())
    all_embs = np.vstack(embs)
    return all_embs.mean(axis=0).astype(np.float32), all_embs.std(axis=0).astype(np.float32)


def train_and_evaluate(
    data_source: Literal["auto", "ptbxl", "synthetic"] = "auto",
    data_dir: Path = DATA_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    n_synthetic: int = 1200,
    max_ptbxl_records: int | None = None,
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = RANDOM_SEED,
) -> dict:
    """Run leakage-free training, threshold tuning, and evaluation for both models."""
    set_seed(seed)
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    use_ptbxl = data_source == "ptbxl" or (
        data_source == "auto" and verify_ptbxl_dataset(data_dir, DEFAULT_FS)
    )

    if use_ptbxl:
        logger.info("Loading real PTB-XL dataset from %s...", data_dir)
        raw_signals, targets, metadata = load_ptbxl_data(
            data_dir=data_dir, sampling_rate=DEFAULT_FS, max_records=max_ptbxl_records
        )
        source_label = "ptb-xl"
    else:
        logger.info("PTB-XL not found locally; generating %d synthetic 12-lead ECGs...", n_synthetic)
        raw_signals, targets, metadata = generate_synthetic_dataset(
            n_records=n_synthetic, fs=DEFAULT_FS, seed=seed
        )
        source_label = "synthetic"

    # Leakage-free patient-disjoint split (folds 1-8 train, 9 val, 10 test)
    splits = make_strat_fold_splits(metadata)
    logger.info(
        "Splits (patient-disjoint) | train=%d, val=%d, test=%d",
        len(splits.train), len(splits.val), len(splits.test),
    )

    # Preprocess waveforms
    proc_signals = preprocess_signals(raw_signals, fs=DEFAULT_FS, apply_bandpass=True, apply_normalization=True)

    X_train_sig, y_train = proc_signals[splits.train], targets[splits.train]
    X_val_sig, y_val = proc_signals[splits.val], targets[splits.val]
    X_test_sig, y_test = proc_signals[splits.test], targets[splits.test]

    # 1. Classical ML Baseline (LightGBM on time/freq/demographic features)
    logger.info("Extracting tabular features for classical ML baseline...")
    X_tab, feat_names = extract_feature_matrix(proc_signals, metadata=metadata, fs=DEFAULT_FS)
    X_train_tab, X_val_tab, X_test_tab = X_tab[splits.train], X_tab[splits.val], X_tab[splits.test]

    baseline = TabularECGBaseline(backend="lightgbm", seed=seed)
    baseline.fit(X_train_tab, y_train, feature_names=feat_names)
    val_probs_base = baseline.predict_proba(X_val_tab)
    test_probs_base = baseline.predict_proba(X_test_tab)
    thresh_base = tune_thresholds(y_val, val_probs_base)
    metrics_base = evaluate_multilabel(y_test, test_probs_base, thresholds=thresh_base)
    baseline.save(artifacts_dir / "baseline_lgbm.joblib")
    logger.info(
        "Baseline LightGBM Test | Macro AUROC=%.4f, PR-AUC=%.4f, F1=%.4f, ECE=%.4f",
        metrics_base["macro_auroc"], metrics_base["macro_prauc"], metrics_base["macro_f1"], metrics_base["macro_ece"],
    )

    # 2. Deep Learning 1D ResNet
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Training 1D ResNet on device=%s for %d epochs...", device, epochs)

    pos_counts = np.maximum(y_train.sum(axis=0), 1.0)
    neg_counts = np.maximum(len(y_train) - pos_counts, 1.0)
    pos_weight = torch.tensor(np.clip(neg_counts / pos_counts, 1.0, 10.0), dtype=torch.float32, device=device)

    model = ECGResNet1D().to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train_sig), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )

    best_val_auroc = -1.0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
        scheduler.step()

        val_probs = _predict_resnet_probs(model, X_val_sig, device=device)
        val_metrics = evaluate_multilabel(y_val, val_probs)
        val_auroc = val_metrics["macro_auroc"]
        if np.isnan(val_auroc):
            val_auroc = 0.0
        if val_auroc >= best_val_auroc:
            best_val_auroc = val_auroc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            logger.info(
                "Epoch %02d/%02d | train_loss=%.4f | val_macro_auroc=%.4f",
                epoch, epochs, total_loss / len(X_train_sig), val_auroc,
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    val_probs_cnn = _predict_resnet_probs(model, X_val_sig, device=device)
    test_probs_cnn = _predict_resnet_probs(model, X_test_sig, device=device)
    thresh_cnn = tune_thresholds(y_val, val_probs_cnn)
    metrics_cnn = evaluate_multilabel(y_test, test_probs_cnn, thresholds=thresh_cnn)

    emb_mean, emb_std = _compute_embedding_stats(model, X_train_sig, device=device)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "thresholds": thresh_cnn,
            "emb_mean": emb_mean,
            "emb_std": emb_std,
            "data_source": source_label,
        },
        artifacts_dir / "resnet1d.pt",
    )
    logger.info(
        "1D ResNet Test        | Macro AUROC=%.4f, PR-AUC=%.4f, F1=%.4f, ECE=%.4f",
        metrics_cnn["macro_auroc"], metrics_cnn["macro_prauc"], metrics_cnn["macro_f1"], metrics_cnn["macro_ece"],
    )

    # Save reliability diagram & metrics JSON
    save_reliability_diagram(
        {"LightGBM": metrics_base, "1D ResNet": metrics_cnn},
        artifacts_dir / "reliability_diagrams.png",
    )

    summary = {
        "data_source": source_label,
        "splits": {
            "train_records": int(len(splits.train)),
            "val_records": int(len(splits.val)),
            "test_records": int(len(splits.test)),
        },
        "superclasses": SUPERCLASSES,
        "baseline_lgbm": metrics_base,
        "resnet1d": metrics_cnn,
    }
    with open(artifacts_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save up to 25 held-out test records for instant demo UI loading
    n_save = min(25, len(splits.test))
    test_meta = metadata.iloc[splits.test[:n_save]]
    np.savez(
        artifacts_dir / "test_samples.npz",
        raw_signals=raw_signals[splits.test[:n_save]],
        targets=y_test[:n_save],
        ecg_ids=test_meta.index.to_numpy(),
        ages=test_meta["age"].fillna(60.0).to_numpy(dtype=np.float32),
        sexes=test_meta["sex"].fillna(0).to_numpy(dtype=np.float32),
        labels=np.array([",".join(x) for x in test_meta["diagnostic_superclass"]], dtype=object),
    )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate PTB-XL ECG models.")
    parser.add_argument("--data-source", choices=["auto", "ptbxl", "synthetic"], default="auto")
    parser.add_argument("--n-synthetic", type=int, default=1200)
    parser.add_argument("--max-ptbxl-records", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    train_and_evaluate(
        data_source=args.data_source,
        n_synthetic=args.n_synthetic,
        max_ptbxl_records=args.max_ptbxl_records,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
