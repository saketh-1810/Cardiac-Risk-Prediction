"""Leakage-free patient-disjoint dataset splitting based on PTB-XL strat_fold."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd

from src.config import TEST_FOLDS, TRAIN_FOLDS, VAL_FOLDS


@dataclass(frozen=True)
class SplitIndices:
    """Integer positional indices for train, validation, and test splits."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def verify_no_patient_leakage(
    metadata: pd.DataFrame,
    splits: SplitIndices,
    patient_col: str = "patient_id",
) -> None:
    """Assert zero patient_id overlap across train, validation, and test splits.

    Raises:
        ValueError: If any patient appears in more than one split or if a split is empty.
    """
    if patient_col not in metadata.columns:
        raise ValueError(f"Missing required column '{patient_col}' in metadata.")

    train_patients = set(metadata.iloc[splits.train][patient_col].dropna().tolist())
    val_patients = set(metadata.iloc[splits.val][patient_col].dropna().tolist())
    test_patients = set(metadata.iloc[splits.test][patient_col].dropna().tolist())

    tv_overlap = train_patients & val_patients
    tt_overlap = train_patients & test_patients
    vt_overlap = val_patients & test_patients

    if tv_overlap or tt_overlap or vt_overlap:
        raise ValueError(
            "Patient leakage detected across splits! "
            f"train∩val={len(tv_overlap)}, train∩test={len(tt_overlap)}, val∩test={len(vt_overlap)}"
        )


def make_strat_fold_splits(
    metadata: pd.DataFrame,
    train_folds: Tuple[int, ...] = TRAIN_FOLDS,
    val_folds: Tuple[int, ...] = VAL_FOLDS,
    test_folds: Tuple[int, ...] = TEST_FOLDS,
    fold_col: str = "strat_fold",
    patient_col: str = "patient_id",
) -> SplitIndices:
    """Create leakage-free train/val/test positional indices using PTB-XL strat_fold.

    Standard PTB-XL protocol:
        - Folds 1-8: Train
        - Fold 9:    Validation
        - Fold 10:   Test
    """
    if fold_col not in metadata.columns:
        raise ValueError(f"Missing required column '{fold_col}' in metadata.")

    folds = metadata[fold_col].to_numpy()
    train_idx = np.where(np.isin(folds, train_folds))[0]
    val_idx = np.where(np.isin(folds, val_folds))[0]
    test_idx = np.where(np.isin(folds, test_folds))[0]

    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        raise ValueError(
            f"Empty split encountered: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}"
        )

    splits = SplitIndices(train=train_idx, val=val_idx, test=test_idx)
    verify_no_patient_leakage(metadata, splits, patient_col=patient_col)
    return splits
