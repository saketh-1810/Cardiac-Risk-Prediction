"""Unit tests for patient-disjoint strat_fold splitting and leakage checks."""

import numpy as np
import pandas as pd
import pytest

from src.data.splits import SplitIndices, make_strat_fold_splits, verify_no_patient_leakage
from src.data.synthetic import generate_synthetic_dataset


def test_synthetic_splits_are_patient_disjoint():
    _, _, metadata = generate_synthetic_dataset(n_records=200, seed=7)
    splits = make_strat_fold_splits(metadata)

    assert len(splits.train) > 0
    assert len(splits.val) > 0
    assert len(splits.test) > 0

    assert set(metadata.iloc[splits.train]["strat_fold"]).issubset(set(range(1, 9)))
    assert set(metadata.iloc[splits.val]["strat_fold"]) == {9}
    assert set(metadata.iloc[splits.test]["strat_fold"]) == {10}

    train_pids = set(metadata.iloc[splits.train]["patient_id"])
    val_pids = set(metadata.iloc[splits.val]["patient_id"])
    test_pids = set(metadata.iloc[splits.test]["patient_id"])

    assert len(train_pids & val_pids) == 0
    assert len(train_pids & test_pids) == 0
    assert len(val_pids & test_pids) == 0


def test_verify_no_patient_leakage_raises_on_overlap():
    df = pd.DataFrame(
        {
            "patient_id": [101, 102, 101, 103],
            "strat_fold": [1, 9, 10, 10],
        }
    )
    splits = SplitIndices(
        train=np.array([0]),
        val=np.array([1]),
        test=np.array([2, 3]),
    )
    with pytest.raises(ValueError, match="Patient leakage detected"):
        verify_no_patient_leakage(df, splits)
