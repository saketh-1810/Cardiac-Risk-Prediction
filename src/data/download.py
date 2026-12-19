"""PhysioNet PTB-XL dataset download, verification, and SCP-code mapping."""

from __future__ import annotations

import ast
import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from src.config import DATA_DIR, DEFAULT_FS, SIGNAL_LENGTH, SUPERCLASSES

logger = logging.getLogger(__name__)


def download_ptbxl(
    data_dir: Path = DATA_DIR,
    sampling_rate: int = DEFAULT_FS,
    max_records: int | None = None,
) -> Path:
    """Download PTB-XL metadata and waveform records from PhysioNet using wfdb.

    Args:
        data_dir: Destination directory for PTB-XL files.
        sampling_rate: 100 (records100) or 500 (records500).
        max_records: Optional cap on number of waveform records to download.

    Returns:
        Path to the populated PTB-XL directory.
    """
    import urllib.request
    import wfdb

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    base_url = "https://physionet.org/files/ptb-xl/1.0.3/"
    for meta_file in ("ptbxl_database.csv", "scp_statements.csv"):
        dest = data_dir / meta_file
        if not dest.exists():
            logger.info("Downloading %s...", meta_file)
            urllib.request.urlretrieve(f"{base_url}{meta_file}", dest)

    db_df = pd.read_csv(data_dir / "ptbxl_database.csv", index_col="ecg_id")
    col = "filename_lr" if sampling_rate == 100 else "filename_hr"
    records = db_df[col].tolist()
    if max_records is not None:
        records = records[:max_records]

    logger.info("Downloading %d WFDB records to %s...", len(records), data_dir)
    for rel_path in records:
        hea_path = data_dir / f"{rel_path}.hea"
        dat_path = data_dir / f"{rel_path}.dat"
        if hea_path.exists() and dat_path.exists():
            continue
        hea_path.parent.mkdir(parents=True, exist_ok=True)
        rec_dir = str(Path(rel_path).parent).replace("\\", "/")
        rec_name = Path(rel_path).name
        wfdb.dl_files(
            db=f"ptb-xl/1.0.3/{rec_dir}",
            dl_dir=str(hea_path.parent),
            files=[f"{rec_name}.hea", f"{rec_name}.dat"],
        )

    return data_dir


def verify_ptbxl_dataset(data_dir: Path = DATA_DIR, sampling_rate: int = DEFAULT_FS) -> bool:
    """Check whether PTB-XL metadata and at least one waveform record exist locally."""
    data_dir = Path(data_dir)
    db_path = data_dir / "ptbxl_database.csv"
    scp_path = data_dir / "scp_statements.csv"
    if not (db_path.exists() and scp_path.exists()):
        return False

    df = pd.read_csv(db_path, nrows=5)
    col = "filename_lr" if sampling_rate == 100 else "filename_hr"
    if col not in df.columns or df.empty:
        return False

    first_rec = data_dir / f"{df[col].iloc[0]}.hea"
    return first_rec.exists()


def load_scp_aggregation_map(scp_statements_path: Path) -> dict[str, str]:
    """Build mapping from individual SCP code -> diagnostic superclass."""
    agg_df = pd.read_csv(scp_statements_path, index_col=0)
    agg_df = agg_df[agg_df["diagnostic"] == 1]
    mapping: dict[str, str] = {}
    for code, row in agg_df.iterrows():
        diag_class = row.get("diagnostic_class")
        if isinstance(diag_class, str) and diag_class in SUPERCLASSES:
            mapping[str(code)] = diag_class
    return mapping


def map_scp_codes_to_superclasses(
    scp_series: pd.Series,
    scp_map: dict[str, str],
) -> Tuple[list[list[str]], np.ndarray]:
    """Map raw PTB-XL `scp_codes` strings/dicts to 5-class multi-hot targets.

    Args:
        scp_series: Series of dict-like strings (e.g. "{'NORM': 100.0, 'SR': 0.0}").
        scp_map: Mapping from SCP code to diagnostic superclass.

    Returns:
        Tuple of (list of superclass lists per record, binary array of shape (N, 5)).
    """
    class_to_idx = {c: i for i, c in enumerate(SUPERCLASSES)}
    y = np.zeros((len(scp_series), len(SUPERCLASSES)), dtype=np.float32)
    labels_list: list[list[str]] = []

    for row_idx, raw in enumerate(scp_series):
        if isinstance(raw, str):
            codes_dict = ast.literal_eval(raw)
        elif isinstance(raw, dict):
            codes_dict = raw
        else:
            codes_dict = {}

        superclasses = sorted(
            {scp_map[k] for k in codes_dict.keys() if k in scp_map}
        )
        labels_list.append(superclasses)
        for cls_name in superclasses:
            y[row_idx, class_to_idx[cls_name]] = 1.0

    return labels_list, y


def load_ptbxl_data(
    data_dir: Path = DATA_DIR,
    sampling_rate: int = DEFAULT_FS,
    max_records: int | None = None,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load PTB-XL waveforms, 5-superclass multi-hot labels, and metadata.

    Only records that have at least one valid diagnostic superclass and existing
    WFDB files are included.

    Returns:
        signals: float32 array of shape (N, 12, SIGNAL_LENGTH)
        targets: float32 array of shape (N, 5)
        metadata: DataFrame with patient_id, strat_fold, age, sex, diagnostic_superclass
    """
    import wfdb

    data_dir = Path(data_dir)
    df = pd.read_csv(data_dir / "ptbxl_database.csv", index_col="ecg_id")
    scp_map = load_scp_aggregation_map(data_dir / "scp_statements.csv")

    superclasses_col, y_all = map_scp_codes_to_superclasses(df["scp_codes"], scp_map)
    df = df.copy()
    df["diagnostic_superclass"] = superclasses_col

    # Keep records with >= 1 diagnostic superclass
    valid_mask = y_all.sum(axis=1) > 0
    df = df.loc[valid_mask].copy()
    y_all = y_all[valid_mask]

    col = "filename_lr" if sampling_rate == 100 else "filename_hr"
    if max_records is not None:
        df = df.iloc[:max_records].copy()
        y_all = y_all[:max_records]

    signals_list = []
    keep_indices = []
    for i, (ecg_id, row) in enumerate(df.iterrows()):
        rec_path = data_dir / str(row[col])
        if not Path(f"{rec_path}.hea").exists():
            continue
        sig, _ = wfdb.rdsamp(str(rec_path))
        # sig has shape (T, 12); transpose to (12, T) and pad/truncate to SIGNAL_LENGTH
        sig_ct = sig.T.astype(np.float32)
        if sig_ct.shape[1] >= SIGNAL_LENGTH:
            sig_ct = sig_ct[:, :SIGNAL_LENGTH]
        else:
            pad = np.zeros((sig_ct.shape[0], SIGNAL_LENGTH - sig_ct.shape[1]), dtype=np.float32)
            sig_ct = np.concatenate([sig_ct, pad], axis=1)
        signals_list.append(sig_ct)
        keep_indices.append(i)

    if not signals_list:
        raise FileNotFoundError(
            f"No readable WFDB records found under {data_dir}. "
            "Run download_ptbxl() or use synthetic fallback."
        )

    signals = np.stack(signals_list, axis=0)
    targets = y_all[keep_indices]
    metadata = df.iloc[keep_indices].copy()
    return signals, targets, metadata
