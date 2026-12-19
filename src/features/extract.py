"""Time-domain, frequency-domain, morphological, and demographic feature extraction."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import kurtosis, skew

from src.config import DEFAULT_FS, LEADS


def _safe_skew(x: np.ndarray) -> float:
    if np.std(x) < 1e-7:
        return 0.0
    val = float(skew(x))
    return 0.0 if np.isnan(val) else val


def _safe_kurtosis(x: np.ndarray) -> float:
    if np.std(x) < 1e-7:
        return 0.0
    val = float(kurtosis(x))
    return 0.0 if np.isnan(val) else val


def extract_record_features(
    signal: np.ndarray,
    age: Optional[float] = None,
    sex: Optional[float] = None,
    fs: int = DEFAULT_FS,
) -> Tuple[np.ndarray, list[str]]:
    """Extract engineered tabular features from a single (12, T) ECG record.

    Returns:
        (feature_vector, feature_names)
    """
    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim != 2 or sig.shape[0] != 12:
        raise ValueError(f"Expected shape (12, T), got {sig.shape}")

    t_len = sig.shape[1]
    freqs = np.fft.rfftfreq(t_len, d=1.0 / fs)
    low_mask = (freqs >= 0.5) & (freqs < 4.0)
    qrs_mask = (freqs >= 4.0) & (freqs < 18.0)
    high_mask = (freqs >= 18.0) & (freqs <= 40.0)

    feats: list[float] = []
    names: list[str] = []

    for idx, lead in enumerate(LEADS):
        x = sig[idx]
        std = float(np.std(x))
        p5, p95 = np.percentile(x, [5, 95])
        ptp = float(p95 - p5)
        rms = float(np.sqrt(np.mean(x ** 2)))
        zcr = float(np.mean(np.diff(np.signbit(x)) != 0))

        # Spectral power ratios
        psd = np.abs(np.fft.rfft(x)) ** 2
        total_pow = float(np.sum(psd)) + 1e-9
        low_ratio = float(np.sum(psd[low_mask]) / total_pow)
        qrs_ratio = float(np.sum(psd[qrs_mask]) / total_pow)
        high_ratio = float(np.sum(psd[high_mask]) / total_pow)

        feats.extend([
            std,
            float(np.min(x)),
            float(np.max(x)),
            ptp,
            rms,
            _safe_skew(x),
            _safe_kurtosis(x),
            zcr,
            low_ratio,
            qrs_ratio,
            high_ratio,
        ])
        names.extend([
            f"{lead}_std",
            f"{lead}_min",
            f"{lead}_max",
            f"{lead}_ptp90",
            f"{lead}_rms",
            f"{lead}_skew",
            f"{lead}_kurtosis",
            f"{lead}_zcr",
            f"{lead}_low_pow",
            f"{lead}_qrs_pow",
            f"{lead}_high_pow",
        ])

    # Cross-lead & rhythm features (Lead II + V5)
    lead_ii = sig[1]
    height_thresh = max(float(np.std(lead_ii)) * 1.2, 0.1)
    peaks, _ = find_peaks(lead_ii, distance=int(0.35 * fs), height=height_thresh)
    if len(peaks) >= 2:
        rr_sec = np.diff(peaks) / float(fs)
        hr_bpm = float(60.0 / np.clip(np.median(rr_sec), 0.25, 2.5))
        rr_std = float(np.std(rr_sec))
    else:
        hr_bpm = 72.0
        rr_std = 0.0

    # Sokolow-Lyon hypertrophy proxy: |min(V1)| + max(V5, V6)
    sokolow = float(abs(np.min(sig[6])) + max(np.max(sig[10]), np.max(sig[11])))
    # Anterior ST/T asymmetry proxy (V1-V4 RMS)
    ant_rms = float(np.mean(np.sqrt(np.mean(sig[6:10] ** 2, axis=1))))

    age_val = 60.0 if (age is None or np.isnan(age)) else float(age)
    sex_val = 0.5 if (sex is None or np.isnan(sex)) else float(sex)

    feats.extend([hr_bpm, rr_std, sokolow, ant_rms, age_val, sex_val])
    names.extend(["hr_bpm", "rr_std_sec", "sokolow_lyon_proxy", "anterior_v1_v4_rms", "age", "sex"])

    return np.asarray(feats, dtype=np.float32), names


def extract_feature_matrix(
    signals: np.ndarray,
    metadata: Optional[pd.DataFrame] = None,
    fs: int = DEFAULT_FS,
) -> Tuple[np.ndarray, list[str]]:
    """Extract feature matrix of shape (N, F) for a batch of (N, 12, T) signals."""
    n = signals.shape[0]
    ages = metadata["age"].to_numpy() if (metadata is not None and "age" in metadata.columns) else [None] * n
    sexes = metadata["sex"].to_numpy() if (metadata is not None and "sex" in metadata.columns) else [None] * n

    rows = []
    feat_names: list[str] = []
    for i in range(n):
        vec, feat_names = extract_record_features(
            signals[i],
            age=None if ages[i] is None else float(ages[i]),
            sex=None if sexes[i] is None else float(sexes[i]),
            fs=fs,
        )
        rows.append(vec)

    return np.vstack(rows).astype(np.float32), feat_names
