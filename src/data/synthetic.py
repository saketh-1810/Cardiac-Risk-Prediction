"""Synthetic 12-lead ECG generator for fallback training, testing, and demo UI."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd

from src.config import DEFAULT_FS, RANDOM_SEED, SIGNAL_LENGTH, SUPERCLASSES


def _gaussian(t: np.ndarray, center: float, width: float) -> np.ndarray:
    return np.exp(-0.5 * ((t - center) / max(width, 1e-4)) ** 2)


def generate_single_ecg(
    superclasses: list[str],
    fs: int = DEFAULT_FS,
    length: int = SIGNAL_LENGTH,
    heart_rate_bpm: Optional[float] = None,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Synthesize a physiologically plausible 12-lead ECG for given superclasses.

    Leads order: [I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6]
    Returns float32 array of shape (12, length) in approximate millivolts.
    """
    rng = np.random.default_rng(seed)
    if heart_rate_bpm is None:
        if "MI" in superclasses:
            hr = rng.uniform(72, 108)
        elif "CD" in superclasses:
            hr = rng.uniform(52, 85)
        else:
            hr = rng.uniform(60, 92)
    else:
        hr = float(heart_rate_bpm)

    rr_sec = 60.0 / hr
    duration_sec = length / float(fs)
    t = np.arange(length, dtype=np.float64) / float(fs)

    # Beat times with subtle sinus arrhythmia
    beat_times = []
    cur = rng.uniform(0.15, 0.45)
    while cur < duration_sec + 0.3:
        beat_times.append(cur)
        cur += rr_sec * rng.uniform(0.96, 1.04)

    # Base waveform template along lead II axis & precordial axis
    is_mi = "MI" in superclasses
    is_sttc = "STTC" in superclasses
    is_cd = "CD" in superclasses
    is_hyp = "HYP" in superclasses

    qrs_width = 0.048 if is_cd else 0.022
    pr_offset = -0.21 if is_cd else -0.16
    r_amp_scale = 1.65 if is_hyp else 1.0

    # Construct 3 orthogonal-ish basis components: Lead I, Lead II, Precordial V1..V6
    lead_i = np.zeros(length, dtype=np.float64)
    lead_ii = np.zeros(length, dtype=np.float64)
    precordial = np.zeros((6, length), dtype=np.float64)

    # Precordial R/S progression factors for V1..V6
    v_r_weights = np.array([0.25, 0.45, 0.75, 1.05, 1.25, 1.15]) * r_amp_scale
    v_s_weights = np.array([1.15, 0.95, 0.55, 0.25, 0.12, 0.08]) * (1.55 if is_hyp else 1.0)

    for bt in beat_times:
        # P wave
        p_wave = 0.14 * _gaussian(t, bt + pr_offset, 0.028)
        lead_i += 0.7 * p_wave
        lead_ii += p_wave

        # Q, R, S waves
        q_amp = -0.35 if is_mi else -0.09
        q_wave = q_amp * _gaussian(t, bt - 0.032, 0.012)
        r_wave = (1.15 * r_amp_scale) * _gaussian(t, bt, qrs_width)
        s_wave = -0.22 * _gaussian(t, bt + 0.035 + (0.02 if is_cd else 0.0), qrs_width * 0.9)

        # CD notched R' wave
        r_prime = 0.45 * _gaussian(t, bt + 0.055, 0.020) if is_cd else 0.0

        # ST segment & T wave modulation
        st_shift = 0.0
        t_amp = 0.28
        if is_mi:
            st_shift += 0.26 * _gaussian(t, bt + 0.11, 0.055)
            t_amp = -0.18
        elif is_sttc:
            st_shift -= 0.18 * _gaussian(t, bt + 0.11, 0.055)
            t_amp = -0.22
        elif is_hyp:
            st_shift -= 0.10 * _gaussian(t, bt + 0.10, 0.05)
            t_amp = -0.10

        t_wave = t_amp * _gaussian(t, bt + 0.25, 0.055)

        lead_i += 0.75 * (q_wave + r_wave + s_wave + r_prime) + 0.6 * st_shift + 0.7 * t_wave
        lead_ii += (q_wave + r_wave + s_wave + r_prime) + st_shift + t_wave

        for v_idx in range(6):
            # Anterior MI affects V1-V4 strongly
            ant_st = (0.34 if (is_mi and v_idx <= 3) else 0.0) * _gaussian(t, bt + 0.11, 0.055)
            v_q = (-0.42 if (is_mi and v_idx <= 3) else -0.05) * _gaussian(t, bt - 0.032, 0.012)
            v_r = v_r_weights[v_idx] * _gaussian(t, bt, qrs_width)
            v_s = -v_s_weights[v_idx] * _gaussian(t, bt + 0.032 + (0.02 if is_cd else 0.0), qrs_width)
            v_rp = (0.55 if (is_cd and v_idx in (0, 1, 4, 5)) else 0.0) * _gaussian(t, bt + 0.058, 0.022)
            v_st = st_shift * (0.8 if v_idx >= 2 else 0.4) + ant_st
            v_t = (t_amp * (0.9 if v_idx >= 2 else 0.35)) * _gaussian(t, bt + 0.25, 0.055)
            precordial[v_idx] += (0.5 * p_wave if v_idx == 0 else 0.2 * p_wave) + v_q + v_r + v_s + v_rp + v_st + v_t

    # Einthoven & Goldberger limb lead relationships
    lead_iii = lead_ii - lead_i
    lead_avr = -0.5 * (lead_i + lead_ii)
    lead_avl = lead_i - 0.5 * lead_ii
    lead_avf = lead_ii - 0.5 * lead_i

    ecg = np.vstack([
        lead_i,
        lead_ii,
        lead_iii,
        lead_avr,
        lead_avl,
        lead_avf,
        precordial,
    ])
    # Add subtle physiological sensor noise
    ecg += rng.normal(0.0, 0.015, size=ecg.shape)
    return ecg.astype(np.float32)


def generate_synthetic_dataset(
    n_records: int = 1200,
    fs: int = DEFAULT_FS,
    length: int = SIGNAL_LENGTH,
    seed: int = RANDOM_SEED,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Generate a patient-disjoint synthetic 12-lead ECG dataset mimicking PTB-XL.

    Assigns ~1.25 records per patient and groups patients into strat_fold 1..10
    so there is zero patient_id leakage across folds.
    """
    rng = np.random.default_rng(seed)

    # Create patient pool and assign each patient to one strat_fold (1..10)
    n_patients = max(int(n_records * 0.82), 50)
    patient_ids = np.arange(10000, 10000 + n_patients)
    # Proportional fold assignment: 80% folds 1-8, 10% fold 9, 10% fold 10
    fold_probs = [0.10] * 10
    patient_folds = rng.choice(np.arange(1, 11), size=n_patients, p=fold_probs)
    # Ensure every fold 1..10 has at least a few patients
    for f in range(1, 11):
        if not np.any(patient_folds == f):
            patient_folds[f - 1] = f

    chosen_p_idx = rng.integers(0, n_patients, size=n_records)
    # Ensure each fold is represented in records
    for f in range(1, 11):
        p_in_f = np.where(patient_folds == f)[0][0]
        chosen_p_idx[f - 1] = p_in_f

    # Class distribution roughly inspired by PTB-XL
    label_combos = [
        (["NORM"], 0.42),
        (["MI"], 0.16),
        (["STTC"], 0.14),
        (["CD"], 0.11),
        (["HYP"], 0.06),
        (["MI", "STTC"], 0.05),
        (["CD", "HYP"], 0.03),
        (["MI", "CD"], 0.03),
    ]
    combo_labels = [c[0] for c in label_combos]
    combo_probs = [c[1] for c in label_combos]

    class_to_idx = {c: i for i, c in enumerate(SUPERCLASSES)}
    signals = np.zeros((n_records, 12, length), dtype=np.float32)
    targets = np.zeros((n_records, len(SUPERCLASSES)), dtype=np.float32)
    rows = []

    for i in range(n_records):
        p_idx = chosen_p_idx[i]
        pid = int(patient_ids[p_idx])
        fold = int(patient_folds[p_idx])

        combo_idx = int(rng.choice(len(combo_labels), p=combo_probs))
        classes = combo_labels[combo_idx]
        for c in classes:
            targets[i, class_to_idx[c]] = 1.0

        # Demographics correlated subtly with pathology (realistic clinical prior)
        if "NORM" in classes:
            age = float(np.clip(rng.normal(48, 14), 18, 88))
        else:
            age = float(np.clip(rng.normal(64, 12), 25, 92))
        sex = int(rng.integers(0, 2))  # 0=female, 1=male

        signals[i] = generate_single_ecg(
            superclasses=classes,
            fs=fs,
            length=length,
            seed=int(seed + i * 17),
        )
        rows.append(
            {
                "ecg_id": i + 1,
                "patient_id": pid,
                "strat_fold": fold,
                "age": round(age, 1),
                "sex": sex,
                "diagnostic_superclass": classes,
                "scp_codes": str({c: 100.0 for c in classes}),
            }
        )

    metadata = pd.DataFrame(rows).set_index("ecg_id")
    return signals, targets, metadata


def generate_ood_signal(
    kind: str = "white_noise",
    fs: int = DEFAULT_FS,
    length: int = SIGNAL_LENGTH,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Generate an Out-of-Distribution (OOD) / corrupted signal for safety testing."""
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float32) / float(fs)
    if kind == "flatline":
        return rng.normal(0.0, 1e-4, size=(12, length)).astype(np.float32)
    if kind == "high_freq_burst":
        return (
            2.5 * np.sin(2 * np.pi * 37.0 * t)[None, :]
            + rng.normal(0.0, 1.5, size=(12, length))
        ).astype(np.float32)
    # Default: pure white noise
    return rng.normal(0.0, 2.0, size=(12, length)).astype(np.float32)
