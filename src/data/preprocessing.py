"""Signal preprocessing, filtering, normalization, and wearable/motion noise injection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.signal import butter, sosfiltfilt

from src.config import BANDPASS_HIGH_HZ, BANDPASS_LOW_HZ, BANDPASS_ORDER, DEFAULT_FS


@dataclass(frozen=True)
class NoiseConfig:
    """Configuration for synthetic wearable/motion artifact injection."""

    baseline_wander_amp: float = 0.0   # mV amplitude of 0.25 Hz drift
    powerline_amp: float = 0.0         # mV amplitude of 50/60 Hz interference
    powerline_freq_hz: float = 50.0    # 50 Hz (EU/PTB-XL) or 60 Hz (US)
    emg_noise_std: float = 0.0         # mV std of high-frequency muscle/motion noise
    lead_dropout_prob: float = 0.0     # Probability of zeroing out a lead (electrode off)


def bandpass_filter(
    signals: np.ndarray,
    fs: int = DEFAULT_FS,
    lowcut: float = BANDPASS_LOW_HZ,
    highcut: float = BANDPASS_HIGH_HZ,
    order: int = BANDPASS_ORDER,
) -> np.ndarray:
    """Apply zero-phase Butterworth bandpass filter along the last (time) axis.

    Removes baseline wander (< lowcut Hz) and high-frequency artifacts (> highcut Hz).
    Supports shapes (C, T) or (N, C, T).
    """
    arr = np.asarray(signals, dtype=np.float64)
    nyq = 0.5 * fs
    low = max(lowcut / nyq, 1e-4)
    high = min(highcut / nyq, 0.99)
    if low >= high:
        raise ValueError(f"Invalid bandpass range ({lowcut}, {highcut}) for fs={fs}")

    sos = butter(order, [low, high], btype="bandpass", output="sos")
    filtered = sosfiltfilt(sos, arr, axis=-1)
    return filtered.astype(np.float32)


def remove_baseline_wander(
    signals: np.ndarray,
    fs: int = DEFAULT_FS,
    cutoff_hz: float = 0.5,
    order: int = 2,
) -> np.ndarray:
    """Apply zero-phase high-pass filter to remove baseline wander."""
    arr = np.asarray(signals, dtype=np.float64)
    nyq = 0.5 * fs
    wn = max(cutoff_hz / nyq, 1e-4)
    sos = butter(order, wn, btype="highpass", output="sos")
    return sosfiltfilt(sos, arr, axis=-1).astype(np.float32)


def normalize_signals(signals: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-lead z-score normalization along the time axis.

    Supports shapes (C, T) or (N, C, T). Flatline leads remain zeros.
    """
    arr = np.asarray(signals, dtype=np.float32)
    mean = np.mean(arr, axis=-1, keepdims=True)
    std = np.std(arr, axis=-1, keepdims=True)
    normed = np.where(std > eps, (arr - mean) / (std + eps), 0.0)
    return np.nan_to_num(normed, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def inject_noise(
    signals: np.ndarray,
    config: NoiseConfig,
    fs: int = DEFAULT_FS,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Inject realistic wearable/motion artifacts into 12-lead ECG signals.

    Supports shapes (C, T) or (N, C, T).
    """
    rng = np.random.default_rng(seed)
    arr = np.asarray(signals, dtype=np.float32).copy()
    is_single = arr.ndim == 2
    if is_single:
        arr = arr[None, ...]

    n, c, t = arr.shape
    time_axis = np.arange(t, dtype=np.float32) / float(fs)

    if config.baseline_wander_amp > 0:
        freqs = rng.uniform(0.15, 0.45, size=(n, c, 1)).astype(np.float32)
        phases = rng.uniform(0, 2 * np.pi, size=(n, c, 1)).astype(np.float32)
        drift = config.baseline_wander_amp * np.sin(
            2 * np.pi * freqs * time_axis[None, None, :] + phases
        )
        arr += drift.astype(np.float32)

    if config.powerline_amp > 0:
        pl_phase = rng.uniform(0, 2 * np.pi, size=(n, c, 1)).astype(np.float32)
        hum = config.powerline_amp * np.sin(
            2 * np.pi * config.powerline_freq_hz * time_axis[None, None, :] + pl_phase
        )
        arr += hum.astype(np.float32)

    if config.emg_noise_std > 0:
        emg = rng.normal(0.0, config.emg_noise_std, size=(n, c, t)).astype(np.float32)
        arr += emg

    if config.lead_dropout_prob > 0:
        keep_mask = rng.random(size=(n, c, 1)) >= config.lead_dropout_prob
        arr = arr * keep_mask.astype(np.float32)

    return arr[0] if is_single else arr


def preprocess_signals(
    signals: np.ndarray,
    fs: int = DEFAULT_FS,
    apply_bandpass: bool = True,
    apply_normalization: bool = True,
    noise_config: Optional[NoiseConfig] = None,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Full preprocessing pipeline: optional noise -> bandpass -> z-score norm."""
    out = np.asarray(signals, dtype=np.float32)
    if noise_config is not None:
        out = inject_noise(out, config=noise_config, fs=fs, seed=seed)
    if apply_bandpass:
        out = bandpass_filter(out, fs=fs)
    if apply_normalization:
        out = normalize_signals(out)
    return out.astype(np.float32)
