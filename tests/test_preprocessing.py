"""Unit tests for signal preprocessing, filtering, and noise injection."""

import numpy as np

from src.config import DEFAULT_FS, SIGNAL_LENGTH
from src.data.preprocessing import (
    NoiseConfig,
    bandpass_filter,
    normalize_signals,
    preprocess_signals,
)
from src.data.synthetic import generate_single_ecg


def test_preprocess_shapes_single_and_batch():
    single = generate_single_ecg(["NORM"], seed=1)
    assert single.shape == (12, SIGNAL_LENGTH)

    out_single = preprocess_signals(single)
    assert out_single.shape == (12, SIGNAL_LENGTH)
    assert out_single.dtype == np.float32
    assert np.all(np.isfinite(out_single))

    batch = np.stack([single, generate_single_ecg(["MI"], seed=2)], axis=0)
    out_batch = preprocess_signals(batch)
    assert out_batch.shape == (2, 12, SIGNAL_LENGTH)
    assert np.all(np.isfinite(out_batch))


def test_bandpass_attenuates_baseline_wander():
    t = np.arange(SIGNAL_LENGTH, dtype=np.float32) / float(DEFAULT_FS)
    drift = 2.0 * np.sin(2 * np.pi * 0.15 * t)  # 0.15 Hz drift
    sig = np.tile(drift, (12, 1))
    filtered = bandpass_filter(sig, fs=DEFAULT_FS, lowcut=0.5, highcut=40.0)
    assert np.std(filtered) < 0.25 * np.std(sig)


def test_normalization_handles_flatline_leads():
    sig = generate_single_ecg(["STTC"], seed=3)
    sig[0] = 0.0  # Flatline lead I
    normed = normalize_signals(sig)
    assert np.allclose(normed[0], 0.0)
    assert abs(float(np.mean(normed[1]))) < 1e-4
    assert abs(float(np.std(normed[1])) - 1.0) < 1e-2


def test_noise_injection_changes_signal():
    sig = generate_single_ecg(["CD"], seed=4)
    cfg = NoiseConfig(baseline_wander_amp=0.5, powerline_amp=0.2, emg_noise_std=0.2)
    noisy = preprocess_signals(sig, apply_bandpass=False, apply_normalization=False, noise_config=cfg, seed=42)
    assert noisy.shape == sig.shape
    assert np.mean(np.abs(noisy - sig)) > 0.1
