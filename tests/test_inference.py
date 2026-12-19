"""Unit tests for model output shapes, Grad-CAM, OOD detection, and inference latency."""

import time

import numpy as np

from src.config import LEADS, NUM_CLASSES, SIGNAL_LENGTH
from src.data.preprocessing import preprocess_signals
from src.data.synthetic import generate_ood_signal, generate_single_ecg
from src.evaluation.explainability import compute_gradcam_1d, compute_lead_attribution
from src.features.extract import extract_record_features
from src.models.baseline import TabularECGBaseline
from src.models.resnet1d import ECGResNet1D, predict_with_uncertainty_and_ood


def test_resnet_inference_and_explainability_shapes():
    model = ECGResNet1D()
    sig = preprocess_signals(generate_single_ecg(["MI"], seed=11))

    res = predict_with_uncertainty_and_ood(model, sig, n_mc=5)
    assert res.probs.shape == (1, NUM_CLASSES)
    assert res.uncertainty.shape == (1, NUM_CLASSES)
    assert np.all((res.probs >= 0.0) & (res.probs <= 1.0))
    assert np.all(res.uncertainty >= 0.0)

    cam = compute_gradcam_1d(model, sig, class_idx=1)
    assert cam.shape == (SIGNAL_LENGTH,)
    assert float(cam.min()) >= 0.0 and float(cam.max()) <= 1.0

    lead_attr = compute_lead_attribution(model, sig, class_idx=1)
    assert set(lead_attr.keys()) == set(LEADS)
    assert abs(sum(lead_attr.values()) - 1.0) < 1e-4


def test_ood_flags_flatline_signal():
    model = ECGResNet1D()
    flat = generate_ood_signal("flatline", seed=5)
    proc = preprocess_signals(flat)
    res = predict_with_uncertainty_and_ood(model, proc, raw_signals=flat, n_mc=4)
    assert bool(res.is_ood[0]) is True
    assert len(res.ood_reasons[0]) >= 1


def test_single_record_inference_latency():
    model = ECGResNet1D()
    sig = generate_single_ecg(["NORM"], seed=9)

    # Fit tiny baseline for end-to-end latency check
    feats, names = extract_record_features(sig, age=55.0, sex=1.0)
    X_tiny = np.tile(feats, (20, 1)) + np.random.default_rng(0).normal(0, 0.01, size=(20, len(feats)))
    y_tiny = np.random.default_rng(0).integers(0, 2, size=(20, NUM_CLASSES))
    baseline = TabularECGBaseline(backend="logreg").fit(X_tiny, y_tiny, feature_names=names)

    t0 = time.perf_counter()
    proc = preprocess_signals(sig)
    _ = predict_with_uncertainty_and_ood(model, proc, raw_signals=sig, n_mc=5)
    _ = compute_gradcam_1d(model, proc, class_idx=0)
    f_vec, _ = extract_record_features(proc, age=55.0, sex=1.0)
    _ = baseline.predict_proba(f_vec.reshape(1, -1))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert elapsed_ms < 1000.0, f"Single-record inference too slow: {elapsed_ms:.1f} ms"
