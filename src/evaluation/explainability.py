"""Interpretability: 1D Grad-CAM, lead attribution, and tabular SHAP/feature importance."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from src.config import LEADS
from src.models.baseline import TabularECGBaseline
from src.models.resnet1d import ECGResNet1D


def compute_gradcam_1d(
    model: ECGResNet1D,
    signal: np.ndarray,
    class_idx: int,
    device: str = "cpu",
) -> np.ndarray:
    """Compute 1D Grad-CAM temporal importance map of shape (T,) normalized to [0, 1]."""
    arr = np.asarray(signal, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, ...]
    target_len = arr.shape[-1]

    model.eval()
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_module, _inp, out):
        activations.append(out)

    def bwd_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0])

    h1 = model.target_layer.register_forward_hook(fwd_hook)
    h2 = model.target_layer.register_full_backward_hook(bwd_hook)

    try:
        x = torch.from_numpy(arr).to(device)
        x.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        logits = model(x)
        score = logits[0, class_idx]
        score.backward()

        act = activations[0].detach()[0]   # (C, T')
        grad = gradients[0].detach()[0]    # (C, T')
        weights = grad.mean(dim=-1, keepdim=True)  # (C, 1)
        cam = torch.relu((weights * act).sum(dim=0))  # (T',)

        cam_up = F.interpolate(
            cam[None, None, :],
            size=target_len,
            mode="linear",
            align_corners=False,
        )[0, 0].cpu().numpy()

        cam_min, cam_max = float(cam_up.min()), float(cam_up.max())
        if cam_max - cam_min > 1e-8:
            cam_up = (cam_up - cam_min) / (cam_max - cam_min)
        else:
            cam_up = np.zeros(target_len, dtype=np.float32)
        return cam_up.astype(np.float32)
    finally:
        h1.remove()
        h2.remove()


def compute_lead_attribution(
    model: ECGResNet1D,
    signal: np.ndarray,
    class_idx: int,
    device: str = "cpu",
) -> dict[str, float]:
    """Compute normalized per-lead saliency attribution (Gradient x Input) summing to 1."""
    arr = np.asarray(signal, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, ...]

    model.eval()
    x = torch.from_numpy(arr).to(device)
    x.requires_grad_(True)
    model.zero_grad(set_to_none=True)
    logits = model(x)
    logits[0, class_idx].backward()

    grad_x_input = (x.grad.detach()[0] * x.detach()[0]).abs().sum(dim=-1).cpu().numpy()
    total = float(np.sum(grad_x_input)) + 1e-9
    scores = grad_x_input / total
    return {lead: float(scores[i]) for i, lead in enumerate(LEADS)}


def explain_tabular_record(
    baseline_model: TabularECGBaseline,
    feature_vector: np.ndarray,
    class_idx: int,
    top_k: int = 8,
) -> list[tuple[str, float, float]]:
    """Return top-k (feature_name, feature_value, attribution_score) for a record.

    Uses SHAP TreeExplainer when LightGBM + shap are available, otherwise falls
    back to model feature importances weighted by feature magnitude.
    """
    vec = np.asarray(feature_vector, dtype=np.float32).reshape(1, -1)
    vec_clean = baseline_model.imputer.transform(vec)
    names = baseline_model.feature_names or [f"f_{i}" for i in range(vec_clean.shape[1])]
    est = baseline_model.estimators[class_idx]

    shap_vals: Optional[np.ndarray] = None
    if baseline_model.backend == "lightgbm":
        try:
            import shap

            explainer = shap.TreeExplainer(est)
            sv = explainer.shap_values(vec_clean)
            if isinstance(sv, list):
                shap_vals = np.asarray(sv[-1][0], dtype=np.float32)
            else:
                arr = np.asarray(sv, dtype=np.float32)
                shap_vals = arr[0, :, -1] if arr.ndim == 3 else arr[0]
        except Exception:
            shap_vals = None

    if shap_vals is None:
        imps = baseline_model.get_feature_importances(class_idx=class_idx)
        shap_vals = imps * vec_clean[0]

    order = np.argsort(np.abs(shap_vals))[::-1][:top_k]
    return [(names[i], float(vec_clean[0, i]), float(shap_vals[i])) for i in order]
