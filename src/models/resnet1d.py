"""1D ResNet for 12-lead ECG multi-label risk estimation with MC-Dropout & OOD scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import NUM_CLASSES, NUM_LEADS


class ResBlock1D(nn.Module):
    """1D Residual block with optional stride downsampling and dropout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        stride: int = 1,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(p=dropout)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = F.relu(out + self.shortcut(x))
        return out


class ECGResNet1D(nn.Module):
    """1D ResNet architecture for 12-lead ECG multi-label classification."""

    def __init__(
        self,
        in_channels: int = NUM_LEADS,
        num_classes: int = NUM_CLASSES,
        base_channels: int = 48,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, base_channels, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
        )
        self.stage1 = ResBlock1D(base_channels, base_channels, kernel_size=9, stride=1, dropout=dropout)
        self.stage2 = ResBlock1D(base_channels, base_channels * 2, kernel_size=7, stride=2, dropout=dropout)
        self.stage3 = ResBlock1D(base_channels * 2, base_channels * 3, kernel_size=5, stride=2, dropout=dropout)
        self.stage4 = ResBlock1D(base_channels * 3, base_channels * 4, kernel_size=3, stride=2, dropout=dropout)

        feat_dim = base_channels * 4 * 2  # avg + max pooling
        self.head = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    @property
    def target_layer(self) -> nn.Module:
        """Final convolutional residual stage used for 1D Grad-CAM."""
        return self.stage4

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return pooled embedding and final conv feature map (B, C, T')."""
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        feat_map = self.stage4(h)
        avg_pool = feat_map.mean(dim=-1)
        max_pool = feat_map.amax(dim=-1)
        emb = torch.cat([avg_pool, max_pool], dim=-1)
        return emb, feat_map

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb, _ = self.forward_features(x)
        return self.head(emb)


@dataclass
class InferenceResult:
    """Structured prediction with MC-Dropout uncertainty and OOD flag."""

    probs: np.ndarray            # (B, 5) mean predicted probability
    uncertainty: np.ndarray      # (B, 5) predictive std across MC samples
    ood_score: np.ndarray        # (B,) normalized OOD score (higher = more anomalous)
    is_ood: np.ndarray           # (B,) boolean OOD flag
    ood_reasons: list[list[str]] # Human-readable reasons per sample


def _enable_mc_dropout(model: nn.Module) -> None:
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


@torch.no_grad()
def predict_with_uncertainty_and_ood(
    model: ECGResNet1D,
    signals: np.ndarray,
    raw_signals: Optional[np.ndarray] = None,
    device: str = "cpu",
    n_mc: int = 12,
    emb_mean: Optional[np.ndarray] = None,
    emb_std: Optional[np.ndarray] = None,
    ood_threshold: float = 3.0,
) -> InferenceResult:
    """Run MC-Dropout inference and compute signal-quality + embedding OOD flags."""
    arr = np.asarray(signals, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, ...]
    raw_arr = np.asarray(raw_signals, dtype=np.float32) if raw_signals is not None else arr
    if raw_arr.ndim == 2:
        raw_arr = raw_arr[None, ...]

    x = torch.from_numpy(arr).to(device)
    _enable_mc_dropout(model)

    mc_probs = []
    mc_embs = []
    for _ in range(max(n_mc, 1)):
        emb, _ = model.forward_features(x)
        logits = model.head(emb)
        mc_probs.append(torch.sigmoid(logits).cpu().numpy())
        mc_embs.append(emb.cpu().numpy())

    model.eval()
    mc_probs_arr = np.stack(mc_probs, axis=0)  # (M, B, 5)
    mean_probs = mc_probs_arr.mean(axis=0)
    std_probs = mc_probs_arr.std(axis=0)
    mean_emb = np.mean(mc_embs, axis=0)

    b = arr.shape[0]
    ood_scores = np.zeros(b, dtype=np.float32)
    is_ood = np.zeros(b, dtype=bool)
    reasons_list: list[list[str]] = []

    for i in range(b):
        reasons: list[str] = []
        score = 0.0

        # 1) Signal quality / flatline / extreme amplitude check on raw signal
        lead_stds = np.std(raw_arr[i], axis=-1)
        flat_leads = int(np.sum(lead_stds < 1e-3))
        if flat_leads >= 3:
            reasons.append(f"{flat_leads}/12 flatline leads detected")
            score += 2.5

        max_abs = float(np.max(np.abs(raw_arr[i])))
        if max_abs > 10.0:
            reasons.append(f"Extreme signal amplitude ({max_abs:.1f} mV)")
            score += 2.0

        # 2) High-frequency noise dominance check (>20 Hz energy ratio)
        fft_pow = np.abs(np.fft.rfft(raw_arr[i], axis=-1)) ** 2
        n_freqs = fft_pow.shape[-1]
        hf_ratio = float(np.sum(fft_pow[:, n_freqs // 2 :]) / (np.sum(fft_pow) + 1e-9))
        if hf_ratio > 0.45:
            reasons.append(f"Excessive high-frequency noise ({hf_ratio:.0%} energy)")
            score += 2.2

        # 3) Embedding z-distance from training distribution
        if emb_mean is not None and emb_std is not None:
            z_dist = float(np.mean(np.abs(mean_emb[i] - emb_mean) / (emb_std + 1e-6)))
            score = max(score, z_dist)
            if z_dist > ood_threshold:
                reasons.append(f"Latent embedding shift (z={z_dist:.2f})")

        # 4) High MC-Dropout epistemic uncertainty
        max_unc = float(np.max(std_probs[i]))
        if max_unc > 0.16:
            reasons.append(f"High epistemic uncertainty (std={max_unc:.2f})")
            score += 1.0

        ood_scores[i] = score
        is_ood[i] = bool(score >= ood_threshold or len(reasons) > 0 and score >= 2.0)
        reasons_list.append(reasons)

    return InferenceResult(
        probs=mean_probs,
        uncertainty=std_probs,
        ood_score=ood_scores,
        is_ood=is_ood,
        ood_reasons=reasons_list,
    )
