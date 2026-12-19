"""Interactive Streamlit Demo for PTB-XL 12-Lead ECG Risk Estimation & Interpretability."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import torch

from src.config import (
    ARTIFACTS_DIR,
    DEFAULT_FS,
    LEADS,
    SIGNAL_LENGTH,
    SUPERCLASSES,
    SUPERCLASS_DESCRIPTIONS,
)
from src.data.preprocessing import NoiseConfig, bandpass_filter, inject_noise, normalize_signals
from src.data.synthetic import generate_ood_signal, generate_single_ecg
from src.evaluation.explainability import (
    compute_gradcam_1d,
    compute_lead_attribution,
    explain_tabular_record,
)
from src.features.extract import extract_record_features
from src.models.baseline import TabularECGBaseline
from src.models.resnet1d import ECGResNet1D, predict_with_uncertainty_and_ood

st.set_page_config(
    page_title="PTB-XL 12-Lead ECG AI Demo",
    page_icon="🫀",
    layout="wide",
)


@st.cache_resource
def load_models(artifacts_dir: Path = ARTIFACTS_DIR):
    """Load trained 1D ResNet and LightGBM baseline if available."""
    resnet_path = artifacts_dir / "resnet1d.pt"
    baseline_path = artifacts_dir / "baseline_lgbm.joblib"

    resnet_model: Optional[ECGResNet1D] = None
    resnet_meta: dict = {}
    if resnet_path.exists():
        ckpt = torch.load(resnet_path, map_location="cpu", weights_only=False)
        resnet_model = ECGResNet1D()
        resnet_model.load_state_dict(ckpt["state_dict"])
        resnet_model.eval()
        resnet_meta = {
            "thresholds": ckpt.get("thresholds", np.full(5, 0.5)),
            "emb_mean": ckpt.get("emb_mean"),
            "emb_std": ckpt.get("emb_std"),
            "data_source": ckpt.get("data_source", "unknown"),
        }

    baseline_model: Optional[TabularECGBaseline] = None
    if baseline_path.exists():
        baseline_model = TabularECGBaseline.load(baseline_path)

    return resnet_model, resnet_meta, baseline_model


@st.cache_data
def load_test_samples(artifacts_dir: Path = ARTIFACTS_DIR):
    npz_path = artifacts_dir / "test_samples.npz"
    if not npz_path.exists():
        return None
    data = np.load(npz_path, allow_pickle=True)
    return {
        "raw_signals": data["raw_signals"],
        "targets": data["targets"],
        "ecg_ids": data["ecg_ids"],
        "ages": data["ages"],
        "sexes": data["sexes"],
        "labels": data["labels"],
    }


def _pad_or_trim(sig_ct: np.ndarray, target_len: int = SIGNAL_LENGTH) -> np.ndarray:
    if sig_ct.shape[1] >= target_len:
        return sig_ct[:, :target_len].astype(np.float32)
    pad = np.zeros((sig_ct.shape[0], target_len - sig_ct.shape[1]), dtype=np.float32)
    return np.concatenate([sig_ct, pad], axis=1).astype(np.float32)


def _parse_uploaded_csv(uploaded_file) -> np.ndarray:
    df = pd.read_csv(uploaded_file)
    # Drop non-numeric columns if present
    num_df = df.select_dtypes(include=[np.number])
    arr = num_df.to_numpy(dtype=np.float32)
    if arr.shape[0] == 12 and arr.shape[1] != 12:
        sig_ct = arr
    elif arr.shape[1] == 12:
        sig_ct = arr.T
    else:
        raise ValueError(f"CSV must have 12 leads (got shape {arr.shape}).")
    return _pad_or_trim(sig_ct)


def _parse_uploaded_wfdb(files) -> np.ndarray:
    import wfdb

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        rec_names = set()
        for f in files:
            dest = tmp_path / f.name
            dest.write_bytes(f.getvalue())
            if f.name.endswith(".hea"):
                rec_names.add(f.name[:-4])
        if not rec_names:
            raise ValueError("Please upload both .hea and .dat WFDB files.")
        rec_name = sorted(rec_names)[0]
        sig, _ = wfdb.rdsamp(str(tmp_path / rec_name))
        return _pad_or_trim(sig.T.astype(np.float32))


def plot_gradcam_focus(signal: np.ndarray, cam: np.ndarray, lead_idx: int, fs: int = DEFAULT_FS) -> go.Figure:
    """Plot a focused lead with 1D Grad-CAM temporal attribution shading."""
    t = np.arange(signal.shape[1]) / float(fs)
    y = signal[lead_idx]
    fig = go.Figure()

    # Highlight high-attribution regions (cam > 0.45) as vertical bands
    high = cam > 0.45
    in_seg = False
    start_t = 0.0
    for i, flag in enumerate(high):
        if flag and not in_seg:
            in_seg = True
            start_t = t[i]
        elif not flag and in_seg:
            in_seg = False
            fig.add_vrect(x0=start_t, x1=t[i], fillcolor="rgba(255, 75, 75, 0.22)", line_width=0)
    if in_seg:
        fig.add_vrect(x0=start_t, x1=t[-1], fillcolor="rgba(255, 75, 75, 0.22)", line_width=0)

    fig.add_trace(
        go.Scatter(x=t, y=y, mode="lines", name=f"Lead {LEADS[lead_idx]}", line=dict(color="#1f77b4", width=1.6))
    )
    fig.add_trace(
        go.Scatter(
            x=t,
            y=cam * (np.max(np.abs(y)) + 1e-3),
            mode="lines",
            name="Grad-CAM Importance",
            line=dict(color="rgba(220, 38, 38, 0.75)", width=1.2, dash="dot"),
        )
    )
    fig.update_layout(
        title=f"Focused Lead {LEADS[lead_idx]} with 1D Grad-CAM Saliency Overlay",
        xaxis_title="Time (s)",
        yaxis_title="Amplitude (norm / mV)",
        height=280,
        margin=dict(l=40, r=20, t=40, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_12_lead_grid(signal: np.ndarray, fs: int = DEFAULT_FS) -> go.Figure:
    """Plot standard 12-lead ECG in a 4x3 clinical grid."""
    t = np.arange(signal.shape[1]) / float(fs)
    fig = make_subplots(rows=4, cols=3, shared_xaxes=True, subplot_titles=LEADS, vertical_spacing=0.06)
    for idx, lead in enumerate(LEADS):
        r = idx // 3 + 1
        c = idx % 3 + 1
        fig.add_trace(
            go.Scatter(x=t, y=signal[idx], mode="lines", line=dict(color="#0f172a", width=1.1), showlegend=False),
            row=r,
            col=c,
        )
    fig.update_layout(
        height=560,
        title="12-Lead ECG Waveform",
        margin=dict(l=35, r=20, t=50, b=30),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(220, 38, 38, 0.12)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(220, 38, 38, 0.12)")
    return fig


def main() -> None:
    st.title("🫀 PTB-XL 12-Lead ECG Risk Estimation & Interpretability")
    st.warning(
        "**Medical Disclaimer:** This application is an **educational and research prototype** built on the "
        "PTB-XL dataset. It is **NOT** validated or intended for clinical diagnosis, triage, or patient care.",
        icon="⚠️",
    )

    resnet_model, resnet_meta, baseline_model = load_models()
    if resnet_model is None or baseline_model is None:
        st.error(
            "Trained model artifacts not found in `artifacts/`. Run `python -m src.train` first to train "
            "the 1D ResNet and LightGBM baseline."
        )
        st.stop()

    test_samples = load_test_samples()

    # --- Sidebar Controls ---
    st.sidebar.header("1. ECG Input Source")
    input_mode = st.sidebar.radio(
        "Choose record source",
        ["Test Fold Record", "Synthetic / OOD Generator", "Upload CSV / WFDB"],
    )

    raw_sig: np.ndarray
    true_label_str = "Unknown"
    age_val = 60.0
    sex_val = 1.0

    if input_mode == "Test Fold Record":
        if test_samples is not None:
            n_avail = len(test_samples["ecg_ids"])
            options = [
                f"ECG #{test_samples['ecg_ids'][i]} ({test_samples['labels'][i]})"
                for i in range(n_avail)
            ]
            sel_idx = st.sidebar.selectbox("Select held-out test record (Fold 10)", range(n_avail), format_func=lambda i: options[i])
            raw_sig = test_samples["raw_signals"][sel_idx]
            true_label_str = str(test_samples["labels"][sel_idx])
            age_val = float(test_samples["ages"][sel_idx])
            sex_val = float(test_samples["sexes"][sel_idx])
        else:
            st.sidebar.info("No saved test_samples.npz; using synthetic sample.")
            raw_sig = generate_single_ecg(["MI"], seed=42)
            true_label_str = "MI (synthetic)"

    elif input_mode == "Synthetic / OOD Generator":
        synth_kind = st.sidebar.selectbox(
            "Pattern / Anomaly",
            ["NORM", "MI", "STTC", "CD", "HYP", "MI + STTC", "OOD: White Noise", "OOD: Flatline", "OOD: High-Freq Burst"],
        )
        hr = st.sidebar.slider("Heart Rate (BPM)", 45, 140, 75)
        age_val = float(st.sidebar.slider("Patient Age", 18, 95, 62))
        sex_val = float(st.sidebar.radio("Sex", [0, 1], format_func=lambda s: "Female (0)" if s == 0 else "Male (1)"))
        seed = st.sidebar.number_input("Random Seed", min_value=0, max_value=9999, value=42)

        if synth_kind.startswith("OOD:"):
            kind_map = {
                "OOD: White Noise": "white_noise",
                "OOD: Flatline": "flatline",
                "OOD: High-Freq Burst": "high_freq_burst",
            }
            raw_sig = generate_ood_signal(kind_map[synth_kind], seed=int(seed))
            true_label_str = synth_kind
        else:
            classes = [c.strip() for c in synth_kind.split("+")]
            raw_sig = generate_single_ecg(classes, heart_rate_bpm=hr, seed=int(seed))
            true_label_str = ", ".join(classes)

    else:
        upload_type = st.sidebar.radio("File format", ["CSV (12 leads)", "WFDB (.hea + .dat)"])
        if upload_type == "CSV (12 leads)":
            up_csv = st.sidebar.file_uploader("Upload 12-lead ECG CSV", type=["csv"])
            if up_csv is None:
                st.info("Upload a 12-lead CSV file in the sidebar (or switch to Test Fold / Synthetic).")
                st.stop()
            raw_sig = _parse_uploaded_csv(up_csv)
        else:
            up_wfdb = st.sidebar.file_uploader("Upload .hea and .dat files", type=["hea", "dat"], accept_multiple_files=True)
            if not up_wfdb:
                st.info("Upload matching `.hea` and `.dat` WFDB files in the sidebar.")
                st.stop()
            raw_sig = _parse_uploaded_wfdb(up_wfdb)

    st.sidebar.header("2. Noise & Preprocessing")
    bw_amp = st.sidebar.slider("Baseline Wander (mV)", 0.0, 1.5, 0.0, 0.05)
    pl_amp = st.sidebar.slider("Powerline 50 Hz Hum (mV)", 0.0, 1.0, 0.0, 0.05)
    emg_std = st.sidebar.slider("Motion / EMG Noise (mV std)", 0.0, 0.8, 0.0, 0.05)
    dropout_p = st.sidebar.slider("Lead Dropout Prob", 0.0, 0.5, 0.0, 0.05)

    apply_bp = st.sidebar.checkbox("Apply Bandpass Filter (0.5–40 Hz)", value=True)
    apply_norm = st.sidebar.checkbox("Apply Per-Lead Z-Score Norm", value=True)

    noise_cfg = NoiseConfig(
        baseline_wander_amp=bw_amp,
        powerline_amp=pl_amp,
        emg_noise_std=emg_std,
        lead_dropout_prob=dropout_p,
    )
    noisy_sig = inject_noise(raw_sig, noise_cfg, fs=DEFAULT_FS, seed=123)
    proc_sig = noisy_sig.copy()
    if apply_bp:
        proc_sig = bandpass_filter(proc_sig, fs=DEFAULT_FS)
    if apply_norm:
        proc_sig = normalize_signals(proc_sig)

    # --- Inference ---
    res = predict_with_uncertainty_and_ood(
        resnet_model,
        proc_sig,
        raw_signals=noisy_sig,
        n_mc=12,
        emb_mean=resnet_meta.get("emb_mean"),
        emb_std=resnet_meta.get("emb_std"),
    )
    cnn_probs = res.probs[0]
    cnn_unc = res.uncertainty[0]
    is_ood = bool(res.is_ood[0])
    ood_score = float(res.ood_score[0])
    ood_reasons = res.ood_reasons[0]

    feat_vec, _ = extract_record_features(proc_sig, age=age_val, sex=sex_val, fs=DEFAULT_FS)
    base_probs = baseline_model.predict_proba(feat_vec.reshape(1, -1))[0]

    # --- Top Status Banner ---
    col_info1, col_info2, col_info3 = st.columns([2, 2, 3])
    col_info1.metric("Ground Truth / Source", true_label_str)
    top_idx = int(np.argmax(cnn_probs))
    col_info2.metric(
        "1D ResNet Top Prediction",
        f"{SUPERCLASSES[top_idx]} ({cnn_probs[top_idx]:.1%})",
        delta=f"±{cnn_unc[top_idx]:.1%} MC std",
    )
    with col_info3:
        if is_ood:
            st.error(f"🚨 **OOD / Low-Quality Signal Flagged** (score={ood_score:.2f}): " + "; ".join(ood_reasons))
        else:
            st.success(f"✅ **In-Distribution Signal** (OOD score={ood_score:.2f})")

    # --- Explainability Controls ---
    st.sidebar.header("3. Interpretability Focus")
    cam_choice = st.sidebar.selectbox(
        "Target Superclass for Grad-CAM & SHAP",
        ["Top Predicted"] + SUPERCLASSES,
    )
    target_cls_idx = top_idx if cam_choice == "Top Predicted" else SUPERCLASSES.index(cam_choice)
    focus_lead_idx = st.sidebar.selectbox("Focused Lead for Grad-CAM Plot", range(len(LEADS)), index=1, format_func=lambda i: LEADS[i])

    cam = compute_gradcam_1d(resnet_model, proc_sig, class_idx=target_cls_idx)
    lead_attr = compute_lead_attribution(resnet_model, proc_sig, class_idx=target_cls_idx)
    top_shap = explain_tabular_record(baseline_model, feat_vec, class_idx=target_cls_idx, top_k=8)

    # --- Main Tabs ---
    tab_wave, tab_models, tab_eval = st.tabs(
        ["📈 Waveforms & Grad-CAM", "⚖️ Model Comparison & Attribution", "📊 Benchmark Metrics & Calibration"]
    )

    with tab_wave:
        st.plotly_chart(plot_gradcam_focus(proc_sig, cam, focus_lead_idx), use_container_width=True)
        st.plotly_chart(plot_12_lead_grid(proc_sig), use_container_width=True)

    with tab_models:
        c1, c2 = st.columns([1.2, 1.0])
        with c1:
            st.subheader("Multi-Label Risk Probabilities (1D ResNet vs. LightGBM Baseline)")
            thresholds = resnet_meta.get("thresholds", np.full(5, 0.5))
            comp_df = pd.DataFrame({
                "Superclass": SUPERCLASSES,
                "Description": [SUPERCLASS_DESCRIPTIONS[c] for c in SUPERCLASSES],
                "1D ResNet Prob": [f"{p:.1%}" for p in cnn_probs],
                "MC Uncertainty (±)": [f"{u:.1%}" for u in cnn_unc],
                "Tuned Threshold": [f"{t:.2f}" for t in thresholds],
                "ResNet Flag": ["POS" if cnn_probs[i] >= thresholds[i] else "neg" for i in range(5)],
                "LightGBM Prob": [f"{p:.1%}" for p in base_probs],
            })
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

            fig_cmp = go.Figure(data=[
                go.Bar(name="1D ResNet", x=SUPERCLASSES, y=cnn_probs, error_y=dict(type="data", array=cnn_unc)),
                go.Bar(name="LightGBM Baseline", x=SUPERCLASSES, y=base_probs),
            ])
            fig_cmp.update_layout(barmode="group", yaxis_range=[0, 1], height=320, title="Predicted Probability Comparison")
            st.plotly_chart(fig_cmp, use_container_width=True)

        with c2:
            st.subheader(f"Lead Attribution (1D ResNet — {SUPERCLASSES[target_cls_idx]})")
            lead_df = pd.DataFrame({"Lead": list(lead_attr.keys()), "Attribution": list(lead_attr.values())})
            fig_lead = go.Figure(go.Bar(x=lead_df["Lead"], y=lead_df["Attribution"], marker_color="#0ea5e9"))
            fig_lead.update_layout(height=250, margin=dict(l=20, r=20, t=25, b=25), yaxis_title="Normalized Saliency")
            st.plotly_chart(fig_lead, use_container_width=True)

            st.subheader(f"Top Tabular Contributors (LightGBM — {SUPERCLASSES[target_cls_idx]})")
            shap_df = pd.DataFrame(top_shap, columns=["Feature", "Value", "Attribution"])
            st.dataframe(shap_df.style.format({"Value": "{:.3f}", "Attribution": "{:+.4f}"}), use_container_width=True, hide_index=True)

    with tab_eval:
        metrics_path = ARTIFACTS_DIR / "metrics_summary.json"
        rel_path = ARTIFACTS_DIR / "reliability_diagrams.png"
        if metrics_path.exists():
            summary = json.loads(metrics_path.read_text(encoding="utf-8"))
            st.caption(
                f"Data source: **{summary['data_source']}** | "
                f"Train={summary['splits']['train_records']}, Val={summary['splits']['val_records']}, Test={summary['splits']['test_records']} (patient-disjoint folds)"
            )
            m1, m2 = st.columns(2)
            for col_obj, title, key in [
                (m1, "1D ResNet (Test Fold 10)", "resnet1d"),
                (m2, "LightGBM Baseline (Test Fold 10)", "baseline_lgbm"),
            ]:
                m = summary[key]
                with col_obj:
                    st.subheader(title)
                    st.json({
                        "macro_auroc": round(m["macro_auroc"], 4),
                        "weighted_auroc": round(m["weighted_auroc"], 4),
                        "macro_prauc": round(m["macro_prauc"], 4),
                        "macro_f1": round(m["macro_f1"], 4),
                        "macro_ece": round(m["macro_ece"], 4),
                    })
        if rel_path.exists():
            st.image(str(rel_path), caption="Reliability Diagrams (Test Fold 10)")


if __name__ == "__main__":
    main()
