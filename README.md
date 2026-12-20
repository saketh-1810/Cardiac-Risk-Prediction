# PTB-XL 12-Lead ECG Multi-Label Risk Estimation & Interpretability

> **⚠️ Medical & Safety Disclaimer:**  
> This repository is an **educational and research prototype** only. It is **not** a medical device, has **not** been clinically validated or cleared by any regulatory body, and must **never** be used for clinical diagnosis, triage, or patient management.

An end-to-end, reproducible medical machine learning pipeline and interactive Streamlit demo built around the **PTB-XL 12-lead ECG dataset** (PhysioNet v1.0.3), featuring a clean synthetic 12-lead ECG fallback generator so the full training, evaluation, testing, and UI pipeline works out of the box even before downloading the PhysioNet dataset.

## Key Features

1. **Leakage-Free Data Pipeline (`src/data/`)**:
   - PhysioNet PTB-XL downloader & verifier (`wfdb` + `pandas`) mapping `scp_codes` via `scp_statements.csv` to the 5 diagnostic superclasses: `NORM`, `MI`, `STTC`, `CD`, `HYP`.
   - Strict patient-disjoint splitting using PTB-XL's `strat_fold` (Folds 1–8 Train, Fold 9 Validation, Fold 10 Test) with automated `patient_id` leakage assertions.
   - Zero-phase Butterworth bandpass filtering (`0.5–40 Hz`), per-lead z-score normalization, and configurable wearable/motion artifact injection (baseline drift, 50/60 Hz powerline hum, EMG noise, lead dropout).
   - Built-in physiological 12-lead synthetic ECG fallback generator (`src/data/synthetic.py`).

2. **Two Distinct Model Families (`src/models/`)**:
   - **Classical ML Baseline**: One-vs-Rest `LightGBM` (or `LogisticRegression`) on engineered time-domain, frequency-domain (FFT band power ratios), morphological (heart rate, RR variability, Sokolow-Lyon proxy), and demographic (`age`, `sex`) features (`src/features/extract.py`).
   - **Deep Learning**: 1D ResNet (`ECGResNet1D`) on raw `(12, 1000)` waveforms with **MC-Dropout uncertainty** and **OOD / signal-quality flagging**.

3. **Calibration & Interpretability (`src/evaluation/`)**:
   - Macro & weighted **AUROC**, **PR-AUC**, **F1** at validation-tuned thresholds, **Expected Calibration Error (ECE)**, and **reliability diagrams**.
   - **1D Grad-CAM** temporal saliency overlays + **per-lead attribution** for the 1D ResNet, and **SHAP / feature importances** for the LightGBM baseline.

4. **Interactive Demo App (`app.py`)**:
   - Pick a held-out Fold-10 test ECG, generate custom synthetic/OOD waveforms, or upload a 12-lead CSV / WFDB (`.hea` + `.dat`) snippet.
   - Toggle synthetic noise and filtering, inspect the 12-lead waveform grid + Grad-CAM highlight overlay, compare 1D ResNet vs. LightGBM probabilities with uncertainty & OOD alerts, and review benchmark calibration plots.

---

## Project Structure

```text
├── app.py                              # Interactive Streamlit demo app
├── requirements.txt                    # Python dependencies
├── src/
│   ├── config.py                       # Leads, superclasses, folds, paths
│   ├── train.py                        # End-to-end training & evaluation CLI
│   ├── data/
│   │   ├── download.py                 # PhysioNet PTB-XL download & SCP mapping
│   │   ├── preprocessing.py            # Bandpass filter, norm, noise injection
│   │   ├── splits.py                   # Patient-disjoint strat_fold splitter
│   │   └── synthetic.py                # Synthetic 12-lead ECG & OOD generator
│   ├── features/
│   │   └── extract.py                  # Time/freq/morphology + demographic features
│   ├── models/
│   │   ├── baseline.py                 # LightGBM / LogisticRegression baseline
│   │   └── resnet1d.py                 # 1D ResNet + MC-Dropout + OOD scoring
│   └── evaluation/
│       ├── metrics.py                  # AUROC, PR-AUC, F1, ECE, reliability plots
│       └── explainability.py           # 1D Grad-CAM, lead attribution, SHAP
├── notebooks/
│   └── ptbxl_exploration_and_eval.ipynb
├── tests/
│   ├── test_preprocessing.py
│   ├── test_splits.py
│   └── test_inference.py
└── artifacts/                          # Saved models, metrics, reliability plots
```

---

## Quickstart Commands

### 1. Create Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Train & Evaluate Models
Run with automatic fallback (uses local PTB-XL if downloaded, otherwise generates patient-disjoint synthetic 12-lead ECGs):
```powershell
python -m src.train --epochs 15
```

To download PTB-XL from PhysioNet first (optional; full 100 Hz dataset is ~3 GB, or pass `max_records` in Python):
```powershell
python -c "from src.data.download import download_ptbxl; download_ptbxl(max_records=2000)"
python -m src.train --data-source ptbxl --epochs 20
```

### 3. Run Unit Tests
```powershell
pytest -v
```

### 4. Launch the Interactive Demo App
```powershell
streamlit run app.py
```

---

## Artifacts & Reproducibility

- **Committed Checkpoint (`287fd96`)**: The weights and metrics currently stored in `artifacts/` represent an **`n = 1,000` record, 3-epoch PTB-XL smoke-test checkpoint** (`train = 739`, `val = 131`, `test = 130`; LightGBM `0.8446` Macro AUROC / `0.1132` ECE; 1D ResNet `0.8625` Macro AUROC / `0.1511` ECE) so the demo app boots immediately after cloning.
- **Full-Dataset Benchmark**: On the full PTB-XL dataset, the LightGBM baseline reaches **0.8866 Macro AUROC** and **0.0773 ECE**. To reproduce full-dataset training locally, ensure `data/ptb-xl/` is populated and run:
  ```powershell
  python -m src.train --data-source ptbxl --epochs 20
  ```

---

## Dataset Attribution

If using the real PTB-XL dataset, please cite:
- Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F. I., Samek, W., & Schaeffter, T. (2020). *PTB-XL, a large publicly available electrocardiography dataset*. Scientific Data, 7(1), 154. https://doi.org/10.1038/s41597-020-0495-6
- Goldberger, A., et al. (2000). *PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals*. Circulation, 101(23), e215–e220.
