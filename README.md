# Cardiac Risk Estimation from 12-Lead ECG

An educational machine-learning project that analyses a **12-lead ECG signal** and estimates the likelihood of five broad ECG diagnostic categories.

The project includes two models:
- **LightGBM** – a traditional machine-learning model that works with features extracted from the ECG.
- **1D ResNet** – a deep-learning model that learns patterns directly from the ECG waveform.

It also includes a Streamlit app where you can explore ECG signals, compare model outputs, and view explanations.

> **Important medical disclaimer**
>
> This is a student/research prototype, not a medical device. It has not been clinically validated or approved for diagnosis. Do not use its predictions to make medical decisions.

---

## 1. What does the project do?

An ECG records the electrical activity of the heart. A standard 12-lead ECG captures this activity from 12 different viewpoints.

This project takes a 12-lead ECG recording and estimates the presence of one or more of these five categories:

| Short name | Meaning |
|---|---|
| NORM | Normal ECG |
| MI | Myocardial Infarction |
| STTC | ST/T Change |
| CD | Conduction Disturbance |
| HYP | Hypertrophy |

This is a **multi-label classification** task. That means a recording can be associated with more than one category at the same time.

The model outputs probabilities. These are model estimates, not confirmed diagnoses.

---

## 2. How does it work?

The overall process is:

```text
12-lead ECG recording
        |
        v
Preprocessing
(filtering and normalization)
        |
        +--------------------------+
        |                          |
        v                          v
Feature extraction             Raw ECG waveform
        |                          |
        v                          v
LightGBM model                 1D ResNet model
        |                          |
        +-------------+------------+
                      |
                      v
          Predicted category probabilities
                      |
                      v
       Explanations, uncertainty and signal checks
                      |
                      v
              Streamlit dashboard
```

### Step 1 – Get the ECG data

The main dataset used by the project is **PTB-XL**, a publicly available collection of 12-lead ECG recordings.

If PTB-XL is not available locally, the training pipeline can generate synthetic ECG signals. These are computer-generated examples for testing the pipeline. They are **not real patient recordings** and results from synthetic data should not be treated as clinical performance.

### Step 2 – Preprocess the signal

Before a model analyses an ECG, the signal is prepared:
- A bandpass filter keeps the selected frequency range and reduces unwanted signal components.
- Each lead is normalized so that its values are on a more comparable scale.
- The app can also add simulated noise, such as baseline drift, powerline interference, muscle noise and lead dropout, to demonstrate how signal quality can affect predictions.

### Step 3 – Run two models

**LightGBM:** The project first extracts numerical information from each ECG lead. Examples include signal variation, amplitude, frequency-band power, heart-rate-related features and basic demographic inputs. LightGBM uses these features to estimate the five category probabilities.

**1D ResNet:** This deep-learning model receives the ECG waveform directly. Its convolutional layers learn patterns across time and across the 12 leads.

### Step 4 – Check the output

The project also includes:
- **MC Dropout:** runs the ResNet multiple times with dropout enabled to estimate how much its predictions vary.
- **Signal-quality / OOD checks:** flags some unusual inputs, such as flat leads, extreme amplitudes, excessive high-frequency noise or signals that differ from the training representation.
- **Grad-CAM:** highlights time regions that influenced a selected ResNet output.
- **Lead attribution:** shows which ECG leads contributed more strongly to the selected output.
- **SHAP / feature explanations:** shows important extracted features for the LightGBM model.
- **Calibration metrics:** evaluates whether predicted probabilities are reasonably aligned with observed labels.

These explanations and flags are experimental aids. They do not prove that a prediction is correct or explain a clinical cause.

---

## 3. Technologies used

- **Python** – main programming language
- **NumPy and Pandas** – numerical operations and data handling
- **SciPy** – ECG filtering and signal processing
- **scikit-learn** – machine-learning utilities and evaluation
- **LightGBM** – classical machine-learning model
- **PyTorch** – 1D ResNet deep-learning model
- **Streamlit** – interactive web application
- **Plotly and Matplotlib** – visualizations
- **WFDB** – reading ECG records in PhysioNet format
- **SHAP** – feature-importance explanations

---

## 4. Project structure

```text
Cardiac-Risk-Prediction/
|
|-- app.py
|-- requirements.txt
|
|-- src/
|   |-- config.py
|   |-- train.py
|   |
|   |-- data/
|   |   |-- download.py
|   |   |-- preprocessing.py
|   |   |-- splits.py
|   |   |-- synthetic.py
|   |
|   |-- features/
|   |   |-- extract.py
|   |
|   |-- models/
|   |   |-- baseline.py
|   |   |-- resnet1d.py
|   |
|   |-- evaluation/
|       |-- metrics.py
|       |-- explainability.py
|
|-- notebooks/
|-- tests/
|-- artifacts/
```

**What the main files do:**

| File / folder | Purpose |
|---|---|
| `app.py` | Runs the Streamlit dashboard and displays predictions and visualizations. |
| `requirements.txt` | Lists the Python packages needed to run the project. |
| `src/config.py` | Stores shared settings such as ECG lead names, sampling rate and output categories. |
| `src/train.py` | Loads data, trains both models, evaluates them and saves the resulting model files. |
| `src/data/download.py` | Loads and checks the PTB-XL dataset. |
| `src/data/preprocessing.py` | Filters, normalizes and optionally adds noise to ECG signals. |
| `src/data/splits.py` | Separates records into training, validation and test sets while checking patient separation. |
| `src/data/synthetic.py` | Generates synthetic ECG signals when real data is unavailable. |
| `src/features/extract.py` | Converts ECG waveforms into numerical features for LightGBM. |
| `src/models/baseline.py` | Defines and trains the LightGBM baseline model. |
| `src/models/resnet1d.py` | Defines the 1D ResNet and its prediction, uncertainty and signal-check functions. |
| `src/evaluation/metrics.py` | Calculates model-performance and calibration metrics. |
| `src/evaluation/explainability.py` | Creates Grad-CAM, lead attribution and feature explanations. |
| `notebooks/` | Contains notebook-based exploration and evaluation. |
| `tests/` | Contains tests for important parts of the pipeline. |
| `artifacts/` | Stores trained models, metrics, plots and saved demo records. |

---

## 5. How to run the project

### Requirements

Install Python 3.10 or newer. Python 3.11 is a suitable choice.

### Step 1 – Download the repository

Clone it using Git:

```bash
git clone https://github.com/saketh-1810/Cardiac-Risk-Prediction.git
cd Cardiac-Risk-Prediction
```

Or download the repository as a ZIP file from GitHub and extract it.

### Step 2 – Create a virtual environment

**Windows (PowerShell):**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If you use Command Prompt instead:

```bat
.venv\Scripts\activate
```

### Step 3 – Install the required packages

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4 – Train the models

```bash
python -m src.train
```

By default, the program checks whether PTB-XL is available in the expected local data folder. If it is not available, it uses generated synthetic ECG data.

To explicitly use synthetic data:

```bash
python -m src.train --data-source synthetic
```

To use a locally downloaded PTB-XL dataset:

```bash
python -m src.train --data-source ptbxl
```

You can change the number of training epochs. For example:

```bash
python -m src.train --epochs 20
```

Training can take some time, especially for the deep-learning model. A GPU can speed up training when a compatible PyTorch setup is available.

### Step 5 – Start the dashboard

After training has created the required files in `artifacts/`, run:

```bash
streamlit run app.py
```

Streamlit will print a local URL in the terminal. Open that URL in your browser.

---

## 6. Using the dashboard

The app provides three ECG input options:

1. **Test Fold Record** – select one of the saved held-out test records, if available.
2. **Synthetic / OOD Generator** – create a synthetic ECG pattern or an unusual signal such as white noise or a flatline.
3. **Upload CSV / WFDB** – upload a 12-lead ECG as a CSV file or as matching WFDB `.hea` and `.dat` files.

You can then:
- Adjust simulated noise and preprocessing settings.
- View the 12-lead ECG waveform.
- Select a lead and view the Grad-CAM highlight.
- Compare LightGBM and ResNet probabilities.
- Inspect uncertainty, signal-quality alerts and feature explanations.
- View saved evaluation metrics and calibration plots.

---

## 7. Understanding model evaluation

The training pipeline reports several metrics:

- **AUROC:** measures how well a model separates positive and negative examples across different thresholds.
- **PR-AUC:** summarizes the precision-recall trade-off; useful when categories are imbalanced.
- **F1-score:** combines precision and recall at a chosen threshold.
- **ECE (Expected Calibration Error):** measures how closely predicted confidence matches observed accuracy.

The project uses separate training, validation and test folds. For PTB-XL, folds 1–8 are used for training, fold 9 for validation and fold 10 for testing. The code also checks that the same patient does not appear in more than one split.

For a fair comparison, use the metrics generated from the same dataset and training run. Synthetic-data results and PTB-XL results should be clearly distinguished.

---

## 8. Dataset and citation

The real ECG dataset used in this project is **PTB-XL**.

Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F. I., Samek, W., & Schaeffter, T. (2020). *PTB-XL, a large publicly available electrocardiography dataset*. Scientific Data, 7, 154.

https://doi.org/10.1038/s41597-020-0495-6

Dataset page: https://physionet.org/content/ptb-xl/1.0.3/

Please follow the dataset's license and citation requirements when using or redistributing it.

---

## 9. Current limitations

- This project is intended for learning and research, not clinical use.
- Synthetic ECGs are generated examples and cannot replace real clinical data.
- Model performance depends on the dataset, labels, preprocessing and training setup.
- An OOD or signal-quality warning does not guarantee that every problematic signal will be detected.
- Grad-CAM and feature-importance plots are approximate model explanations, not medical evidence.
- Results should be independently reproduced and clinically validated before any real-world medical application could be considered.

---

## Author

**Saketh**  
GitHub: https://github.com/saketh-1810
