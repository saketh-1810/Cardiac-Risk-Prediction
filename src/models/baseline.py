"""Classical ML multi-label baseline (LightGBM / Logistic Regression) on ECG features."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_SEED, SUPERCLASSES


class TabularECGBaseline:
    """One-vs-Rest multi-label tabular classifier for 5 PTB-XL superclasses."""

    def __init__(
        self,
        backend: Literal["lightgbm", "logreg"] = "lightgbm",
        seed: int = RANDOM_SEED,
    ) -> None:
        self.backend = backend
        self.seed = seed
        self.estimators: list[object] = []
        self.feature_names: list[str] = []
        self.imputer = SimpleImputer(strategy="median")

    def _build_estimator(self) -> object:
        if self.backend == "logreg":
            return Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=self.seed)),
            ])
        return LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=50000,
            class_weight="balanced",
            random_state=self.seed,
            n_jobs=-1,
            verbose=-1,
        )

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: Optional[list[str]] = None,
    ) -> "TabularECGBaseline":
        """Fit one binary classifier per diagnostic superclass."""
        self.feature_names = feature_names or [f"f_{i}" for i in range(X_train.shape[1])]
        X_clean = self.imputer.fit_transform(X_train)

        self.estimators = []
        for cls_idx in range(len(SUPERCLASSES)):
            est = self._build_estimator()
            est.fit(X_clean, y_train[:, cls_idx].astype(int))
            self.estimators.append(est)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return predicted probabilities of shape (N, 5)."""
        if not self.estimators:
            raise RuntimeError("Model has not been fitted yet.")
        X_clean = self.imputer.transform(X)
        probs = np.zeros((X_clean.shape[0], len(SUPERCLASSES)), dtype=np.float32)
        for cls_idx, est in enumerate(self.estimators):
            probs[:, cls_idx] = est.predict_proba(X_clean)[:, 1]
        return probs

    def get_feature_importances(self, class_idx: Optional[int] = None) -> np.ndarray:
        """Return normalized feature importances for a class or averaged across all classes."""
        if not self.estimators:
            raise RuntimeError("Model has not been fitted yet.")

        indices = [class_idx] if class_idx is not None else list(range(len(self.estimators)))
        imps = []
        for i in indices:
            est = self.estimators[i]
            if self.backend == "logreg":
                coef = np.abs(est.named_steps["clf"].coef_[0])
                imps.append(coef / (np.sum(coef) + 1e-9))
            else:
                raw = np.asarray(est.feature_importances_, dtype=np.float64)
                imps.append(raw / (np.sum(raw) + 1e-9))
        return np.mean(imps, axis=0).astype(np.float32)

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "TabularECGBaseline":
        return joblib.load(path)
