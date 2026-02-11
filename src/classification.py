"""ML-based candidate match classification with scikit-learn."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


FEATURE_COLUMNS = ["final_similarity", "skill_overlap", "experience_gap"]
LABEL_COLUMN = "label"


@dataclass
class ClassificationArtifacts:
    model: RandomForestClassifier
    metrics: dict[str, Any]
    test_predictions: pd.DataFrame


class CandidateMatchClassifier:
    """Trains a classifier to predict Strong/Medium/Weak match categories."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.model = RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=2,
            random_state=random_state,
        )

    @staticmethod
    def generate_weak_supervision_labels(df: pd.DataFrame) -> pd.DataFrame:
        """Create labels from score bands when manual labels are unavailable."""
        out = df.copy()

        def _label(row: pd.Series) -> str:
            if row["final_similarity"] >= 0.75 and row["skill_overlap"] >= 0.7 and row["experience_gap"] >= -1:
                return "Strong match"
            if row["final_similarity"] >= 0.45 and row["skill_overlap"] >= 0.4:
                return "Medium match"
            return "Weak match"

        out[LABEL_COLUMN] = out.apply(_label, axis=1)
        return out

    def train(self, labeled_df: pd.DataFrame, test_size: float = 0.2) -> ClassificationArtifacts:
        """Train/test split and model evaluation."""
        missing = [col for col in FEATURE_COLUMNS + [LABEL_COLUMN] if col not in labeled_df.columns]
        if missing:
            raise ValueError(f"Missing columns for training: {missing}")

        x = labeled_df[FEATURE_COLUMNS]
        y = labeled_df[LABEL_COLUMN]

        if y.nunique() < 2:
            raise ValueError("Need at least two label classes to train classifier.")

        class_counts = y.value_counts()
        use_stratify = bool((class_counts >= 2).all() and len(labeled_df) >= 6)

        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=y if use_stratify else None,
        )

        self.model.fit(x_train, y_train)
        preds = self.model.predict(x_test)

        metrics = {
            "accuracy": float(accuracy_score(y_test, preds)),
            "classification_report": classification_report(y_test, preds, output_dict=True),
            "confusion_matrix": confusion_matrix(y_test, preds, labels=sorted(y.unique())).tolist(),
            "labels": sorted(y.unique()),
            "feature_importance": dict(zip(FEATURE_COLUMNS, self.model.feature_importances_)),
        }

        prediction_df = x_test.copy()
        prediction_df["actual"] = y_test.values
        prediction_df["predicted"] = preds

        return ClassificationArtifacts(model=self.model, metrics=metrics, test_predictions=prediction_df)

    def predict(self, feature_df: pd.DataFrame) -> pd.Series:
        """Infer labels for new match feature rows."""
        return pd.Series(self.model.predict(feature_df[FEATURE_COLUMNS]), index=feature_df.index)
