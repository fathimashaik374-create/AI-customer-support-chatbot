"""Module 3: Intent Classification using TF-IDF and scikit-learn models."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import get_settings
from src.preprocessing import TextPreprocessor, build_tfidf_vectorizer


@dataclass
class IntentPrediction:
    """Structured prediction returned by the intent classifier."""

    intent: str
    display_name: str
    confidence: float
    top_intents: List[Dict[str, Any]]
    preprocessed: Dict[str, Any]


class IntentClassifier:
    """Trains, evaluates, persists, and serves customer support intent models."""

    def __init__(
        self,
        intents_path: Optional[Path] = None,
        model_dir: Optional[Path] = None,
        use_spacy: bool = True,
    ) -> None:
        settings = get_settings()
        self.intents_path = intents_path or settings.intents_path
        self.model_dir = model_dir or settings.intent_model_dir
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = self.model_dir / "intent_classifier.joblib"
        self.report_path = self.model_dir / "evaluation_report.json"

        self.preprocessor = TextPreprocessor(use_spacy=use_spacy)
        self.pipeline: Optional[Pipeline] = None
        self.tag_to_display: Dict[str, str] = {}
        self.evaluation_report: Optional[Dict[str, Any]] = None

        self._load_intent_metadata()
        self.load_or_train()

    def _load_intent_metadata(self) -> List[Tuple[str, str]]:
        """Load labeled utterances and display names from intents.json."""
        if not self.intents_path.exists():
            raise FileNotFoundError(f"Intents dataset not found at {self.intents_path}")
        with self.intents_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        samples: List[Tuple[str, str]] = []
        self.tag_to_display = {}
        for item in payload.get("intents", []):
            tag = item["tag"]
            self.tag_to_display[tag] = item.get("display_name", tag.replace("_", " ").title())
            for pattern in item.get("patterns", []):
                if pattern and pattern.strip():
                    samples.append((pattern.strip(), tag))
        return samples

    def _build_candidate_pipelines(self) -> Dict[str, Pipeline]:
        """Construct candidate TF-IDF + classifier pipelines."""
        return {
            "Logistic Regression": Pipeline(
                [
                    ("tfidf", build_tfidf_vectorizer()),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=1000,
                            C=3.0,
                            class_weight="balanced",
                            random_state=42,
                        ),
                    ),
                ]
            ),
            "Multinomial Naive Bayes": Pipeline(
                [
                    ("tfidf", build_tfidf_vectorizer()),
                    ("clf", MultinomialNB(alpha=0.5)),
                ]
            ),
            "Support Vector Machine (Calibrated LinearSVC)": Pipeline(
                [
                    ("tfidf", build_tfidf_vectorizer()),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            estimator=LinearSVC(C=1.0, class_weight="balanced", random_state=42),
                            cv=3,
                        ),
                    ),
                ]
            ),
        }

    def train_and_evaluate(self, test_size: float = 0.2, random_state: int = 42) -> Dict[str, Any]:
        """Train candidate models on stratified split, evaluate all metrics, and save best."""
        samples = self._load_intent_metadata()
        raw_texts = [text for text, _ in samples]
        labels = [label for _, label in samples]

        normalized_texts = [self.preprocessor.normalize_for_vectorizer(t) for t in raw_texts]

        X_train, X_test, y_train, y_test = train_test_split(
            normalized_texts,
            labels,
            test_size=test_size,
            random_state=random_state,
            stratify=labels,
        )

        class_labels = sorted(list(set(labels)))
        candidates = self._build_candidate_pipelines()
        model_results: Dict[str, Any] = {}
        best_name = ""
        best_f1 = -1.0
        best_pipeline: Optional[Pipeline] = None

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

        for name, pipe in candidates.items():
            cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)

            acc = float(accuracy_score(y_test, y_pred))
            prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
            rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
            f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
            f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
            cm = confusion_matrix(y_test, y_pred, labels=class_labels).tolist()
            cls_report = classification_report(
                y_test, y_pred, labels=class_labels, output_dict=True, zero_division=0
            )

            model_results[name] = {
                "cv_f1_macro_mean": round(float(np.mean(cv_scores)), 4),
                "cv_f1_macro_std": round(float(np.std(cv_scores)), 4),
                "test_accuracy": round(acc, 4),
                "test_precision_macro": round(prec_macro, 4),
                "test_recall_macro": round(rec_macro, 4),
                "test_f1_macro": round(f1_macro, 4),
                "test_f1_weighted": round(f1_weighted, 4),
                "confusion_matrix": cm,
                "classification_report": cls_report,
            }

            if f1_macro > best_f1:
                best_f1 = f1_macro
                best_name = name
                best_pipeline = pipe

        assert best_pipeline is not None
        # Refit selected model architecture on full split? Keep test-evaluated model or refit on full dataset?
        # Keeping the evaluated pipeline guarantees exact reproducibility with reported test metrics;
        # we also record exact dataset counts and split parameters honestly.
        self.pipeline = best_pipeline

        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "dataset_path": str(self.intents_path.name),
            "total_samples": len(samples),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "num_classes": len(class_labels),
            "class_labels": class_labels,
            "display_names": self.tag_to_display,
            "best_model": best_name,
            "best_test_f1_macro": round(best_f1, 4),
            "models": model_results,
        }
        self.evaluation_report = report

        joblib.dump(
            {
                "pipeline": self.pipeline,
                "tag_to_display": self.tag_to_display,
                "best_model": best_name,
            },
            self.model_path,
        )
        with self.report_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        return report

    def load_or_train(self) -> None:
        """Load persisted model if available; otherwise train from intents.json."""
        if self.model_path.exists():
            try:
                bundle = joblib.load(self.model_path)
                self.pipeline = bundle["pipeline"]
                self.tag_to_display = bundle.get("tag_to_display", self.tag_to_display)
                if self.report_path.exists():
                    with self.report_path.open("r", encoding="utf-8") as f:
                        self.evaluation_report = json.load(f)
                return
            except Exception:
                pass
        self.train_and_evaluate()

    def predict(self, text: str, top_k: int = 3) -> IntentPrediction:
        """Predict customer intent and confidence score for a raw user message."""
        if self.pipeline is None:
            self.load_or_train()
        assert self.pipeline is not None

        processed = self.preprocessor.process(text)
        model_input = processed.normalized_text or processed.cleaned_text or text.lower().strip()

        probs = self.pipeline.predict_proba([model_input])[0]
        classes = list(self.pipeline.classes_)
        ranked_indices = np.argsort(probs)[::-1]

        best_idx = int(ranked_indices[0])
        best_tag = str(classes[best_idx])
        best_conf = float(probs[best_idx])

        top_intents = [
            {
                "intent": str(classes[int(idx)]),
                "display_name": self.tag_to_display.get(
                    str(classes[int(idx)]), str(classes[int(idx)])
                ),
                "confidence": round(float(probs[int(idx)]), 4),
            }
            for idx in ranked_indices[:top_k]
        ]

        return IntentPrediction(
            intent=best_tag,
            display_name=self.tag_to_display.get(best_tag, best_tag),
            confidence=round(best_conf, 4),
            top_intents=top_intents,
            preprocessed=processed.to_dict(),
        )


if __name__ == "__main__":
    classifier = IntentClassifier()
    summary = classifier.train_and_evaluate()
    print(f"Best model: {summary['best_model']} (F1 macro={summary['best_test_f1_macro']})")
    for name, metrics in summary["models"].items():
        print(
            f"  - {name}: acc={metrics['test_accuracy']}, "
            f"prec={metrics['test_precision_macro']}, "
            f"rec={metrics['test_recall_macro']}, f1={metrics['test_f1_macro']}"
        )
