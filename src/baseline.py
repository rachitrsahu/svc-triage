"""Baseline 1: majority class and TF-IDF + Logistic Regression.

Trains on split == "train", evaluates on split == "val". The test split is
counted and never read. Deterministic: fixed seed, no tuning, no sampling.

The fitted TF-IDF + LogisticRegression pipeline is persisted to
models/tfidf_logreg.joblib together with a model card recording the seed, the
library versions and a checksum of the corpus it was trained on. src/evaluate.py
and src/predict.py load that artefact rather than refitting, so the model that is
scored is provably the model that is served.

Run from the project root:  python src/baseline.py
"""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "processed" / "corpus_clean.parquet"
OUT = ROOT / "reports" / "baseline_val.json"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "tfidf_logreg.joblib"
CARD_PATH = MODEL_DIR / "model_card.json"

TEXT_COL, LABEL_COL, SPLIT_COL = "narrative_clean", "triage_label", "split"
LABELS = ["doorstep", "escalate", "workshop"]


def build_pipeline() -> Pipeline:
    """The challenger model, defined in exactly one place.

    src/baseline.py fits this to produce the tracked artefact; app.py imports it
    so the deployed demo trains this pipeline rather than a retyped copy that
    could silently drift from it. Every hyperparameter the model has lives here.
    """
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(
                lowercase=True,
                sublinear_tf=True,
                ngram_range=(1, 2),
                min_df=2,
                strip_accents="unicode",
            )),
            ("clf", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=SEED,
            )),
        ]
    )


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    df = pd.read_parquet(CORPUS)

    train = df[df[SPLIT_COL] == "train"]
    val = df[df[SPLIT_COL] == "val"]
    n_test = int((df[SPLIT_COL] == "test").sum())  # counted only; never read

    print(f"corpus {len(df)} rows | train {len(train)} | val {len(val)} | test {n_test} (sealed)")
    print(f"seed {SEED}\n")

    X_tr, y_tr = train[TEXT_COL], train[LABEL_COL]
    X_va, y_va = val[TEXT_COL], val[LABEL_COL]

    models = {
        "majority_class": DummyClassifier(strategy="most_frequent"),
        "tfidf_logreg": build_pipeline(),
    }

    results: dict[str, dict] = {}
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_va)

        acc = accuracy_score(y_va, pred)
        macro_f1 = f1_score(y_va, pred, average="macro", zero_division=0)
        report = classification_report(
            y_va, pred, labels=LABELS, zero_division=0, output_dict=True
        )
        cm = confusion_matrix(y_va, pred, labels=LABELS)

        results[name] = {
            "accuracy": round(float(acc), 4),
            "macro_f1": round(float(macro_f1), 4),
            "per_class": {
                lab: {k: round(float(report[lab][k]), 4) for k in
                      ("precision", "recall", "f1-score", "support")}
                for lab in LABELS
            },
            "confusion_matrix": {"labels": LABELS, "rows_true_cols_pred": cm.tolist()},
        }

        print("=" * 62)
        print(f"{name}   val accuracy {acc:.4f}   val macro-F1 {macro_f1:.4f}")
        print("=" * 62)
        print(classification_report(y_va, pred, labels=LABELS, zero_division=0, digits=4))
        print("confusion matrix (rows = true, cols = predicted)")
        print(pd.DataFrame(cm, index=LABELS, columns=LABELS).to_string())
        print()

    # ------------------------------------------------------------------
    # persist the challenger pipeline so evaluation and inference load the
    # same fitted object instead of refitting. The majority-class dummy is a
    # reference point, not a deliverable, and is deliberately not saved.
    # ------------------------------------------------------------------
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(models["tfidf_logreg"], MODEL_PATH)

    card = {
        "model": "tfidf_logreg",
        "artefact": MODEL_PATH.name,
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": SEED,
        "labels": LABELS,
        "text_column": TEXT_COL,
        "label_column": LABEL_COL,
        "n_train": len(train),
        "n_val": len(val),
        "n_test_sealed": n_test,
        "train_label_counts": {k: int(v) for k, v in y_tr.value_counts().items()},
        "corpus": {
            "path": str(CORPUS.relative_to(ROOT)),
            "sha256": sha256(CORPUS),
            "n_rows": len(df),
        },
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        "val_metrics": {
            "accuracy": results["tfidf_logreg"]["accuracy"],
            "macro_f1": results["tfidf_logreg"]["macro_f1"],
        },
    }
    CARD_PATH.write_text(json.dumps(card, indent=2))
    print(f"written: {MODEL_PATH.relative_to(ROOT)}")
    print(f"written: {CARD_PATH.relative_to(ROOT)}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(
        {"seed": SEED, "eval_split": "val", "n_train": len(train),
         "n_val": len(val), "n_test_sealed": n_test, "results": results},
        indent=2,
    ))
    print(f"written: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
