"""Score the LLM triage predictions against the validation labels.

Reads the predictions CSV written by src/llm_gemini.py and writes a metrics
report. Makes no API calls, so it can be rerun freely.

Metrics use the same label order and the same definitions as src/baseline.py,
so the numbers are directly comparable to reports/baseline_val.json.

Usage (from the project root):
    python src/eval_llm.py
    python src/eval_llm.py --preds reports/llm_gemini_val_predictions.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["doorstep", "escalate", "workshop"]  # same order as baseline.py
BASELINE = ROOT / "reports" / "baseline_val.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preds", default="reports/llm_gemini_val_predictions.csv")
    ap.add_argument("--out", default="reports/llm_gemini_val.json")
    ap.add_argument("--model", default="gemini-3.6-flash",
                    help="recorded in the report for provenance")
    args = ap.parse_args()

    preds_path = ROOT / args.preds if not Path(args.preds).is_absolute() else Path(args.preds)
    df = pd.read_csv(preds_path)

    n_total = len(df)
    n_invalid = int((~df["predicted_label"].isin(LABELS)).sum())
    scored = df[df["predicted_label"].isin(LABELS)].copy()

    if n_invalid:
        print(f"warning: {n_invalid} row(s) had an out-of-space label and are excluded")

    y_true, y_pred = scored["true_label"], scored["predicted_label"]

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    report = classification_report(
        y_true, y_pred, labels=LABELS, zero_division=0, output_dict=True
    )
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)

    conf = scored["confidence"]
    correct = (y_true == y_pred)

    results = {
        "system": "llm_gemini",
        "model": args.model,
        "eval_split": "val",
        "n_rows": n_total,
        "n_scored": int(len(scored)),
        "n_off_schema": n_invalid,
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "per_class": {
            lab: {k: round(float(report[lab][k]), 4)
                  for k in ("precision", "recall", "f1-score", "support")}
            for lab in LABELS
        },
        "confusion_matrix": {"labels": LABELS, "rows_true_cols_pred": cm.tolist()},
        "confidence": {
            "mean": round(float(conf.mean()), 4),
            "mean_when_correct": round(float(conf[correct].mean()), 4) if correct.any() else None,
            "mean_when_wrong": round(float(conf[~correct].mean()), 4) if (~correct).any() else None,
            "min": round(float(conf.min()), 4),
            "max": round(float(conf.max()), 4),
        },
    }

    print("=" * 62)
    print(f"llm_gemini ({args.model})   val accuracy {acc:.4f}   val macro-F1 {macro_f1:.4f}")
    print("=" * 62)
    print(classification_report(y_true, y_pred, labels=LABELS, zero_division=0, digits=4))
    print("confusion matrix (rows = true, cols = predicted)")
    print(pd.DataFrame(cm, index=LABELS, columns=LABELS).to_string())
    print()
    print(f"confidence: mean {conf.mean():.3f} | "
          f"when correct {conf[correct].mean():.3f} | "
          f"when wrong {conf[~correct].mean():.3f}")

    # side-by-side with the traditional baseline
    if BASELINE.exists():
        base = json.loads(BASELINE.read_text())["results"]
        rows = [
            ("majority_class", base["majority_class"]["accuracy"], base["majority_class"]["macro_f1"]),
            ("tfidf_logreg", base["tfidf_logreg"]["accuracy"], base["tfidf_logreg"]["macro_f1"]),
            (f"llm_gemini", round(float(acc), 4), round(float(macro_f1), 4)),
        ]
        print("\ncomparison on the same validation split")
        print(f"{'system':<20}{'accuracy':>10}{'macro-F1':>10}")
        for name, a, f in rows:
            print(f"{name:<20}{a:>10.4f}{f:>10.4f}")
        delta = float(macro_f1) - base["tfidf_logreg"]["macro_f1"]
        print(f"\nmacro-F1 vs TF-IDF + LogReg: {delta:+.4f}")
        results["comparison"] = {
            "majority_class_macro_f1": base["majority_class"]["macro_f1"],
            "tfidf_logreg_macro_f1": base["tfidf_logreg"]["macro_f1"],
            "llm_gemini_macro_f1": round(float(macro_f1), 4),
            "delta_vs_tfidf_logreg": round(delta, 4),
        }

    out_path = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    try:
        shown = out_path.relative_to(ROOT)
    except ValueError:
        shown = out_path
    print(f"\nwritten: {shown}")


if __name__ == "__main__":
    main()
