"""Score the saved TF-IDF + LogisticRegression model on a split, and choose a
confidence gate from the validation data.

This script never fits a model. It loads models/tfidf_logreg.joblib, which
src/baseline.py wrote, so the numbers reported here belong to the same fitted
object that src/predict.py serves. No API keys, no network.

Two things are produced:

1. Full-coverage metrics — accuracy, macro-F1, per-class scores and a confusion
   matrix over every row in the split. Same label order and same metric
   definitions as src/baseline.py, so the numbers are directly comparable to
   reports/baseline_val.json.

2. A confidence-gate sweep. The classifier's confidence is max(predict_proba).
   Rows at or above a threshold are auto-dispatched; rows below it are handed to
   a human. The sweep reports, at every threshold, how much of the workload stays
   automated (coverage) and how accurate the automated part is. The threshold is
   selected on validation only, by a stated rule, and written to models/gate.json
   for src/predict.py to read.

The test split stays sealed. --split test is refused unless --unseal-test is
passed, which is a deliberate one-time act and not something to do casually.

Usage (from the project root):
    python src/evaluate.py --split val
    python src/evaluate.py --split val --min-coverage 0.70
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "processed" / "corpus_clean.parquet"
MODEL_PATH = ROOT / "models" / "tfidf_logreg.joblib"
GATE_PATH = ROOT / "models" / "gate.json"

TEXT_COL, LABEL_COL, SPLIT_COL = "narrative_clean", "triage_label", "split"
LABELS = ["doorstep", "escalate", "workshop"]  # same order as baseline.py

# thresholds swept, inclusive of both ends
GRID = [round(x, 2) for x in np.arange(0.30, 0.96, 0.05)]


# --------------------------------------------------------------------------
# gate
# --------------------------------------------------------------------------
def sweep(y_true: pd.Series, y_pred: np.ndarray, conf: np.ndarray) -> list[dict]:
    """Coverage and accuracy-on-covered at every threshold in the grid."""
    n = len(y_true)
    y_true = np.asarray(y_true)
    rows = []
    for t in GRID:
        covered = conf >= t
        n_cov = int(covered.sum())
        if n_cov:
            acc_cov = float(accuracy_score(y_true[covered], y_pred[covered]))
            f1_cov = float(f1_score(y_true[covered], y_pred[covered],
                                    average="macro", zero_division=0))
        else:
            acc_cov = f1_cov = 0.0
        escalated = ~covered
        n_esc = int(escalated.sum())
        # of the rows the gate hands to a human, how many would the model have
        # got wrong? A gate that escalates rows the model was getting right is
        # just throwing away automation for nothing.
        err_caught = (
            float((y_true[escalated] != y_pred[escalated]).mean()) if n_esc else 0.0
        )
        rows.append({
            "threshold": t,
            "coverage": round(n_cov / n, 4),
            "n_covered": n_cov,
            "n_escalated": n_esc,
            "accuracy_on_covered": round(acc_cov, 4),
            "macro_f1_on_covered": round(f1_cov, 4),
            "error_rate_among_escalated": round(err_caught, 4),
        })
    return rows


def choose(rows: list[dict], min_coverage: float) -> tuple[dict, str]:
    """Selection rule, stated once and applied without exception.

    Maximise accuracy on the auto-dispatched jobs, subject to keeping at least
    `min_coverage` of the workload automated. Ties break toward higher coverage,
    because a gate that automates more at equal accuracy is the better product.

    If no threshold clears the coverage floor, fall back to the lowest threshold
    in the grid and say so, rather than silently shipping a gate that escalates
    almost everything.
    """
    eligible = [r for r in rows if r["coverage"] >= min_coverage]
    if not eligible:
        return rows[0], (
            f"no threshold kept coverage >= {min_coverage:.2f}; fell back to the "
            f"lowest threshold in the grid"
        )
    best = max(eligible, key=lambda r: (r["accuracy_on_covered"], r["coverage"]))
    return best, (
        f"highest accuracy_on_covered among thresholds with coverage >= "
        f"{min_coverage:.2f}; ties broken toward higher coverage"
    )


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--min-coverage", type=float, default=0.60,
                    help="coverage floor for the gate selection rule")
    ap.add_argument("--out", default=None, help="metrics JSON path")
    ap.add_argument("--unseal-test", action="store_true",
                    help="required to evaluate the sealed test split")
    args = ap.parse_args()

    if args.split == "test" and not args.unseal_test:
        raise SystemExit(
            "Refusing to evaluate the test split.\n"
            "  It stays sealed until the local pipeline is finished and the\n"
            "  modelling decisions are frozen. Pass --unseal-test when that is\n"
            "  true, and report whatever comes back."
        )

    if not MODEL_PATH.exists():
        raise SystemExit(f"model not found: {MODEL_PATH}\n  run: python src/baseline.py")
    if not CORPUS.exists():
        raise SystemExit(f"corpus not found: {CORPUS}")

    model = joblib.load(MODEL_PATH)
    df = pd.read_parquet(CORPUS)
    sub = df[df[SPLIT_COL] == args.split].reset_index(drop=True)
    if sub.empty:
        raise SystemExit(f"no rows for split={args.split!r}")

    X, y = sub[TEXT_COL], sub[LABEL_COL]
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    pred = np.array([classes[i] for i in proba.argmax(axis=1)])
    conf = proba.max(axis=1)

    acc = accuracy_score(y, pred)
    macro_f1 = f1_score(y, pred, average="macro", zero_division=0)
    report = classification_report(y, pred, labels=LABELS, zero_division=0,
                                   output_dict=True)
    cm = confusion_matrix(y, pred, labels=LABELS)

    print("=" * 62)
    print(f"tfidf_logreg   {args.split} accuracy {acc:.4f}   "
          f"{args.split} macro-F1 {macro_f1:.4f}   coverage 1.0000")
    print("=" * 62)
    print(classification_report(y, pred, labels=LABELS, zero_division=0, digits=4))
    print("confusion matrix (rows = true, cols = predicted)")
    print(pd.DataFrame(cm, index=LABELS, columns=LABELS).to_string())
    print()

    correct = (np.asarray(y) == pred)
    rows = sweep(y, pred, conf)

    print("confidence-gate sweep")
    print(f"{'thresh':>7}{'coverage':>10}{'n_cov':>7}{'n_esc':>7}"
          f"{'acc_cov':>10}{'F1_cov':>9}{'err_among_esc':>15}")
    for r in rows:
        print(f"{r['threshold']:>7.2f}{r['coverage']:>10.4f}{r['n_covered']:>7}"
              f"{r['n_escalated']:>7}{r['accuracy_on_covered']:>10.4f}"
              f"{r['macro_f1_on_covered']:>9.4f}"
              f"{r['error_rate_among_escalated']:>15.4f}")
    print()

    chosen, rule = choose(rows, args.min_coverage)

    results = {
        "system": "tfidf_logreg",
        "eval_split": args.split,
        "n_rows": len(sub),
        "full_coverage": {
            "accuracy": round(float(acc), 4),
            "macro_f1": round(float(macro_f1), 4),
            "per_class": {
                lab: {k: round(float(report[lab][k]), 4)
                      for k in ("precision", "recall", "f1-score", "support")}
                for lab in LABELS
            },
            "confusion_matrix": {"labels": LABELS, "rows_true_cols_pred": cm.tolist()},
        },
        "confidence": {
            "mean": round(float(conf.mean()), 4),
            "mean_when_correct": round(float(conf[correct].mean()), 4) if correct.any() else None,
            "mean_when_wrong": round(float(conf[~correct].mean()), 4) if (~correct).any() else None,
            "min": round(float(conf.min()), 4),
            "max": round(float(conf.max()), 4),
        },
        "gate_sweep": rows,
        "gate_selected": chosen,
        "gate_rule": rule,
        "gate_min_coverage": args.min_coverage,
    }

    print(f"selected threshold {chosen['threshold']:.2f}  "
          f"coverage {chosen['coverage']:.4f}  "
          f"accuracy on covered {chosen['accuracy_on_covered']:.4f}  "
          f"({chosen['n_escalated']} of {len(sub)} escalated)")
    print(f"rule: {rule}")

    # The gate is chosen on validation and only on validation. Evaluating another
    # split must never move the threshold, or the gate is fitted to the data it
    # is being scored on.
    if args.split == "val":
        GATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        GATE_PATH.write_text(json.dumps({
            "threshold": chosen["threshold"],
            "selected_on": "val",
            "rule": rule,
            "min_coverage": args.min_coverage,
            "val_coverage": chosen["coverage"],
            "val_accuracy_on_covered": chosen["accuracy_on_covered"],
            "val_macro_f1_on_covered": chosen["macro_f1_on_covered"],
            "labels": LABELS,
        }, indent=2))
        print(f"written: {GATE_PATH.relative_to(ROOT)}")
    else:
        print(f"gate not rewritten: thresholds are selected on val only "
              f"(current gate: {GATE_PATH.relative_to(ROOT)})")

    out = Path(args.out) if args.out else ROOT / "reports" / f"tfidf_logreg_{args.split}.json"
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"written: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
