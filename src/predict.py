"""Triage a single free-text complaint with the saved model. No API keys.

Loads models/tfidf_logreg.joblib (written by src/baseline.py) and, if present,
models/gate.json (written by src/evaluate.py). Prints the predicted route, the
full probability distribution, the model's confidence, and the triage decision
the confidence gate produces.

The decision is not the same thing as the label. Two situations send a job to a
human: the model predicts `escalate` outright, or the model is not confident
enough to be trusted, whatever it predicted. Both are reported as ESCALATE, with
the reason stated, because "the model said workshop but only just" is a
different operational fact from "the model is sure this is undecidable".

Usage (from the project root):
    python src/predict.py --text "MY BRAKE PEDAL GOES TO THE FLOOR"
    python src/predict.py --file complaint.txt
    echo "WIPERS STOPPED WORKING" | python src/predict.py
    python src/predict.py --text "..." --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "tfidf_logreg.joblib"
GATE_PATH = ROOT / "models" / "gate.json"


def read_narrative(args) -> str:
    if args.text is not None:
        text = args.text
    elif args.file is not None:
        path = Path(args.file)
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists():
            raise SystemExit(f"file not found: {path}")
        text = path.read_text()
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        raise SystemExit(
            "no input. Pass --text '...', --file path, or pipe text on stdin."
        )
    text = text.strip()
    if not text:
        raise SystemExit("empty narrative")
    return text


def load_gate() -> tuple[float, str]:
    """Returns (threshold, provenance). Absent gate means no gating at all."""
    if not GATE_PATH.exists():
        return 0.0, "no gate file; every prediction is auto-dispatched"
    gate = json.loads(GATE_PATH.read_text())
    return float(gate["threshold"]), (
        f"threshold {gate['threshold']:.2f} selected on {gate.get('selected_on', '?')} "
        f"(coverage {gate.get('val_coverage', float('nan')):.4f}, "
        f"accuracy on covered {gate.get('val_accuracy_on_covered', float('nan')):.4f})"
    )


def triage(narrative: str) -> dict:
    if not MODEL_PATH.exists():
        raise SystemExit(
            f"model not found: {MODEL_PATH}\n  run: python src/baseline.py"
        )
    model = joblib.load(MODEL_PATH)
    proba = model.predict_proba([narrative])[0]
    classes = list(model.classes_)
    order = sorted(range(len(classes)), key=lambda i: -proba[i])
    label = classes[order[0]]
    confidence = float(proba[order[0]])
    margin = float(proba[order[0]] - proba[order[1]]) if len(order) > 1 else 1.0

    threshold, provenance = load_gate()

    if label == "escalate":
        decision, reason = "ESCALATE", "predicted label is escalate"
    elif confidence < threshold:
        decision, reason = "ESCALATE", (
            f"confidence {confidence:.4f} below gate threshold {threshold:.2f}"
        )
    else:
        decision, reason = "DISPATCH", (
            f"confidence {confidence:.4f} at or above gate threshold {threshold:.2f}"
        )

    return {
        "narrative": narrative,
        "predicted_label": label,
        "confidence": round(confidence, 4),
        "margin_over_runner_up": round(margin, 4),
        "probabilities": {classes[i]: round(float(proba[i]), 4) for i in order},
        "gate_threshold": threshold,
        "gate_provenance": provenance,
        "decision": decision,
        "decision_reason": reason,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--text", help="the complaint narrative")
    src.add_argument("--file", help="path to a file containing the narrative")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args()

    result = triage(read_narrative(args))

    if args.json:
        print(json.dumps(result, indent=2))
        return

    print("=" * 62)
    print("narrative")
    print("=" * 62)
    print(result["narrative"])
    print()
    print(f"predicted route   {result['predicted_label']}")
    print(f"confidence        {result['confidence']:.4f} "
          f"(margin over runner-up {result['margin_over_runner_up']:.4f})")
    print("probabilities")
    for lab, p in result["probabilities"].items():
        bar = "#" * int(round(p * 40))
        print(f"  {lab:<10}{p:>8.4f}  {bar}")
    print()
    print(f"decision          {result['decision']}")
    print(f"reason            {result['decision_reason']}")
    print(f"gate              {result['gate_provenance']}")


if __name__ == "__main__":
    main()
