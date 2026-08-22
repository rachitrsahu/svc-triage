"""Eight tests. The cap is deliberate.

These check the things that would silently corrupt a result if they broke:
the corpus contract, the group-disjoint splits, that the saved artefact is the
model it claims to be, that inference is deterministic, that the gate is applied
as written, and that the sealed test split cannot be opened by accident.

Run from the project root:  python -m pytest tests/
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CORPUS = ROOT / "data" / "processed" / "corpus_clean.parquet"
MODEL_PATH = ROOT / "models" / "tfidf_logreg.joblib"
CARD_PATH = ROOT / "models" / "model_card.json"
GATE_PATH = ROOT / "models" / "gate.json"

LABELS = {"doorstep", "escalate", "workshop"}

needs_model = pytest.mark.skipif(
    not MODEL_PATH.exists(), reason="run `python src/baseline.py` first"
)
needs_gate = pytest.mark.skipif(
    not GATE_PATH.exists(), reason="run `python src/evaluate.py --split val` first"
)


@pytest.fixture(scope="module")
def corpus() -> pd.DataFrame:
    return pd.read_parquet(CORPUS)


# 1 ---------------------------------------------------------------------
def test_corpus_contract(corpus):
    """The columns and the label space the whole pipeline assumes."""
    for col in ("narrative_clean", "triage_label", "split", "ODINO"):
        assert col in corpus.columns, f"missing column: {col}"
    assert set(corpus["triage_label"]) == LABELS
    assert set(corpus["split"]) == {"train", "val", "test"}
    assert corpus["narrative_clean"].str.strip().str.len().gt(0).all()


# 2 ---------------------------------------------------------------------
def test_splits_are_group_disjoint(corpus):
    """No complaint may appear in two splits. This is the leakage guard."""
    groups = corpus.groupby("ODINO")["split"].nunique()
    assert groups.max() == 1, (
        f"{int((groups > 1).sum())} ODINO group(s) span more than one split"
    )


# 3 ---------------------------------------------------------------------
@needs_model
def test_saved_model_label_space():
    """The artefact predicts inside the label space and nowhere else."""
    import joblib

    model = joblib.load(MODEL_PATH)
    assert set(model.classes_) == LABELS
    pred = model.predict(["MY BRAKE PEDAL GOES TO THE FLOOR"])
    assert pred[0] in LABELS


# 4 ---------------------------------------------------------------------
@needs_model
def test_model_card_matches_corpus():
    """The card's checksum must be the corpus actually on disk.

    If these diverge, the reported metrics belong to a different dataset than
    the one in the repository, and every number downstream is unattributable.
    """
    import hashlib

    card = json.loads(CARD_PATH.read_text())
    h = hashlib.sha256()
    with CORPUS.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    assert card["corpus"]["sha256"] == h.hexdigest()
    assert card["seed"] == 42


# 5 ---------------------------------------------------------------------
@needs_model
def test_prediction_is_deterministic_and_normalised():
    from predict import triage

    text = "THE WIPER BLADES STOPPED MOVING IN HEAVY RAIN"
    a, b = triage(text), triage(text)
    assert a["predicted_label"] == b["predicted_label"]
    assert a["confidence"] == b["confidence"]
    assert abs(sum(a["probabilities"].values()) - 1.0) < 1e-6
    assert a["confidence"] == max(a["probabilities"].values())


# 6 ---------------------------------------------------------------------
@needs_gate
def test_gate_decision_follows_the_threshold():
    from predict import triage

    threshold = json.loads(GATE_PATH.read_text())["threshold"]
    for text in (
        "MY BRAKE PEDAL GOES TO THE FLOOR",
        "SOMETHING IS WRONG WITH THE CAR BUT I CANNOT TELL WHAT",
        "THE HEADLIGHT BULB ON THE LEFT SIDE IS OUT",
    ):
        r = triage(text)
        if r["predicted_label"] == "escalate" or r["confidence"] < threshold:
            assert r["decision"] == "ESCALATE"
        else:
            assert r["decision"] == "DISPATCH"


# 7 ---------------------------------------------------------------------
def test_gate_coverage_is_monotonic():
    """Raising the threshold can never automate more work."""
    import numpy as np

    from evaluate import sweep

    rng = np.random.default_rng(0)
    y = pd.Series(rng.choice(sorted(LABELS), size=200))
    pred = rng.choice(sorted(LABELS), size=200)
    conf = rng.uniform(0.34, 1.0, size=200)

    coverage = [r["coverage"] for r in sweep(y, pred, conf)]
    assert all(a >= b for a, b in zip(coverage, coverage[1:]))


# 8 ---------------------------------------------------------------------
def test_test_split_stays_sealed():
    """`--split test` must fail loudly without the explicit unseal flag."""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "src" / "evaluate.py"), "--split", "test"],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0
    assert "sealed" in (proc.stdout + proc.stderr).lower()
