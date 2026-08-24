"""Streamlit demo for the vehicle service triage classifier.

Runs entirely offline: no API keys, no network calls, no Gemini or Groq.

The model is trained at startup from the corpus committed to this repository —
about 1.4 seconds, cached for the life of the container — rather than loaded
from a binary. That keeps one code path locally and in deployment, removes any
chance of a pickle written by one scikit-learn version failing to load under
another, and means the demo re-proves the reproducibility claim on every cold
start.

The confidence threshold is READ from models/gate.json, never recomputed here.
It was selected on the validation split and is frozen; recalculating it against
anything else would quietly undo the methodology it represents.

Run locally:  python3 -m streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from baseline import (  # noqa: E402
    CORPUS, LABEL_COL, SPLIT_COL, TEXT_COL, build_pipeline,
)

GATE_PATH = ROOT / "models" / "gate.json"
TEST_REPORT = ROOT / "reports" / "tfidf_logreg_test.json"

GITHUB_URL = "https://github.com/REPLACE-ME/vehicle-service-triage"

ROUTE_COPY = {
    "doorstep": ("Doorstep", "A mobile technician can complete this where the vehicle is."),
    "workshop": ("Workshop", "Needs a lift, a bay, a calibration rig or a road test."),
    "escalate": ("Human review", "A person should look at this before any dispatch promise."),
}

EXAMPLES = {
    "— type your own —": "",
    "Brakes": "MY BRAKE PEDAL GOES TO THE FLOOR WHEN I PRESS IT AND THE CAR TAKES MUCH LONGER TO STOP.",
    "Lighting": "THE HEADLIGHT ON THE LEFT SIDE STOPPED WORKING. THE BULB LOOKS BURNT OUT.",
    "Vague": "SOMETHING IS WRONG WITH MY CAR. IT MAKES A NOISE SOMETIMES AND I CANNOT TELL WHAT IT IS.",
    "Electrical": "THE DASHBOARD WARNING LIGHTS ALL CAME ON AT ONCE AND THE CAR WOULD NOT START THE NEXT MORNING.",
}


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Training the model from the project corpus…")
def load_model():
    df = pd.read_parquet(CORPUS)
    train = df[df[SPLIT_COL] == "train"]
    pipe = build_pipeline()
    pipe.fit(train[TEXT_COL], train[LABEL_COL])
    return pipe, len(train)


@st.cache_data
def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


# --------------------------------------------------------------------------
st.set_page_config(page_title="Vehicle Service Triage", page_icon="🔧",
                   layout="centered")

st.title("Vehicle Service Triage")
st.write(
    "Describe a vehicle problem in plain language. The model routes it to a "
    "**doorstep** visit, a **workshop** booking, or **human review** — and "
    "abstains rather than guessing when it is not confident enough."
)

missing = [p.name for p in (CORPUS, GATE_PATH, TEST_REPORT) if not p.exists()]
if missing:
    st.error("The demo is missing part of the project data and cannot start.")
    st.stop()

model, n_train = load_model()
gate = load_json(GATE_PATH)
test = load_json(TEST_REPORT)

THRESHOLD = float(gate["threshold"])
test_full = test["full_coverage"]
test_gated = test["gate_selected"]

# --- headline numbers -----------------------------------------------------
c1, c2, c3 = st.columns(3)
c1.metric("Test accuracy", fmt_pct(test_full["accuracy"]),
          help="Overall accuracy on the held-out test set. Every case answered.")
c2.metric("Test macro-F1", f"{test_full['macro_f1']:.3f}",
          help="Averaged equally across the three routes.")
c3.metric("Auto-dispatched", fmt_pct(test_gated["coverage"]),
          help="Share of cases the model was confident enough to answer.")
st.caption(
    f"Overall accuracy is {fmt_pct(test_full['accuracy'])}. On the "
    f"{fmt_pct(test_gated['coverage'])} of cases it chooses to answer, it is "
    f"{fmt_pct(test_gated['accuracy_on_covered'])} accurate — that second number "
    "is accuracy on a self-selected subset, not the model's overall accuracy."
)

st.divider()

# --- input ----------------------------------------------------------------
choice = st.selectbox("Start from an example, or write your own",
                      list(EXAMPLES), index=1)
narrative = st.text_area(
    "Complaint",
    value=EXAMPLES[choice],
    height=140,
    placeholder="e.g. THE WIPERS STOPPED MOVING IN HEAVY RAIN",
    label_visibility="collapsed",
)

if st.button("Triage this complaint", type="primary", use_container_width=True):
    if not narrative.strip():
        st.warning("Enter a complaint first.")
        st.stop()

    proba = model.predict_proba([narrative.strip()])[0]
    classes = list(model.classes_)
    ranked = sorted(zip(classes, proba), key=lambda kv: -kv[1])
    label, confidence = ranked[0][0], float(ranked[0][1])
    runner_up = float(ranked[1][1])

    if label == "escalate":
        decision, why = "ESCALATE", (
            "the model's own reading is that this narrative does not determine "
            "what the job needs"
        )
    elif confidence < THRESHOLD:
        decision, why = "ESCALATE", (
            f"confidence {confidence:.2f} is below the {THRESHOLD:.2f} threshold, "
            "so the case goes to a person rather than a dispatch queue"
        )
    else:
        decision, why = "DISPATCH", (
            f"confidence {confidence:.2f} clears the {THRESHOLD:.2f} threshold"
        )

    st.divider()
    title, blurb = ROUTE_COPY[label]

    left, right = st.columns([2, 1])
    left.subheader(title)
    left.write(blurb)
    right.metric("Confidence", f"{confidence:.2f}",
                 delta=f"{confidence - runner_up:+.2f} vs next",
                 delta_color="off")

    if decision == "DISPATCH":
        st.success(f"**DISPATCH** — {why}.")
    else:
        st.warning(f"**ESCALATE** — {why}.")

    st.write("**Class probabilities**")
    for name, p in ranked:
        st.caption(f"{ROUTE_COPY[name][0]} — {p:.1%}")
        st.progress(float(p))

    st.caption(
        f"The {THRESHOLD:.2f} threshold was chosen on the validation split and is "
        "held fixed. It is not tuned to this input or to the test data."
    )

st.divider()

# --- explanatory sections -------------------------------------------------
with st.expander("How this works"):
    st.markdown(
        f"""
Complaint narratives are turned into TF-IDF features (unigrams and bigrams) and
classified by a logistic regression trained on **{n_train:,} labelled
complaints** drawn from the public NHTSA vehicle complaint database. Class
weights are balanced, since the three routes are not equally common.

Routing labels are inherited from the component family recorded on each
complaint through a fixed policy — they are never authored by a model.
Train, validation and test sets are split so that no complaint appears in more
than one of them, and vehicle make and model are stripped from the text before
the model sees it, so it cannot learn to route by brand.

**The confidence gate.** The model reports how sure it is. Above
{THRESHOLD:.2f} the job is dispatched automatically; below it, a person decides.
That threshold was selected on validation data using a rule fixed in advance —
the highest accuracy on auto-dispatched jobs that still keeps at least 60% of
the workload automated — and then applied unchanged to the held-out test set.
        """
    )

with st.expander("Measured performance"):
    st.markdown(
        f"""
Held-out test set, **{test['n_rows']} complaints**, opened once after the model
was finalised.

| | Accuracy | Macro-F1 | Cases answered |
|---|---:|---:|---:|
| **Overall — every case answered** | **{fmt_pct(test_full['accuracy'])}** | **{test_full['macro_f1']:.4f}** | 100% |
| With the confidence gate applied | {fmt_pct(test_gated['accuracy_on_covered'])} | {test_gated['macro_f1_on_covered']:.4f} | {fmt_pct(test_gated['coverage'])} |

The second row is **not** the model's accuracy. It is how often the model is
right about the cases it chose to answer, having handed
{test_gated['n_escalated']} of {test['n_rows']} to a human. Of those escalated
cases, {fmt_pct(test_gated['error_rate_among_escalated'])} were ones the model
would have got wrong — so escalation concentrates on likely failures rather
than discarding work at random.

Per route, on the test set:

| Route | F1 | Cases |
|---|---:|---:|
| Doorstep | {test_full['per_class']['doorstep']['f1-score']:.4f} | {int(test_full['per_class']['doorstep']['support'])} |
| Workshop | {test_full['per_class']['workshop']['f1-score']:.4f} | {int(test_full['per_class']['workshop']['support'])} |
| Human review | {test_full['per_class']['escalate']['f1-score']:.4f} | {int(test_full['per_class']['escalate']['support'])} |

Human review is the hardest class, which is expected: it is defined partly by a
narrative not saying enough to determine the job.
        """
    )

with st.expander("Limitations"):
    st.markdown(
        """
- Trained on **US** complaints about **US-market vehicles**. The vocabulary and
  the failure modes are American; performance on other markets is untested.
- The labels encode **one** routing policy. A workshop with different
  capabilities would draw the doorstep/workshop line elsewhere.
- This is a demonstration of a triage model, **not** roadside or safety advice.
  A real deployment would keep a human in the loop for anything safety-critical.
        """
    )

st.caption(f"No API keys, no external services. [Source and full evaluation]({GITHUB_URL})")
