# svc-triage — AI-assisted vehicle service intake and triage

Route a free-text vehicle complaint to one of three destinations — **doorstep**
(a mobile technician can finish the job where the vehicle is), **workshop**
(needs a lift, a bay, a rig or a road test), or **escalate** (a human must look
at it before any dispatch promise is made) — and, optionally, refuse to answer
when the model is not confident enough to be trusted.

Built on public [NHTSA vehicle complaint](https://www.nhtsa.gov/) narratives. It
contains no proprietary data, code, prompts or taxonomy from any employer.

The system that produces the headline result runs offline with **no API keys and
no network access**.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)
![tests](https://img.shields.io/badge/tests-8%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

**[▶ Live demo](REPLACE-WITH-STREAMLIT-URL)** · 76.54% accuracy on a held-out
test set opened once · 8 passing tests · no API keys required

<!-- Replace the line below with a real screenshot once the app is deployed:
     save it to docs/screenshot.png and the image will render here. -->
![Demo screenshot](docs/screenshot.png)

## Quickstart

```bash
git clone https://github.com/REPLACE-ME/vehicle-service-triage.git
cd vehicle-service-triage
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python3 src/baseline.py                    # train and save (~1.4s)
python3 src/predict.py --text "MY BRAKE PEDAL GOES TO THE FLOOR"
python3 -m streamlit run app.py            # the demo, locally
```

---

## 1. Primary system — TF-IDF + Logistic Regression

This is the model. It answers every complaint, abstains from nothing, and its
accuracy is the number below.

**Held-out test set, 358 complaints, opened once:**

| System | Accuracy | Macro-F1 | Coverage |
|---|---:|---:|---:|
| Majority class (val reference) | 0.3820 | 0.1843 | 100% |
| **TF-IDF + Logistic Regression** | **0.7654** | **0.7395** | **100%** |

Validation, for comparison: 0.7556 accuracy / 0.7399 macro-F1 on 356 complaints.

Validation macro-F1 0.7399 → test macro-F1 0.7395. The test set was sealed until
the modelling decisions were frozen, opened once, and is reported as it came
back. That the two numbers agree to within 0.0004 is the useful part: nothing
here was tuned against the test data, and there is no visible overfit.

**Per class, test set:**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| doorstep | 0.8138 | 0.8194 | 0.8166 | 144 |
| workshop | 0.7635 | 0.8129 | 0.7875 | 139 |
| escalate | 0.6615 | 0.5733 | 0.6143 | 75 |

**Confusion matrix, test set** (rows = true, columns = predicted):

|  | doorstep | escalate | workshop |
|---|---:|---:|---:|
| **doorstep** | 118 | 11 | 15 |
| **escalate** | 12 | 43 | 20 |
| **workshop** | 15 | 11 | 113 |

`escalate` is the weakest class on both splits and got weaker on test (0.6667 →
0.6143 F1). That is expected rather than surprising: `escalate` is defined partly
by the narrative *not* determining what the job needs, so it has no vocabulary of
its own the way brakes or headlights do. 20 of the 75 true escalate cases were
sent to workshop.

Reports: `reports/baseline_val.json`, `reports/tfidf_logreg_val.json`,
`reports/tfidf_logreg_test.json`.

---

## 2. Confidence-gated abstention analysis

**This is an analysis of the same model, not a second model, and the numbers in
this section are not the system's accuracy.** A gated accuracy is measured only
on the subset the model chose to answer, so it is not comparable to the 0.7654
above and must never be quoted as if it were.

Confidence is `max(predict_proba)`. Above a threshold the job is auto-dispatched;
below it, a human sees it. The threshold was selected **on validation only**, by a
rule fixed in advance — *highest accuracy on auto-dispatched jobs, subject to
keeping at least 60% of the workload automated* — and stored in `models/gate.json`.
Selecting it on validation and applying it unchanged to test is the whole point;
re-tuning it per split would make the covered accuracy meaningless.

**Selected threshold: 0.45.**

| Split | Coverage | Accuracy on covered | Macro-F1 on covered | Escalated |
|---|---:|---:|---:|---:|
| Validation (threshold chosen here) | 73.6% | 0.8435 | 0.8300 | 94 of 356 |
| Test (threshold applied unchanged) | 71.2% | 0.8431 | 0.8136 | 103 of 358 |

Read that as: *the model answers about seven complaints in ten, and is right
about 84% of the time on those, while handing the other three to a human.* The
full-coverage system is right 76.54% of the time. Which is preferable depends on
what a wrong dispatch costs relative to a human review.

**Test-set sweep** (threshold 0.45 is the one in use; the rest is diagnostic):

| Threshold | Coverage | Accuracy on covered | Escalated | Error rate among escalated |
|---:|---:|---:|---:|---:|
| 0.30 | 100.0% | 0.7654 | 0 | — |
| 0.40 | 87.7% | 0.8057 | 44 | 0.523 |
| **0.45** | **71.2%** | **0.8431** | **103** | **0.427** |
| 0.50 | 54.5% | 0.9128 | 163 | 0.411 |
| 0.60 | 27.7% | 0.9495 | 259 | 0.305 |
| 0.70 | 13.7% | 1.0000 | 309 | 0.272 |

The last column is the check that the gate does real work: at threshold 0.45,
42.7% of escalated jobs were ones the model would have got wrong, against a
23.5% base error rate — so escalation is concentrated on failures rather than
sampled at random. Above ~0.70 the covered set falls under 50 rows and its
accuracy stops meaning anything, which is why the coverage floor exists.

Full sweeps for both splits are in `reports/tfidf_logreg_val.json` and
`reports/tfidf_logreg_test.json`.

---

## 3. Method

**Labels.** `triage_label` is derived from the NHTSA component family recorded on
the complaint, through a routing policy written once and applied uniformly. The
label is inherited from the source record — it is never authored by a model, and
never by hand per-row. The policy is stated in full in `src/llm_prompt.py`.

**Splits.** Group-disjoint on `ODINO` (the complaint identifier), so no complaint
appears in two splits. 1,051 train / 356 validation / 358 test. A test asserts
the disjointness rather than trusting it.

**Leakage.** NHTSA narratives routinely name the vehicle in the first person
("THE CONTACT OWNS A 2015 FORD F-250"). 29.3% of narratives did so. Vehicle
identity, ODI boilerplate and administrative sentences are stripped during
cleaning; the model sees `narrative_clean`, not the raw text. `cleaning_ops`
records which transformations were applied to each row.

**Class balance.** The corpus is 700 doorstep / 691 workshop / 374 escalate. It
is a rebalanced sample of a safety-defect corpus that is far more skewed than
this; the rebalancing is disclosed rather than presented as the natural
distribution. `class_weight="balanced"` handles the residual imbalance.

**Baseline first.** The majority-class classifier scores 0.1843 macro-F1, which
is what the accuracy of an unbalanced guesser is actually worth. TF-IDF +
Logistic Regression exists so that anything more expensive has to beat it.

---

## 4. Running it

```bash
pip install -r requirements.txt

python3 src/baseline.py                     # train, save model + card, val metrics
python3 src/evaluate.py --split val         # score saved model, choose the gate
python3 src/predict.py --text "MY BRAKE PEDAL GOES TO THE FLOOR"
python3 -m pytest tests/                    # 8 tests
```

`src/baseline.py` writes `models/tfidf_logreg.joblib` and
`models/model_card.json` (seed, library versions, train row count, and a SHA-256
of the corpus it was trained on). Everything downstream loads that artefact
rather than refitting, so the model that is scored is the model that is served —
and a test asserts the card's checksum still matches the corpus on disk.

`src/evaluate.py --split test` refuses to run without an explicit `--unseal-test`
flag. The seal was opened once, after the pipeline was verified and the modelling
decisions frozen, producing `reports/tfidf_logreg_test.json`. The guard remains
in place so it cannot be reopened casually.

Example prediction output:

```
predicted route   workshop
confidence        0.6435 (margin over runner-up 0.4254)
probabilities
  workshop    0.6435  ##########################
  doorstep    0.2182  #########
  escalate    0.1383  ######

decision          DISPATCH
reason            confidence 0.6435 at or above gate threshold 0.45
```

`--json` gives the same thing machine-readable.

---

## 5. Deployment

The demo is a single Streamlit app, `app.py`, deployed on Streamlit Community
Cloud straight from this repository. It needs no API keys and makes no external
calls.

**The model is not committed.** `models/tfidf_logreg.joblib` is in `.gitignore`;
the app trains the pipeline from `data/processed/corpus_clean.parquet` when the
container starts — about 1.4 seconds, cached for the life of the process. That
is a deliberate choice over shipping the binary: a pickle written by one
scikit-learn version can fail to load under another, and training from the
committed corpus removes that failure mode while re-proving on every cold start
that the corpus in this repository reproduces the model.

`app.py` imports `build_pipeline()` from `src/baseline.py`, so the demo and the
training script cannot drift apart, and it reads the frozen threshold from
`models/gate.json` rather than recomputing it.

To deploy your own copy: push this repository to GitHub, then at
[share.streamlit.io](https://share.streamlit.io) choose the repo, branch `main`,
and main file `app.py`. Dependencies come from `requirements.txt`. Community
Cloud apps sleep after a period of inactivity and take a few seconds to wake.

Run it locally with:

```bash
python3 -m streamlit run app.py
```

---

## 6. Optional experiments — Gemini and Groq

Not part of the system above. Nothing in sections 1–4 imports these modules, and
the pipeline runs to completion without them.

`src/llm_gemini.py` and `src/llm_groq.py` run the same three-way classification
through a hosted LLM, given the routing policy in the prompt rather than learned
from data. They need `pip install -r requirements-llm.txt` plus a
`GEMINI_API_KEY` or `GROQ_API_KEY`.

Responses are cached on disk under `.cache/`, keyed by model, narrative and
prompt version, so a fully cached rerun needs no key at all and editing the
prompt invalidates the cache instead of silently mixing results from two
different prompts.

### Status: partial, and reported as partial

The Groq run was cut off by a free-tier daily token cap (200,000 TPD) after
**175 of 356 validation rows**. A separate 25-row scored subset returned 0.48
accuracy / 0.4127 macro-F1. The transcript of the run, including the point at
which the quota was exhausted, is in `reports/groq_full_low.log`.

**25 rows is far too small to state as a result, so no LLM number appears in
section 1 and none should be quoted from this project.** What can honestly be
said is narrower: a TF-IDF baseline trained on 1,051 rows was not beaten by a
prompted LLM on the fraction of the split that was actually scored, and
finishing the comparison needs a token quota this project did not have. The
partial evaluation is kept rather than deleted because a truncated experiment
that is labelled truncated is evidence; a quietly dropped one is not.

Existing artefacts: `reports/llm_gemini_val_predictions.csv` (12 rows),
`reports/llm_groq_val_predictions.csv` (25 rows),
`reports/llm_groq_val_low_predictions.csv` (175 rows),
`reports/llm_groq_val.json`, `reports/llm_groq_val_medium25.json`.

Note that `reports/llm_groq_val.json` carries `"system": "llm_gemini"` while its
`"model"` field correctly reads `openai/gpt-oss-120b` — a provenance bug in the
`src/eval_llm.py` argument defaults. The file is left as it was written rather
than edited after the fact.

---

## 7. Layout

```
svc-triage/
├── app.py                                Streamlit demo (no API keys)
├── LICENSE                               MIT
├── data/processed/corpus_clean.parquet   1,765 cleaned, split, labelled rows
├── models/
│   ├── tfidf_logreg.joblib               fitted pipeline (regenerable, untracked)
│   ├── model_card.json                   seed, versions, corpus checksum
│   └── gate.json                         threshold, and the split it came from
├── reports/
│   ├── baseline_val.json                 majority + TF-IDF/LogReg, validation
│   ├── tfidf_logreg_val.json             saved model + gate sweep, validation
│   ├── tfidf_logreg_test.json            saved model + gate sweep, held-out test
│   ├── llm_*.csv / llm_*.json            optional LLM experiments (partial)
│   └── groq_full_low.log                 Groq run transcript, incl. quota cutoff
├── src/
│   ├── baseline.py       build_pipeline() + majority baseline, trains and saves
│   ├── evaluate.py       scores the saved model, sweeps and selects the gate
│   ├── predict.py        single free-text complaint -> route + decision
│   ├── llm_prompt.py     routing policy and schema (optional LLM path)
│   ├── llm_gemini.py     optional, needs a key
│   ├── llm_groq.py       optional, needs a key
│   └── eval_llm.py       scores an LLM predictions CSV
└── tests/test_pipeline.py
```

---

## 8. Limitations

- **The cleaning pipeline is not in this repository.** `corpus_clean.parquet` is
  checked in as a finished artefact; the code that produced it from the raw
  NHTSA flat file is not, so the corpus cannot currently be regenerated from
  source. The checksum in the model card pins which corpus the results belong
  to, but that is provenance, not reproducibility.
- **US complaints, US vehicles.** NHTSA holds no Indian-market vehicles. The
  language, the failure modes and the component vocabulary are American.
- **The labels are a policy, not ground truth.** They encode one reasonable
  routing policy applied to a component family. A different workshop would draw
  the doorstep/workshop line differently, and the model would then be wrong
  about a different set of jobs.
- **`escalate` is the weakest class** (0.6143 F1 on test) and the gap widened
  between validation and test, so its true performance is probably at the lower
  end of that range.
- **The gate threshold was selected on 356 validation rows.** Coverage moved
  73.6% → 71.2% between splits. Treat the coverage figure as approximate and
  re-select on more data before relying on it operationally.
- **The test set has now been opened.** Any further modelling decision made
  against these numbers is tuning on the test set, and the result would need a
  fresh held-out split to be worth reporting.
- **No business-impact claim is made.** Nothing here measures time saved or
  trips avoided, so no such number appears.
