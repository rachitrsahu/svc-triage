"""LLM triage classification with the Groq API.

A second, independent LLM run of the same experiment as src/llm_gemini.py: same
corpus, same split, same prompt (src/llm_prompt.py), same three-label contract.
Only the provider changes. Everything Groq touches is kept separate from the
Gemini run - separate cache directory, separate predictions CSV - so the two
runs can never contaminate each other and either one can be rerun alone.

Structured output is enforced at decode time with Groq's strict JSON-schema
mode, so `predicted_label` is constrained to the enum rather than validated
after the fact. The parser still checks the contract, because a strict decoder
is a claim by the provider and a benchmark should not take that on trust.

The API key is read from the GROQ_API_KEY environment variable. It is never
written to disk, to the cache, to the predictions file, or to stdout.

The test split is refused by this script. It cannot be evaluated here.

Usage (from the project root):

    export GROQ_API_KEY=...                 # or put it in your shell profile
    python src/llm_groq.py --dry-run        # no API calls; prints the prompt
    python src/llm_groq.py --limit 25       # smoke test, ~25 API calls
    python src/llm_groq.py                  # full validation set (356 rows)
    python src/llm_groq.py --list-models    # what your key can reach

Reruns are free: anything already in .cache/groq/ is not requested again, so an
interrupted or rate-limited run can simply be restarted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_prompt import (  # noqa: E402
    LABELS,
    PROMPT_VERSION,
    SYSTEM_INSTRUCTION,
    build_user_prompt,
)

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "processed" / "corpus_clean.parquet"
CACHE_DIR = ROOT / ".cache" / "groq"          # never .cache/gemini
OUT_DIR = ROOT / "reports"

TEXT_COL, LABEL_COL, SPLIT_COL, ID_COL = (
    "narrative_clean",
    "triage_label",
    "split",
    "CMPLID",
)

DEFAULT_MODEL = "openai/gpt-oss-120b"
SEED = 42

# gpt-oss models reason before answering. The classification is short and the
# policy is given in full in the prompt, so a low budget is enough and keeps
# latency and token cost down. Set to "medium"/"high" to spend more on it.
DEFAULT_REASONING_EFFORT = "low"

# Stop the run rather than hammer a failure that will not fix itself.
MAX_CONSECUTIVE_FAILURES = 5


def rel(path: Path) -> str:
    """Display path relative to the project root when it is inside it."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


# --------------------------------------------------------------------------
# structured output schema
# --------------------------------------------------------------------------
JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {
            "type": "string",
            "description": (
                "One or two sentences: the system identified and the rule applied."
            ),
        },
        "predicted_label": {
            "type": "string",
            "enum": list(LABELS),
            "description": "Exactly one of doorstep, workshop, escalate.",
        },
        "confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "description": "Confidence that the label is correct, from 0.0 to 1.0.",
        },
    },
    # Strict mode requires every property to be required and forbids extras.
    # `reasoning` is listed first so the model commits to an explanation before
    # it commits to a label - the same ordering used in the Gemini run.
    "required": ["reasoning", "predicted_label", "confidence"],
    "additionalProperties": False,
}


def response_format() -> dict:
    """Groq strict structured output. The enum is what stops the model
    inventing a fourth category: the label is constrained at decode time."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "triage_decision",
            "strict": True,
            "schema": JSON_SCHEMA,
        },
    }


# --------------------------------------------------------------------------
# cache
# --------------------------------------------------------------------------
def cache_key(model: str, narrative: str, reasoning_effort: str | None) -> str:
    """Cache identity = model + reasoning effort + prompt version + prompt text
    + narrative.

    Every knob that can change the answer is in the key. reasoning_effort in
    particular: it is a decode-time setting that does not appear in the prompt,
    so leaving it out would make `--reasoning-effort medium` silently replay the
    low-effort answers off disk and report them as a new result. Changing any of
    these produces different keys, so stale answers can never be quietly reused
    across experiments. The Gemini run uses a different directory, so the two
    never collide.
    """
    blob = "\x00".join(
        [model, reasoning_effort or "none", PROMPT_VERSION, SYSTEM_INSTRUCTION, narrative]
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class Cache:
    def __init__(self, directory: Path):
        self.dir = directory
        self.dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> dict | None:
        path = self.dir / f"{key}.json"
        if not path.exists():
            self.misses += 1
            return None
        try:
            payload = json.loads(path.read_text())
        except json.JSONDecodeError:
            path.unlink(missing_ok=True)
            self.misses += 1
            return None
        self.hits += 1
        return payload

    def put(self, key: str, payload: dict) -> None:
        (self.dir / f"{key}.json").write_text(json.dumps(payload, indent=2))


# --------------------------------------------------------------------------
# client
# --------------------------------------------------------------------------
def get_api_key() -> str:
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        sys.exit(
            "GROQ_API_KEY is not set.\n"
            "  export GROQ_API_KEY='your-key'   # then rerun\n"
            "Do not pass the key as a command-line argument and do not put it "
            "in a tracked file."
        )
    return key.strip()


def make_client():
    try:
        from groq import Groq
    except ImportError:
        sys.exit("groq is not installed.  pip install 'groq>=0.11.0'")
    return Groq(api_key=get_api_key())


@dataclass
class Prediction:
    predicted_label: str
    confidence: float
    reasoning: str
    ok: bool
    error: str = ""


def parse_response(raw_text: str) -> Prediction:
    """Validate the model's JSON against the three-class contract.

    Same contract as the Gemini run, so the two providers are held to an
    identical standard and their off-schema counts mean the same thing.
    """
    try:
        obj = json.loads(raw_text)
    except (json.JSONDecodeError, TypeError):
        return Prediction("", 0.0, "", False, "response was not valid JSON")

    if not isinstance(obj, dict):
        return Prediction("", 0.0, "", False, "response JSON was not an object")

    label = str(obj.get("predicted_label", "")).strip().lower()
    if label not in LABELS:
        return Prediction("", 0.0, "", False, f"label not in label space: {label!r}")

    try:
        confidence = float(obj.get("confidence"))
    except (TypeError, ValueError):
        return Prediction(label, 0.0, "", False, "confidence was not numeric")
    if not 0.0 <= confidence <= 1.0:
        return Prediction(label, confidence, "", False, f"confidence out of range: {confidence}")

    reasoning = str(obj.get("reasoning", "")).strip()
    return Prediction(label, confidence, reasoning, True)


def _completion(client, model: str, narrative: str, reasoning_effort: str | None):
    """One chat completion. Isolated so the reasoning_effort retry below reads
    clearly: older SDKs and non-reasoning models reject that field, and it is
    an optimisation, not a requirement."""
    kwargs = dict(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": build_user_prompt(narrative)},
        ],
        response_format=response_format(),
        temperature=0.0,
        seed=SEED,
        max_completion_tokens=4096,
    )
    if reasoning_effort:
        kwargs["reasoning_effort"] = reasoning_effort
    return client.chat.completions.create(**kwargs)


def classify(
    client, model: str, narrative: str, reasoning_effort: str | None = DEFAULT_REASONING_EFFORT
) -> tuple[Prediction, dict]:
    """One API call. Returns the parsed prediction and the cacheable payload."""
    try:
        response = _completion(client, model, narrative, reasoning_effort)
    except TypeError:
        # SDK too old to know the field.
        response = _completion(client, model, narrative, None)
    except Exception as exc:  # noqa: BLE001
        # Model or endpoint rejects reasoning_effort; retry once without it
        # rather than fail the row. Any other error propagates to the runner,
        # which counts it and stops after MAX_CONSECUTIVE_FAILURES.
        if reasoning_effort and "reasoning_effort" in str(exc):
            response = _completion(client, model, narrative, None)
        else:
            raise

    choice = response.choices[0]
    raw = (choice.message.content or "").strip()
    pred = parse_response(raw)

    # A response cut short by the token budget, or stopped by a filter, arrives
    # as empty content and would otherwise be reported only as "not valid
    # JSON". Name the real cause instead.
    finish_reason = getattr(choice, "finish_reason", None)
    if not pred.ok and not raw and finish_reason:
        pred.error = f"empty response (finish_reason={finish_reason})"

    usage = getattr(response, "usage", None)
    payload = {
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "raw": raw,
        "predicted_label": pred.predicted_label,
        "confidence": pred.confidence,
        "reasoning": pred.reasoning,
        "ok": pred.ok,
        "error": pred.error,
        "finish_reason": finish_reason,
        "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
        "output_tokens": getattr(usage, "completion_tokens", None) if usage else None,
    }
    return pred, payload


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------
def load_split(split: str) -> pd.DataFrame:
    if split == "test":
        sys.exit(
            "Refusing to load the test split. It stays sealed until the final "
            "evaluation, and this script is not that evaluation."
        )
    if not CORPUS.exists():
        sys.exit(f"corpus not found: {CORPUS}")
    df = pd.read_parquet(CORPUS)
    sub = df[df[SPLIT_COL] == split].copy()
    if sub.empty:
        sys.exit(f"no rows for split={split!r}")
    return sub.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="val", choices=["train", "val"],
                    help="which split to classify (test is refused)")
    ap.add_argument("--limit", type=int, default=None,
                    help="classify only the first N rows (smoke test)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--reasoning-effort", default=DEFAULT_REASONING_EFFORT,
                    choices=["none", "low", "medium", "high"],
                    help="gpt-oss thinking budget; 'none' omits the field")
    ap.add_argument("--rpm", type=float, default=30.0,
                    help="requests per minute throttle for uncached rows")
    ap.add_argument("--out", default=None, help="predictions CSV path")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the prompt for row 0 and exit; no API calls")
    ap.add_argument("--list-models", action="store_true",
                    help="list models your key can use, then exit")
    args = ap.parse_args()

    effort = None if args.reasoning_effort == "none" else args.reasoning_effort

    if args.list_models:
        client = make_client()
        for m in client.models.list().data:
            print(getattr(m, "id", m))
        return

    df = load_split(args.split)
    if args.limit:
        df = df.head(args.limit)

    if args.dry_run:
        print("=" * 70)
        print("SYSTEM INSTRUCTION")
        print("=" * 70)
        print(SYSTEM_INSTRUCTION)
        print("=" * 70)
        print("USER PROMPT (row 0)")
        print("=" * 70)
        print(build_user_prompt(df.iloc[0][TEXT_COL]))
        print("=" * 70)
        print("RESPONSE FORMAT (strict json_schema)")
        print("=" * 70)
        print(json.dumps(response_format(), indent=2))
        print("=" * 70)
        print(f"rows that would be sent: {len(df)}   model: {args.model}")
        print(f"cache dir: {rel(CACHE_DIR)}   (gemini cache untouched)")
        return

    cache = Cache(CACHE_DIR)
    client = None  # created lazily so a fully cached run needs no key

    # The reasoning effort is part of the filename because it is part of the
    # result: two runs that differ only by effort are different experiments, and
    # a shared default path would let the second silently overwrite the first.
    out_path = Path(args.out) if args.out else (
        OUT_DIR / f"llm_groq_{args.split}_{args.reasoning_effort}_predictions.csv"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"model {args.model} | prompt {PROMPT_VERSION} | split {args.split} | rows {len(df)}")
    print(f"cache {rel(CACHE_DIR)}\n")

    rows: list[dict] = []
    api_calls = 0
    consecutive_failures = 0
    min_interval = 60.0 / args.rpm if args.rpm > 0 else 0.0
    last_call = 0.0
    started = time.time()

    for i, row in df.iterrows():
        narrative = row[TEXT_COL]
        key = cache_key(args.model, narrative, effort)
        payload = cache.get(key)

        if payload is None:
            if client is None:
                client = make_client()
            wait = min_interval - (time.time() - last_call)
            if wait > 0:
                time.sleep(wait)
            try:
                _, payload = classify(client, args.model, narrative, effort)
                last_call = time.time()
                api_calls += 1
            except Exception as exc:  # noqa: BLE001
                last_call = time.time()
                api_calls += 1
                consecutive_failures += 1
                msg = f"{type(exc).__name__}: {exc}"
                print(f"\n[row {i}] API error ({consecutive_failures}/"
                      f"{MAX_CONSECUTIVE_FAILURES}): {msg[:400]}")
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    print("\nStopping: too many consecutive API failures. "
                          "Nothing further was requested, so no quota was wasted.")
                    print("Cached rows are kept; rerun to resume where this left off.")
                    break
                continue
            if payload["ok"]:
                cache.put(key, payload)  # only cache clean, contract-valid answers
                consecutive_failures = 0
            else:
                consecutive_failures += 1
                print(f"\n[row {i}] schema violation: {payload['error']}")
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    print("\nStopping: the model repeatedly broke the output contract.")
                    break

        rows.append({
            "row_index": int(i),
            ID_COL: row[ID_COL],
            "true_label": row[LABEL_COL],
            "predicted_label": payload["predicted_label"],
            "confidence": payload["confidence"],
            "reasoning": payload["reasoning"],
            "ok": payload["ok"],
            "error": payload["error"],
            "prompt_tokens": payload.get("prompt_tokens"),
            "output_tokens": payload.get("output_tokens"),
        })

        done = len(rows)
        if done % 10 == 0 or done == len(df):
            print(f"  {done}/{len(df)}  api={api_calls}  "
                  f"cache_hit={cache.hits}  elapsed={time.time()-started:.0f}s",
                  flush=True)

    if not rows:
        print("\nNo rows were classified. Nothing was written.")
        print(f"api calls attempted: {api_calls}")
        sys.exit(1)

    preds = pd.DataFrame(rows)
    preds.to_csv(out_path, index=False)

    valid = preds["predicted_label"].isin(LABELS)
    print("\n" + "=" * 62)
    print(f"rows written        {len(preds)} / {len(df)}")
    print(f"api calls           {api_calls}")
    print(f"cache hits/misses   {cache.hits} / {cache.misses}")
    print(f"labels in space     {int(valid.sum())} / {len(preds)}")
    if not valid.all():
        print("  OFF-SCHEMA:", preds.loc[~valid, 'predicted_label'].unique().tolist())
    tok_in = preds["prompt_tokens"].dropna().sum()
    tok_out = preds["output_tokens"].dropna().sum()
    if tok_in or tok_out:
        print(f"tokens (this run)   in {int(tok_in)}  out {int(tok_out)}")
    print(f"elapsed             {time.time()-started:.0f}s")
    print(f"written             {rel(out_path)}")
    print("=" * 62)
    print("\nnext:  python src/eval_llm.py \\")
    print(f"         --preds {rel(out_path)} \\")
    print(f"         --out reports/llm_groq_{args.split}_{args.reasoning_effort}.json \\")
    print(f"         --model {args.model}")


if __name__ == "__main__":
    main()
