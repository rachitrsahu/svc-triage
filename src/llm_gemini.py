"""LLM triage classification with the Gemini API.

Reads narratives from the processed corpus, asks Gemini for a structured
{predicted_label, confidence, reasoning}, caches every response on disk, and
writes a predictions CSV. Metrics are computed separately by src/eval_llm.py so
that scoring never costs an API call.

The API key is read from the GEMINI_API_KEY environment variable. It is never
written to disk, to the cache, to the predictions file, or to stdout.

The test split is refused by this script. It cannot be evaluated here.

Usage (from the project root):

    export GEMINI_API_KEY=...          # or put it in your shell profile
    python src/llm_gemini.py --limit 25       # smoke test, ~25 API calls
    python src/llm_gemini.py                  # full validation set (356 rows)
    python src/llm_gemini.py --list-models    # what your key can reach
    python src/llm_gemini.py --dry-run        # no API calls; prints the prompt

Reruns are free: anything already in .cache/gemini/ is not requested again, so
an interrupted or quota-limited run can simply be restarted.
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
CACHE_DIR = ROOT / ".cache" / "gemini"
OUT_DIR = ROOT / "reports"

TEXT_COL, LABEL_COL, SPLIT_COL, ID_COL = (
    "narrative_clean",
    "triage_label",
    "split",
    "CMPLID",
)

DEFAULT_MODEL = "gemini-3.6-flash"
SEED = 42

# Stop the run rather than burn quota on a failure that will not fix itself.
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
def response_schema():
    """Gemini response schema. The enum is what stops the model inventing a
    fourth category: the label is constrained at decode time, not validated
    after the fact. `reasoning` is ordered first so the model commits to an
    explanation before it commits to a label."""
    from google.genai import types

    return types.Schema(
        type=types.Type.OBJECT,
        properties={
            "reasoning": types.Schema(
                type=types.Type.STRING,
                description="One or two sentences: the system identified and the rule applied.",
            ),
            "predicted_label": types.Schema(
                type=types.Type.STRING,
                enum=list(LABELS),
                description="Exactly one of doorstep, workshop, escalate.",
            ),
            "confidence": types.Schema(
                type=types.Type.NUMBER,
                description="Confidence that the label is correct, from 0.0 to 1.0.",
            ),
        },
        required=["reasoning", "predicted_label", "confidence"],
        property_ordering=["reasoning", "predicted_label", "confidence"],
    )


# --------------------------------------------------------------------------
# cache
# --------------------------------------------------------------------------
def cache_key(model: str, narrative: str) -> str:
    """Cache identity = model + prompt version + exact narrative text.

    Changing the prompt or the model produces different keys, so stale answers
    can never be silently reused across experiments.
    """
    blob = "\x00".join([model, PROMPT_VERSION, SYSTEM_INSTRUCTION, narrative])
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
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        sys.exit(
            "GEMINI_API_KEY is not set.\n"
            "  export GEMINI_API_KEY='your-key'   # then rerun\n"
            "Do not pass the key as a command-line argument and do not put it "
            "in a tracked file."
        )
    return key.strip()


def make_client():
    try:
        from google import genai
    except ImportError:
        sys.exit("google-genai is not installed.  pip install 'google-genai>=1.0.0'")
    return genai.Client(api_key=get_api_key())


@dataclass
class Prediction:
    predicted_label: str
    confidence: float
    reasoning: str
    ok: bool
    error: str = ""


def parse_response(raw_text: str) -> Prediction:
    """Validate the model's JSON against the three-class contract."""
    try:
        obj = json.loads(raw_text)
    except (json.JSONDecodeError, TypeError):
        return Prediction("", 0.0, "", False, "response was not valid JSON")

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


def classify(client, model: str, narrative: str) -> tuple[Prediction, dict]:
    """One API call. Returns the parsed prediction and the cacheable payload."""
    from google.genai import types

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        response_mime_type="application/json",
        response_schema=response_schema(),
        temperature=0.0,
        seed=SEED,
        max_output_tokens=8192,
    )
    # gemini-2.5-* models reason before answering by default, which costs tokens
    # and latency for no benefit on a short classification, and the budget knob
    # is cheap to set. Other model families (including 3.x) reject this field or
    # spell it differently, so it is only sent where it is known to be accepted.
    # Everything else runs with the provider's default thinking behaviour, which
    # is why max_output_tokens above is generous: on this API thinking tokens are
    # drawn from the same output budget, and a truncated response arrives as
    # empty text rather than as an error.
    if "2.5" in model:
        try:
            config.thinking_config = types.ThinkingConfig(thinking_budget=0)
        except Exception:  # noqa: BLE001 - SDK version without the field
            pass

    response = client.models.generate_content(
        model=model,
        contents=build_user_prompt(narrative),
        config=config,
    )
    raw = (response.text or "").strip()
    pred = parse_response(raw)

    # A response cut short by the output budget, or stopped by a safety filter,
    # arrives as empty text and would otherwise be reported only as "not valid
    # JSON". Name the real cause instead.
    finish_reason = None
    candidates = getattr(response, "candidates", None) or []
    if candidates:
        finish_reason = getattr(candidates[0], "finish_reason", None)
        finish_reason = getattr(finish_reason, "name", finish_reason)
    if not pred.ok and not raw and finish_reason:
        pred.error = f"empty response (finish_reason={finish_reason})"

    usage = getattr(response, "usage_metadata", None)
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
        "prompt_tokens": getattr(usage, "prompt_token_count", None) if usage else None,
        "output_tokens": getattr(usage, "candidates_token_count", None) if usage else None,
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
    ap.add_argument("--rpm", type=float, default=10.0,
                    help="requests per minute throttle for uncached rows")
    ap.add_argument("--out", default=None, help="predictions CSV path")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the prompt for row 0 and exit; no API calls")
    ap.add_argument("--list-models", action="store_true",
                    help="list models your key can use, then exit")
    args = ap.parse_args()

    if args.list_models:
        client = make_client()
        for m in client.models.list():
            actions = getattr(m, "supported_actions", None) or []
            if not actions or "generateContent" in actions:
                print(m.name)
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
        print(f"rows that would be sent: {len(df)}   model: {args.model}")
        return

    cache = Cache(CACHE_DIR)
    client = None  # created lazily so a fully cached run needs no key

    out_path = Path(args.out) if args.out else (
        OUT_DIR / f"llm_gemini_{args.split}_predictions.csv"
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
        key = cache_key(args.model, narrative)
        payload = cache.get(key)

        if payload is None:
            if client is None:
                client = make_client()
            wait = min_interval - (time.time() - last_call)
            if wait > 0:
                time.sleep(wait)
            try:
                _, payload = classify(client, args.model, narrative)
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
    print("\nnext:  python src/eval_llm.py")


if __name__ == "__main__":
    main()
