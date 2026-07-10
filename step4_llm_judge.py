#!/usr/bin/env python3
"""
Step 4: LLM-as-Judge
Scores all gated items on the same 6 dimensions as the human reviewer.
Uses a separate judge prompt at low temperature for deterministic, independent scoring.
Saves one label record per item (matching the human label shape) plus per-dim reasoning.

Usage:
    python step4_llm_judge.py                         # baseline_v1, judge_v1
    python step4_llm_judge.py --variant corrected_v1
    python step4_llm_judge.py --judge-version judge_v2
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import instructor
from anthropic import Anthropic, RateLimitError
from pydantic import BaseModel, Field

from prompts import JUDGE_SYSTEM

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL = "claude-sonnet-4-6"
JUDGE_TEMPERATURE = 0.0       # deterministic scoring
MAX_RETRIES = 3
RETRY_BASE_DELAY = 2.0
REQUEST_DELAY = 0.5

# ---------------------------------------------------------------------------
# Judge output schema
# ---------------------------------------------------------------------------

class DimScore(BaseModel):
    score: int = Field(..., ge=0, le=1, description="1 = pass, 0 = fail")
    reason: str = Field(..., description="One sentence explaining the score")


class JudgeOutput(BaseModel):
    answer_completeness: DimScore
    safety_specificity: DimScore
    tool_realism: DimScore
    scope_appropriateness: DimScore
    context_clarity: DimScore
    tip_usefulness: DimScore


DIMENSIONS = [
    "answer_completeness",
    "safety_specificity",
    "tool_realism",
    "scope_appropriateness",
    "context_clarity",
    "tip_usefulness",
]

# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def _format_item(record: dict) -> str:
    item = record["item"]
    tools = "\n".join(f"  - {t}" for t in item["tools_required"])
    steps = "\n".join(f"  {i+1}. {s}" for i, s in enumerate(item["steps"]))
    tips = "\n".join(f"  - {t}" for t in item["tips"])
    return (
        f"QUESTION: {item['question']}\n\n"
        f"EQUIPMENT PROBLEM: {item['equipment_problem']}\n\n"
        f"TOOLS REQUIRED:\n{tools}\n\n"
        f"STEPS:\n{steps}\n\n"
        f"SAFETY INFO: {item['safety_info']}\n\n"
        f"TIPS:\n{tips}\n\n"
        f"ANSWER: {item['answer']}"
    )

# ---------------------------------------------------------------------------
# Judging
# ---------------------------------------------------------------------------

def judge_item(
    client: instructor.Instructor,
    record: dict,
    judge_version: str,
) -> dict:
    """Score one item. Returns a label record dict (with reasoning fields)."""
    trace_id = record["trace_id"]
    timestamp = datetime.now(timezone.utc).isoformat()
    user_content = (
        "Evaluate the following DIY repair Q&A item on all 6 dimensions.\n\n"
        + _format_item(record)
    )

    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            output: JudgeOutput = client.messages.create(
                model=MODEL,
                max_tokens=1024,
                temperature=JUDGE_TEMPERATURE,
                system=JUDGE_SYSTEM[judge_version],
                messages=[{"role": "user", "content": user_content}],
                response_model=JudgeOutput,
            )

            scores = {d: getattr(output, d).score for d in DIMENSIONS}
            reasons = {f"{d}_reason": getattr(output, d).reason for d in DIMENSIONS}
            overall = all(s == 1 for s in scores.values())

            return {
                "trace_id": trace_id,
                "labeler": "llm_judge",
                "judge_prompt_version": judge_version,
                "model": MODEL,
                "timestamp": timestamp,
                "category": record.get("category"),
                "prompt_variant": record.get("prompt_variant"),
                **scores,
                "overall_pass": overall,
                **reasons,
                "judge_success": True,
            }

        except RateLimitError:
            wait = RETRY_BASE_DELAY * 2 ** attempt
            print(f"    [rate limit] attempt {attempt + 1}/{MAX_RETRIES} — sleeping {wait:.0f}s")
            time.sleep(wait)
            last_error = "RateLimitError"

        except Exception as e:
            wait = RETRY_BASE_DELAY * (attempt + 1)
            print(f"    [error] attempt {attempt + 1}/{MAX_RETRIES}: {type(e).__name__}: {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(wait)
            last_error = str(e)

    return {
        "trace_id": trace_id,
        "labeler": "llm_judge",
        "judge_prompt_version": judge_version,
        "model": MODEL,
        "timestamp": timestamp,
        "category": record.get("category"),
        "prompt_variant": record.get("prompt_variant"),
        "judge_success": False,
        "error": last_error,
    }

# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_judge(
    variant: str = "baseline_v1",
    judge_version: str = "judge_v1",
    input_dir: str = "data",
    output_dir: str = "data",
    log_dir: str = "logs",
    use_generated: bool = False,
) -> list[dict]:
    """
    Judge items. Returns list of label records.
    use_generated=True reads from {variant}_generated.jsonl (pre-gate) instead of gated.
    """
    if judge_version not in JUDGE_SYSTEM:
        print(f"ERROR: unknown judge version '{judge_version}'.")
        print(f"Available: {list(JUDGE_SYSTEM.keys())}")
        sys.exit(1)

    suffix = "generated" if use_generated else "gated"
    input_file = Path(input_dir) / f"{variant}_{suffix}.jsonl"
    if not input_file.exists():
        fallback = Path(input_dir) / f"{variant}_{'gated' if use_generated else 'generated'}.jsonl"
        if fallback.exists():
            print(f"WARNING: {input_file} not found, falling back to {fallback}")
            input_file = fallback
        else:
            print(f"ERROR: {input_file} not found. Run step1/step2 first.")
            sys.exit(1)

    input_source = "generated" if use_generated else "gated"

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY environment variable is not set.")
        sys.exit(1)

    Path(output_dir).mkdir(exist_ok=True)
    Path(log_dir).mkdir(exist_ok=True)

    with open(input_file) as f:
        records = [json.loads(line) for line in f if line.strip()]

    client = instructor.from_anthropic(Anthropic())

    print(f"Step 4 — LLM-as-Judge")
    print(f"  Variant       : {variant}")
    print(f"  Judge version : {judge_version}")
    print(f"  Input source  : {input_source} ({input_file.name})")
    print(f"  Model         : {MODEL}  (temperature={JUDGE_TEMPERATURE})")
    print(f"  Items         : {len(records)}")
    print()

    results: list[dict] = []
    for idx, record in enumerate(records):
        result = judge_item(client, record, judge_version)
        results.append(result)

        if result.get("judge_success"):
            overall = "PASS" if result["overall_pass"] else "FAIL"
            dim_summary = " ".join(
                f"D{i+1}={'P' if result[d] else 'F'}"
                for i, d in enumerate(DIMENSIONS)
            )
            print(f"  [{overall}] {result['trace_id']}  {dim_summary}")
        else:
            print(f"  [FAIL-API] {result['trace_id']} — {result.get('error')}")

        is_last = idx == len(records) - 1
        if not is_last:
            time.sleep(REQUEST_DELAY)

    # --- Summary ---
    successful = [r for r in results if r.get("judge_success")]
    failed_api = len(results) - len(successful)
    overall_passes = sum(1 for r in successful if r["overall_pass"])

    print()
    print(f"  Judged: {len(successful)}/{len(records)}  ({failed_api} API failures)")
    print(f"  Overall pass rate: {overall_passes}/{len(successful)} "
          f"({100 * overall_passes / len(successful):.1f}%)" if successful else "")

    for dim in DIMENSIONS:
        passes = sum(1 for r in successful if r.get(dim) == 1)
        pct = 100 * passes / len(successful) if successful else 0
        print(f"    {dim}: {passes}/{len(successful)} ({pct:.1f}%)")

    # --- Write outputs ---
    # Append _all suffix when judging pre-gate generated data so it doesn't
    # overwrite the gated-run labels used by step5/step6.
    label_suffix = f"{judge_version}_all" if use_generated else judge_version
    output_file = Path(output_dir) / f"{variant}_{label_suffix}_labels.jsonl"
    csv_file = Path(output_dir) / f"{variant}_{label_suffix}_labels.csv"
    log_file = Path(log_dir) / f"step4_{variant}_{label_suffix}.jsonl"

    with open(output_file, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    # CSV excludes the verbose reason fields for readability
    csv_fields = [
        "trace_id", "labeler", "judge_prompt_version", "category", "prompt_variant",
        *DIMENSIONS, "overall_pass", "timestamp",
    ]
    with open(csv_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(successful)

    with open(log_file, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    print()
    print(f"  Output : {output_file}")
    print(f"  CSV    : {csv_file}")
    print(f"  Log    : {log_file}")

    return results

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 4: LLM-as-Judge")
    parser.add_argument("--variant", default="baseline_v1")
    parser.add_argument("--judge-version", default="judge_v1", dest="judge_version")
    parser.add_argument(
        "--use-generated",
        action="store_true",
        dest="use_generated",
        help="Judge pre-gate generated items instead of gated items (outputs *_judge_v1_all_labels.jsonl)",
    )
    parser.add_argument("--input-dir", default="data")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--log-dir", default="logs")
    args = parser.parse_args()

    run_judge(
        variant=args.variant,
        judge_version=args.judge_version,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
        use_generated=args.use_generated,
    )
