#!/usr/bin/env python3
"""
Step 1: Synthetic Q&A Generation
Generates DIY repair Q&A items using Claude + Instructor for schema-safe output.
Parameterized by category across all 5 repair domains.

Usage:
    python step1_generate.py                        # baseline_v1, 12 items/category
    python step1_generate.py --variant corrected_v1 # use a different prompt variant
    python step1_generate.py --per-category 5       # fewer items for quick testing
"""

import argparse
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import instructor
from anthropic import Anthropic, APIError, RateLimitError

from models import QAItem
from prompts import CATEGORY_CONTEXT, GENERATOR_SYSTEM, GENERATOR_USER_TEMPLATE

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL = "claude-sonnet-4-6"
DEFAULT_ITEMS_PER_CATEGORY = 12   # 60 total; buffer for Step 2 filtering
MAX_RETRIES = 3
RETRY_BASE_DELAY = 2.0            # seconds; doubles on each retry
REQUEST_DELAY = 0.5               # seconds between successful requests

CATEGORIES = list(CATEGORY_CONTEXT.keys())

# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def _build_messages(category: str, index: int, variant: str) -> list[dict]:
    user_prompt = GENERATOR_USER_TEMPLATE[variant].format(
        category=category,
        context=CATEGORY_CONTEXT[category],
        index=index,
    )
    return [{"role": "user", "content": user_prompt}]


def generate_item(
    client: instructor.Instructor,
    category: str,
    index: int,
    variant: str,
) -> dict:
    """Generate one Q&A item and return a log record."""
    trace_id = f"qa_{uuid.uuid4().hex[:8]}"
    timestamp = datetime.now(timezone.utc).isoformat()
    messages = _build_messages(category, index, variant)

    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            item: QAItem = client.messages.create(
                model=MODEL,
                max_tokens=2048,
                system=GENERATOR_SYSTEM[variant],
                messages=messages,
                response_model=QAItem,
            )
            return {
                "trace_id": trace_id,
                "category": category,
                "prompt_variant": variant,
                "model": MODEL,
                "timestamp": timestamp,
                "item": item.model_dump(),
                "generation_success": True,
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
        "category": category,
        "prompt_variant": variant,
        "model": MODEL,
        "timestamp": timestamp,
        "item": None,
        "generation_success": False,
        "error": last_error,
    }


def run_generation(
    variant: str = "baseline_v1",
    items_per_category: int = DEFAULT_ITEMS_PER_CATEGORY,
    output_dir: str = "data",
    log_dir: str = "logs",
) -> tuple[list[dict], list[dict]]:
    """
    Generate items across all 5 categories.
    Returns (successful_records, all_log_records).
    """
    if variant not in GENERATOR_SYSTEM:
        print(f"ERROR: unknown prompt variant '{variant}'.")
        print(f"Available variants: {list(GENERATOR_SYSTEM.keys())}")
        sys.exit(1)

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY environment variable is not set.")
        sys.exit(1)

    Path(output_dir).mkdir(exist_ok=True)
    Path(log_dir).mkdir(exist_ok=True)

    client = instructor.from_anthropic(Anthropic())

    total = len(CATEGORIES) * items_per_category
    print(f"Step 1 — Generation")
    print(f"  Variant : {variant}")
    print(f"  Model   : {MODEL}")
    print(f"  Items   : {items_per_category}/category x {len(CATEGORIES)} categories = {total} total")
    print()

    all_logs: list[dict] = []
    successful: list[dict] = []

    for cat_idx, category in enumerate(CATEGORIES):
        print(f"  [{cat_idx + 1}/{len(CATEGORIES)}] {category}")
        for i in range(items_per_category):
            record = generate_item(client, category, i, variant)
            all_logs.append(record)

            if record["generation_success"]:
                successful.append(record)
                print(f"    [ok] {record['trace_id']}")
            else:
                print(f"    [fail] {record['trace_id']} — {record.get('error', '')}")

            # Rate limiting: small pause between every request
            is_last = cat_idx == len(CATEGORIES) - 1 and i == items_per_category - 1
            if not is_last:
                time.sleep(REQUEST_DELAY)

        print()

    # Write JSONL outputs
    output_file = Path(output_dir) / f"{variant}_generated.jsonl"
    log_file = Path(log_dir) / f"step1_{variant}.jsonl"

    with open(output_file, "w") as f:
        for record in successful:
            f.write(json.dumps(record) + "\n")

    with open(log_file, "w") as f:
        for record in all_logs:
            f.write(json.dumps(record) + "\n")

    success_count = len(successful)
    fail_count = len(all_logs) - success_count
    print(f"Results: {success_count} succeeded, {fail_count} failed out of {total}")
    print(f"Output : {output_file}")
    print(f"Log    : {log_file}")

    return successful, all_logs


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1: DIY Q&A generation")
    parser.add_argument(
        "--variant",
        default="baseline_v1",
        help="Prompt variant key (must exist in prompts.py GENERATOR_SYSTEM)",
    )
    parser.add_argument(
        "--per-category",
        type=int,
        default=DEFAULT_ITEMS_PER_CATEGORY,
        dest="per_category",
        help="Number of items to generate per category",
    )
    parser.add_argument("--output-dir", default="data", help="Directory for generated JSONL")
    parser.add_argument("--log-dir", default="logs", help="Directory for step logs")
    args = parser.parse_args()

    run_generation(
        variant=args.variant,
        items_per_category=args.per_category,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
    )


if __name__ == "__main__":
    main()
