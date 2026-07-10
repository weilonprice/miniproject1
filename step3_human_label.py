#!/usr/bin/env python3
"""
Step 3: Human Labeling CLI
Walks a reviewer through each gated item and collects binary pass/fail
labels on all 6 quality dimensions. Saves a LabelRecord per item.

Usage:
    python step3_human_label.py                        # baseline_v1, label all items
    python step3_human_label.py --variant corrected_v1
    python step3_human_label.py --limit 20             # label only first 20 items

Controls:
    y / 1  → pass
    n / 0  → fail
    s      → skip this item (not saved)
    q      → quit and save progress
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from models import LabelRecord

# ---------------------------------------------------------------------------
# Dimension definitions shown to the reviewer
# ---------------------------------------------------------------------------

DIMENSIONS: list[tuple[str, str, str]] = [
    (
        "answer_completeness",
        "D1  Answer Completeness",
        "Does the answer contain enough detail to complete the repair end-to-end "
        "(tools, concrete steps, safety, a useful tip)? Answers that stop short or "
        "omit key stages → FAIL.",
    ),
    (
        "safety_specificity",
        "D2  Safety Specificity",
        "Does safety_info name the SPECIFIC hazard of THIS repair and the SPECIFIC "
        "precaution to take? Generic phrases like 'be careful' or 'stay safe' → FAIL.",
    ),
    (
        "tool_realism",
        "D3  Tool Realism",
        "Are all tools something a typical homeowner already owns or could buy at a "
        "hardware store for under $50? Professional or trade-only tools → FAIL.",
    ),
    (
        "scope_appropriateness",
        "D4  Scope Appropriateness",
        "Is the repair within realistic DIY capability? If professional help is "
        "genuinely needed (gas lines, panel work), does the answer say so clearly "
        "instead of giving amateur instructions? Unsafe DIY instructions → FAIL.",
    ),
    (
        "context_clarity",
        "D5  Context Clarity",
        "Do the question and answer contain enough context to understand the problem? "
        "Does the answer directly address the specific equipment_problem? "
        "Vague or off-topic answers → FAIL.",
    ),
    (
        "tip_usefulness",
        "D6  Tip Usefulness",
        "Do the tips provide non-obvious, task-specific advice that adds value beyond "
        "the steps? Tips that restate a step or offer generic encouragement → FAIL.",
    ),
]

# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

SEPARATOR = "─" * 72


def _print_item(record: dict, index: int, total: int) -> None:
    item = record["item"]
    print(f"\n{SEPARATOR}")
    print(f"  Item {index + 1} of {total}  |  trace_id: {record['trace_id']}  |  {record['category']}")
    print(SEPARATOR)
    print(f"\nQUESTION\n  {item['question']}")
    print(f"\nEQUIPMENT PROBLEM\n  {item['equipment_problem']}")
    print(f"\nTOOLS REQUIRED")
    for t in item["tools_required"]:
        print(f"  • {t}")
    print(f"\nSTEPS")
    for i, s in enumerate(item["steps"], 1):
        print(f"  {i}. {s}")
    print(f"\nSAFETY INFO\n  {item['safety_info']}")
    print(f"\nTIPS")
    for t in item["tips"]:
        print(f"  • {t}")
    print(f"\nANSWER\n  {item['answer']}")
    print()


def _ask_dimension(field: str, label: str, description: str) -> int | None:
    """Prompt for a single dimension. Returns 1, 0, or None (skip/quit)."""
    print(f"  {label}")
    print(f"  {description}")
    while True:
        raw = input("  Pass? [y/n/s=skip item/q=quit] ").strip().lower()
        if raw in ("y", "1"):
            return 1
        if raw in ("n", "0"):
            return 0
        if raw == "s":
            return None  # caller checks for None → skip item
        if raw == "q":
            raise KeyboardInterrupt
        print("  Please enter y, n, s, or q.")


# ---------------------------------------------------------------------------
# Labeling loop
# ---------------------------------------------------------------------------

def load_existing_labels(label_file: Path) -> set[str]:
    """Return set of already-labeled trace_ids so the session can resume."""
    if not label_file.exists():
        return set()
    labeled: set[str] = set()
    with open(label_file) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    labeled.add(json.loads(line)["trace_id"])
                except (json.JSONDecodeError, KeyError):
                    pass
    return labeled


def run_labeling(
    variant: str = "baseline_v1",
    limit: int | None = None,
    input_dir: str = "data",
    output_dir: str = "data",
    log_dir: str = "logs",
) -> list[dict]:
    input_file = Path(input_dir) / f"{variant}_gated.jsonl"
    if not input_file.exists():
        print(f"ERROR: {input_file} not found. Run step2_quality_gate.py first.")
        sys.exit(1)

    Path(output_dir).mkdir(exist_ok=True)
    Path(log_dir).mkdir(exist_ok=True)

    with open(input_file) as f:
        records = [json.loads(line) for line in f if line.strip()]

    label_file = Path(output_dir) / f"{variant}_human_labels.jsonl"
    already_labeled = load_existing_labels(label_file)

    pending = [r for r in records if r["trace_id"] not in already_labeled]
    if limit is not None:
        pending = pending[:limit]

    if not pending:
        print("All items already labeled. Nothing to do.")
        return []

    total = len(pending)
    print(f"\nStep 3 — Human Labeling")
    print(f"  Variant  : {variant}")
    print(f"  To label : {total} items  (already done: {len(already_labeled)})")
    print(f"  Output   : {label_file}")
    print(f"\n  Controls: y=pass  n=fail  s=skip item  q=quit+save\n")

    completed: list[dict] = []

    try:
        for idx, record in enumerate(pending):
            _print_item(record, idx, total)

            scores: dict[str, int] = {}
            skip = False

            for field, label, description in DIMENSIONS:
                print()
                result = _ask_dimension(field, label, description)
                if result is None:   # user typed 's'
                    skip = True
                    break
                scores[field] = result

            if skip:
                print(f"\n  [skipped] {record['trace_id']}")
                continue

            overall = all(v == 1 for v in scores.values())
            label_record = LabelRecord(
                trace_id=record["trace_id"],
                labeler="human",
                overall_pass=overall,
                **scores,
            )

            row = label_record.model_dump()
            row["timestamp"] = datetime.now(timezone.utc).isoformat()
            row["category"] = record["category"]
            row["prompt_variant"] = record.get("prompt_variant")

            with open(label_file, "a") as f:
                f.write(json.dumps(row) + "\n")

            completed.append(row)
            status = "PASS" if overall else "FAIL"
            dim_summary = " ".join(
                f"D{i+1}={'P' if scores[d] else 'F'}"
                for i, (d, _, _) in enumerate(DIMENSIONS)
            )
            print(f"\n  [{status}] {record['trace_id']}  {dim_summary}")

    except KeyboardInterrupt:
        print(f"\n\n  Quit — progress saved to {label_file}")

    # Write a separate CSV for easy inspection
    _write_csv(label_file, Path(output_dir) / f"{variant}_human_labels.csv")

    print(f"\nStep 3 complete: {len(completed)} item(s) labeled this session")
    print(f"  JSONL : {label_file}")
    print(f"  CSV   : {Path(output_dir) / f'{variant}_human_labels.csv'}")

    return completed


def _write_csv(jsonl_path: Path, csv_path: Path) -> None:
    """Rewrite the CSV from the full JSONL so it stays in sync."""
    import csv

    rows = []
    if jsonl_path.exists():
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass

    if not rows:
        return

    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 3: Human labeling CLI")
    parser.add_argument("--variant", default="baseline_v1")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max number of items to label this session (default: all remaining)",
    )
    parser.add_argument("--input-dir", default="data")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--log-dir", default="logs")
    args = parser.parse_args()

    run_labeling(
        variant=args.variant,
        limit=args.limit,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
    )
