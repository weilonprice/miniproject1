#!/usr/bin/env python3
"""
Step 2: Data Quality Gate
Per-item: schema validation + lightweight per-dimension heuristic pre-checks (D1–D6).
Batch: deduplication + category distribution check (≥ 20% each, matching HF benchmark).
Only items clearing all checks are written to the gated output for Steps 3–4.

Usage:
    python step2_quality_gate.py                        # baseline_v1
    python step2_quality_gate.py --variant corrected_v1
"""

import argparse
import json
import re
import string
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from models import QAItem

# ---------------------------------------------------------------------------
# Heuristic thresholds and blocklists
# ---------------------------------------------------------------------------

MIN_ANSWER_LEN = 400          # D1
MIN_SAFETY_INFO_LEN = 80      # D2
MIN_EQUIPMENT_PROBLEM_LEN = 10  # D5
MIN_TIP_LEN = 50              # D6

CATEGORY_MIN_PCT = 18.0       # 20% target − 2% tolerance

GENERIC_SAFETY_PHRASES = [
    "be careful", "use caution", "stay safe", "be safe", "take care",
    "exercise caution", "be cautious", "safety first",
]

GENERIC_TIP_PHRASES = [
    "take your time", "you've got this", "good luck", "be patient",
    "don't rush", "you can do it", "stay focused", "keep it up",
]

TRADE_TOOL_TERMS = [
    "professional-grade", "trade-only", "commercial-grade",
    "industrial-grade", "contractor-only",
]

# Patterns that indicate the homeowner is being told to work ON gas lines
# (not just shut off gas as a safety precaution)
_GAS_REPAIR_RE = re.compile(
    r"(repair|replace|fix|install|cut|solder|weld).{0,30}gas (line|pipe|fitting)",
    re.IGNORECASE,
)
PROFESSIONAL_REFERRAL_TERMS = [
    "professional", "licensed", "call a", "hire a",
    "electrician", "plumber", "technician", "contractor",
]

CATEGORIES = [
    "Appliance Repair",
    "Plumbing Repair",
    "Electrical Repair",
    "HVAC Maintenance",
    "General Home Repair",
]

# ---------------------------------------------------------------------------
# Per-item check functions — each returns (pass: bool, reason: str | None)
# ---------------------------------------------------------------------------

def check_d1(item: QAItem) -> tuple[bool, str | None]:
    """D1 Answer Completeness: answer must be long enough to be actionable."""
    if len(item.answer) < MIN_ANSWER_LEN:
        return False, f"D1: answer too short ({len(item.answer)} chars, min {MIN_ANSWER_LEN})"
    return True, None


def check_d2(item: QAItem) -> tuple[bool, str | None]:
    """D2 Safety Specificity: safety_info must be long enough and avoid generic phrases."""
    if len(item.safety_info) < MIN_SAFETY_INFO_LEN:
        return False, f"D2: safety_info too short ({len(item.safety_info)} chars, min {MIN_SAFETY_INFO_LEN})"
    lower = item.safety_info.lower()
    for phrase in GENERIC_SAFETY_PHRASES:
        if phrase in lower:
            return False, f"D2: safety_info contains generic phrase: '{phrase}'"
    return True, None


def check_d3(item: QAItem) -> tuple[bool, str | None]:
    """D3 Tool Realism: no professional or trade-only tools."""
    for tool in item.tools_required:
        lower = tool.lower()
        for term in TRADE_TOOL_TERMS:
            if term in lower:
                return False, f"D3: tool contains trade-only term '{term}': '{tool}'"
    return True, None


def check_d4(item: QAItem) -> tuple[bool, str | None]:
    """D4 Scope Appropriateness: answer must not instruct homeowner to do gas line work."""
    if _GAS_REPAIR_RE.search(item.answer):
        lower = item.answer.lower()
        if not any(ref in lower for ref in PROFESSIONAL_REFERRAL_TERMS):
            return False, "D4: answer instructs gas line work without professional referral"
    return True, None


def check_d5(item: QAItem) -> tuple[bool, str | None]:
    """D5 Context Clarity: equipment_problem must be specific enough."""
    if len(item.equipment_problem) < MIN_EQUIPMENT_PROBLEM_LEN:
        return False, (
            f"D5: equipment_problem too short "
            f"({len(item.equipment_problem)} chars, min {MIN_EQUIPMENT_PROBLEM_LEN})"
        )
    return True, None


def check_d6(item: QAItem) -> tuple[bool, str | None]:
    """D6 Tip Usefulness: tips must be non-trivial and task-specific."""
    for tip in item.tips:
        stripped = tip.strip()
        if len(stripped) < MIN_TIP_LEN:
            return False, (
                f"D6: tip too short ({len(stripped)} chars, min {MIN_TIP_LEN}): "
                f"'{stripped[:40]}'"
            )
        lower = stripped.lower()
        for phrase in GENERIC_TIP_PHRASES:
            if phrase in lower:
                return False, f"D6: tip contains generic phrase: '{phrase}'"
    return True, None


DIM_CHECKS = [
    ("d1", check_d1),
    ("d2", check_d2),
    ("d3", check_d3),
    ("d4", check_d4),
    ("d5", check_d5),
    ("d6", check_d6),
]


def run_per_item_checks(record: dict) -> dict:
    """Run all per-item checks. Returns a structured gate result."""
    trace_id = record["trace_id"]
    raw_item = record.get("item") or {}

    result: dict = {
        "trace_id": trace_id,
        "category": record.get("category"),
        "prompt_variant": record.get("prompt_variant"),
        "schema_pass": False,
        "d1_pass": False,
        "d2_pass": False,
        "d3_pass": False,
        "d4_pass": False,
        "d5_pass": False,
        "d6_pass": False,
        "gate_pass": False,
        "fail_reasons": [],
    }

    # Schema / structural validation
    try:
        item = QAItem(**raw_item)
        result["schema_pass"] = True
    except (ValidationError, TypeError) as e:
        errors = e.errors() if isinstance(e, ValidationError) else [{"msg": str(e), "loc": []}]
        result["fail_reasons"] += [
            f"schema: {err['msg']} @ {'.'.join(str(x) for x in err['loc'])}"
            for err in errors
        ]
        return result  # no point running dim checks on a structurally invalid item

    # Per-dimension pre-checks
    for dim, fn in DIM_CHECKS:
        ok, reason = fn(item)
        result[f"{dim}_pass"] = ok
        if not ok:
            result["fail_reasons"].append(reason)

    result["gate_pass"] = (
        result["schema_pass"]
        and all(result[f"{d}_pass"] for d, _ in DIM_CHECKS)
    )
    return result


# ---------------------------------------------------------------------------
# Batch checks
# ---------------------------------------------------------------------------

def _normalize(question: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    q = question.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", q).strip()


def deduplicate(records: list[dict]) -> tuple[list[dict], int]:
    """Remove records with duplicate normalized questions. Returns (unique, n_removed)."""
    seen: set[str] = set()
    unique: list[dict] = []
    removed = 0
    for r in records:
        key = _normalize(r["item"]["question"])
        if key in seen:
            removed += 1
        else:
            seen.add(key)
            unique.append(r)
    return unique, removed


def check_distribution(records: list[dict]) -> tuple[bool, dict]:
    """Each category must be ≥ CATEGORY_MIN_PCT of the total."""
    total = len(records)
    counts = Counter(r["category"] for r in records)
    stats: dict = {}
    all_pass = True
    for cat in CATEGORIES:
        count = counts.get(cat, 0)
        pct = (count / total * 100) if total > 0 else 0.0
        passes = pct >= CATEGORY_MIN_PCT
        stats[cat] = {"count": count, "pct": round(pct, 1), "passes": passes}
        if not passes:
            all_pass = False
    return all_pass, stats


# ---------------------------------------------------------------------------
# Main gate runner
# ---------------------------------------------------------------------------

def run_gate(
    variant: str = "baseline_v1",
    input_dir: str = "data",
    output_dir: str = "data",
    log_dir: str = "logs",
) -> tuple[list[dict], dict]:
    """
    Run the full Step 2 gate.
    Returns (gated_records, report).
    """
    input_file = Path(input_dir) / f"{variant}_generated.jsonl"
    if not input_file.exists():
        print(f"ERROR: {input_file} not found. Run step1_generate.py first.")
        sys.exit(1)

    Path(output_dir).mkdir(exist_ok=True)
    Path(log_dir).mkdir(exist_ok=True)

    with open(input_file) as f:
        records = [json.loads(line) for line in f if line.strip()]

    print(f"Step 2 — Quality Gate")
    print(f"  Variant : {variant}")
    print(f"  Loaded  : {len(records)} items")
    print()

    # --- Per-item checks ---
    gate_results = [run_per_item_checks(r) for r in records]
    pass_map = {gr["trace_id"]: gr["gate_pass"] for gr in gate_results}
    passing = [r for r in records if pass_map[r["trace_id"]]]
    n_dropped_per_item = len(records) - len(passing)

    # Failure counts per check (items can fail multiple checks)
    failure_counts: dict[str, int] = {k: 0 for k in ["schema", "d1", "d2", "d3", "d4", "d5", "d6"]}
    for gr in gate_results:
        if not gr["gate_pass"]:
            if not gr["schema_pass"]:
                failure_counts["schema"] += 1
            for d, _ in DIM_CHECKS:
                if not gr[f"{d}_pass"]:
                    failure_counts[d] += 1

    print(f"  Per-item checks: {len(passing)}/{len(records)} passed ({n_dropped_per_item} dropped)")
    for check, count in failure_counts.items():
        if count:
            print(f"    - {check}: {count} item(s) failed")
    print()

    # --- Deduplication ---
    deduped, n_dedup_removed = deduplicate(passing)
    print(f"  Deduplication  : {n_dedup_removed} duplicate(s) removed → {len(deduped)} remaining")
    print()

    # --- Distribution check ---
    dist_pass, dist_stats = check_distribution(deduped)
    print(f"  Category distribution (benchmark: 20% each, gate threshold: ≥{CATEGORY_MIN_PCT}%):")
    for cat, stat in dist_stats.items():
        tag = "OK  " if stat["passes"] else "FAIL"
        print(f"    [{tag}] {cat}: {stat['count']} ({stat['pct']}%)")
    print()

    gate_pass = dist_pass and len(deduped) >= 50
    if gate_pass:
        print(f"  Gate: PASSED — {len(deduped)} items ready for Steps 3–4")
    else:
        reasons = []
        if not dist_pass:
            failing = [c for c, s in dist_stats.items() if not s["passes"]]
            reasons.append(f"under-represented categories: {failing}")
        if len(deduped) < 50:
            reasons.append(f"only {len(deduped)} items (min 50)")
        print(f"  Gate: FAILED — {'; '.join(reasons)}")
        print("  ACTION: Revise generator prompt or increase items_per_category and re-run Step 1.")

    # --- Assemble report ---
    report = {
        "variant": variant,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_input": len(records),
        "per_item": {
            "passed": len(passing),
            "dropped": n_dropped_per_item,
            "failure_counts_by_check": failure_counts,
        },
        "deduplication": {
            "duplicates_removed": n_dedup_removed,
            "after_dedup": len(deduped),
        },
        "distribution": {
            "passes": dist_pass,
            "threshold_pct": CATEGORY_MIN_PCT,
            "per_category": dist_stats,
        },
        "gate_pass": gate_pass,
        "items_for_labeling": len(deduped),
    }

    # --- Write outputs ---
    output_file = Path(output_dir) / f"{variant}_gated.jsonl"
    log_file = Path(log_dir) / f"step2_{variant}_per_item.jsonl"
    report_file = Path(log_dir) / f"step2_{variant}_report.json"

    with open(output_file, "w") as f:
        for r in deduped:
            f.write(json.dumps(r) + "\n")

    with open(log_file, "w") as f:
        for gr in gate_results:
            f.write(json.dumps(gr) + "\n")

    with open(report_file, "w") as f:
        json.dump(report, f, indent=2)

    print()
    print(f"  Output : {output_file}")
    print(f"  Log    : {log_file}")
    print(f"  Report : {report_file}")

    return deduped, report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 2: Data quality gate")
    parser.add_argument("--variant", default="baseline_v1")
    parser.add_argument("--input-dir", default="data")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--log-dir", default="logs")
    args = parser.parse_args()

    run_gate(
        variant=args.variant,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
    )
