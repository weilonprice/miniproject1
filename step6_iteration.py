#!/usr/bin/env python3
"""
Step 6: Iteration — Judge Calibration (Phase A) → Generator Correction (Phase B)

Phase A: Verify human/LLM agreement ≥ 80% on every dimension. If any dimension
         is below threshold, the judge prompt must be revised before proceeding.
Phase B: Once the judge is trusted, identify the worst segment × dimension,
         correct the generator prompt, re-run Steps 1–5, and compute the
         before/after improvement ratio.

Usage:
    python step6_iteration.py                        # report Phase A/B status
    python step6_iteration.py --corrected-variant corrected_v1  # compute improvement
"""

import argparse
import json
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DIMENSIONS = [
    "answer_completeness",
    "safety_specificity",
    "tool_realism",
    "scope_appropriateness",
    "context_clarity",
    "tip_usefulness",
]

CATEGORIES = [
    "Appliance Repair",
    "Plumbing Repair",
    "Electrical Repair",
    "HVAC Maintenance",
    "General Home Repair",
]

AGREEMENT_THRESHOLD = 80.0
IMPROVEMENT_TARGET = 0.80   # >80% reduction in failure rate

# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_metrics(vis_dir: Path, label: str) -> dict:
    path = vis_dir / f"metrics_{label}.json"
    if not path.exists():
        raise FileNotFoundError(f"Metrics not found: {path}. Run step5_analysis.py first.")
    with open(path) as f:
        return json.load(f)


def load_judge_labels(variant: str, judge_version: str, data_dir: Path) -> pd.DataFrame:
    path = data_dir / f"{variant}_{judge_version}_labels.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Judge labels not found: {path}")
    return pd.DataFrame([r for r in _load_jsonl(path) if r.get("judge_success", True)])


def load_human_labels(variant: str, data_dir: Path) -> pd.DataFrame:
    path = data_dir / f"{variant}_human_labels.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Human labels not found: {path}")
    return pd.DataFrame(_load_jsonl(path))

# ---------------------------------------------------------------------------
# Phase A — Judge calibration
# ---------------------------------------------------------------------------

def run_phase_a(metrics: dict) -> tuple[bool, list[str]]:
    """
    Check human/LLM agreement per dimension.
    Returns (calibrated: bool, dims_below_threshold: list[str]).
    """
    below = metrics.get("agreement_below_80", [])
    calibrated = len(below) == 0
    return calibrated, below


def report_phase_a(metrics: dict) -> bool:
    print("Phase A — Judge Calibration")
    print(f"  Threshold: ≥ {AGREEMENT_THRESHOLD}% human/LLM agreement per dimension")
    print()

    agreement = {r["dimension"]: r["agreement_pct"] for r in metrics["agreement_per_dim"]}
    all_pass = True
    for dim in DIMENSIONS:
        pct = agreement.get(dim, 0.0)
        status = "OK  " if pct >= AGREEMENT_THRESHOLD else "FAIL"
        print(f"  [{status}] {dim}: {pct}%")
        if pct < AGREEMENT_THRESHOLD:
            all_pass = False

    print()
    if all_pass:
        print("  Result: CALIBRATED — all dimensions ≥ 80% agreement. Proceed to Phase B.")
    else:
        below = [d for d, p in agreement.items() if p < AGREEMENT_THRESHOLD]
        print(f"  Result: MISCALIBRATED on {below}")
        print("  Action: Revise judge prompt for those dimensions, re-run Step 4, recheck.")
    print()
    return all_pass

# ---------------------------------------------------------------------------
# Phase B — Generator correction
# ---------------------------------------------------------------------------

def find_worst_segment(judge_df: pd.DataFrame) -> tuple[str, str, float]:
    """
    Return (worst_category, worst_dimension, pass_rate_pct) using LLM judge labels.
    """
    worst_cat, worst_dim, worst_rate = None, None, 101.0
    for cat, group in judge_df.groupby("category"):
        for dim in DIMENSIONS:
            rate = 100 * group[dim].mean()
            if rate < worst_rate:
                worst_rate = rate
                worst_cat = cat
                worst_dim = dim
    return worst_cat, worst_dim, worst_rate


def report_phase_b(
    judge_df: pd.DataFrame,
    metrics: dict,
    variant: str,
    corrected_variant: str,
) -> tuple[str, str]:
    print("Phase B — Generator Correction")
    overall_fail = 100 - metrics["overall_metrics"]["overall_pass_rate"]
    print(f"  Baseline overall failure rate: {overall_fail:.1f}%")
    print()

    print("  Segment pass rates by category (LLM judge):")
    for cat, group in judge_df.groupby("category"):
        rates = {d: round(100 * group[d].mean(), 1) for d in DIMENSIONS}
        overall = round(100 * group["overall_pass"].mean(), 1)
        worst_dim = min(rates, key=rates.get)
        print(f"  {cat}")
        print(f"    overall: {overall}%  |  worst dim: {worst_dim} ({rates[worst_dim]}%)")

    worst_cat, worst_dim, worst_rate = find_worst_segment(judge_df)
    print()
    print(f"  Worst segment  : {worst_cat}")
    print(f"  Worst dimension: {worst_dim} ({worst_rate:.1f}% pass)")
    print()
    print(f"  Correction target  : improve {worst_dim} in {worst_cat}")
    print(f"  Corrected variant  : {corrected_variant} (see prompts.py)")
    print()
    print("  To apply correction:")
    print(f"    python step1_generate.py --variant {corrected_variant}")
    print(f"    python step2_quality_gate.py --variant {corrected_variant}")
    print(f"    python step4_llm_judge.py --variant {corrected_variant}")
    print(f"    python step5_analysis.py --variant {variant} --corrected-variant {corrected_variant}")
    print(f"    python step6_iteration.py --variant {variant} --corrected-variant {corrected_variant}")
    return worst_cat, worst_dim

# ---------------------------------------------------------------------------
# Improvement ratio
# ---------------------------------------------------------------------------

def compute_improvement(
    baseline_df: pd.DataFrame,
    corrected_df: pd.DataFrame,
) -> dict:
    base_fail = 1 - baseline_df["overall_pass"].mean()
    corr_fail = 1 - corrected_df["overall_pass"].mean()
    ratio = (base_fail - corr_fail) / base_fail if base_fail > 0 else 0.0

    per_dim = {}
    for dim in DIMENSIONS:
        b = 1 - baseline_df[dim].mean()
        c = 1 - corrected_df[dim].mean()
        per_dim[dim] = {
            "baseline_fail_rate": round(100 * b, 1),
            "corrected_fail_rate": round(100 * c, 1),
            "reduction_pct": round(100 * (b - c) / b, 1) if b > 0 else None,
        }

    return {
        "baseline_overall_fail_rate": round(100 * base_fail, 1),
        "corrected_overall_fail_rate": round(100 * corr_fail, 1),
        "improvement_ratio": round(ratio, 4),
        "improvement_pct": round(100 * ratio, 1),
        "meets_target": ratio >= IMPROVEMENT_TARGET,
        "per_dimension": per_dim,
    }


def report_improvement(improvement: dict) -> None:
    print("  Before/After Comparison:")
    print(f"    Baseline failure rate : {improvement['baseline_overall_fail_rate']}%")
    print(f"    Corrected failure rate: {improvement['corrected_overall_fail_rate']}%")
    print(f"    Improvement ratio     : {improvement['improvement_pct']}%  "
          f"(target > 80%)")
    status = "MET" if improvement["meets_target"] else "NOT MET"
    print(f"    Target (>80% reduction): {status}")
    print()
    print("  Per-dimension:")
    for dim, stats in improvement["per_dimension"].items():
        reduction = f"{stats['reduction_pct']}%" if stats["reduction_pct"] is not None else "N/A"
        print(f"    {dim}: {stats['baseline_fail_rate']}% → {stats['corrected_fail_rate']}%  (reduction: {reduction})")

# ---------------------------------------------------------------------------
# Iteration log
# ---------------------------------------------------------------------------

def append_iteration_log(entry: dict, log_dir: Path) -> None:
    log_file = log_dir / "iteration_log.jsonl"
    with open(log_file, "a") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"  Iteration log updated: {log_file}")


def build_iteration_entry(
    iteration: int,
    phase: str,
    change: str,
    hypothesis: str,
    result: str,
    decision: str,
    next_step: str,
    metrics: dict | None = None,
) -> dict:
    return {
        "iteration": iteration,
        "date": date.today().isoformat(),
        "phase": phase,
        "change": change,
        "hypothesis": hypothesis,
        "result": result,
        "decision": decision,
        "next_step": next_step,
        "metrics_snapshot": metrics,
    }

# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_iteration(
    variant: str = "baseline_v1",
    judge_version: str = "judge_v1",
    corrected_variant: str | None = None,
    corrected_judge_version: str | None = None,
    data_dir: str = "data",
    vis_dir: str = "visualizations",
    log_dir: str = "logs",
) -> None:
    data_path = Path(data_dir)
    vis_path = Path(vis_dir)
    log_path = Path(log_dir)
    log_path.mkdir(exist_ok=True)

    label = f"{variant}_{judge_version}"
    metrics = load_metrics(vis_path, label)
    judge_df = load_judge_labels(variant, judge_version, data_path)

    print("=" * 60)
    print("Step 6 — Iteration")
    print("=" * 60)
    print()

    # Phase A
    phase_a_ok = report_phase_a(metrics)

    if not phase_a_ok:
        print("  Cannot proceed to Phase B until judge is calibrated.")
        return

    # Phase B
    next_variant = corrected_variant or "corrected_v1"
    worst_cat, worst_dim = report_phase_b(judge_df, metrics, variant, next_variant)

    # Log Phase A completion
    phase_a_entry = build_iteration_entry(
        iteration=1,
        phase="A",
        change=f"Baseline generator prompt ({variant}) + judge prompt ({judge_version})",
        hypothesis="Establish baseline failure rate and verify judge calibration.",
        result=(
            f"Overall pass rate: {metrics['overall_metrics']['overall_pass_rate']}%. "
            f"Min human/LLM agreement: "
            f"{min(r['agreement_pct'] for r in metrics['agreement_per_dim'])}% "
            f"(all dimensions ≥ 80%). Judge is calibrated."
        ),
        decision="Phase A complete. Proceed to Phase B.",
        next_step=f"Correct generator prompt targeting {worst_dim} in {worst_cat}.",
        metrics=metrics["overall_metrics"],
    )
    append_iteration_log(phase_a_entry, log_path)

    # If corrected data is available, compute improvement
    if corrected_variant:
        cj_version = corrected_judge_version or judge_version
        print()
        print("=" * 60)
        print("Phase B — Improvement Results")
        print("=" * 60)
        print()
        try:
            corrected_df = load_judge_labels(corrected_variant, cj_version, data_path)
            improvement = compute_improvement(judge_df, corrected_df)
            report_improvement(improvement)

            # Save improvement report
            report_file = log_path / f"step6_improvement_{variant}_vs_{corrected_variant}.json"
            with open(report_file, "w") as f:
                json.dump(improvement, f, indent=2)
            print(f"\n  Report saved: {report_file}")

            # Log Phase B
            phase_b_entry = build_iteration_entry(
                iteration=2,
                phase="B",
                change=(
                    f"{corrected_variant}: Added explicit quality rules for all 6 dimensions — "
                    "specific safety hazard naming, homeowner-realistic tools, non-obvious tips, "
                    "and a coherent narrative answer format."
                ),
                hypothesis=(
                    f"{variant} omits all quality constraints, expected to fail on D2 "
                    "(generic safety phrases), D6 (vague tips), and D1 (incomplete answers). "
                    f"{corrected_variant} enforces each dimension explicitly."
                ),
                result=(
                    f"Baseline overall failure: {improvement['baseline_overall_fail_rate']}% → "
                    f"Corrected: {improvement['corrected_overall_fail_rate']}%. "
                    f"Improvement ratio: {improvement['improvement_pct']}%."
                ),
                decision="Keep" if improvement["meets_target"] else "Revise further — target not met.",
                next_step=(
                    "Target met — pipeline complete."
                    if improvement["meets_target"]
                    else "Identify next worst segment and apply additional targeted correction."
                ),
                metrics=improvement,
            )
            append_iteration_log(phase_b_entry, log_path)

        except FileNotFoundError as e:
            print(f"  Corrected data not found: {e}")
            print("  Run the pipeline with --variant corrected_v1 first.")

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 6: Iteration")
    parser.add_argument("--variant", default="baseline_v1")
    parser.add_argument("--judge-version", default="judge_v1", dest="judge_version")
    parser.add_argument("--corrected-variant", default=None, dest="corrected_variant")
    parser.add_argument("--corrected-judge-version", default=None, dest="corrected_judge_version")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--vis-dir", default="visualizations")
    parser.add_argument("--log-dir", default="logs")
    args = parser.parse_args()

    run_iteration(
        variant=args.variant,
        judge_version=args.judge_version,
        corrected_variant=args.corrected_variant,
        corrected_judge_version=args.corrected_judge_version,
        data_dir=args.data_dir,
        vis_dir=args.vis_dir,
        log_dir=args.log_dir,
    )
