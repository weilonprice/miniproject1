#!/usr/bin/env python3
"""
Step 5: Analysis & Visualization
Aggregates human labels, LLM judge labels, and Step 2 gate results into
segment-level metrics and produces all required charts.

Usage:
    python step5_analysis.py                          # baseline_v1, judge_v1
    python step5_analysis.py --corrected-variant corrected_v1  # adds before/after chart
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend; no display required
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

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

DIM_LABELS = ["D1\nCompleteness", "D2\nSafety", "D3\nTools", "D4\nScope", "D5\nClarity", "D6\nTips"]
DIM_LABELS_SHORT = ["D1", "D2", "D3", "D4", "D5", "D6"]

CATEGORIES = [
    "Appliance Repair",
    "Plumbing Repair",
    "Electrical Repair",
    "HVAC Maintenance",
    "General Home Repair",
]

CAT_SHORT = ["Appliance", "Plumbing", "Electrical", "HVAC", "General"]

BENCHMARK_PCT = 20.0          # each category is 20% of the HF benchmark

# Quality thresholds (spec)
THRESHOLDS = {
    "answer_completeness": 85,
    "safety_specificity": 90,
    "tool_realism": 95,
    "scope_appropriateness": 95,
    "context_clarity": 90,
    "tip_usefulness": 85,
    "overall": 80,
}

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_jsonl(path: Path) -> pd.DataFrame:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def load_judge_labels(variant: str, judge_version: str, data_dir: Path) -> pd.DataFrame:
    path = data_dir / f"{variant}_{judge_version}_labels.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Judge labels not found: {path}")
    df = _load_jsonl(path)
    success_mask = df["judge_success"].fillna(True) if "judge_success" in df.columns else pd.Series([True] * len(df))
    return df[success_mask]


def load_human_labels(variant: str, data_dir: Path) -> pd.DataFrame:
    path = data_dir / f"{variant}_human_labels.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Human labels not found: {path}")
    return _load_jsonl(path)


def load_gated_items(variant: str, data_dir: Path) -> pd.DataFrame:
    path = data_dir / f"{variant}_gated.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Gated items not found: {path}")
    df = _load_jsonl(path)
    # Flatten category from record level
    if "category" not in df.columns and "item" in df.columns:
        df["category"] = df["item"].apply(lambda x: x.get("category") if isinstance(x, dict) else None)
    return df

# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def compute_agreement(human_df: pd.DataFrame, judge_df: pd.DataFrame) -> pd.DataFrame:
    """Per-dimension agreement between human and LLM judge on shared items."""
    merged = human_df[["trace_id"] + DIMENSIONS].merge(
        judge_df[["trace_id"] + DIMENSIONS],
        on="trace_id",
        suffixes=("_human", "_judge"),
    )
    rows = []
    for dim in DIMENSIONS:
        h = merged[f"{dim}_human"]
        j = merged[f"{dim}_judge"]
        agree = (h == j).sum()
        total = len(merged)
        rows.append({
            "dimension": dim,
            "n_items": total,
            "n_agree": int(agree),
            "agreement_pct": round(100 * agree / total, 1) if total > 0 else 0.0,
        })
    return pd.DataFrame(rows)


def compute_segment_metrics(judge_df: pd.DataFrame, segment_col: str = "category") -> pd.DataFrame:
    """Per-dimension pass rate per segment (for the LLM judge)."""
    rows = []
    for seg_val, group in judge_df.groupby(segment_col):
        row = {"segment": seg_val, "n_items": len(group)}
        for dim in DIMENSIONS:
            row[dim] = round(100 * group[dim].mean(), 1) if dim in group else None
        row["overall"] = round(100 * group["overall_pass"].mean(), 1) if "overall_pass" in group else None
        rows.append(row)
    return pd.DataFrame(rows)


def compute_overall_metrics(judge_df: pd.DataFrame) -> dict:
    metrics = {"n_items": len(judge_df)}
    for dim in DIMENSIONS:
        metrics[f"{dim}_pass_rate"] = round(100 * judge_df[dim].mean(), 1)
    metrics["overall_pass_rate"] = round(100 * judge_df["overall_pass"].mean(), 1)
    return metrics

# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------

PALETTE_PASS = "#4C9BE8"
PALETTE_FAIL = "#E87C4C"
PALETTE_AGREE = "#5CB85C"
PALETTE_DISAGREE = "#D9534F"
PALETTE_BEFORE = "#7B9ED9"
PALETTE_AFTER = "#5CB85C"
PALETTE_BENCHMARK = "#AAAAAA"

def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")

# ---------------------------------------------------------------------------
# Chart 1: Per-dimension pass rate (LLM judge)
# ---------------------------------------------------------------------------

def plot_pass_rates(judge_df: pd.DataFrame, vis_dir: Path, label: str = "baseline") -> None:
    rates = [100 * judge_df[d].mean() for d in DIMENSIONS]
    overall = 100 * judge_df["overall_pass"].mean()

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = [PALETTE_PASS if r >= THRESHOLDS[d] else PALETTE_FAIL
              for r, d in zip(rates, DIMENSIONS)]
    bars = ax.bar(DIM_LABELS, rates, color=colors, edgecolor="white", linewidth=0.8)

    # Threshold lines
    for i, (d, bar) in enumerate(zip(DIMENSIONS, bars)):
        ax.plot([bar.get_x(), bar.get_x() + bar.get_width()],
                [THRESHOLDS[d], THRESHOLDS[d]], color="black", linewidth=1.2, linestyle="--")

    ax.axhline(THRESHOLDS["overall"], color="red", linewidth=1.2, linestyle=":",
               label=f"Overall threshold ({THRESHOLDS['overall']}%)")

    for bar, rate in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{rate:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_ylim(0, 110)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_xlabel("Quality Dimension", fontsize=12)
    ax.set_ylabel("Pass Rate", fontsize=12)
    ax.set_title(
        f"Per-Dimension Pass Rate — LLM Judge ({label})\n"
        f"Overall: {overall:.1f}%  |  dashed lines = per-dim thresholds",
        fontsize=13, fontweight="bold",
    )
    ax.legend(fontsize=9)
    fig.tight_layout()
    _save(fig, vis_dir / f"pass_rates_{label}.png")

# ---------------------------------------------------------------------------
# Chart 2: Segment heatmap (categories × 6 dimensions)
# ---------------------------------------------------------------------------

def plot_segment_heatmap(judge_df: pd.DataFrame, vis_dir: Path, label: str = "baseline") -> None:
    seg_metrics = compute_segment_metrics(judge_df, "category")
    seg_metrics = seg_metrics.set_index("segment").reindex(CATEGORIES)

    matrix = seg_metrics[DIMENSIONS].values.astype(float)

    fig, ax = plt.subplots(figsize=(11, 4))
    sns.heatmap(
        matrix,
        ax=ax,
        annot=True,
        fmt=".0f",
        cmap="RdYlGn",
        vmin=0,
        vmax=100,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Pass Rate (%)", "shrink": 0.8},
        xticklabels=DIM_LABELS_SHORT,
        yticklabels=CAT_SHORT,
    )
    ax.set_xlabel("Quality Dimension", fontsize=12)
    ax.set_ylabel("Repair Category", fontsize=12)
    ax.set_title(
        f"Segment Heatmap — LLM Judge Pass Rate by Category ({label})",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout()
    _save(fig, vis_dir / f"segment_heatmap_{label}.png")

# ---------------------------------------------------------------------------
# Chart 3: Human vs. LLM agreement
# ---------------------------------------------------------------------------

def plot_agreement(agreement_df: pd.DataFrame, vis_dir: Path, label: str = "baseline") -> None:
    rates = agreement_df["agreement_pct"].tolist()
    colors = [PALETTE_AGREE if r >= 80 else PALETTE_DISAGREE for r in rates]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(DIM_LABELS, rates, color=colors, edgecolor="white", linewidth=0.8)
    ax.axhline(80, color="black", linewidth=1.2, linestyle="--", label="80% agreement threshold")

    for bar, rate in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{rate:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    n = agreement_df["n_items"].iloc[0] if not agreement_df.empty else "?"
    ax.set_ylim(0, 110)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_xlabel("Quality Dimension", fontsize=12)
    ax.set_ylabel("Agreement Rate", fontsize=12)
    ax.set_title(
        f"Human vs. LLM Judge Agreement by Dimension ({label})\n"
        f"n = {n} shared items  |  green = ≥ 80%, red = needs calibration",
        fontsize=13, fontweight="bold",
    )
    ax.legend(fontsize=9)
    fig.tight_layout()
    _save(fig, vis_dir / f"agreement_{label}.png")

# ---------------------------------------------------------------------------
# Chart 4: Category distribution vs. benchmark
# ---------------------------------------------------------------------------

def plot_distribution(judge_df: pd.DataFrame, vis_dir: Path, label: str = "baseline") -> None:
    counts = judge_df["category"].value_counts()
    total = len(judge_df)
    gen_pcts = [100 * counts.get(c, 0) / total for c in CATEGORIES]
    bench_pcts = [BENCHMARK_PCT] * len(CATEGORIES)

    x = np.arange(len(CATEGORIES))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 5))
    bars_gen = ax.bar(x - width / 2, gen_pcts, width, label="Generated", color=PALETTE_PASS, edgecolor="white")
    bars_bench = ax.bar(x + width / 2, bench_pcts, width, label="Benchmark (HF)", color=PALETTE_BENCHMARK, edgecolor="white")

    for bar, pct in zip(bars_gen, gen_pcts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{pct:.1f}%", ha="center", va="bottom", fontsize=9)
    for bar, pct in zip(bars_bench, bench_pcts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{pct:.1f}%", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(CAT_SHORT, fontsize=11)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_ylim(0, 35)
    ax.set_xlabel("Repair Category", fontsize=12)
    ax.set_ylabel("Share of Dataset (%)", fontsize=12)
    ax.set_title(
        f"Category Distribution: Generated vs. Benchmark ({label})\n"
        f"n(generated) = {total}  |  n(benchmark) = 5,000",
        fontsize=13, fontweight="bold",
    )
    ax.legend(fontsize=10)
    fig.tight_layout()
    _save(fig, vis_dir / f"distribution_{label}.png")

# ---------------------------------------------------------------------------
# Chart 5: Before / after per-dimension
# ---------------------------------------------------------------------------

def plot_before_after(
    baseline_df: pd.DataFrame,
    corrected_df: pd.DataFrame,
    vis_dir: Path,
) -> None:
    baseline_rates = [100 * baseline_df[d].mean() for d in DIMENSIONS]
    corrected_rates = [100 * corrected_df[d].mean() for d in DIMENSIONS]

    x = np.arange(len(DIMENSIONS))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 5))
    bars_b = ax.bar(x - width / 2, baseline_rates, width, label="Baseline", color=PALETTE_BEFORE, edgecolor="white")
    bars_c = ax.bar(x + width / 2, corrected_rates, width, label="Corrected", color=PALETTE_AFTER, edgecolor="white")

    for bar, rate in zip(bars_b, baseline_rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                f"{rate:.1f}%", ha="center", va="bottom", fontsize=8)
    for bar, rate in zip(bars_c, corrected_rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                f"{rate:.1f}%", ha="center", va="bottom", fontsize=8)

    base_overall = 100 * baseline_df["overall_pass"].mean()
    corr_overall = 100 * corrected_df["overall_pass"].mean()
    base_fail = 100 - base_overall
    corr_fail = 100 - corr_overall
    improvement = (base_fail - corr_fail) / base_fail * 100 if base_fail > 0 else 0

    ax.set_xticks(x)
    ax.set_xticklabels(DIM_LABELS, fontsize=10)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_ylim(0, 115)
    ax.set_xlabel("Quality Dimension", fontsize=12)
    ax.set_ylabel("Pass Rate", fontsize=12)
    ax.set_title(
        f"Before vs. After Prompt Correction — LLM Judge Pass Rate\n"
        f"Baseline overall: {base_overall:.1f}%  →  Corrected: {corr_overall:.1f}%  "
        f"|  Failure rate reduction: {improvement:.1f}%",
        fontsize=13, fontweight="bold",
    )
    ax.legend(fontsize=10)
    fig.tight_layout()
    _save(fig, vis_dir / "before_after.png")

# ---------------------------------------------------------------------------
# Metrics JSON
# ---------------------------------------------------------------------------

def save_metrics_json(
    judge_df: pd.DataFrame,
    human_df: pd.DataFrame,
    agreement_df: pd.DataFrame,
    vis_dir: Path,
    label: str,
) -> None:
    seg_metrics = compute_segment_metrics(judge_df, "category")
    overall = compute_overall_metrics(judge_df)

    report = {
        "label": label,
        "overall_metrics": overall,
        "agreement_per_dim": agreement_df.to_dict(orient="records"),
        "segment_metrics_by_category": seg_metrics.to_dict(orient="records"),
        "thresholds": THRESHOLDS,
        "dims_below_threshold": [
            d for d in DIMENSIONS
            if overall.get(f"{d}_pass_rate", 0) < THRESHOLDS[d]
        ],
        "agreement_below_80": [
            row["dimension"]
            for _, row in agreement_df.iterrows()
            if row["agreement_pct"] < 80
        ],
    }

    out = vis_dir / f"metrics_{label}.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Saved: {out}")
    return report

# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_analysis(
    variant: str = "baseline_v1",
    judge_version: str = "judge_v1",
    corrected_variant: str | None = None,
    corrected_judge_version: str | None = None,
    data_dir: str = "data",
    vis_dir: str = "visualizations",
    log_dir: str = "logs",
) -> dict:
    data_path = Path(data_dir)
    vis_path = Path(vis_dir)
    vis_path.mkdir(exist_ok=True)

    print(f"Step 5 — Analysis & Visualization")
    print(f"  Variant      : {variant}")
    print(f"  Judge version: {judge_version}")
    print()

    judge_df = load_judge_labels(variant, judge_version, data_path)
    human_df = load_human_labels(variant, data_path)
    agreement_df = compute_agreement(human_df, judge_df)

    print(f"  Loaded {len(judge_df)} judge labels, {len(human_df)} human labels")
    print(f"  Shared items for agreement: {agreement_df['n_items'].iloc[0]}")
    print()

    label = f"{variant}_{judge_version}"

    # Print quick summary
    overall_rate = 100 * judge_df["overall_pass"].mean()
    print(f"  Overall pass rate (LLM judge): {overall_rate:.1f}%")
    for dim in DIMENSIONS:
        rate = 100 * judge_df[dim].mean()
        threshold = THRESHOLDS[dim]
        status = "OK" if rate >= threshold else "BELOW TARGET"
        print(f"    {dim}: {rate:.1f}% (target ≥ {threshold}%)  [{status}]")
    print()
    print(f"  Human/LLM agreement per dimension:")
    for _, row in agreement_df.iterrows():
        status = "OK" if row["agreement_pct"] >= 80 else "NEEDS CALIBRATION"
        print(f"    {row['dimension']}: {row['agreement_pct']}%  [{status}]")
    print()

    print("  Generating charts...")
    plot_pass_rates(judge_df, vis_path, label)
    plot_segment_heatmap(judge_df, vis_path, label)
    plot_agreement(agreement_df, vis_path, label)
    plot_distribution(judge_df, vis_path, label)

    # Before/after chart — only if corrected data provided
    if corrected_variant:
        cj_version = corrected_judge_version or judge_version
        try:
            corrected_df = load_judge_labels(corrected_variant, cj_version, data_path)
            plot_before_after(judge_df, corrected_df, vis_path)
        except FileNotFoundError as e:
            print(f"  [skip before/after] {e}")

    report = save_metrics_json(judge_df, human_df, agreement_df, vis_path, label)
    print()
    print(f"  Charts and metrics saved to {vis_path}/")

    return report

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 5: Analysis & visualization")
    parser.add_argument("--variant", default="baseline_v1")
    parser.add_argument("--judge-version", default="judge_v1", dest="judge_version")
    parser.add_argument("--corrected-variant", default=None, dest="corrected_variant")
    parser.add_argument("--corrected-judge-version", default=None, dest="corrected_judge_version")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--vis-dir", default="visualizations")
    parser.add_argument("--log-dir", default="logs")
    args = parser.parse_args()

    run_analysis(
        variant=args.variant,
        judge_version=args.judge_version,
        corrected_variant=args.corrected_variant,
        corrected_judge_version=args.corrected_judge_version,
        data_dir=args.data_dir,
        vis_dir=args.vis_dir,
        log_dir=args.log_dir,
    )
