[README.md](https://github.com/user-attachments/files/30632607/README.md)
# Synthetic Data Generation Pipeline with LLM-as-Judge Evaluation

An end-to-end Python pipeline that generates synthetic Q&A training data for a home-repair assistant, then **proves the data is good** — using schema validation, quality gates, human + LLM-as-Judge labeling, judge calibration, and data-driven prompt iteration.

The goal isn't just generating data. It's building a measurable feedback loop: generate → evaluate → diagnose the worst failure segment → fix the prompt → prove the improvement with before/after metrics.

## Why this exists

Training a domain assistant requires large volumes of accurate, safe Q&A data, and writing it by hand doesn't scale. LLMs can generate it cheaply — but they also produce vague tips, unrealistic tool lists, and dangerously generic safety advice. Raw generation without evaluation is worthless as training data.

This pipeline treats data quality as an engineering problem: every item is validated, gated, labeled on six quality dimensions by both a human reviewer and an independent LLM judge, and traced end-to-end so any label can be audited.

## Architecture

```
┌─────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐
│  1. Generate │──▶│ 2. Quality   │──▶│ 3. Human     │──▶│ 5. Analysis  │
│  (Instructor │   │    Gate      │   │    Labeling  │   │  & Segment   │
│  + Pydantic) │   │ (schema +    │   │    (CLI)     │   │    Heatmap   │
└─────────────┘   │  dedup +     │   ├──────────────┤   └──────┬───────┘
       ▲          │  distribution)│   │ 4. LLM-as-   │          │
       │          └──────────────┘   │    Judge     │          ▼
       │                             └──────────────┘   ┌──────────────┐
       └─────────────────────────────────────────────── │ 6. Iterate   │
                    targeted prompt corrections          │ (calibrate   │
                                                         │  judge, then │
                                                         │  fix worst   │
                                                         │  segment)    │
                                                         └──────────────┘
```

**Step 1 — Generation.** A single parameterized prompt (conditioned on repair category) generates structured Q&A items via the `instructor` library, with Pydantic enforcing a 7-field schema (question, answer, equipment problem, tools, steps, safety info, tips). Malformed LLM responses are retried and logged — the pipeline never crashes on one bad output.

**Step 2 — Quality gate.** A cheap first-pass filter before any expensive labeling: Pydantic structural validation, heuristic per-dimension pre-checks (e.g., generic-phrase block-lists like "be careful", minimum safety-info length, unrealistic-tool block-lists), deduplication via normalized question matching, and a category-distribution check against a 5,000-item Hugging Face benchmark ([dipenbhuva/home-diy-repair-qa](https://huggingface.co/datasets/dipenbhuva/home-diy-repair-qa)) — each of the 5 repair categories must hold ≥ 20% of the set.

**Steps 3 & 4 — Dual labeling.** Every gated item is scored pass/fail on the same six quality dimensions by two independent labelers: a human reviewer (via a CLI labeling tool) and an LLM-as-Judge running at low temperature with structured output. Both write identical record shapes keyed by `trace_id`, so agreement can be computed per dimension.

**Step 5 — Analysis.** Labels and gate results aggregate into segment-level metrics (by category and prompt variant): per-dimension pass rates, human/LLM agreement, and a segment × dimension failure heatmap — the primary diagnostic for deciding what to fix.

**Step 6 — Two-phase iteration.** The part that makes this a pipeline rather than a script:
- **Phase A — calibrate the judge.** If human/LLM agreement falls below 80% on any dimension, the *judge* prompt gets fixed first (tighter rubrics, pass/fail examples) and re-run on the same items. An uncalibrated judge produces meaningless scores.
- **Phase B — fix the generator.** With a trusted judge, rank segments by failure rate, target the worst segment × worst dimension, make one targeted generation-prompt change, re-run, and measure the before/after improvement ratio.

Every prompt change is documented in an iteration log with hypothesis, result, and keep/revert decision.

## The 6 Quality Dimensions

| Dimension | What fails |
|---|---|
| **Answer Completeness** | Answers that stop short of a full end-to-end repair |
| **Safety Specificity** | Generic warnings ("be careful") instead of the actual hazard + precaution |
| **Tool Realism** | Professional or specialty tools a homeowner wouldn't own |
| **Scope Appropriateness** | Amateur instructions for jobs that genuinely need a professional |
| **Context Clarity** | Answers that don't address the stated equipment problem |
| **Tip Usefulness** | Tips that restate a step or offer generic encouragement |

An item passes overall only if **all six** dimensions pass.

## Results

<!-- TODO: replace with your actual run numbers -->
| Metric | Baseline | After correction |
|---|---|---|
| Overall failure rate | XX% | XX% (**XX% reduction**) |
| Worst dimension (DX) pass rate | XX% | XX% |
| Human/LLM judge agreement (min across dims) | XX% | ≥ 80% on all 6 |
| Schema validation pass rate | ≥ 95% | ≥ 95% |

Sample visualizations from `visualizations/`:

<!-- TODO: embed 2–3 of your actual chart PNGs here, e.g.: -->
<!-- ![Segment heatmap](visualizations/segment_heatmap.png) -->
<!-- ![Before/after per dimension](visualizations/before_after.png) -->

## Tech Stack

- **Python 3.10+**
- **[Instructor](https://github.com/jxnl/instructor)** — schema-enforced structured LLM output for both the generator and the judge
- **Pydantic** — data models and validation for the Q&A schema and 6-dimension label records
- **Matplotlib / Seaborn** — failure heatmaps and before/after charts
- **JSONL/JSON logging** — per-item trace records spanning all pipeline steps for full auditability

## Running the pipeline

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your API key
export ANTHROPIC_API_KEY=...   # or OPENAI_API_KEY depending on configured provider

# 3. Generate the baseline dataset (50+ items across 5 categories)
python -m pipeline.generate

# 4. Run the quality gate (schema, pre-checks, dedup, distribution)
python -m pipeline.quality_gate

# 5. Label: human CLI reviewer (20+ items) and LLM judge (all items)
python -m pipeline.label_human
python -m pipeline.label_judge

# 6. Analyze and produce charts
python -m pipeline.analyze

# 7. Iterate: re-run judge or generator after prompt corrections
python -m pipeline.iterate
```

<!-- TODO: adjust module/script names above to match your actual entry points -->

Each step is independently runnable and writes its output (JSONL data, JSON metrics, PNG charts) to disk, so Step 6 corrections can be re-run without regenerating the baseline.

## Project structure

```
├── pipeline/
│   ├── generate.py        # Step 1: category-parameterized generation via Instructor
│   ├── quality_gate.py    # Step 2: schema + heuristic pre-checks + dedup + distribution
│   ├── label_human.py     # Step 3: CLI labeling tool (6-dim pass/fail)
│   ├── label_judge.py     # Step 4: LLM-as-Judge, low temp, structured output
│   ├── analyze.py         # Step 5: segment metrics + charts
│   ├── iterate.py         # Step 6: judge calibration + generator correction
│   ├── schemas.py         # Pydantic models (Q&A item, label record, trace record)
│   └── prompts/           # Versioned generator + judge prompt templates
├── data/                  # Generated datasets (JSONL), labels, trace records
├── visualizations/        # Output charts (PNG)
├── iteration_log.md       # Documented prompt-change history with before/after metrics
└── README.md
```

<!-- TODO: adjust to your actual layout -->

## Design decisions worth noting

**Why gate before labeling?** Human review and judge calls are the expensive part of the loop. The Step 2 gate drops obviously-broken items with cheap heuristics first, so labeling effort is only spent on plausible candidates.

**Why calibrate the judge before trusting it?** An LLM judge can be systematically too strict or too lenient, and without a human reference on the same items there's no way to know. Judge calibration (Phase A) comes strictly before generator correction (Phase B) — otherwise you're optimizing against a broken metric.

**Why binary per-dimension scores instead of a 1–10 quality score?** Aggregate scores hide the structure of the problem. Six binary dimensions make failures diagnosable: if 80% of failures cluster in one dimension of one category, that's a single targeted prompt fix.

**Why one targeted prompt change per iteration?** Changing everything at once makes improvements untraceable. Every correction in the iteration log maps to a specific segment's failure on a specific dimension, with before/after numbers.

## What I'd improve next

- Per-item auto-correction: regenerate only the flagged fields of a failed item instead of correcting at the prompt level
- Embedding-based dedup to catch semantic near-duplicates that normalized string matching misses
- Multi-run evaluation tracking (Braintrust or similar) to visualize failure-rate trends across iterations rather than a single before/after
- Difficulty-tiered generation to test whether harder repairs correlate with specific dimension failures
