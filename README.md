# An Empirical Study of Process Reward Models in Small-Scale Language Models

This repository contains the official source code and experimental data for our paper
[An Empirical Study of Process Reward Models in Small-Scale Language Models](https://doi.org/10.1016/j.ins.2026.124598),
published in **Information Sciences** (Elsevier), article 124598.

**Authors:** Wei Wu, Jiacheng Yang, Yudi Zhang, Jiaxu Zhao, Jianxin Wang, and Meng Fang.

We evaluate 13 process reward models (PRMs) on GSM8K, MATH500, and AIME.
The analyses cover step verification, error localization, answer selection,
candidate budgets, and inference time.

[Result tables](experiments/runs/) · [Figures](figures/) · [Data guide](DATA.md) · [Record inventory](records.csv)

## Getting started

The code, result tables, figures and data are all in this repository.
Clone it or use **Code → Download ZIP** and extract the ZIP. Use Python 3.11
on Linux. The commands below restore the analysis inputs and replay the
MATH500 generator comparison on CPU.

```bash
git clone https://github.com/AIandBD/prm.git
cd prm
python -m pip install -r requirements-analysis.txt
python unpack_results.py
python experiments/replay_generator_comparisons.py
```

To inspect candidate solutions, PRM scores and timing records, install the
`zstd` command-line tool and allow 16 GB of free space. The following command
also restores the raw records from [data/records/](data/records/):

```bash
python unpack_results.py --records
```

## Environment and execution

`requirements-reproduction.txt` additionally records the model-inference
environment. Model inference requires separately downloaded model weights and
suitable GPUs. CPU result replay does not require model weights or GPUs.

The scripts write results under `experiments/runs/`. To check the distributed
tables, figures and data parts before running an analysis, use
`sha256sum -c SHA256SUMS` from the repository root.

Paths use package-relative locations. For new model inference, set
`PRM_MODEL_ROOT` to the downloaded model directory and `PRM_ORIGINAL_DATA` to the
separate candidate archive directory; their defaults are `models/` and
`candidate_archives/`. Neither directory is needed for the CPU replay commands.
The analysis inputs retain question identifiers and reference answers where needed.

`original_workflow/` contains the initial Search-and-Learn evaluation code, its
configurations and aggregated outputs. The 45 CSV tables and 28 PDF figures
can be viewed directly on GitHub.

## Results and commands

| Analysis | Scripts and saved records |
| --- | --- |
| Generator baselines | `generator_baseline_summary.csv`, `generator_baseline_outcomes.jsonl`, `generator_baselines.py` |
| Generator comparisons | Paired predictions, analysis protocol and replay results in `experiments/runs/generator_comparison/` |
| Human-step evaluation | `summarize_revision.py`, `analyze_process_metrics.py`, the 13 `process_*.jsonl` files and their metadata |
| Six aggregation rules and weighting controls | `replay_mechanism_tables.py`, compact question records and reference CSVs |
| Matched PRMs | `analyze_matched_supervision.py` and paired outcomes in `experiments/runs/matched_supervision/` |
| Question-disjoint calibration | `crossfit_calibration.py`, `calibration_followup.py`, held-out question records, fitted mappings and per-model summaries |
| Length-conditioned aggregation | `targeted_length_aggregation.py`, `length_inputs/` and 13-model result CSVs |
| Independent generation | `analyze_multiseed.py`, per-question outcomes and generation metadata |
| Measured cost and resource comparisons | `analyze_cost100.py`, `analyze_adjacent_budget_cost.py`, timings and accuracy records |
| QwQ-AIME selection | `analyze_qwq_expansion.py`, question outcomes and generation and scoring configurations |

The outcome calibration summaries and length-conditioned aggregation comparisons
cover all 13 PRMs. `reference_table_scope.json` describes the settings included
in the reference CSVs.

The following commands replay saved records without candidate generation,
model scoring, weight updates or timing measurements:

```bash
python experiments/summarize_revision.py --process-only
python experiments/analyze_process_metrics.py --root experiments/runs/main
python experiments/replay_mechanism_tables.py --root experiments/runs/main --verify-reference
python experiments/paired_revision_stats.py --root experiments/runs/main --primary-only
python experiments/analyze_multiseed.py --root experiments/runs/main --from-outcomes
python experiments/targeted_length_aggregation.py --output experiments/runs/length_aggregation --workers 2
python experiments/analyze_cost100.py --root experiments/runs/cost --from-inputs
python experiments/analyze_adjacent_budget_cost.py
python experiments/analyze_qwq_expansion.py --root experiments/runs/qwq_aime --suite aime90 --from-outcomes
python experiments/replay_generator_comparisons.py
python experiments/analyze_matched_supervision.py --output experiments/runs/matched_supervision
```
