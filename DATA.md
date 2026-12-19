# Data guide

All data parts are tracked in this repository. Run the commands in the
[README](README.md) from the repository root. The extraction script checks
each part against `SHA256SUMS` before restoring the files.

## Analysis inputs and results

Browse the [28 PDF figures](figures/) and [45 CSV tables](experiments/runs/)
directly. `python unpack_results.py` restores the remaining inputs from
[data/inputs/](data/inputs/) into the following folders under `experiments/runs/`:

| Folder | Contents |
| --- | --- |
| `main/` | Model and tokenizer metadata, benchmark selections, step labels and scores, aggregation results and multiple-seed outcomes |
| `generator_comparison/` | MATH500 predictions, paired outcomes, analysis protocol, and replay results |
| `matched_supervision/` | Matched PRM comparisons and model provenance |
| `calibration/` | Calibration inputs, fits and evaluation results |
| `length_aggregation/` | Length-conditioned score aggregation inputs and results |
| `cost/`, `budget_cost/` | Timing measurements and accuracy comparisons across candidate budgets |
| `qwq_aime/` | QwQ-AIME outcomes, comparisons and run configurations |

For MATH500, `generator_comparison/generator_outcomes.csv` supplies the
26,000 predictions for the paired replay. The replay uses these saved
predictions, including results from rescoring retained 1B candidates for 11
PRMs.

## Candidate and scoring records

`python unpack_results.py --records` also extracts [data/records/](data/records/)
to `candidate_archives/` and `raw_runs/`.

The [inventory](records.csv) covers 435 files. `candidate_archives/` holds
the original generator and benchmark folders. Each `completions.jsonl` contains
generated solutions. PRM folders contain `accuracy_results.json` and, where
available, per-question `best_of_n_completions.jsonl` records.

| Generator | Benchmark | PRM summaries per pool | PRMs with original individual score files per pool |
| --- | --- | ---: | ---: |
| Llama 1B and 3B | GSM8K | 13 | 0 |
| Llama 1B | MATH500 | 13 | 2 |
| Llama 3B | MATH500 | 13 | 13 |
| Llama 1B, Llama 3B and QwQ | AIME 2023, 2024 and 2025 separately | 13 | 13 |

The `openr` subfolder contains an alternative scoring record for the same PRM.
The `raw_runs/` directory contains the following additional records:

- `main/`: PRM800K phase-two test data, process scores, question selections,
  multiple-seed outputs and selection analyses.
- `generator_coverage500/`: MATH500 candidates, rescoring outputs and retained
  predictions for the two Llama generators.
- `cost/`: timing measurements and question selections.
- `qwq_aime/`: long AIME solutions, score shards, outcomes and summaries.

## Provenance

The public copy replaces an email address in reference solutions with
`[email removed]` and omits the `labeler` and `timestamp` fields from the
PRM800K source records. Model outputs retain their original text, including
occasional non-English passages. `records.csv` describes the distributed files;
historical hashes in experiment metadata refer to the source files before
redaction. The upstream PRM800K links are in `experiments/runs/main/prm800k_source.json`.
Model weights are distributed separately by their providers; see
`experiments/runs/main/model_asset_manifest.json` for the evaluated versions.
