# Original evaluation workflow

The original Search-and-Learn adaptation is included with the scorer, the best-of-N configurations and the aggregation and plotting utilities. Machine-specific paths were replaced with paths relative to `original_workflow/`. Place model assets under `models/` and use a copy or symbolic link of `candidate_archives/` as `data/` when invoking `scripts/test_time_compute.py` from this directory. Use the model asset manifest in `../experiments/runs/main/` to identify the model versions and weights. The saved configuration files are snapshots of the original workflow.

`scripts/test_time_compute.py` scores retained candidates. See `../experiments/revision_run.py` for the candidate generation entry point and `../experiments/revision_score.py` for the scoring entry point used with the revision analyses. Both can be invoked with `--help` for the available settings.

Run `collect_aime.py` from a writable copy of `candidate_archives/` to collect the per-model AIME summaries. `aggregate_scores.py` and `plot_accuracy.py` are archived utilities for the initial experiments. They use the current working directory as the archive root and write outputs there. Set `PRM_GENERATOR` and `PRM_BENCHMARK` for the intended pool. Use the main repository README for the verified CPU replay commands. `reference_summaries/` preserves the original combined outputs.
