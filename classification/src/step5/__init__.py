"""Stage-modularized experiment stages for step 5 (metrics, tune, matrix, dimreduce, sweep, audit)."""
from __future__ import annotations

from classification.src.step5.audit import cmd_audit, save_curves
from classification.src.step5.dimreduce import DIMREDUCE_MODELS, cmd_dimreduce
from classification.src.step5.matrix import (
    append_jsonl,
    cmd_matrix,
    read_existing_trial_ids,
    run_fold,
    trial_id,
    write_metrics_table,
)
from classification.src.step5.metrics import (
    DEFAULT_DATA,
    DEFAULT_DIMREDUCE_OUT,
    DEFAULT_HOLDOUT,
    DEFAULT_LOCK,
    DEFAULT_OUT,
    DEFAULT_SWEEP_OUT,
    DEFAULT_TUNE_OUT,
    RESULTS,
    ROOT,
    _resample_block_indices,
    _sorted_blocks,
    block_bootstrap_ci,
    compute_all_views,
    expected_calibration_error,
    find_f1_threshold,
    fine_block_sizes,
    load_dev,
    metric_view,
)
from classification.src.step5.sweep import cmd_sweep, load_predictions
from classification.src.step5.tune import TUNE_BASE_VARIANTS, TUNE_TRIALS, cmd_tune, suggest_params

__all__ = [
    "DEFAULT_DATA",
    "DEFAULT_DIMREDUCE_OUT",
    "DEFAULT_HOLDOUT",
    "DEFAULT_LOCK",
    "DEFAULT_OUT",
    "DEFAULT_SWEEP_OUT",
    "DEFAULT_TUNE_OUT",
    "DIMREDUCE_MODELS",
    "RESULTS",
    "ROOT",
    "TUNE_BASE_VARIANTS",
    "TUNE_TRIALS",
    "_resample_block_indices",
    "_sorted_blocks",
    "append_jsonl",
    "block_bootstrap_ci",
    "cmd_audit",
    "cmd_dimreduce",
    "cmd_matrix",
    "cmd_sweep",
    "cmd_tune",
    "compute_all_views",
    "expected_calibration_error",
    "find_f1_threshold",
    "fine_block_sizes",
    "load_dev",
    "load_predictions",
    "metric_view",
    "read_existing_trial_ids",
    "run_fold",
    "save_curves",
    "suggest_params",
    "trial_id",
    "write_metrics_table",
]
