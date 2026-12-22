"""SCARLET: Staged Clinically Anchored Risk Learning from Late Enhancement and Tabular data."""

from .metrics import evaluate_ranking
from .ordering import (
    apply_step_size,
    bhattacharyya_overlap,
    consensus_gated_move,
    consensus_gated_thresholds,
    donor_weights,
    log_hazard,
    select_lower_overlap_forms,
    select_seeded_forms,
)
from .pipeline import MODEL_NAMES, SPLITS, fit_panel_signals, run_refitted_pipeline, split_holdout
from .preprocessing import FoldPreprocessor
from .representations import (
    MaskedEncoder,
    fit_offset_cox,
    fit_pairwise_readout,
    fit_rsf,
    forest_predict,
    partition_groups,
    project_pca,
    teach_landmarks,
    train_regional_encoder,
    training_pairs,
)

__all__ = [
    "FoldPreprocessor",
    "MaskedEncoder",
    "MODEL_NAMES",
    "SPLITS",
    "apply_step_size",
    "bhattacharyya_overlap",
    "consensus_gated_move",
    "consensus_gated_thresholds",
    "donor_weights",
    "evaluate_ranking",
    "fit_offset_cox",
    "fit_pairwise_readout",
    "fit_panel_signals",
    "fit_rsf",
    "forest_predict",
    "log_hazard",
    "partition_groups",
    "project_pca",
    "run_refitted_pipeline",
    "select_lower_overlap_forms",
    "select_seeded_forms",
    "split_holdout",
    "teach_landmarks",
    "train_regional_encoder",
    "training_pairs",
]
