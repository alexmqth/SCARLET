"""Self-contained SCARLET refit pipeline and temporal/scanner holdout splitting."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sksurv.nonparametric import CensoringDistributionEstimator
from sksurv.util import Surv
import torch

from .ordering import (
    consensus_gated_thresholds,
    donor_weights,
    log_hazard,
    select_seeded_forms,
)
from .preprocessing import FoldPreprocessor
from .representations import (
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

MODEL_NAMES = ["EHR", "missing", "structured", "image", "gate0", "gate1", "gate2", "gate3"]
SPLITS = ["time", "scanner_A", "scanner_B", "other", "time_exact"]


def split_holdout(data: dict, name: str):
    """Build leakage-free temporal or scanner holdout partitions with calendar truncation."""
    if name.startswith("time"):
        eligible = data["exact"] if name == "time_exact" else np.ones(len(data["day"]), bool)
        test = eligible & ~data["history"]
        candidate = eligible & data["history"] & (data["available"] > 0)
    else:
        test = {
            "scanner_A": data["device"] == 0,
            "scanner_B": data["device"] == 1,
            "other": data["device"] >= 2,
        }[name]
        candidate = ~test

    train = candidate & ~np.isin(data["group"], data["group"][test])
    days, flags = data["day"][train].copy(), data["event"][train].copy()
    if name.startswith("time"):
        available = data["available"][train]
        flags &= days <= available
        days = np.minimum(days, available)
        assert np.all((days > 0) & (days <= available))
    assert not np.intersect1d(data["group"][train], data["group"][test]).size

    use = np.r_[np.flatnonzero(train), np.flatnonzero(test)]
    features = {k: data[k][use] for k in ("raw", "base", "cells", "dispersion", "shape", "group")}
    support = {
        "train": int(len(days)),
        "test": int(test.sum()),
        "removed": int((candidate & ~train).sum()),
        "shortened": int((days < data["day"][train]).sum()),
        "train_events": int(flags.sum()),
        "train_3y_events": int((flags & (days <= 1095)).sum()),
        "train_3y_controls": int((days > 1095).sum()),
        "test_components": int(len(np.unique(data["group"][test]))),
    }
    return features, days, flags, test, support


def fit_panel_signals(
    data: dict,
    train: np.ndarray,
    held: np.ndarray,
    days: np.ndarray,
    events: np.ndarray,
    full: bool = False,
    device: str = "cpu",
):
    """Fit anchored RSF forecasts and the three LGE voting signals (v1, v2, v3)."""
    assert not np.intersect1d(data["group"][train], data["group"][held]).size
    select_rows = np.r_[train, held]
    count = len(train)
    fit_idx, pred_idx = np.arange(count), np.arange(count, len(select_rows))
    raw, base, group, cells, variance, shape = [
        data[k][select_rows] for k in ("raw", "base", "group", "cells", "dispersion", "shape")
    ]
    tr_days, tr_events = days[train], events[train]
    outcome = Surv.from_arrays(tr_events, tr_days)

    clinical = FoldPreprocessor().fit(raw[fit_idx]).transform(raw)
    visual = StandardScaler().fit(base[fit_idx].astype(float)).transform(base.astype(float))
    pcs = PCA(16, random_state=41, svd_solver="randomized").fit(visual[fit_idx]).transform(visual)
    matrices = [np.column_stack((clinical, pcs))]
    if full:
        ehr = FoldPreprocessor().fit(raw[fit_idx, :12]).transform(raw[:, :12])
        matrices = [ehr, np.column_stack([ehr, np.isnan(raw[:, 12:])]), clinical, *matrices]
    anchor = np.column_stack([forest_predict(m, outcome, fit_idx, pred_idx, 0) for m in matrices])

    # Signal v1: RSF contrast with vs without 16 whitened frozen LGE PCs
    risks = []
    for matrix in (clinical, np.column_stack([clinical, project_pca(base, fit_idx, 16)])):
        preds = []
        for seed in (42, 142, 242):
            fitted = fit_rsf(matrix[fit_idx], outcome, seed, 180)
            tick = fitted.unique_times_.searchsorted(1095, "right") - 1
            preds.append(1.0 - fitted.predict_survival_function(matrix[pred_idx], return_array=True)[:, tick])
        risks.append(np.mean(preds, axis=0))
    v1 = log_hazard(risks[1]) - log_hazard(risks[0])

    # Signal v2: Penalized Cox score with clinical offset on residualized log token dispersion
    forecast, *pairs = training_pairs(raw[fit_idx], tr_days, tr_events, group[fit_idx], 0)
    nuisance = np.column_stack([clinical, project_pca(base, fit_idx, 12), shape])
    nuisance = StandardScaler().fit(nuisance[fit_idx]).transform(nuisance).clip(-4.0, 4.0)
    design = project_pca(np.log(variance + 0.01 * variance[fit_idx].mean(0) + 1e-10), fit_idx, 12)
    residual = design - Ridge(alpha=0.25 * count).fit(nuisance[fit_idx], design[fit_idx]).predict(nuisance)
    design = StandardScaler().fit(residual[fit_idx]).transform(residual).clip(-4.0, 4.0)
    beta = fit_offset_cox(design[fit_idx], tr_days, tr_events, log_hazard(forecast.clip(0.002, 0.998)))
    v2 = (design[pred_idx] @ beta).clip(-1.0, 1.0)

    # Signal v3: Masked 27-region transformer + ridge-penalized pairwise logistic readout
    flat_cells = project_pca(cells.reshape(-1, cells.shape[-1]), np.arange(count * 27), 24)
    tokens = torch.tensor(flat_cells.reshape(len(group), 27, 24), dtype=torch.float32)
    targets = teach_landmarks(raw[fit_idx], tr_days, tr_events, group[fit_idx], count, 93048)
    supervision = [torch.tensor(v, dtype=torch.float32) for v in targets]
    vectors, _, _ = train_regional_encoder(tokens, *supervision, count, True, 18042, device=device)
    v3 = 4.0 * fit_pairwise_readout(vectors, count, *pairs)

    output = np.column_stack([log_hazard(anchor[:, -1]), v1, v2, v3])
    assert np.isfinite(output).all()
    return anchor, output


def run_refitted_pipeline(
    data: dict, days: np.ndarray, events: np.ndarray, device: str = "cpu"
) -> np.ndarray:
    """Run the self-contained refitted multimodal RSF + Stage II two-panel refinement."""
    count = len(days)
    group = data["group"][:count]
    test = np.arange(count, len(data["group"]))
    start, query = fit_panel_signals(data, np.arange(count), test, days, events, full=True, device=device)

    changes = []
    panels = partition_groups(group, 20261214, 5)[:2]
    assert not (panels[0] & panels[1]).any()
    for index, mask in enumerate(panels):
        train = np.flatnonzero(~mask)
        refs = np.flatnonzero(mask)[np.unique(group[mask], return_index=True)[1]]
        _, bank = fit_panel_signals(data, train, refs, days, events, full=False, device=device)
        order = np.argsort(bank[:, 0], kind="stable")
        bank = bank[order]

        raw = data["raw"]
        matrix = FoldPreprocessor().fit(raw[train]).transform(raw[np.r_[train, refs[order], test]])
        local_days, local_events, local_groups = days[train], events[train], group[train]
        weights = donor_weights(matrix, local_days, local_events, local_groups, fold=0)
        reference, target = np.split(weights, [len(bank)])

        mass = np.zeros(len(local_days))
        observed = local_events & (local_days < 1095)
        censor = CensoringDistributionEstimator().fit(Surv.from_arrays(local_events, local_days))
        mass[observed] = censor.predict_proba(local_days[observed]) ** (-2)
        allowed = (
            (local_days[:, None] < local_days) | ((local_days[:, None] == local_days) & ~local_events)
        ) & (local_groups[:, None] != local_groups)
        weighted = allowed * mass[:, None]
        ahead, behind = weighted @ reference.T, weighted.T @ reference.T
        prior = 0.05 * (reference @ (ahead + behind)).mean()
        evidence = (target @ (ahead - behind)) / (target @ (ahead + behind) + 2.0 * prior)

        for choice in select_seeded_forms(len(bank), 61374 + index):
            changes.append(
                np.stack([consensus_gated_thresholds(row, bank, sup, choice) for row, sup in zip(query, evidence)])
            )

    revised = -np.expm1(-np.exp(query[:, :1] + np.mean(changes, axis=0)))
    scores = np.column_stack([start, revised])
    assert scores.shape == (len(test), len(MODEL_NAMES)) and np.isfinite(scores).all()
    return scores
