"""End-to-end synthetic CPU smoke test for SCARLET (zero patient data required)."""

import numpy as np
from sksurv.util import Surv
from threadpoolctl import threadpool_limits
import torch

from scarlet import (
    MODEL_NAMES,
    SPLITS,
    evaluate_ranking,
    run_refitted_pipeline,
    split_holdout,
)


def make_synthetic_cohort(count: int = 480, seed: int = 109318) -> dict:
    """Generate synthetic tabular and multi-view LGE feature tensors matching SCARLET shapes."""
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(count, 35))
    features[rng.uniform(size=features.shape) < 0.08] = np.nan
    return {
        "raw": features,
        "base": rng.normal(size=(count, 1152)).astype(np.float32),
        "cells": rng.normal(size=(count, 27, 1152)).astype(np.float32),
        "dispersion": rng.exponential(size=(count, 1152)).astype(np.float32),
        "shape": rng.integers(3, 13, (count, 3)),
        "day": rng.integers(40, 2000, count),
        "group": rng.permutation(count),
        "event": rng.random(count) < 0.4,
        "history": np.arange(count) < 300,
        "device": np.arange(count) % 4,
        "available": rng.integers(150, 1900, count),
        "exact": np.arange(count) % 7 != 1,
    }


def main() -> None:
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data = make_synthetic_cohort()

    # 1. Verify group-disjoint split integrity across all five holdout definitions
    for name in SPLITS:
        features, days, flags, test, support = split_holdout(data, name)
        assert len(days) + support["test"] <= len(data["day"])
        assert not np.intersect1d(features["group"][: len(days)], data["group"][test]).size

    # 2. Run the full refitted multimodal RSF + Stage II two-panel consensus pipeline on CPU
    features, days, flags, test, _ = split_holdout(data, "time")
    with threadpool_limits(2):
        scores = run_refitted_pipeline(features, days, flags, device="cpu")
        assert scores.shape == (180, len(MODEL_NAMES))
        for horizon in (365, 1095):
            output = evaluate_ranking(
                scores,
                data["day"][test],
                data["event"][test],
                data["group"][test],
                Surv.from_arrays(flags, days),
                horizon=horizon,
                model_names=MODEL_NAMES,
            )
            print(
                f"Horizon {horizon:4d} d | pairs={output['pairs']:5d} | "
                f"evaluable bootstrap draws={output['training']['valid']} | "
                f"gate2 Uno C={output['training']['estimates']['gate2'][0]:.4f}"
            )
    print("SYNTHETIC SMOKE TEST PASSED: 5 splits, 3 LGE signals, 2 panels, 0-3 vote gates, 2 horizons.")


if __name__ == "__main__":
    main()
