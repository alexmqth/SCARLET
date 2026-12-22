"""IPCW truncated Uno concordance, grouped bootstrap CIs and pairwise ordering audits."""

import numpy as np
from sksurv.metrics import concordance_index_ipcw
from sksurv.nonparametric import CensoringDistributionEstimator
from sksurv.util import Surv


def evaluate_ranking(
    scores: np.ndarray,
    days: np.ndarray,
    flags: np.ndarray,
    groups: np.ndarray,
    training_surv,
    horizon: int = 1095,
    model_names: list[str] | None = None,
    n_bootstrap: int = 2000,
    seed: int = 61943,
) -> dict:
    """Compute IPCW truncated Uno C, 2,000 grouped bootstrap CIs and pairwise corrections/reversals."""
    names = model_names or [f"model_{i}" for i in range(scores.shape[1])]
    target = Surv.from_arrays(flags, days)
    observed = flags & (days < horizon)
    early, late = np.where(
        observed[:, None] & ((days[:, None] < days) | ((days[:, None] == days) & ~flags))
    )
    result = {
        "events": int(observed.sum()),
        "controls": int((days > horizon).sum()),
        "pairs": int(len(early)),
    }
    if not len(early):
        return result

    delta = scores[early] - scores[late]
    credit = (delta > 1e-8) + 0.5 * (np.abs(delta) <= 1e-8)
    if scores.shape[1] >= 8:
        result["corrections"] = (credit[:, 4:] - credit[:, 3:4] == 1).sum(0).tolist()
        result["reversals"] = (credit[:, 4:] - credit[:, 3:4] == -1).sum(0).tolist()

    labels, inverse = np.unique(groups, return_inverse=True)
    draws = np.random.default_rng(seed).multinomial(
        len(labels), np.full(len(labels), 1.0 / len(labels)), n_bootstrap
    )

    for label, source in (("training", training_surv), ("held", target)):
        censor = CensoringDistributionEstimator().fit(source)
        try:
            survival = censor.predict_proba(days[early])
        except ValueError:
            result[label] = None
            continue
        if survival.min() <= 0:
            result[label] = None
            continue
        weights = survival ** (-2)
        event_mass = np.bincount(early, weights)
        point = weights @ credit / weights.sum()
        compare = [
            concordance_index_ipcw(source, target, prediction, tau=horizon)[0]
            for prediction in scores.T
        ]
        np.testing.assert_allclose(point, compare, atol=1e-10, rtol=0)

        sample = []
        for chunk in np.array_split(draws, 20):
            mass = chunk[:, inverse[early]] * chunk[:, inverse[late]] * weights
            valid = mass.sum(1) > 0
            sample.extend((mass[valid] @ credit) / mass[valid].sum(1, keepdims=True))
        matrix = np.vstack([point, sample])

        def interval(values: np.ndarray) -> list[float]:
            return [float(values[0]), *np.quantile(values[1:], [0.025, 0.975]).tolist()]

        summary = {
            "valid": len(sample),
            "min_G": float(min(survival)),
            "max_event_share": float(event_mass.max() / event_mass.sum()),
            "estimates": {name: interval(values) for name, values in zip(names, matrix.T)},
        }
        if scores.shape[1] >= 8:
            summary["changes"] = {
                f"{names[r]}_minus_{names[l]}": interval(matrix[:, r] - matrix[:, l])
                for l, r in [(0, 1), (1, 2), (2, 3), (3, 6), (4, 6), (5, 6), (7, 6)]
            }
        result[label] = summary
    return result
