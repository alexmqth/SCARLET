"""Stage II consensus-gated reference ordering, donor weighting and step-size scaling."""

import numpy as np
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv


def log_hazard(probability: np.ndarray) -> np.ndarray:
    """Map three-year risk probability in [0, 1] to log cumulative hazard scale."""
    return np.log(-np.log1p(-np.clip(probability, 1e-5, 1.0 - 1e-5)))


def apply_step_size(z0: np.ndarray, proposals: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """Combine proposal mean z_bar with Stage I log cumulative hazard z0 using step size lambda."""
    z_bar = np.mean(proposals, axis=0)
    return -np.expm1(-np.exp(z0 + lam * (z_bar - z0)))


def donor_weights(
    tab: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    group: np.ndarray,
    fold: int = 0,
    n_forests: int = 3,
    trees_per_forest: int = 180,
) -> np.ndarray:
    """Compute out-of-bag donor co-leaf weights with a 5% group-balanced uniform floor."""
    count = len(time)
    _, inverse, size = np.unique(group, return_inverse=True, return_counts=True)
    group_mass = 1.0 / size[inverse]
    result = np.zeros((len(tab) - count, count))
    target = Surv.from_arrays(event, time)

    for seed in range(n_forests):
        model = RandomSurvivalForest(
            n_estimators=trees_per_forest,
            min_samples_leaf=12,
            min_samples_split=24,
            max_features="sqrt",
            n_jobs=1,
            random_state=65211 + seed + fold,
        ).fit(tab[:count], target)
        for tree, sampled in zip(model.estimators_, model.estimators_samples_):
            omitted = ~np.isin(group, group[sampled])
            leaf = tree.apply(np.asarray(tab, dtype=np.float32))
            share = (leaf[count:, None] == leaf[:count]) * (group_mass * omitted)
            result += share / np.maximum(share.sum(1, keepdims=True), 1e-12)

    return 0.95 * result / result.sum(1, keepdims=True) + 0.05 * group_mass / group_mass.sum()


def bhattacharyya_overlap(query_weights: np.ndarray, ref_weights: np.ndarray) -> np.ndarray:
    """Compute Bhattacharyya donor-weight overlap sum_d sqrt(w_{q,d} * w_{r,d})."""
    return np.sqrt(np.maximum(query_weights, 0.0)) @ np.sqrt(np.maximum(ref_weights, 0.0)).T


def select_lower_overlap_forms(
    level: np.ndarray, similarity: np.ndarray, fold: int = 0
) -> list[np.ndarray]:
    """Pair consecutive reference quadruples three ways and keep lower-overlap reference."""
    rng = np.random.default_rng(61374 + fold)
    selected = [[], [], []]
    for start in range(0, len(level), 4):
        block = list(range(start, min(start + 4, len(level))))
        if len(block) == 4:
            a, b, c, d = block
            variants = [((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))]
        elif len(block) == 3:
            a, b, c = block
            variants = [((a, b), (c,)), ((a, c), (b,)), ((b, c), (a,))]
        else:
            variants = [(tuple(block),)] * 3
        if rng.integers(2):
            variants[1], variants[2] = variants[2], variants[1]
        for form, variant in zip(selected, variants):
            for pair in variant:
                keep = pair[0] if len(pair) == 1 or similarity[pair[0]] < similarity[pair[1]] else pair[1]
                form.append(keep)
    return [np.sort(form) for form in selected]


def select_seeded_forms(count: int, seed: int) -> list[np.ndarray]:
    """Overlap-independent seeded pairing of consecutive reference quadruples."""
    generator = np.random.default_rng(seed)
    choices = [[], [], []]
    for start in range(0, count, 4):
        for selected, pairing in zip(
            choices, [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
        ):
            for pair in pairing:
                options = [start + index for index in pair if start + index < count]
                if options:
                    selected.append(int(generator.choice(options)))
    return [np.sort(indices) for indices in choices]


def consensus_gated_move(
    query_z0: float,
    query_signals: np.ndarray,
    bank: np.ndarray,
    preference: np.ndarray,
    selected: np.ndarray,
    min_votes: int = 2,
) -> float:
    """Reposition query z0 inside the consensus-gated admissible interval."""
    ref = bank[selected]
    levels = ref[:, 0]
    below = levels <= query_z0
    before = int(below.sum())
    contrary = (query_signals - ref[:, 1:]) * np.sign(levels - query_z0)[:, None] > 0
    blocked = contrary.sum(1) < min_votes
    slots = np.arange(len(levels) + 1)
    left_bound = np.max(np.flatnonzero(below & blocked), initial=-1) + 1
    right_bound = np.min(np.flatnonzero(~below & blocked), initial=len(levels))
    allowed = (slots >= left_bound) & (slots <= right_bound)
    utility = np.r_[0.0, np.cumsum(preference[selected])]
    best = np.flatnonzero(allowed & (utility >= utility[allowed].max() - 1e-12))
    after = int(best[np.argmin(np.abs(best - before))])
    if before == after:
        return float(query_z0)
    width = max(float(np.median(np.diff(np.unique(levels)))), 0.001)
    edges = np.r_[levels[0] - width, levels, levels[-1] + width]
    gap = edges[before + 1] - edges[before]
    frac = float(np.clip((query_z0 - edges[before]) / gap, 0.001, 0.999)) if gap > 0 else 0.5
    return float((1.0 - frac) * edges[after] + frac * edges[after + 1])


def consensus_gated_thresholds(
    query: np.ndarray,
    bank: np.ndarray,
    preference: np.ndarray,
    selected: np.ndarray,
) -> np.ndarray:
    """Evaluate Stage II log-hazard shifts simultaneously for vote thresholds 0, 1, 2 and 3."""
    reference = bank[selected]
    levels = reference[:, 0]
    utility = np.r_[0.0, np.cumsum(preference[selected])]
    below = levels <= query[0]
    before = int(below.sum())
    votes = ((query[1:] - reference[:, 1:]) * np.sign(levels - query[0])[:, None] > 0).sum(1)
    width = max(float(np.median(np.diff(np.unique(levels)))), 0.001)
    edges = np.r_[levels[0] - width, levels, levels[-1] + width]
    gap = edges[before + 1] - edges[before]
    fraction = float(np.clip((query[0] - edges[before]) / gap, 0.001, 0.999)) if gap > 0 else 0.5
    updates = np.zeros(4)
    for threshold in range(4):
        left = int(np.flatnonzero(below & (votes < threshold)).max(initial=-1)) + 1
        right = int(np.flatnonzero(~below & (votes < threshold)).min(initial=len(levels)))
        active = utility[left : right + 1]
        best = left + np.flatnonzero(active >= active.max() - 1e-12)
        after = int(best[np.argmin(np.abs(best - before))])
        if before != after:
            updates[threshold] = (1.0 - fraction) * edges[after] + fraction * edges[after + 1] - query[0]
    return updates
