"""Multi-view LGE-CMR signal extractors (v1, v2, v3) and regional masked transformer."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import RandomSurvivalForest
from sksurv.nonparametric import CensoringDistributionEstimator
from sksurv.util import Surv
import torch
from torch import nn

from .preprocessing import FoldPreprocessor


def project_pca(image: np.ndarray, fit_idx: np.ndarray, n_components: int) -> np.ndarray:
    """Training-fitted whitened PCA projection clipped to [-5, 5]."""
    standard = StandardScaler().fit(image[fit_idx]).transform(image)
    projection = PCA(
        n_components, svd_solver="randomized", whiten=True, random_state=721
    ).fit(standard[fit_idx])
    return projection.transform(standard).clip(-5.0, 5.0).astype(np.float32)


def partition_groups(groups: np.ndarray, seed: int, n_blocks: int) -> list[np.ndarray]:
    """Randomly split unique identity groups into n_blocks disjoint boolean masks."""
    unique_groups = np.random.default_rng(seed).permutation(np.unique(groups))
    return [np.isin(groups, subset) for subset in np.array_split(unique_groups, n_blocks)]


def fit_rsf(features: np.ndarray, target, seed: int, n_trees: int) -> RandomSurvivalForest:
    """Fit a regularized Random Survival Forest with fixed leaf/split constraints."""
    model = RandomSurvivalForest(
        n_estimators=n_trees,
        min_samples_leaf=12,
        min_samples_split=24,
        max_features="sqrt",
        random_state=seed,
        n_jobs=1,
    )
    return model.fit(features, target)


def forest_predict(
    matrix: np.ndarray,
    target,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    fold: int = 0,
    horizon: int = 1095,
) -> np.ndarray:
    """Three-seed ensemble of 300-tree RSFs predicting cumulative event risk at `horizon`."""
    members = []
    for seed in (42, 142, 242):
        model = fit_rsf(matrix[train_idx], target, seed + fold, 300)
        tick = model.unique_times_.searchsorted(horizon, "right") - 1
        members.append(
            1.0 - model.predict_survival_function(matrix[test_idx], return_array=True)[:, tick]
        )
    return np.mean(members, axis=0)


class MaskedEncoder(nn.Module):
    """Two-layer pre-normalized transformer over 27 (3x3x3) spatial LGE token regions."""

    def __init__(self, in_dim: int = 24, d_model: int = 32, n_heads: int = 4, ff_dim: int = 64):
        super().__init__()
        self.input = nn.Linear(in_dim, d_model)
        self.position = nn.Parameter(torch.randn(27, d_model) * 0.02)
        self.mask = nn.Parameter(torch.zeros(d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, ff_dim, dropout=0.0, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.summary = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 16))
        self.decoder = nn.Linear(d_model, in_dim)
        self.relation = nn.Linear(16, 32)

    def forward(self, image: torch.Tensor, mask: torch.Tensor):
        tokens = torch.where(mask[..., None], self.mask, self.input(image)) + self.position
        hidden = self.encoder(tokens)
        live = (~mask)[..., None]
        vector = self.summary((hidden * live).sum(1) / live.sum(1).clamp_min(1))
        return self.decoder(hidden), vector, self.relation(vector)


def teach_landmarks(
    raw: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    groups: np.ndarray,
    count: int,
    seed: int = 93048,
):
    """Compute stability-weighted clinical co-leaf similarity targets to 32 landmarks."""
    rng = np.random.default_rng(seed)
    _, representatives = np.unique(groups[:count], return_index=True)
    landmarks = rng.choice(representatives, 32, replace=False)
    anchor_group = np.isin(groups[:count], groups[landmarks])
    visible = groups[:, None] != groups[landmarks]
    target = np.zeros((len(raw), 32))
    variance = np.zeros_like(target)

    for block in partition_groups(groups[:count], seed + 1, 3):
        allowed = np.flatnonzero(~(block | anchor_group))
        units = np.unique(groups[allowed])
        held = np.r_[np.flatnonzero(block), np.arange(count, len(raw))]
        votes = []
        for member in range(6):
            chosen = rng.choice(units, round(0.8 * len(units)), replace=False)
            source = allowed[np.isin(groups[allowed], chosen)]
            assert set(groups[source]).isdisjoint(groups[np.r_[held, landmarks]])
            matrix = FoldPreprocessor().fit(raw[source]).transform(raw)
            outcome = Surv.from_arrays(events[source], times[source])
            model = fit_rsf(matrix[source], outcome, seed + member, 96)
            leaves = model.apply(matrix[np.r_[landmarks, held]])
            votes.append((leaves[32:, None, :] == leaves[None, :32, :]).mean(2))
        votes_arr = np.stack(votes)
        scale = np.where(held < count, 1.0, 1.0 / 3.0)[:, None]
        target[held] += scale * votes_arr.mean(0)
        variance[held] += scale * votes_arr.var(0, ddof=1)

    avg = (target[:count] * visible[:count]).sum(0) / visible[:count].sum(0)
    spread = np.sqrt(
        ((target[:count] - avg) ** 2 * visible[:count]).sum(0) / visible[:count].sum(0)
    ).clip(0.02)
    target = ((target - avg) / spread).clip(-4.0, 4.0)
    normalized = variance / (spread ** 2)
    floor = max(float(np.median(normalized[:count][visible[:count]])), 0.01)
    weight = 1.0 / (floor + normalized)
    weight /= (weight[:count] * visible[:count]).sum() / visible[:count].sum()
    weight = np.clip(weight, 0.25, 4.0)
    weight /= (weight[:count] * visible[:count]).sum() / visible[:count].sum()
    return target, visible, weight


def train_regional_encoder(
    pcs: torch.Tensor,
    teacher: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor,
    count: int,
    supervised: bool = True,
    seed: int = 18042,
    device: str = "cpu",
):
    """Train the 27-region MaskedEncoder under 45% masking MSE + 0.35 co-leaf similarity."""
    torch.manual_seed(seed)
    dev = torch.device(device)
    model = MaskedEncoder().to(dev)
    pcs_d = pcs.to(dev)
    teacher_d = teacher.to(dev)
    mask_d = mask.to(dev)
    weights_d = weights.to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.02)
    for epoch in range(18):
        rng = np.random.default_rng(seed + 10 + epoch)
        for batch in np.array_split(rng.permutation(count), int(np.ceil(count / 32))):
            inputs = pcs_d[batch]
            hidden = torch.as_tensor(rng.random((len(batch), 27)) < 0.45, device=dev)
            reconstructed, _, estimates = model(inputs, hidden)
            loss = (reconstructed[hidden] - inputs[hidden]).square().mean()
            if supervised:
                mass = weights_d[batch] * mask_d[batch]
                loss = loss + 0.35 * ((estimates - teacher_d[batch]).square() * mass).sum() / mass.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()

    model.eval()
    vectors, predictions = [], []
    with torch.no_grad():
        for part in pcs_d.split(48):
            zeros = torch.zeros(part.shape[:2], dtype=torch.bool, device=dev)
            _, representation, prediction = model(part, zeros)
            vectors.append(representation.cpu().numpy())
            predictions.append(prediction.cpu().numpy())
    return np.concatenate(vectors), np.concatenate(predictions), model.state_dict()


def training_pairs(
    raw: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    groups: np.ndarray,
    fold: int = 0,
    horizon: int = 1095,
):
    """Build cross-fitted clinically close comparable training pairs for v2/v3 readouts."""
    risk = np.full(len(time), np.nan)
    pieces = []
    for mask in partition_groups(groups, 82109 + fold, 4):
        idx = np.flatnonzero(mask)
        matrix = FoldPreprocessor().fit(raw[~mask]).transform(raw)
        train_outcome = Surv.from_arrays(event[~mask], time[~mask])
        model = fit_rsf(matrix[~mask], train_outcome, 63120 + fold, 160)
        tick = model.unique_times_.searchsorted(horizon, "left") - 1
        assert tick >= 0
        risk[mask] = 1.0 - model.predict_survival_function(matrix[mask], return_array=True)[:, tick]
        days, flags, grp = time[mask], event[mask], groups[mask]
        comparable = (flags & (days < horizon))[:, None] & (
            (days[:, None] < days) | ((days[:, None] == days) & ~flags)
        )
        first, last = np.where(
            comparable & (grp[:, None] != grp) & (np.abs(risk[idx, None] - risk[idx]) <= 0.03)
        )
        censor = CensoringDistributionEstimator().fit(train_outcome)
        if len(first):
            mass = censor.predict_proba(days[first]) ** (-2) / np.bincount(first)[first]
            pieces.append((idx[first], idx[last], mass))
    assert np.isfinite(risk).all()
    first, last, mass = [np.concatenate(parts) for parts in zip(*pieces)]
    hazard = np.log(-np.log1p(-risk.clip(0.002, 0.998)))
    return risk, first, last, hazard[first] - hazard[last], mass


def fit_offset_cox(
    features: np.ndarray,
    day: np.ndarray,
    event: np.ndarray,
    offset: np.ndarray,
    horizon: int = 1095,
) -> np.ndarray:
    """L2-penalized Cox partial-likelihood score with fixed clinical log-hazard offset (v2)."""
    failures = event & (day < horizon)
    times, frequency = np.unique(day[failures], return_counts=True)
    atrisk = times[:, None] <= day
    event_sum = features[failures].sum(0)
    n_events = failures.sum()

    def objective(beta: np.ndarray):
        eta = offset + features @ beta
        partial = np.where(atrisk, eta[None, :], -np.inf)
        denom = logsumexp(partial, axis=1)
        likelihood = (frequency @ denom - eta[failures].sum()) / n_events
        expected = frequency @ np.exp(partial - denom[:, None])
        grad = (expected @ features - event_sum) / n_events
        return likelihood + 0.5 * (beta @ beta), grad + beta

    fit = minimize(objective, np.zeros(features.shape[1]), method="L-BFGS-B", jac=True)
    assert fit.success and np.isfinite(fit.x).all()
    return fit.x


def fit_pairwise_readout(
    features: np.ndarray,
    count: int,
    early: np.ndarray,
    late: np.ndarray,
    gap: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Ridge-penalized pairwise logistic survival readout with clinical margin (v3)."""
    design = StandardScaler().fit(features[:count]).transform(features).clip(-4.0, 4.0).astype(float)
    design /= np.sqrt(design.shape[1])
    norm_w = weights / weights.sum()

    def objective(beta: np.ndarray):
        score = design[:count] @ beta
        margin = gap + score[early] - score[late]
        slope = norm_w * expit(-margin)
        grad = np.bincount(late, slope, minlength=count) - np.bincount(early, slope, minlength=count)
        return norm_w @ np.logaddexp(0.0, -margin) + 0.025 * (beta @ beta), grad @ design[:count] + 0.05 * beta

    result = minimize(objective, np.zeros(design.shape[1]), method="L-BFGS-B", jac=True)
    assert result.success
    return 0.25 * (design[count:] @ result.x).clip(-1.0, 1.0)
