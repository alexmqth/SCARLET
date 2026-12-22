"""Stage I clinically anchored multimodal forecast components.

Implements the four Stage I modules described in Methods:
1. Anchored base ensemble (B_0): 102-feature pairwise-ranking & 3-interval hazard heads,
   7:1/7:1 blending and inner-validation penalized logistic recalibration.
2. Offset AFT boosting: normal accelerated failure time XGBoost trees with cross-fitted
   log-time margin, averaged across 24 identity-group bags with 0.25 shrinkage.
3. Residual image hazard head (B): ridge-residualized Recon-MAE PCs with bounded linear
   cumulative-hazard scaling fitted under scanner-specific censoring weights.
4. Dual-student clinical distillation (p_0): heteroscedastic smooth-L1 distillation from
   original and expanded clinical teachers into paired Teacher-MAE LGE students.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, ndtr, ndtri
from sklearn.linear_model import Ridge
from sksurv.nonparametric import CensoringDistributionEstimator
from sksurv.util import Surv
import torch
from torch import nn
import torch.nn.functional as F
import xgboost as xgb

from .mae_3d import DistillationStudent, TransformerBlock3D

TAU = 1095.0
AFT_SCALE = 1.25
HORIZONS = np.array([365.0, 730.0, TAU])


# ---------------------------------------------------------------------------
# 1. Anchored base ensemble (B_0): survival heads, blending & recalibration
# ---------------------------------------------------------------------------
def fit_survival_head(
    kind: str,
    x: np.ndarray,
    event: np.ndarray,
    time: np.ndarray,
    groups: np.ndarray,
    penalty: float = 1.0,
    tau: float = TAU,
) -> tuple[np.ndarray, float]:
    """Fit either the censoring-weighted pairwise 'rank' head or 3-interval 'hazard' head."""
    failures = event & (time <= tau)
    if kind == "rank":
        first, second = np.where(
            (event & (time < tau))[:, None]
            & ((time[:, None] < time[None, :]) | ((time[:, None] == time[None, :]) & ~event[None, :]))
            & (groups[:, None] != groups[None, :])
        )
        ce = CensoringDistributionEstimator().fit(Surv.from_arrays(event, time))
        weight = 1.0 / (ce.predict_proba(time[first]) ** 2)
        weight /= weight.sum()

        def objective(beta: np.ndarray):
            score = x @ beta
            margin = score[first] - score[second]
            deriv = -weight * expit(-margin)
            grad = np.bincount(first, deriv, minlength=len(x)) - np.bincount(second, deriv, minlength=len(x))
            return weight @ np.logaddexp(0.0, -margin) + 0.5 * penalty * (beta @ beta), x.T @ grad + penalty * beta

        init = np.zeros(x.shape[1])
    elif kind == "hazard":
        cuts = np.array([0.0, 365.0, 730.0])
        exposure = np.clip(time[:, None] - cuts, 0.0, 365.0) / 365.0
        bins = np.searchsorted([365.0, 730.0], time, side="left")
        counts = np.bincount(bins[failures], minlength=3)
        assert counts.min() > 0
        init = np.r_[np.log(counts / exposure.sum(0)), np.zeros(x.shape[1])]

        def objective(param: np.ndarray):
            intercept, beta = param[:3], param[3:]
            linear = x @ beta
            expected = exposure * np.exp(linear[:, None] + intercept)
            nll = (expected.sum() - counts @ intercept - linear[failures].sum()) / failures.sum()
            grad = np.r_[
                (expected.sum(0) - counts) / failures.sum(),
                x.T @ (expected.sum(1) - failures) / failures.sum() + penalty * beta,
            ]
            return nll + 0.5 * penalty * (beta @ beta), grad
    else:
        raise ValueError(f"Unsupported survival head kind: {kind!r}")

    fit = minimize(objective, init, jac=True, method="L-BFGS-B", options={"ftol": 1e-14, "maxiter": 300})
    assert fit.success and np.max(np.abs(fit.jac)) < 1e-4
    if kind == "rank":
        beta = fit.x
        event_times, counts = np.unique(time[failures], return_counts=True)
        hazards = np.exp(x @ beta)
        baseline = float(sum(c / hazards[time >= t].sum() for t, c in zip(event_times, counts)))
    else:
        beta = fit.x[3:]
        baseline = float(np.exp(fit.x[:3]).sum())
    return beta, baseline


def predict_head_risk(model: tuple[np.ndarray, float], x: np.ndarray) -> np.ndarray:
    """Map linear predictor and cumulative baseline hazard to three-year event risk."""
    beta, baseline = model
    return -np.expm1(-baseline * np.exp(x @ beta))


def calibrate_logistic(p: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Inner-validation penalized logistic recalibration (intercept + slope shrinkage)."""
    linear = logit(np.clip(p, 1e-6, 1.0 - 1e-6))
    terms = np.column_stack((np.ones(len(y)), linear - logit(0.15)))
    w = weights / weights[weights > 0].mean()

    def objective(params: np.ndarray):
        adjusted = linear + terms @ params
        loss = w @ (np.logaddexp(0.0, adjusted) - y * adjusted) + 0.5 * (params @ params) / (0.35 ** 2)
        grad = terms.T @ (w * (expit(adjusted) - y)) + params / (0.35 ** 2)
        return loss, grad

    fit = minimize(objective, [0.0, 0.0], jac=True, bounds=[(None, None), (-0.9, None)], method="L-BFGS-B")
    assert fit.success
    return fit.x


def apply_calibration(p: np.ndarray, params: np.ndarray) -> np.ndarray:
    logits = logit(np.clip(p, 1e-6, 1.0 - 1e-6))
    return expit(logits + params[0] + params[1] * (logits - logit(0.15)))


def blend_base_ensemble(
    h_risk: np.ndarray,
    mae_rsf_risk: np.ndarray,
    rank_head_risk: np.ndarray,
    hazard_head_risk: np.ndarray,
    cal_params: np.ndarray,
    clinical_delta: np.ndarray | None = None,
    early_student_delta: np.ndarray | None = None,
) -> np.ndarray:
    """Compute Stage I anchored base ensemble B_0 via 7:1 + 7:1 blending and bounded updates."""
    anchor = (7.0 * h_risk + mae_rsf_risk) / 8.0
    combined = (7.0 * anchor + 0.5 * (rank_head_risk + hazard_head_risk)) / 8.0
    b0 = apply_calibration(combined, cal_params)
    if clinical_delta is not None:
        b0 = np.clip(b0 + 0.25 * clinical_delta, 0.0, 1.0)
    if early_student_delta is not None:
        b0 = np.clip(b0 + 0.25 * early_student_delta, 0.0, 1.0)
    return b0


# ---------------------------------------------------------------------------
# 2. Offset AFT boosting (24 identity-group bags, 0.25 shrinkage)
# ---------------------------------------------------------------------------
def aft_location(probability: np.ndarray, tau: float = TAU, scale: float = AFT_SCALE) -> np.ndarray:
    """Convert three-year risk probability to normal AFT log-time location margin."""
    return np.log(tau) - scale * ndtri(np.clip(probability, 0.002, 0.998))


def fit_offset_aft(
    matrix: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    train_risk: np.ndarray,
    test_risk: np.ndarray,
    rounds: int = 40,
    seed: int = 6123,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a single normal AFT gradient-boosted tree model with fixed clinical log-time offset."""
    learn = xgb.DMatrix(matrix[train_idx], base_margin=aft_location(train_risk), nthread=1)
    query = xgb.DMatrix(matrix[test_idx], base_margin=aft_location(test_risk), nthread=1)
    lower = np.minimum(time[train_idx], TAU)
    upper = np.where(event[train_idx] & (time[train_idx] < TAU), lower, np.inf)
    learn.set_float_info("label_lower_bound", lower)
    learn.set_float_info("label_upper_bound", upper)
    params = {
        "objective": "survival:aft",
        "aft_loss_distribution": "normal",
        "aft_loss_distribution_scale": AFT_SCALE,
        "max_depth": 2,
        "min_child_weight": 6,
        "reg_lambda": 8,
        "learning_rate": 0.045,
        "max_bin": 32,
        "tree_method": "hist",
        "nthread": 1,
        "seed": seed,
    }
    model = xgb.train(params, learn, num_boost_round=rounds)
    log_time = model.predict(query, output_margin=True)
    delta = log_time - aft_location(test_risk)
    return ndtr((np.log(TAU) - log_time) / AFT_SCALE), delta


def bagged_offset_aft(
    inputs: np.ndarray,
    train_count: int,
    days: np.ndarray,
    events: np.ndarray,
    groups: np.ndarray,
    crossfit_risk: np.ndarray,
    prior_risk: np.ndarray,
    fold: int = 0,
    n_bags: int = 24,
    shrinkage: float = 0.25,
) -> np.ndarray:
    """Average 24 identity-group 80% bags of offset AFT boosting with 0.25 shrinkage."""
    rng = np.random.default_rng(81922 + fold)
    families = np.unique(groups)
    test_idx = np.arange(train_count, len(inputs))
    deltas = []
    for _ in range(n_bags):
        chosen = rng.choice(families, int(0.8 * len(families)), replace=False)
        bag_idx = np.flatnonzero(np.isin(groups, chosen))
        _, delta = fit_offset_aft(
            inputs, bag_idx, test_idx, days, events, crossfit_risk[bag_idx], prior_risk, rounds=40
        )
        deltas.append(delta)
    return ndtr((np.log(TAU) - aft_location(prior_risk) - shrinkage * np.mean(deltas, axis=0)) / AFT_SCALE)


# ---------------------------------------------------------------------------
# 3. Residual image hazard head (B) with scanner-specific IPCW
# ---------------------------------------------------------------------------
def ridge_residualize(
    image_pcs: np.ndarray, clinical: np.ndarray, train_count: int, alpha: float = 10.0
) -> np.ndarray:
    """Project Recon-MAE PCs orthogonal to linear clinical anchor x_c."""
    reg = Ridge(alpha=alpha).fit(clinical[:train_count], image_pcs[:train_count])
    return image_pcs - reg.predict(clinical)


def censoring_observation(time: np.ndarray, event: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Annual exposure fractions and censoring indicators across years 1, 2 and 3."""
    exposure = ((time[:, None] - np.array([0.0, 365.0, 730.0])) / 365.0).clip(0.0, 1.0)
    censor = (~event & (time < TAU))[:, None] & (time[:, None] // 365 == np.arange(3))
    return exposure, censor


def scanner_censoring_rates(
    source_idx: np.ndarray,
    dest_idx: np.ndarray,
    strata: np.ndarray,
    exposure: np.ndarray,
    censor: np.ndarray,
    prior_years: float = 20.0,
) -> np.ndarray:
    """Scanner-specific piecewise-constant censoring hazards shrunk towards overall rate."""
    pooled = (censor[source_idx].sum(0) + 0.5) / (exposure[source_idx].sum(0) + 1.0)
    result = np.tile(pooled, (len(dest_idx), 1))
    for label in np.unique(strata[source_idx]):
        use = source_idx[strata[source_idx] == label]
        result[strata[dest_idx] == label] = (
            censor[use].sum(0) + prior_years * pooled
        ) / (exposure[use].sum(0) + prior_years)
    return result


def fit_residual_hazard_head(
    z_train: np.ndarray,
    risk_3y_grid: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    censor_survival: np.ndarray,
) -> np.ndarray:
    """Fit bounded linear hazard head (beta_j in [-0.25, 0.25]) by weighted Bernoulli likelihood."""
    earlier = event[:, None] & (time[:, None] < HORIZONS)
    known = earlier | (time[:, None] >= HORIZONS)
    w = known / censor_survival.clip(0.05)
    w /= w.sum()
    base = -np.log1p(-np.clip(risk_3y_grid, 1e-4, 1.0 - 1e-4))

    def objective(beta: np.ndarray):
        hazard = base * np.exp((z_train @ beta)[:, None])
        prob = -np.expm1(-hazard)
        loss = np.where(earlier, -np.log(prob), hazard)
        grad = np.where(earlier, -hazard * np.exp(-hazard) / prob, hazard)
        return (w * loss).sum() + 0.125 * (beta @ beta), z_train.T @ (w * grad).sum(1) + 0.25 * beta

    bounds = [(-0.25, 0.25)] * z_train.shape[1]
    fit = minimize(objective, np.zeros(z_train.shape[1]), jac=True, method="L-BFGS-B", bounds=bounds)
    assert fit.success and np.isfinite(fit.x).all()
    return fit.x


def apply_residual_hazard(prior_risk: np.ndarray, z_test: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Scale cumulative hazard by exp(0.5 * clip(z @ beta, -1, 1))."""
    log_surv = np.log1p(-np.clip(prior_risk, 1e-4, 1.0 - 1e-4))
    return -np.expm1(log_surv * np.exp(0.5 * np.clip(z_test @ beta, -1.0, 1.0)))


# ---------------------------------------------------------------------------
# 4. Dual-student clinical distillation (p_0)
# ---------------------------------------------------------------------------
def train_distill_student(
    hidden_tokens: list[torch.Tensor],
    last_block: TransformerBlock3D,
    encoder_norm: nn.LayerNorm,
    target_logits: np.ndarray,
    train_count: int,
    center: np.ndarray,
    scale: np.ndarray,
    fold: int = 0,
    epochs: int = 8,
    device: str = "cpu",
):
    """Fine-tune final Teacher-MAE block + norm + heteroscedastic smooth-L1 head."""
    rng = np.random.default_rng(19101 + fold)
    torch.manual_seed(15501 + fold)
    dev = torch.device(device)
    net = DistillationStudent(last_block, encoder_norm, hidden_tokens[0].shape[-1]).to(dev)
    optim = torch.optim.AdamW(
        [
            {"params": net.block.parameters(), "lr": 1e-4},
            {"params": net.norm.parameters(), "lr": 1e-4},
            {"params": net.head.parameters(), "lr": 1e-3},
        ],
        weight_decay=0.02,
    )
    target = torch.as_tensor((target_logits[:train_count] - center) / scale, dtype=torch.float32, device=dev)

    def pack(indices, sample_rng=None):
        cells = []
        for idx in indices:
            vals = hidden_tokens[idx]
            if sample_rng is not None and len(vals) > 192:
                vals = vals[sample_rng.choice(len(vals), 192, replace=False)]
            cells.append(vals)
        inputs = nn.utils.rnn.pad_sequence(cells, batch_first=True).to(dev)
        lengths = torch.as_tensor([len(c) for c in cells], device=dev)
        mask = torch.arange(inputs.shape[1], device=dev)[None, :] < lengths[:, None]
        return inputs, mask

    for _ in range(epochs):
        net.train()
        order = rng.permutation(train_count)
        for start in range(0, train_count, 16):
            take = order[start : start + 16]
            inputs, mask = pack(take, rng)
            optim.zero_grad(set_to_none=True)
            score = net(inputs, mask)
            mean = score[:, :3].float()
            logvar = score[:, 3:].float().clamp(-4.0, 3.0)
            residual = F.smooth_l1_loss(mean, target[take], reduction="none")
            loss = (torch.exp(-logvar) * residual + 0.5 * logvar).mean() + 0.01 * logvar.square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optim.step()

    net.eval()
    means = []
    with torch.no_grad():
        for start in range(train_count, len(hidden_tokens), 4):
            inputs, mask = pack(range(start, min(start + 4, len(hidden_tokens))))
            score = net(inputs, mask).float().cpu().numpy()
            means.append(expit(score[:, :3] * scale + center))
    return net, np.vstack(means)


def apply_student_transfer(
    b_risk: np.ndarray, r_original: np.ndarray, r_expanded: np.ndarray, alpha: float = 0.25
) -> np.ndarray:
    """Bounded dual-student distillation transfer: p_0 = clip(B + 0.25 * (r_E - r_O), 0, 1)."""
    return np.clip(b_risk + alpha * (r_expanded - r_original), 0.0, 1.0)
