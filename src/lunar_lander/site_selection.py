"""
Shared site-selection procedure: Nadaraya-Watson kernel regression (a local
weighted MEAN of some per-trial value over x/y), masked by an effective-
sample-count threshold, with the recommended site being the argmin (safest
= lowest force or lowest failure risk).

Uses ``mode="constant", cval=0.0`` in ``gaussian_filter`` so interior samples
do not reflect across the domain boundary and inflate edge ``effective_n``.
Also provides Beta-binomial empirical Bayes UCB ranking, safe/hazard zone
Jaccard (IoU) set-stability metrics, and a bounded annotation helper.
"""

import math

import numpy as np
from scipy import stats
from scipy.ndimage import gaussian_filter

GRID_MARGIN = 25.0
DOMAIN_MIN, DOMAIN_MAX = GRID_MARGIN, 127.0 - GRID_MARGIN
KERNEL_RES = 200
SIGMA_CELLS = 8
MIN_EFFECTIVE_SAMPLES = 5.0


def kernel_regression_field_with_eff(
    xs,
    ys,
    values,
    x_min=DOMAIN_MIN,
    x_max=DOMAIN_MAX,
    y_min=DOMAIN_MIN,
    y_max=DOMAIN_MAX,
    res=KERNEL_RES,
    sigma_cells=SIGMA_CELLS,
    min_eff=MIN_EFFECTIVE_SAMPLES,
):
    """Nadaraya-Watson local weighted mean with effective sample count.

    Returns ``(xi, yi, field, valid_mask, effective_n, n_dropped)``:
      - ``xi, yi``: 1D grid axes
      - ``field``: local weighted mean (``nan`` where smoothed count is 0)
      - ``valid_mask``: boolean mask where ``effective_n >= min_eff``
      - ``effective_n``: KDE effective sample count per cell
      - ``n_dropped``: number of input samples outside ``[x_min, x_max] x [y_min, y_max]``
    """
    xi = np.linspace(x_min, x_max, res)
    yi = np.linspace(y_min, y_max, res)
    value_sum = np.zeros((res, res), dtype=float)
    count = np.zeros((res, res), dtype=float)

    xs_arr = np.asarray(xs, dtype=float)
    ys_arr = np.asarray(ys, dtype=float)
    vals_arr = np.asarray(values, dtype=float)

    in_bounds = (
        np.isfinite(xs_arr)
        & np.isfinite(ys_arr)
        & np.isfinite(vals_arr)
        & (xs_arr >= x_min)
        & (xs_arr <= x_max)
        & (ys_arr >= y_min)
        & (ys_arr <= y_max)
    )
    if np.any(in_bounds):
        ix = ((xs_arr[in_bounds] - x_min) / (x_max - x_min) * (res - 1)).astype(np.int64)
        iy = ((ys_arr[in_bounds] - y_min) / (y_max - y_min) * (res - 1)).astype(np.int64)
        valid_idx = (ix >= 0) & (ix < res) & (iy >= 0) & (iy < res)
        ix = ix[valid_idx]
        iy = iy[valid_idx]
        v_in = vals_arr[in_bounds][valid_idx]
        np.add.at(value_sum, (iy, ix), v_in)
        np.add.at(count, (iy, ix), 1.0)
        n_kept = int(len(v_in))
    else:
        n_kept = 0
    n_dropped = int(len(xs_arr) - n_kept)

    smoothed_sum = gaussian_filter(value_sum, sigma=sigma_cells, mode="constant", cval=0.0)
    smoothed_count = gaussian_filter(count, sigma=sigma_cells, mode="constant", cval=0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        field = smoothed_sum / smoothed_count

    kernel_norm = 2.0 * math.pi * sigma_cells ** 2
    effective_n = smoothed_count * kernel_norm
    valid_mask = effective_n >= min_eff
    return xi, yi, field, valid_mask, effective_n, n_dropped


def kernel_regression_field(
    xs,
    ys,
    values,
    x_min=DOMAIN_MIN,
    x_max=DOMAIN_MAX,
    y_min=DOMAIN_MIN,
    y_max=DOMAIN_MAX,
    res=KERNEL_RES,
    sigma_cells=SIGMA_CELLS,
    min_eff=MIN_EFFECTIVE_SAMPLES,
):
    """Nadaraya-Watson local weighted mean of ``values`` over ``(xs, ys)``.

    Returns ``(xi, yi, field, valid_mask)``.
    """
    xi, yi, field, valid_mask, _effective_n, _n_dropped = kernel_regression_field_with_eff(
        xs,
        ys,
        values,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        res=res,
        sigma_cells=sigma_cells,
        min_eff=min_eff,
    )
    return xi, yi, field, valid_mask


def recommended_site(xs, ys, values, **kwargs):
    """Argmin of the kernel-regression field (safest = lowest value).

    Returns ``(opt_x, opt_y)``, or ``(None, None)`` if no cell anywhere in the
    domain reached the minimum effective sample count.
    """
    xi, yi, field, valid_mask = kernel_regression_field(xs, ys, values, **kwargs)
    if not np.any(valid_mask):
        return None, None
    masked = np.where(valid_mask, field, np.inf)
    iy, ix = np.unravel_index(np.argmin(masked), masked.shape)
    return float(xi[ix]), float(yi[iy])


def _beta_binomial_from_field(
    failures_arr: np.ndarray,
    field: np.ndarray,
    valid_mask: np.ndarray,
    effective_n: np.ndarray,
    prior_n: float = 2.0,
    confidence: float = 0.95,
):
    p0 = float(np.clip(np.mean(failures_arr), 0.01, 0.99)) if len(failures_arr) > 0 else 0.5
    alpha0 = prior_n * p0
    beta0 = prior_n * (1.0 - p0)
    safe_field = np.where(np.isfinite(field) & (effective_n > 0.0), field, 0.0)
    k_eff = np.clip(safe_field * effective_n, 0.0, effective_n)
    alpha = alpha0 + k_eff
    beta = beta0 + np.maximum(effective_n - k_eff, 0.0)
    post_mean = alpha / (alpha + beta)
    ucb_field = np.full(field.shape, np.nan, dtype=float)
    if np.any(valid_mask):
        ucb_field[valid_mask] = stats.beta.ppf(confidence, alpha[valid_mask], beta[valid_mask])
    return post_mean, ucb_field


def beta_binomial_risk_field(
    xs,
    ys,
    failures,
    *,
    prior_n=2.0,
    confidence=0.95,
    **kwargs,
):
    """Empirical-Bayes Beta-binomial posterior mean and UCB risk surface.

    Breaks ties on 0%-failure plateaus in favor of higher effective sample
    counts instead of sparse edge pockets. Returns
    ``(xi, yi, post_mean, ucb_field, valid_mask, effective_n, n_dropped)``.
    """
    failures_arr = np.asarray(failures, dtype=float)
    xi, yi, field, valid_mask, effective_n, n_dropped = kernel_regression_field_with_eff(
        xs, ys, failures_arr, **kwargs
    )
    post_mean, ucb_field = _beta_binomial_from_field(
        failures_arr,
        field,
        valid_mask,
        effective_n,
        prior_n=prior_n,
        confidence=confidence,
    )
    return xi, yi, post_mean, ucb_field, valid_mask, effective_n, n_dropped


def recommended_site_ucb(xs, ys, failures, *, prior_n=2.0, confidence=0.95, **kwargs):
    """Argmin of the Beta-binomial upper confidence bound surface over ``valid_mask``."""
    xi, yi, _post_mean, ucb_field, valid_mask, _eff, _drop = beta_binomial_risk_field(
        xs, ys, failures, prior_n=prior_n, confidence=confidence, **kwargs
    )
    if not np.any(valid_mask):
        return None, None
    masked = np.where(valid_mask, ucb_field, np.inf)
    iy, ix = np.unravel_index(np.argmin(masked), masked.shape)
    return float(xi[ix]), float(yi[iy])


def zone_jaccard_iou(mask_a, mask_b) -> float | None:
    """Intersection-over-union (Jaccard index) between two boolean grid masks."""
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    union = int(np.count_nonzero(a | b))
    if union == 0:
        return None
    inter = int(np.count_nonzero(a & b))
    return float(inter / union)


def bootstrap_zone_stability(
    xs,
    ys,
    failures,
    *,
    safe_thresh=0.05,
    hazard_thresh=0.25,
    prior_n=2.0,
    confidence=0.95,
    n_boot=200,
    seed=42,
    **kwargs,
) -> dict:
    """Evaluate Jaccard IoU stability of safe/hazard zones and UCB site spread."""
    xs_arr = np.asarray(xs, dtype=float)
    ys_arr = np.asarray(ys, dtype=float)
    fail_arr = np.asarray(failures, dtype=float)
    xi, yi, field, valid_mask, _eff, _drop = kernel_regression_field_with_eff(
        xs_arr, ys_arr, fail_arr, **kwargs
    )
    ref_safe = valid_mask & np.isfinite(field) & (field < safe_thresh)
    ref_haz = valid_mask & np.isfinite(field) & (field > hazard_thresh)
    total_cells = max(1, int(valid_mask.size))

    rng = np.random.default_rng(seed)
    n = len(xs_arr)
    safe_ious, haz_ious = [], []
    ucb_bx, ucb_by = [], []
    for _ in range(n_boot):
        if n < 1:
            break
        idx = rng.integers(0, n, n)
        b_fail = fail_arr[idx]
        b_xi, b_yi, b_field, b_valid, b_eff, _ = kernel_regression_field_with_eff(
            xs_arr[idx], ys_arr[idx], b_fail, **kwargs
        )
        if np.any(ref_safe):
            b_safe = b_valid & np.isfinite(b_field) & (b_field < safe_thresh)
            iou_s = zone_jaccard_iou(ref_safe, b_safe)
            if iou_s is not None:
                safe_ious.append(iou_s)
        if np.any(ref_haz):
            b_haz = b_valid & np.isfinite(b_field) & (b_field > hazard_thresh)
            iou_h = zone_jaccard_iou(ref_haz, b_haz)
            if iou_h is not None:
                haz_ious.append(iou_h)
        if np.any(b_valid):
            _pm, b_ucb = _beta_binomial_from_field(
                b_fail, b_field, b_valid, b_eff, prior_n=prior_n, confidence=confidence
            )
            masked = np.where(b_valid, b_ucb, np.inf)
            iy, ix = np.unravel_index(np.argmin(masked), masked.shape)
            ucb_bx.append(float(b_xi[ix]))
            ucb_by.append(float(b_yi[iy]))

    ucb_spread = bootstrap_spread_95pct(ucb_bx, ucb_by)
    return {
        "n_boot": int(n_boot),
        "safe_thresh": float(safe_thresh),
        "hazard_thresh": float(hazard_thresh),
        "safe_zone_coverage_pct": 100.0 * float(np.count_nonzero(ref_safe)) / total_cells,
        "hazard_zone_coverage_pct": 100.0 * float(np.count_nonzero(ref_haz)) / total_cells,
        "safe_zone_iou_mean": float(np.mean(safe_ious)) if safe_ious else None,
        "safe_zone_iou_median": float(np.median(safe_ious)) if safe_ious else None,
        "safe_zone_iou_p05": float(np.percentile(safe_ious, 5)) if safe_ious else None,
        "hazard_zone_iou_mean": float(np.mean(haz_ious)) if haz_ious else None,
        "hazard_zone_iou_median": float(np.median(haz_ious)) if haz_ious else None,
        "hazard_zone_iou_p05": float(np.percentile(haz_ious, 5)) if haz_ious else None,
        "ucb_boot_n_valid": int(len(ucb_bx)),
        "ucb_boot_centroid_x_m": float(np.mean(ucb_bx)) if ucb_bx else None,
        "ucb_boot_centroid_y_m": float(np.mean(ucb_by)) if ucb_by else None,
        "ucb_boot_spread_95pct_m": ucb_spread,
    }


def cross_seed_zone_stability(
    seed_datasets: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    safe_thresh=0.05,
    hazard_thresh=0.25,
    prior_n=2.0,
    confidence=0.95,
    **kwargs,
) -> dict:
    """Compare safe/hazard zone masks and UCB sites across multiple campaign seeds."""
    seeds_sorted = sorted(seed_datasets)
    safe_masks, haz_masks = {}, {}
    ucb_sites, raw_sites = {}, {}

    for s in seeds_sorted:
        xs, ys, failures = seed_datasets[s]
        fail_arr = np.asarray(failures, dtype=float)
        xi, yi, field, valid_mask, effective_n, _drop = kernel_regression_field_with_eff(
            xs, ys, fail_arr, **kwargs
        )
        safe_masks[s] = valid_mask & np.isfinite(field) & (field < safe_thresh)
        haz_masks[s] = valid_mask & np.isfinite(field) & (field > hazard_thresh)
        if np.any(valid_mask):
            raw_iy, raw_ix = np.unravel_index(
                np.argmin(np.where(valid_mask, field, np.inf)), field.shape
            )
            raw_sites[str(s)] = [float(xi[raw_ix]), float(yi[raw_iy])]
            _pm, ucb_field = _beta_binomial_from_field(
                fail_arr, field, valid_mask, effective_n, prior_n=prior_n, confidence=confidence
            )
            ucb_iy, ucb_ix = np.unravel_index(
                np.argmin(np.where(valid_mask, ucb_field, np.inf)), ucb_field.shape
            )
            ucb_sites[str(s)] = [float(xi[ucb_ix]), float(yi[ucb_iy])]

    pairwise = []
    safe_vals, haz_vals = [], []
    for i, si in enumerate(seeds_sorted):
        for sj in seeds_sorted[i + 1 :]:
            s_iou = zone_jaccard_iou(safe_masks[si], safe_masks[sj])
            h_iou = zone_jaccard_iou(haz_masks[si], haz_masks[sj])
            pairwise.append(
                {
                    "seed_a": int(si),
                    "seed_b": int(sj),
                    "safe_zone_iou": s_iou,
                    "hazard_zone_iou": h_iou,
                }
            )
            if s_iou is not None:
                safe_vals.append(s_iou)
            if h_iou is not None:
                haz_vals.append(h_iou)

    def _max_spread(sites_dict):
        if len(sites_dict) < 2:
            return None
        pts = np.asarray(list(sites_dict.values()), dtype=float)
        centroid = pts.mean(axis=0)
        return float(np.max(np.hypot(pts[:, 0] - centroid[0], pts[:, 1] - centroid[1])))

    return {
        "seeds": [int(s) for s in seeds_sorted],
        "safe_thresh": float(safe_thresh),
        "hazard_thresh": float(hazard_thresh),
        "safe_zone_iou_mean": float(np.mean(safe_vals)) if safe_vals else None,
        "safe_zone_iou_min": float(np.min(safe_vals)) if safe_vals else None,
        "safe_zone_iou_max": float(np.max(safe_vals)) if safe_vals else None,
        "hazard_zone_iou_mean": float(np.mean(haz_vals)) if haz_vals else None,
        "hazard_zone_iou_min": float(np.min(haz_vals)) if haz_vals else None,
        "hazard_zone_iou_max": float(np.max(haz_vals)) if haz_vals else None,
        "raw_sites": raw_sites,
        "ucb_sites": ucb_sites,
        "raw_site_spread_max_m": _max_spread(raw_sites),
        "ucb_site_spread_max_m": _max_spread(ucb_sites),
        "pairwise": pairwise,
    }


def smart_annotate_offset(
    opt_x: float,
    opt_y: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> tuple[tuple[float, float], str, str]:
    """Return ``((tx, ty), ha, va)`` keeping annotation callouts inside plot bounds."""
    span_x = x_max - x_min
    span_y = y_max - y_min
    dx = 0.12 * span_x
    dy = 0.10 * span_y

    if opt_x > x_min + 0.52 * span_x:
        tx = opt_x - dx
        ha = "right"
        tx = min(max(tx, x_min + 0.36 * span_x), x_max - 0.04 * span_x)
    else:
        tx = opt_x + dx
        ha = "left"
        tx = max(min(tx, x_max - 0.36 * span_x), x_min + 0.04 * span_x)

    if opt_y > y_min + 0.55 * span_y:
        ty = opt_y - dy
        va = "top"
        ty = min(max(ty, y_min + 0.18 * span_y), y_max - 0.06 * span_y)
    else:
        ty = opt_y + dy
        va = "bottom"
        ty = max(min(ty, y_max - 0.22 * span_y), y_min + 0.05 * span_y)

    return (float(tx), float(ty)), ha, va


def bootstrap_recommended_sites(xs, ys, values, n_boot=1000, seed=42, **kwargs):
    """Resample trials with replacement and recompute recommended_site.

    Returns (boot_x, boot_y) arrays of valid sites (length may be < n_boot
    when a resample never reaches min_eff anywhere). Used by the force-map
    validator and the failure/tip-risk map so both share one procedure.
    """
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(xs)
    boot_x, boot_y = [], []
    if n < 1:
        return np.array([]), np.array([])
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        bx, by = recommended_site(xs[idx], ys[idx], values[idx], **kwargs)
        if bx is not None:
            boot_x.append(bx)
            boot_y.append(by)
    return np.asarray(boot_x, dtype=float), np.asarray(boot_y, dtype=float)


def bootstrap_spread_95pct(boot_x, boot_y):
    """95th-percentile radius of bootstrap sites from their centroid.

    Returns None if fewer than 50 valid resamples exist (same gate as
    validate_results.py).
    """
    boot_x = np.asarray(boot_x, dtype=float)
    boot_y = np.asarray(boot_y, dtype=float)
    if len(boot_x) < 50:
        return None
    centroid_x, centroid_y = float(boot_x.mean()), float(boot_y.mean())
    dists = np.hypot(boot_x - centroid_x, boot_y - centroid_y)
    return float(np.percentile(dists, 95))
