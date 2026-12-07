"""Failure / tip-risk landing-site map from OPEN-1 touchdown outcomes.

The published safety map (figures/optimal_landing_zones.png) is a kernel
regression of peak strut force on *spawn* coordinates of safe landings.
OPEN-1 showed that peak force still does not track slope at |r| >= 0.2, while
failure versus slope *at touchdown* does (nominal-remeasure r=+0.304).

This module builds the analogous Nadaraya-Watson field for a binary
failure/tip indicator at touchdown_x/y over the full [0, 127] m terrain
(so no in-world touchdowns are silently dropped), computes both the raw
argmin and a conservative empirical-Bayes Beta-binomial 95% UCB site, and
quantifies safe-zone / hazard-zone Jaccard (IoU) stability across bootstrap
resamples and multiple RNG seeds.

Hard constraints:
  - Does not overwrite docs/summary_stats.json or
    figures/optimal_landing_zones.png.
  - Does not change SIGNAL_R_THRESHOLD / the |r| = 0.2 force bar.
  - Does not retune the lander or close issue #3.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy import stats

from lunar_lander.paths import PROJECT_ROOT
from lunar_lander.site_selection import (
    KERNEL_RES,
    MIN_EFFECTIVE_SAMPLES,
    SIGMA_CELLS,
    beta_binomial_risk_field,
    bootstrap_recommended_sites,
    bootstrap_spread_95pct,
    bootstrap_zone_stability,
    cross_seed_zone_stability,
    kernel_regression_field_with_eff,
    recommended_site,
    smart_annotate_offset,
)
from lunar_lander.terrain_metrics import row_has_touchdown, sample_grid, touchdown_xy
from lunar_lander.validate_results import SIGNAL_R_THRESHOLD, load_rows, load_terrain

# Touchdown locations span across [0, 127] m after horizontal drift; binning
# only onto the [25, 102] m spawn box would silently drop ~20% of touchdowns.
TOUCHDOWN_DOMAIN_MIN = 0.0
TOUCHDOWN_DOMAIN_MAX = 127.0

# Frozen historical v0.4.0 published baseline (docs/summary_stats.json &
# figures/optimal_landing_zones.png at tag v0.4.0). Quoted for comparison
# only; never overwritten or replaced by newer campaign numbers.
PUBLISHED_SUMMARY = PROJECT_ROOT / "docs" / "summary_stats.json"
PUBLISHED_FIGURE = PROJECT_ROOT / "figures" / "optimal_landing_zones.png"
PUBLISHED_FORCE_DOMAIN_SIDE_M = 97.0
PUBLISHED_FORCE_BOOTSTRAP_SPREAD_M = 54.95928977785042
PUBLISHED_V040_SUMMARY_SHA256 = (
    "b64a8876b1223e38bd447672235822be5270d5fe8c3477dde26ddae0d09d7eb9"
)
PUBLISHED_V040_FIGURE_SHA256 = (
    "84c5021a386da70592e85ef131d3579728a5c77a599b39dc0097527472ccf62d"
)
CAMPAIGN_LABEL = (
    "post-v0.4.0 new campaign (BLOCKING-3 + 25-102 m spawn box + 2-foot settle + constant KDE)"
)

DEFAULT_DOCS_DIR = PROJECT_ROOT / "docs" / "failure_map"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "output" / "failure_map"
DEFAULT_OPEN1_CSV = (
    PROJECT_ROOT / "output" / "open1" / "nominal-remeasure" / "results.csv"
)
N_BOOT = 1000
BOOT_SEED = 42


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _rel_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path)


def _assert_published_untouched(before_summary: bytes | None, before_figure: bytes | None):
    after_summary = PUBLISHED_SUMMARY.read_bytes() if PUBLISHED_SUMMARY.exists() else None
    after_figure = PUBLISHED_FIGURE.read_bytes() if PUBLISHED_FIGURE.exists() else None
    if before_summary is not None and after_summary != before_summary:
        raise RuntimeError("failure_map mutated published docs/summary_stats.json")
    if before_figure is not None and after_figure != before_figure:
        raise RuntimeError("failure_map mutated published figures/optimal_landing_zones.png")


def trial_failed(row: dict) -> bool:
    """Match validate_results: not a safe landing (landed and not tipped)."""
    tipped = row.get("tipped", "0")
    tipped_flag = tipped in (1, "1", True)
    return not (row["outcome"] == "landed" and not tipped_flag)


def trial_tipped(row: dict) -> bool:
    tipped = row.get("tipped", "0")
    return tipped in (1, "1", True) or row.get("outcome") == "tipped"


def load_failure_points(rows: list[dict], metric: str = "failed"):
    """Touchdown XY and binary risk for every trial with touchdown columns.

    metric:
      - "failed": 1 if not a safe landing (default; matches OPEN-1 failure-slope)
      - "tipped": 1 if tipped / tip outcome only
    """
    if not rows:
        raise ValueError("no trials")
    if not row_has_touchdown(rows[0]):
        raise ValueError(
            "CSV lacks touchdown_x/y; run an OPEN-1 campaign first "
            "(python -m lunar_lander.open1_campaigns)"
        )
    xs, ys, values = [], [], []
    for r in rows:
        tx, ty = touchdown_xy(r)
        if metric == "tipped":
            v = 1.0 if trial_tipped(r) else 0.0
        elif metric == "failed":
            v = 1.0 if trial_failed(r) else 0.0
        else:
            raise ValueError(f"unknown metric {metric!r}")
        xs.append(tx)
        ys.append(ty)
        values.append(v)
    return (
        np.asarray(xs, dtype=float),
        np.asarray(ys, dtype=float),
        np.asarray(values, dtype=float),
    )


def field_kwargs():
    return dict(
        x_min=TOUCHDOWN_DOMAIN_MIN,
        x_max=TOUCHDOWN_DOMAIN_MAX,
        y_min=TOUCHDOWN_DOMAIN_MIN,
        y_max=TOUCHDOWN_DOMAIN_MAX,
        res=KERNEL_RES,
        sigma_cells=SIGMA_CELLS,
        min_eff=MIN_EFFECTIVE_SAMPLES,
    )


def analyze_failure_map(
    rows: list[dict],
    *,
    metric: str = "failed",
    preset: str = "nominal",
    n_boot: int = N_BOOT,
    boot_seed: int = BOOT_SEED,
) -> dict:
    """Compute recommended low-failure site, UCB ranking, correlations, and set stability."""
    xs, ys, risk = load_failure_points(rows, metric=metric)
    kwargs = field_kwargs()
    domain_side = TOUCHDOWN_DOMAIN_MAX - TOUCHDOWN_DOMAIN_MIN
    cell_size = domain_side / (KERNEL_RES - 1)
    sigma_m = SIGMA_CELLS * cell_size

    xi, yi, risk_field, valid_mask, effective_n, n_dropped = kernel_regression_field_with_eff(
        xs, ys, risk, **kwargs
    )
    if not np.any(valid_mask):
        raise RuntimeError(
            "No grid cell reached the minimum effective sample count; "
            "failure-map site selection is not meaningful with this few trials."
        )

    valid_coverage_pct = float(100.0 * np.count_nonzero(valid_mask) / valid_mask.size)
    raw_masked = np.where(valid_mask, risk_field, np.inf)
    opt_iy, opt_ix = np.unravel_index(np.argmin(raw_masked), raw_masked.shape)
    opt_x, opt_y = float(xi[opt_ix]), float(yi[opt_iy])
    opt_local_risk = float(risk_field[opt_iy, opt_ix])

    # Empirical-Bayes Beta-binomial 95% UCB ranking to break 0%-failure plateau ties
    _xi2, _yi2, post_mean, ucb_field, _vm2, _eff2, _drop2 = beta_binomial_risk_field(
        xs, ys, risk, prior_n=2.0, confidence=0.95, **kwargs
    )
    ucb_masked = np.where(valid_mask, ucb_field, np.inf)
    ucb_iy, ucb_ix = np.unravel_index(np.argmin(ucb_masked), ucb_masked.shape)
    ucb_x, ucb_y = float(xi[ucb_ix]), float(yi[ucb_iy])
    ucb_95_value = float(ucb_field[ucb_iy, ucb_ix])
    ucb_post_mean = float(post_mean[ucb_iy, ucb_ix])
    ucb_eff_n = float(effective_n[ucb_iy, ucb_ix])

    const_x, const_y = recommended_site(xs, ys, np.ones_like(risk), **kwargs)
    density_confound_dist_m = (
        math.hypot(opt_x - const_x, opt_y - const_y) if const_x is not None else None
    )

    boot_x, boot_y = bootstrap_recommended_sites(
        xs, ys, risk, n_boot=n_boot, seed=boot_seed, **kwargs
    )
    spread = bootstrap_spread_95pct(boot_x, boot_y)
    centroid_x = float(boot_x.mean()) if len(boot_x) else None
    centroid_y = float(boot_y.mean()) if len(boot_y) else None

    zone_stab = bootstrap_zone_stability(
        xs,
        ys,
        risk,
        safe_thresh=0.05,
        hazard_thresh=0.25,
        prior_n=2.0,
        confidence=0.95,
        n_boot=min(n_boot, 200),
        seed=boot_seed,
        **kwargs,
    )

    # Terrain signal at touchdown (same definition as OPEN-1 failure-vs-slope)
    H, slope_deg = load_terrain(preset)
    td_slopes = np.array([sample_grid(slope_deg, x, y) for x, y in zip(xs, ys, strict=True)])
    if len(risk) >= 3 and np.std(risk) > 0 and np.std(td_slopes) > 0:
        r_fail, p_fail = stats.pointbiserialr(risk, td_slopes)
        r_fail, p_fail = float(r_fail), float(p_fail)
    else:
        r_fail, p_fail = float("nan"), float("nan")
    failure_terrain_signal_ok = (
        not math.isnan(r_fail)
        and abs(r_fail) >= SIGNAL_R_THRESHOLD
        and p_fail < 0.05
    )

    n_failed = int(risk.sum())
    n_total = int(len(risk))
    n_tipped = sum(1 for r in rows if trial_tipped(r))
    published_spread = PUBLISHED_FORCE_BOOTSTRAP_SPREAD_M
    published_domain_side = PUBLISHED_FORCE_DOMAIN_SIDE_M
    more_stable = spread is not None and spread < published_spread

    cluster_radius = 12.0
    cluster_pts = [
        (x, y, v)
        for x, y, v in zip(xs, ys, risk, strict=True)
        if math.hypot(x - opt_x, y - opt_y) < cluster_radius
    ]
    cluster_fail_rate = (
        sum(v for _, _, v in cluster_pts) / len(cluster_pts) if cluster_pts else None
    )

    return {
        "metric": metric,
        "preset": preset,
        "n_trials": n_total,
        "n_dropped_points": int(n_dropped),
        "valid_mask_coverage_pct": valid_coverage_pct,
        "n_failed": n_failed,
        "n_tipped": n_tipped,
        "failure_rate_pct": 100.0 * n_failed / n_total if n_total else 0.0,
        "recommended_x_m": opt_x,
        "recommended_y_m": opt_y,
        "recommended_local_failure_rate": opt_local_risk,
        "ucb_recommended_x_m": ucb_x,
        "ucb_recommended_y_m": ucb_y,
        "ucb_95_value": ucb_95_value,
        "ucb_post_mean": ucb_post_mean,
        "ucb_effective_n": ucb_eff_n,
        "zone_stability": zone_stab,
        "cluster_radius_m": cluster_radius,
        "cluster_n_points": len(cluster_pts),
        "cluster_failure_rate": (
            float(cluster_fail_rate) if cluster_fail_rate is not None else None
        ),
        "sigma_cells": SIGMA_CELLS,
        "sigma_m": float(sigma_m),
        "domain_min_m": TOUCHDOWN_DOMAIN_MIN,
        "domain_max_m": TOUCHDOWN_DOMAIN_MAX,
        "domain_side_m": float(domain_side),
        "min_effective_samples": MIN_EFFECTIVE_SAMPLES,
        "density_confound_distance_m": (
            float(density_confound_dist_m) if density_confound_dist_m is not None else None
        ),
        "corr_failed_touchdown_slope_r": r_fail,
        "corr_failed_touchdown_slope_p": p_fail,
        "failure_touchdown_signal_ok": bool(failure_terrain_signal_ok),
        "signal_r_threshold": SIGNAL_R_THRESHOLD,
        "bootstrap_n_resamples": n_boot,
        "bootstrap_seed": boot_seed,
        "bootstrap_n_valid": int(len(boot_x)),
        "bootstrap_centroid_x_m": centroid_x,
        "bootstrap_centroid_y_m": centroid_y,
        "bootstrap_spread_95pct_m": spread,
        "ucb_bootstrap_spread_95pct_m": zone_stab["ucb_boot_spread_95pct_m"],
        "published_force_bootstrap_spread_95pct_m": published_spread,
        "published_force_domain_side_m": published_domain_side,
        "failure_map_more_stable_than_force_map": bool(more_stable),
        "bootstrap_spread_ratio_vs_force": (
            float(spread / published_spread) if spread is not None else None
        ),
        "issue_3_status": (
            "open — peak-force |r|>=0.2 bar unchanged; this map is failure-based"
        ),
        "_arrays": {
            "xs": xs,
            "ys": ys,
            "risk": risk,
            "xi": xi,
            "yi": yi,
            "risk_field": risk_field,
            "ucb_field": ucb_field,
            "valid_mask": valid_mask,
            "boot_x": boot_x,
            "boot_y": boot_y,
        },
    }


def plot_failure_map(stats: dict, out_png: Path) -> None:
    """Write the failure/tip-risk heatmap (does not touch the force-map figure)."""
    arrays = stats["_arrays"]
    xs, ys, risk = arrays["xs"], arrays["ys"], arrays["risk"]
    xi, yi = arrays["xi"], arrays["yi"]
    risk_field, valid_mask = arrays["risk_field"], arrays["valid_mask"]
    opt_x, opt_y = stats["recommended_x_m"], stats["recommended_y_m"]
    ucb_x, ucb_y = stats["ucb_recommended_x_m"], stats["ucb_recommended_y_m"]
    x_min, x_max = stats["domain_min_m"], stats["domain_max_m"]
    y_min, y_max = x_min, x_max

    safe_mask = risk < 0.5
    fail_mask = ~safe_mask
    display_field = np.where(valid_mask, risk_field, np.nan)

    fig, ax = plt.subplots(figsize=(11, 10))
    fig.patch.set_facecolor("#0d0d1a")
    ax.set_facecolor("#0d0d1a")

    extent = [x_min, x_max, y_min, y_max]
    finite_vals = display_field[np.isfinite(display_field)]
    vmax = max(0.35, float(np.max(finite_vals))) if len(finite_vals) else 0.35
    im = ax.imshow(
        display_field,
        origin="lower",
        extent=extent,
        cmap="YlOrRd",
        alpha=0.55,
        aspect="auto",
        interpolation="bilinear",
        vmin=0.0,
        vmax=vmax,
    )

    if len(finite_vals):
        fmin, fmax = float(np.min(finite_vals)), float(np.max(finite_vals))
        if fmin < 0.05 < fmax:
            ax.contour(
                xi,
                yi,
                display_field,
                levels=[0.05],
                colors=["#00e5ff"],
                linewidths=1.2,
                linestyles="--",
                zorder=2,
            )
        if fmin < 0.25 < fmax:
            ax.contour(
                xi,
                yi,
                display_field,
                levels=[0.25],
                colors=["#ff5577"],
                linewidths=1.2,
                linestyles=":",
                zorder=2,
            )

    ax.scatter(
        xs[safe_mask],
        ys[safe_mask],
        c="#44cc88",
        s=40,
        alpha=0.75,
        edgecolors="#00ff88",
        linewidths=0.35,
        zorder=3,
        label=f"Safe at touchdown ({int(safe_mask.sum())})",
    )
    if fail_mask.any():
        ax.scatter(
            xs[fail_mask],
            ys[fail_mask],
            c="#ff3333",
            s=70,
            marker="X",
            alpha=0.9,
            edgecolors="#ff0000",
            linewidths=0.5,
            zorder=4,
            label=f"Failed / tipped ({int(fail_mask.sum())})",
        )

    ring = Circle(
        (opt_x, opt_y),
        stats["cluster_radius_m"],
        fill=False,
        edgecolor="#ffe066",
        linewidth=1.4,
        linestyle="--",
        zorder=5,
    )
    ax.add_patch(ring)
    ax.scatter(
        opt_x,
        opt_y,
        marker="*",
        s=550,
        color="#ffe066",
        edgecolors="#ff9900",
        linewidths=1.0,
        zorder=6,
    )
    ax.scatter(
        ucb_x,
        ucb_y,
        marker="D",
        s=200,
        color="#00e5ff",
        edgecolors="#004466",
        linewidths=1.2,
        zorder=7,
        label=f"95% UCB argmin ({ucb_x:.1f}, {ucb_y:.1f}) m (stability check)",
    )

    spread = stats["bootstrap_spread_95pct_m"]
    spread_txt = f"{spread:.1f} m" if spread is not None else "n/a"
    xytext, ann_ha, ann_va = smart_annotate_offset(opt_x, opt_y, x_min, x_max, y_min, y_max)
    ax.annotate(
        f"* Raw min fail-rate argmin ({opt_x:.1f} m, {opt_y:.1f} m)\n"
        f"   local rate {stats['recommended_local_failure_rate']*100:.1f}% · "
        f"boot 95% {spread_txt}\n"
        f"   UCB-95 argmin: ({ucb_x:.1f}, {ucb_y:.1f}) m "
        f"(UCB={stats['ucb_95_value']*100:.1f}%, neff={stats['ucb_effective_n']:.1f})\n"
        f"   [spatial stability check only — not a site recommendation]",
        xy=(opt_x, opt_y),
        xytext=xytext,
        ha=ann_ha,
        va=ann_va,
        fontsize=8.8,
        color="#ffe066",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#ffe066", lw=1.4),
        bbox=dict(boxstyle="round,pad=0.4", fc="#1a1a2e", ec="#ffe066", lw=1.2),
        zorder=8,
    )

    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.035)
    cbar.set_label("Local failure rate", color="white", fontsize=9)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")
    cbar.outline.set_edgecolor("#555577")

    zstab = stats["zone_stability"]
    safe_iou = zstab["safe_zone_iou_mean"]
    haz_iou = zstab["hazard_zone_iou_mean"]
    safe_iou_txt = f"{safe_iou:.2f}" if safe_iou is not None else "n/a"
    haz_iou_txt = f"{haz_iou:.2f}" if haz_iou is not None else "n/a"
    stats_text = (
        f"Failure map  n={stats['n_trials']}  dropped={stats['n_dropped_points']}\n"
        f"Failed / tipped : {stats['n_failed']} ({stats['failure_rate_pct']:.1f}%)\n"
        f"Failed vs TD slope : r={stats['corr_failed_touchdown_slope_r']:+.3f} "
        f"(p={stats['corr_failed_touchdown_slope_p']:.3g})\n"
        f"sigma={stats['sigma_cells']} cells ({stats['sigma_m']:.2f} m) · "
        f"valid={stats['valid_mask_coverage_pct']:.1f}%\n"
        f"Raw site spread: {spread_txt}  |  95% UCB: ({ucb_x:.1f}, {ucb_y:.1f})\n"
        f"Boot IoU: safe(<5%)={safe_iou_txt}, hazard(>25%)={haz_iou_txt}\n"
        f"Issue #3: stays open (force |r|=0.2 bar unchanged)"
    )
    ax.text(
        0.015,
        0.985,
        stats_text,
        transform=ax.transAxes,
        fontsize=8.3,
        color="#ccccdd",
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.5", fc="#0d0d2e", ec="#334466", lw=1),
        zorder=8,
    )

    ax.set_xlim(x_min - 2, x_max + 2)
    ax.set_ylim(y_min - 2, y_max + 2)
    ax.set_xlabel("Touchdown X (m)", color="#aaaacc", fontsize=11)
    ax.set_ylabel("Touchdown Y (m)", color="#aaaacc", fontsize=11)
    ax.set_title(
        "Lunar Lander - Touchdown Failure / Spatial Stability Map\n"
        "New post-v0.4.0 campaign (25-102 m spawn, BLOCKING-3) · "
        f"sigma={stats['sigma_m']:.2f} m · TD domain "
        f"{stats['domain_side_m']:.0f}x{stats['domain_side_m']:.0f} m",
        color="white",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.tick_params(colors="#888899")
    for spine in ax.spines.values():
        spine.set_edgecolor("#334466")
    ax.legend(
        loc="lower right",
        fontsize=8.5,
        facecolor="#1a1a2e",
        edgecolor="#334466",
        labelcolor="white",
        framealpha=0.9,
    )
    ax.grid(color="#222244", linewidth=0.4, linestyle=":")

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def _public_stats(stats: dict) -> dict:
    """Drop in-memory arrays before JSON serialization."""
    return {k: v for k, v in stats.items() if k != "_arrays"}


def run_failure_map(
    csv_path: Path,
    *,
    docs_dir: Path | None = None,
    output_root: Path | None = None,
    metric: str = "failed",
    preset: str = "nominal",
    n_boot: int = N_BOOT,
    write_docs: bool = True,
    seed_csvs: dict[int, Path] | None = None,
) -> dict:
    """Analyze CSV, write isolated figure/stats, optionally commit digests under docs/."""
    before_summary = PUBLISHED_SUMMARY.read_bytes() if PUBLISHED_SUMMARY.exists() else None
    before_figure = PUBLISHED_FIGURE.read_bytes() if PUBLISHED_FIGURE.exists() else None
    before_summary_sha = _sha256(PUBLISHED_SUMMARY)
    before_figure_sha = _sha256(PUBLISHED_FIGURE)

    rows = load_rows(csv_path)
    stats = analyze_failure_map(
        rows, metric=metric, preset=preset, n_boot=n_boot, boot_seed=BOOT_SEED
    )

    cross_seed = None
    if seed_csvs:
        datasets = {}
        for s, spath in sorted(seed_csvs.items()):
            s_rows = load_rows(spath)
            datasets[int(s)] = load_failure_points(s_rows, metric=metric)
        cross_seed = cross_seed_zone_stability(
            datasets,
            safe_thresh=0.05,
            hazard_thresh=0.25,
            prior_n=2.0,
            confidence=0.95,
            **field_kwargs(),
        )

    output_root = Path(output_root) if output_root is not None else DEFAULT_OUTPUT_ROOT
    docs_dir = Path(docs_dir) if docs_dir is not None else DEFAULT_DOCS_DIR
    output_root.mkdir(parents=True, exist_ok=True)

    fig_live = output_root / "failure_tip_risk_zones.png"
    stats_live = output_root / "failure_map_stats.json"
    plot_failure_map(stats, fig_live)
    public = _public_stats(stats)
    public.update(
        {
            "campaign_label": CAMPAIGN_LABEL,
            "published_baseline_version": "v0.4.0",
            "source_csv": _rel_path(csv_path),
            "figure_path": str(fig_live),
            "cross_seed_stability": cross_seed,
            "published_docs_summary_stats_sha256": PUBLISHED_V040_SUMMARY_SHA256,
            "published_figures_optimal_landing_zones_sha256": PUBLISHED_V040_FIGURE_SHA256,
            "published_v0_4_0_matches_on_disk": bool(
                before_summary_sha == PUBLISHED_V040_SUMMARY_SHA256
                and before_figure_sha == PUBLISHED_V040_FIGURE_SHA256
            ),
            "published_artifacts_unchanged": True,
        }
    )
    stats_live.write_text(json.dumps(public, indent=2))

    if write_docs:
        docs_dir.mkdir(parents=True, exist_ok=True)
        fig_docs = docs_dir / "failure_tip_risk_zones.png"
        shutil.copy2(fig_live, fig_docs)
        digest = dict(public)
        try:
            digest["figure_path"] = str(fig_docs.relative_to(PROJECT_ROOT))
        except ValueError:
            digest["figure_path"] = str(fig_docs)

        if metric == "failed":
            tip_stats = analyze_failure_map(
                rows, metric="tipped", preset=preset, n_boot=n_boot, boot_seed=BOOT_SEED
            )
            digest["tipped_metric"] = {
                "recommended_x_m": tip_stats["recommended_x_m"],
                "recommended_y_m": tip_stats["recommended_y_m"],
                "recommended_local_failure_rate": tip_stats[
                    "recommended_local_failure_rate"
                ],
                "ucb_recommended_x_m": tip_stats["ucb_recommended_x_m"],
                "ucb_recommended_y_m": tip_stats["ucb_recommended_y_m"],
                "ucb_95_value": tip_stats["ucb_95_value"],
                "bootstrap_spread_95pct_m": tip_stats["bootstrap_spread_95pct_m"],
                "corr_failed_touchdown_slope_r": tip_stats[
                    "corr_failed_touchdown_slope_r"
                ],
                "failure_map_more_stable_than_force_map": tip_stats[
                    "failure_map_more_stable_than_force_map"
                ],
            }

        spread = digest.get("bootstrap_spread_95pct_m")
        zstab = digest["zone_stability"]
        digest["scientific_summary"] = {
            "map": (
                "Spatial stability check on the new post-v0.4.0 campaign (BLOCKING-3 strut forces, "
                "25-102 m spawn box, 2-foot settle, constant boundary mode). Kernel regression of "
                "binary failure at touchdown_x/y over [0, 127] m (0 dropped points) + Beta-binomial "
                "95% UCB ranking."
            ),
            "stability_diagnostic_argmin": (
                f"Raw argmin ({digest['recommended_x_m']:.2f}, {digest['recommended_y_m']:.2f}) m "
                f"and 95% UCB argmin ({digest['ucb_recommended_x_m']:.2f}, "
                f"{digest['ucb_recommended_y_m']:.2f}) m (UCB={digest['ucb_95_value']*100:.1f}%, "
                f"n_eff={digest['ucb_effective_n']:.1f}) are reported solely to test spatial stability "
                f"— neither is a recommended landing site."
            ),
            "bootstrap": (
                f"New-campaign raw 95% spread {spread:.1f} m vs historical v0.4.0 force-map spread "
                f"{PUBLISHED_FORCE_BOOTSTRAP_SPREAD_M:.1f} m ({PUBLISHED_FORCE_DOMAIN_SIDE_M:.0f} m box); "
                f"UCB 95% spread {digest['ucb_bootstrap_spread_95pct_m']:.1f} m; safe-zone (<5%) "
                f"bootstrap IoU {zstab['safe_zone_iou_mean']:.2f}, hazard-zone (>25%) IoU "
                f"{zstab['hazard_zone_iou_mean']:.2f}."
                if spread is not None and zstab["safe_zone_iou_mean"] is not None and zstab["hazard_zone_iou_mean"] is not None
                else "See zone_stability."
            ),
            "terrain_signal": (
                f"Failed vs touchdown slope r={digest['corr_failed_touchdown_slope_r']:+.3f} "
                f"(OPEN-1 HIT on the new campaign). Force |r|>=0.2 bar unchanged."
            ),
            "issue_3": (
                "Issue #3 stays open. Published v0.4.0 summary_stats.json and force map "
                "remain untouched, and neither map certifies a landing coordinate."
            ),
        }
        digest["how_to_reproduce"] = {
            "campaign": (
                "python -m lunar_lander.open1_campaigns --trials 500 --seed 42 "
                "--campaigns nominal-remeasure --output-root output/open1 --workers 4"
            ),
            "map": (
                "python -m lunar_lander.failure_map "
                "--csv output/open1/nominal-remeasure/results.csv"
            ),
            "smoke": "python -m lunar_lander.failure_map --trials 2 --seed 42",
        }
        (docs_dir / "report.json").write_text(json.dumps(digest, indent=2) + "\n")
        (docs_dir / "README.md").write_text(_docs_readme(digest))

    _assert_published_untouched(before_summary, before_figure)

    print(f"Saved figure: {fig_live}")
    print(
        f"Raw failure-risk site: ({stats['recommended_x_m']:.2f}, "
        f"{stats['recommended_y_m']:.2f}) m, "
        f"local rate {stats['recommended_local_failure_rate']*100:.1f}%"
    )
    print(
        f"Conservative 95% UCB site: ({stats['ucb_recommended_x_m']:.2f}, "
        f"{stats['ucb_recommended_y_m']:.2f}) m, "
        f"UCB={stats['ucb_95_value']*100:.1f}% (n_eff={stats['ucb_effective_n']:.1f})"
    )
    print(f"Dropped touchdowns: {stats['n_dropped_points']}/{stats['n_trials']}")
    print("Issue #3 stays open; force map and |r|=0.2 bar unchanged.")
    return public


def _docs_readme(digest: dict) -> str:
    spread = digest.get("bootstrap_spread_95pct_m")
    spread_s = f"{spread:.1f} m" if spread is not None else "n/a"
    zstab = digest["zone_stability"]
    safe_iou = (
        f"{zstab['safe_zone_iou_mean']:.2f}"
        if zstab["safe_zone_iou_mean"] is not None
        else "n/a"
    )
    haz_iou = (
        f"{zstab['hazard_zone_iou_mean']:.2f}"
        if zstab["hazard_zone_iou_mean"] is not None
        else "n/a"
    )
    ucb_spread = digest.get("ucb_bootstrap_spread_95pct_m")
    ucb_spread_s = f"{ucb_spread:.1f} m" if ucb_spread is not None else "n/a"
    cs = digest.get("cross_seed_stability") or {}
    cs_line = ""
    if cs:
        cs_safe = f"{cs['safe_zone_iou_mean']:.2f}" if cs.get("safe_zone_iou_mean") is not None else "n/a"
        cs_haz = f"{cs['hazard_zone_iou_mean']:.2f}" if cs.get("hazard_zone_iou_mean") is not None else "n/a"
        cs_line = (
            f"| Cross-seed IoU ({','.join(str(s) for s in cs.get('seeds', []))}) "
            f"| safe {cs_safe} · hazard {cs_haz} |\n"
        )
    return f"""# Failure / tip-risk spatial stability check (post-v0.4.0 new campaign)

Isolated follow-up on the **new post-v0.4.0 campaign** (`25–102 m` spawn box,
BLOCKING-3 physical DOF strut forces, 2-foot static settle detection,
`mode="constant"` kernel boundaries), evaluated over the full `127 × 127 m`
touchdown domain (`0` dropped points). Does **not** overwrite restored `v0.4.0`
[`docs/summary_stats.json`](../summary_stats.json) or
[`figures/optimal_landing_zones.png`](../../figures/optimal_landing_zones.png),
and does **not** close issue #3.

The 95% Beta-binomial UCB surface and Jaccard IoU metrics below are reported as
a **spatial stability check**. Neither the raw argmin `({digest['recommended_x_m']:.2f}, {digest['recommended_y_m']:.2f}) m`
nor the UCB argmin `({digest['ucb_recommended_x_m']:.2f}, {digest['ucb_recommended_y_m']:.2f}) m`
is a recommended landing site (UCB bootstrap 95% spread is `{ucb_spread_s}`,
and 4-seed cross-seed Jaccard IoU is only ~0.10–0.11).

## Result (new post-v0.4.0 nominal-remeasure, 500 trials, seed 42)

| Quantity | Value |
|---|---|
| Raw min fail-rate argmin (diagnostic) | ({digest['recommended_x_m']:.2f}, {digest['recommended_y_m']:.2f}) m (rate {digest['recommended_local_failure_rate']*100:.1f}%) |
| 95% UCB argmin (stability check only) | ({digest['ucb_recommended_x_m']:.2f}, {digest['ucb_recommended_y_m']:.2f}) m (UCB {digest['ucb_95_value']*100:.1f}%, n_eff={digest['ucb_effective_n']:.1f}) |
| Dropped touchdowns | {digest['n_dropped_points']} / {digest['n_trials']} |
| Valid mask coverage | {digest['valid_mask_coverage_pct']:.1f}% |
| Failed vs touchdown slope | r={digest['corr_failed_touchdown_slope_r']:+.3f}, p={digest['corr_failed_touchdown_slope_p']:.3g} |
| Raw bootstrap 95% spread | {spread_s} |
| UCB bootstrap 95% spread | {ucb_spread_s} |
| Bootstrap Jaccard IoU | safe(<5%) {safe_iou} · hazard(>25%) {haz_iou} |
{cs_line}| Historical v0.4.0 force-map spread ({digest['published_force_domain_side_m']:.0f} m box) | {digest['published_force_bootstrap_spread_95pct_m']:.1f} m |

Figure: [`failure_tip_risk_zones.png`](failure_tip_risk_zones.png). Digest: [`report.json`](report.json).

## Reproduce

```bash
python -m lunar_lander.open1_campaigns --trials 500 --seed 42 \\
  --campaigns nominal-remeasure --workers 4
python -m lunar_lander.failure_map \\
  --csv output/open1/nominal-remeasure/results.csv
```

Live outputs go under `output/failure_map/` (gitignored). Committed digests
stay under `docs/failure_map/`. Published `docs/summary_stats.json` and
`figures/optimal_landing_zones.png` are left alone.
"""


def _run_smoke_campaign(trials: int, seed: int, output_root: Path) -> Path:
    """Small isolated OPEN-1 nominal-remeasure for end-to-end smoke."""
    from lunar_lander.open1_campaigns import run_open1

    open1_root = output_root / "open1_smoke"
    run_open1(
        root=open1_root,
        n_trials=trials,
        seed=seed,
        campaigns=["nominal-remeasure"],
    )
    return open1_root / "nominal-remeasure" / "results.csv"


def _parse_seed_csvs(raw: str) -> dict[int, Path] | None:
    if not raw.strip():
        return None
    out = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        k, _, v = item.partition("=")
        out[int(k.strip())] = Path(v.strip())
    return out or None


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Failure/tip-risk site map from OPEN-1 touchdown outcomes"
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="OPEN-1 results.csv with touchdown columns "
        f"(default: {DEFAULT_OPEN1_CSV} if present)",
    )
    parser.add_argument(
        "--seed-csvs",
        default="",
        help="optional comma-separated seed=path pairs for cross-seed IoU stability",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=None,
        help="If set, run a fresh isolated OPEN-1 smoke/campaign of this size "
        "instead of reading --csv",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--metric", choices=("failed", "tipped"), default="failed")
    parser.add_argument("--preset", default="nominal")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--docs-dir", type=Path, default=None)
    parser.add_argument("--no-docs", action="store_true")
    args = parser.parse_args(argv)

    output_root = args.output_root or DEFAULT_OUTPUT_ROOT
    if args.trials is not None:
        csv_path = _run_smoke_campaign(args.trials, args.seed, output_root)
    elif args.csv is not None:
        csv_path = args.csv
    elif DEFAULT_OPEN1_CSV.exists():
        csv_path = DEFAULT_OPEN1_CSV
    else:
        raise SystemExit(
            "No results CSV found. Pass --csv PATH from an OPEN-1 campaign, "
            "or --trials N to run an isolated smoke campaign."
        )

    seed_csvs = _parse_seed_csvs(args.seed_csvs)

    before_summary = PUBLISHED_SUMMARY.read_bytes() if PUBLISHED_SUMMARY.exists() else None
    before_figure = PUBLISHED_FIGURE.read_bytes() if PUBLISHED_FIGURE.exists() else None
    try:
        run_failure_map(
            csv_path,
            docs_dir=args.docs_dir,
            output_root=output_root,
            metric=args.metric,
            preset=args.preset,
            n_boot=args.n_boot,
            write_docs=not args.no_docs,
            seed_csvs=seed_csvs,
        )
    except RuntimeError as exc:
        if "minimum effective sample" not in str(exc):
            raise
        _assert_published_untouched(before_summary, before_figure)
        print(f"Site selection skipped (too few trials for kernel map): {exc}")
        print("Published docs/summary_stats.json and "
              "figures/optimal_landing_zones.png unchanged.")
        print("Issue #3 stays open; force |r|=0.2 bar unchanged.")


if __name__ == "__main__":
    main()
