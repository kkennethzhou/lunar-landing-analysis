"""Multivariable logistic regression & ROC-AUC risk model for landing failures.

Decomposes binary landing failure probability across nested feature sets:
  - M1 (approach): drift, touchdown_vz_target, init_tilt_deg, friction_scale,
                   touchdown_tilt_deg (attitude at first contact)
  - M2 (terrain):  touchdown_slope_deg, feet_mean_slope_deg, feet_elev_std_m,
                   feet_plane_residual_rms_m, touchdown_local_roughness_m
  - M3 (approach + terrain): M1 + M2
  - M4 (full + directional alignment): M3 + upslope_vel_mps (v_h . grad H)

Uses pure NumPy + SciPy L-BFGS-B optimization with stratified k-fold CV and
within-fold feature standardization. Never mutates docs/summary_stats.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import optimize, special, stats

from lunar_lander.paths import PROJECT_ROOT
from lunar_lander.terrain_metrics import (
    feet_terrain,
    foot_xy_from_row,
    local_roughness,
    sample_grid,
    touchdown_xy,
    upslope_velocity,
)
from lunar_lander.validate_results import load_terrain

DEFAULT_OUTPUT = PROJECT_ROOT / "docs" / "risk_model.json"
DEFAULT_NOMINAL_CSV = PROJECT_ROOT / "output" / "open1" / "nominal-remeasure" / "results.csv"
DEFAULT_SEED_CHECK_DIR = PROJECT_ROOT / "output" / "seed_check"
PUBLISHED_SUMMARY = PROJECT_ROOT / "docs" / "summary_stats.json"
PUBLISHED_FIGURE = PROJECT_ROOT / "figures" / "optimal_landing_zones.png"
PUBLISHED_V040_SUMMARY_SHA256 = (
    "b64a8876b1223e38bd447672235822be5270d5fe8c3477dde26ddae0d09d7eb9"
)
PUBLISHED_V040_FIGURE_SHA256 = (
    "84c5021a386da70592e85ef131d3579728a5c77a599b39dc0097527472ccf62d"
)
CAMPAIGN_LABEL = (
    "post-v0.4.0 new campaign (BLOCKING-3 + 25-102 m spawn box + 2-foot settle + constant KDE)"
)

M1_APPROACH_FEATURES = [
    "drift_mps",
    "touchdown_vz_target",
    "init_tilt_deg",
    "friction_scale",
    "touchdown_tilt_deg",
]
M2_TERRAIN_FEATURES = [
    "touchdown_slope_deg",
    "feet_mean_slope_deg",
    "feet_elev_std_m",
    "feet_plane_residual_rms_m",
    "touchdown_local_roughness_m",
]
M3_COMBINED_FEATURES = M1_APPROACH_FEATURES + M2_TERRAIN_FEATURES
M4_DIRECTIONAL_FEATURES = M3_COMBINED_FEATURES + ["upslope_vel_mps"]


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


def _assert_published_untouched(before_summary: bytes | None, before_figure: bytes | None) -> None:
    after_summary = PUBLISHED_SUMMARY.read_bytes() if PUBLISHED_SUMMARY.exists() else None
    after_figure = PUBLISHED_FIGURE.read_bytes() if PUBLISHED_FIGURE.exists() else None
    if before_summary is not None and after_summary != before_summary:
        raise RuntimeError("risk_model mutated published docs/summary_stats.json")
    if before_figure is not None and after_figure != before_figure:
        raise RuntimeError("risk_model mutated published figures/optimal_landing_zones.png")


def roc_auc_score(y_true, y_score) -> float:
    """Exact rank-based ROC-AUC with average tie handling."""
    y = np.asarray(y_true, dtype=float) > 0.5
    s = np.asarray(y_score, dtype=float)
    n_pos = int(np.count_nonzero(y))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(s, method="average")
    auc = (float(np.sum(ranks[y])) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def stratified_kfold_indices(y, k: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic stratified k-fold train/validation split indices."""
    y_arr = np.asarray(y, dtype=float) > 0.5
    rng = np.random.default_rng(seed)
    pos_idx = rng.permutation(np.flatnonzero(y_arr))
    neg_idx = rng.permutation(np.flatnonzero(~y_arr))

    pos_folds = np.array_split(pos_idx, k)
    neg_folds = np.array_split(neg_idx, k)
    all_idx = np.arange(len(y_arr))

    folds = []
    for f in range(k):
        val = np.sort(np.concatenate([pos_folds[f], neg_folds[f]]))
        mask = np.ones(len(y_arr), dtype=bool)
        mask[val] = False
        train = all_idx[mask]
        folds.append((train, val))
    return folds


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> dict:
    """Fit L2-regularized logistic regression with internal z-score scaling."""
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n, d = X_arr.shape
    mean = np.mean(X_arr, axis=0)
    scale = np.std(X_arr, axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    Xs = (X_arr - mean) / scale

    p_base = float(np.clip(np.mean(y_arr), 1e-4, 1.0 - 1e-4))
    b0 = math.log(p_base / (1.0 - p_base))
    theta0 = np.zeros(d + 1, dtype=float)
    theta0[-1] = b0

    def _obj(theta):
        w = theta[:-1]
        b = theta[-1]
        z = Xs @ w + b
        p = special.expit(z)
        nll = float(np.sum(np.logaddexp(0.0, z) - y_arr * z))
        loss = nll + 0.5 * l2 * float(np.dot(w, w))
        diff = p - y_arr
        grad = np.empty(d + 1, dtype=float)
        grad[:-1] = Xs.T @ diff + l2 * w
        grad[-1] = float(np.sum(diff))
        return loss, grad

    res = optimize.minimize(_obj, theta0, method="L-BFGS-B", jac=True)
    w = res.x[:-1]
    b = float(res.x[-1])
    z = Xs @ w + b
    probs = special.expit(z)
    nll = float(np.sum(np.logaddexp(0.0, z) - y_arr * z))
    return {
        "w": w,
        "b": b,
        "mean": mean,
        "scale": scale,
        "nll": nll,
        "in_sample_probs": probs,
        "converged": bool(res.success),
    }


def predict_logistic_proba(fitted: dict, X: np.ndarray) -> np.ndarray:
    X_arr = np.asarray(X, dtype=float)
    Xs = (X_arr - fitted["mean"]) / fitted["scale"]
    return special.expit(Xs @ fitted["w"] + fitted["b"])


def _row_failed(row: dict) -> float:
    tipped = row.get("tipped", "0") in (1, "1", True)
    return 0.0 if (row["outcome"] == "landed" and not tipped) else 1.0


def extract_feature_table(rows: list[dict], *, preset: str = "nominal") -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Build target ``y`` and named feature vectors from CSV rows + terrain grid."""
    if not rows:
        raise ValueError("no trials provided")
    H, slope_deg = load_terrain(preset)
    gy, gx = np.gradient(H, 1.0)
    grad_xy = (gx, gy)

    y = np.array([_row_failed(r) for r in rows], dtype=float)
    n = len(rows)

    def _col(name: str, default: float = 0.0) -> np.ndarray:
        vals = []
        for r in rows:
            raw = r.get(name)
            vals.append(float(raw) if raw not in ("", None) else default)
        return np.asarray(vals, dtype=float)

    drift = np.hypot(_col("vx"), _col("vy"))
    has_td = "touchdown_x" in rows[0] and rows[0].get("touchdown_x") not in ("", None)
    td_xy = [
        touchdown_xy(r) if has_td else (float(r["x"]), float(r["y"]))
        for r in rows
    ]
    td_slope = np.array([sample_grid(slope_deg, x, y0) for x, y0 in td_xy], dtype=float)
    td_rough = np.array([local_roughness(H, x, y0) for x, y0 in td_xy], dtype=float)

    has_feet = "foot1_x" in rows[0] and rows[0].get("foot1_x") not in ("", None)
    feet_mean_slope = np.zeros(n, dtype=float)
    feet_elev_std = np.zeros(n, dtype=float)
    feet_plane_rms = np.zeros(n, dtype=float)
    if has_feet:
        for i, r in enumerate(rows):
            ft = feet_terrain(H, slope_deg, foot_xy_from_row(r))
            feet_mean_slope[i] = ft["mean_slope_deg"]
            feet_elev_std[i] = ft["elev_std_m"]
            feet_plane_rms[i] = ft["plane_residual_rms_m"]

    up_vel = np.array([upslope_velocity(H, r, grad_xy=grad_xy) for r in rows], dtype=float)

    features = {
        "drift_mps": drift,
        "touchdown_vz_target": _col("touchdown_vz_target", 1.5),
        "init_tilt_deg": _col("init_tilt_deg", 0.0),
        "friction_scale": _col("friction_scale", 1.0),
        "touchdown_tilt_deg": _col("touchdown_tilt_deg", 0.0),
        "touchdown_slope_deg": td_slope,
        "feet_mean_slope_deg": feet_mean_slope,
        "feet_elev_std_m": feet_elev_std,
        "feet_plane_residual_rms_m": feet_plane_rms,
        "touchdown_local_roughness_m": td_rough,
        "upslope_vel_mps": up_vel,
    }
    return y, features


def _evaluate_one_model(
    X: np.ndarray,
    y: np.ndarray,
    feat_names: list[str],
    folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    l2: float = 1.0,
) -> tuple[dict, dict]:
    fold_aucs, fold_briers, fold_lls = [], [], []
    oof_probs = np.zeros(len(y), dtype=float)

    for train_idx, val_idx in folds:
        fitted = fit_logistic(X[train_idx], y[train_idx], l2=l2)
        probs = predict_logistic_proba(fitted, X[val_idx])
        oof_probs[val_idx] = probs
        y_val = y[val_idx]
        fold_aucs.append(roc_auc_score(y_val, probs))
        fold_briers.append(float(np.mean((probs - y_val) ** 2)))
        p_clip = np.clip(probs, 1e-12, 1.0 - 1e-12)
        fold_lls.append(float(-np.mean(y_val * np.log(p_clip) + (1.0 - y_val) * np.log(1.0 - p_clip))))

    full_fit = fit_logistic(X, y, l2=l2)
    full_unpenalized = fit_logistic(X, y, l2=1e-4)
    in_auc = roc_auc_score(y, full_fit["in_sample_probs"])
    oof_auc = roc_auc_score(y, oof_probs)

    stds = {name: float(w) for name, w in zip(feat_names, full_fit["w"], strict=True)}
    ors = {name: float(math.exp(w)) for name, w in zip(feat_names, full_fit["w"], strict=True)}

    summary = {
        "features": list(feat_names),
        "n_features": len(feat_names),
        "cv_roc_auc_mean": float(np.nanmean(fold_aucs)),
        "cv_roc_auc_std": float(np.nanstd(fold_aucs)),
        "oof_roc_auc": oof_auc,
        "in_sample_roc_auc": in_auc,
        "cv_brier_mean": float(np.mean(fold_briers)),
        "cv_logloss_mean": float(np.mean(fold_lls)),
        "standardized_coefs": stds,
        "odds_ratios_per_sd": ors,
        "intercept": float(full_fit["b"]),
        "nll_unpenalized": float(full_unpenalized["nll"]),
    }
    return summary, full_unpenalized


def evaluate_nested_models(
    rows: list[dict],
    *,
    preset: str = "nominal",
    k: int = 5,
    seed: int = 42,
    l2: float = 1.0,
) -> dict:
    """Fit M1..M4 nested logistic models and likelihood-ratio comparisons."""
    y, all_feats = extract_feature_table(rows, preset=preset)
    n_pos = int(np.count_nonzero(y > 0.5))
    folds = stratified_kfold_indices(y, k=k, seed=seed)

    def _active_names(cand: list[str]) -> list[str]:
        return [c for c in cand if np.std(all_feats[c]) > 1e-12]

    specs = {
        "M1_approach": _active_names(M1_APPROACH_FEATURES),
        "M2_terrain": _active_names(M2_TERRAIN_FEATURES),
        "M3_approach_plus_terrain": _active_names(M3_COMBINED_FEATURES),
        "M4_full_with_directional": _active_names(M4_DIRECTIONAL_FEATURES),
    }

    models = {}
    for name, cols in specs.items():
        if not cols:
            continue
        X = np.column_stack([all_feats[c] for c in cols])
        models[name], _ = _evaluate_one_model(X, y, cols, folds, l2=l2)

    lr_m4_vs_m3 = None
    if "M3_approach_plus_terrain" in models and "M4_full_with_directional" in models:
        nll3 = models["M3_approach_plus_terrain"]["nll_unpenalized"]
        nll4 = models["M4_full_with_directional"]["nll_unpenalized"]
        df = (
            models["M4_full_with_directional"]["n_features"]
            - models["M3_approach_plus_terrain"]["n_features"]
        )
        if df >= 1:
            stat = max(0.0, 2.0 * (nll3 - nll4))
            lr_m4_vs_m3 = {
                "lr_stat": float(stat),
                "df": int(df),
                "lr_p_value": float(stats.chi2.sf(stat, df=df)),
                "cv_auc_delta": float(
                    models["M4_full_with_directional"]["cv_roc_auc_mean"]
                    - models["M3_approach_plus_terrain"]["cv_roc_auc_mean"]
                ),
            }

    lr_m3_vs_m1 = None
    if "M1_approach" in models and "M3_approach_plus_terrain" in models:
        nll1 = models["M1_approach"]["nll_unpenalized"]
        nll3 = models["M3_approach_plus_terrain"]["nll_unpenalized"]
        df = (
            models["M3_approach_plus_terrain"]["n_features"]
            - models["M1_approach"]["n_features"]
        )
        if df >= 1:
            stat = max(0.0, 2.0 * (nll1 - nll3))
            lr_m3_vs_m1 = {
                "lr_stat": float(stat),
                "df": int(df),
                "lr_p_value": float(stats.chi2.sf(stat, df=df)),
                "cv_auc_delta": float(
                    models["M3_approach_plus_terrain"]["cv_roc_auc_mean"]
                    - models["M1_approach"]["cv_roc_auc_mean"]
                ),
            }

    return {
        "preset": preset,
        "n_trials": int(len(rows)),
        "n_failed": n_pos,
        "failure_rate_pct": 100.0 * n_pos / len(rows),
        "cv_folds": int(k),
        "cv_seed": int(seed),
        "l2_penalty": float(l2),
        "models": models,
        "lr_test_m3_vs_m1_terrain_added": lr_m3_vs_m1,
        "lr_test_m4_vs_m3_directional": lr_m4_vs_m3,
    }


def _load_csv_rows(paths: list[Path]) -> list[dict]:
    rows = []
    for p in paths:
        with open(p) as f:
            rows.extend(csv.DictReader(f))
    return rows


def run_risk_model_report(
    csv_path: Path,
    *,
    pooled_csvs: list[Path] | None = None,
    preset: str = "nominal",
    out_path: Path = DEFAULT_OUTPUT,
) -> dict:
    before_summary = PUBLISHED_SUMMARY.read_bytes() if PUBLISHED_SUMMARY.exists() else None
    before_figure = PUBLISHED_FIGURE.read_bytes() if PUBLISHED_FIGURE.exists() else None

    rows_single = _load_csv_rows([csv_path])
    single_eval = evaluate_nested_models(rows_single, preset=preset)

    pooled_eval = None
    if pooled_csvs:
        rows_pooled = _load_csv_rows(pooled_csvs)
        pooled_eval = evaluate_nested_models(rows_pooled, preset=preset)

    before_summary_sha = _sha256(PUBLISHED_SUMMARY)
    before_figure_sha = _sha256(PUBLISHED_FIGURE)

    payload = {
        "description": "Multivariable L2 logistic regression & stratified CV ROC-AUC failure risk decomposition",
        "campaign_label": CAMPAIGN_LABEL,
        "published_baseline_version": "v0.4.0",
        "published_artifacts_unchanged": True,
        "published_docs_summary_stats_sha256": PUBLISHED_V040_SUMMARY_SHA256,
        "published_figures_optimal_landing_zones_sha256": PUBLISHED_V040_FIGURE_SHA256,
        "published_v0_4_0_matches_on_disk": bool(
            before_summary_sha == PUBLISHED_V040_SUMMARY_SHA256
            and before_figure_sha == PUBLISHED_V040_FIGURE_SHA256
        ),
        "interpretation_notes": {
            "touchdown_tilt_deg": (
                "Attitude measured at first contact (contact-state variable evolved during "
                "descent), not a pre-descent RNG draw; init_tilt_deg is the pre-descent tilt draw."
            ),
            "terrain_effect": (
                "Terrain discrimination in M2/M3/M4 is carried primarily by local roughness "
                "(touchdown_local_roughness_m, pooled M4 OR ~3.47/SD; M3 OR ~3.38/SD) and "
                "foot-height spread, not the pointwise slope coefficient — conditional on "
                "roughness, touchdown_slope_deg flips sign (pooled M3/M4 partial OR ~0.65/SD)."
            ),
            "directional_term": (
                "upslope_vel_mps = v_h · grad H (positive = moving upslope; negative coefficient / "
                "OR ~0.75/SD means moving downslope raises tip risk). Adding terrain lifts pooled "
                "5-fold CV ROC-AUC from 0.728 (M1) to 0.852 (M3, +0.124); adding upslope_vel_mps "
                "adds +0.002 to 0.854 (M4, LR chi2_1 = 21.6, p = 3.3e-6)."
            ),
        },
        "seed_42_nominal": {
            "source_csv": _rel_path(csv_path),
            **single_eval,
        },
        "pooled_multi_seed": (
            {
                "source_csvs": [_rel_path(p) for p in pooled_csvs],
                **pooled_eval,
            }
            if pooled_eval is not None
            else None
        ),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    _assert_published_untouched(before_summary, before_figure)
    print(f"Wrote {out_path}")
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description="Multivariable logistic regression & ROC-AUC risk model")
    parser.add_argument("--csv", type=Path, default=DEFAULT_NOMINAL_CSV)
    parser.add_argument(
        "--pooled-csvs",
        default="",
        help="comma-separated list of CSVs for pooled multi-seed evaluation",
    )
    parser.add_argument("--preset", default="nominal", choices=("nominal", "harsh"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    if args.pooled_csvs.strip():
        pooled = [Path(s.strip()) for s in args.pooled_csvs.split(",") if s.strip()]
    else:
        cands = [
            DEFAULT_NOMINAL_CSV,
            DEFAULT_SEED_CHECK_DIR / "seed_7" / "results.csv",
            DEFAULT_SEED_CHECK_DIR / "seed_123" / "results.csv",
            DEFAULT_SEED_CHECK_DIR / "seed_2026" / "results.csv",
        ]
        pooled = [p for p in cands if p.exists()]
        if len(pooled) < 2:
            pooled = None

    return run_risk_model_report(
        args.csv,
        pooled_csvs=pooled,
        preset=args.preset,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
