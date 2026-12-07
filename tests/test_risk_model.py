"""Tests for multivariable logistic regression & ROC-AUC risk decomposition."""

from __future__ import annotations

import math

import numpy as np

from lunar_lander.risk_model import (
    evaluate_nested_models,
    fit_logistic,
    predict_logistic_proba,
    roc_auc_score,
    stratified_kfold_indices,
)
from lunar_lander.terrain_metrics import sample_grid
from lunar_lander.validate_results import load_terrain


def test_roc_auc_score_known_cases():
    y = np.array([0, 0, 1, 1], dtype=float)
    assert roc_auc_score(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert roc_auc_score(y, [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert roc_auc_score(y, [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert math.isnan(roc_auc_score([0, 0, 0], [0.1, 0.2, 0.3]))


def test_stratified_kfold_preserves_balance():
    y = np.array([1] * 25 + [0] * 100, dtype=float)
    folds = stratified_kfold_indices(y, k=5, seed=42)
    assert len(folds) == 5
    seen_val = []
    for train_idx, val_idx in folds:
        assert len(np.intersect1d(train_idx, val_idx)) == 0
        assert len(train_idx) + len(val_idx) == len(y)
        assert abs(y[val_idx].mean() - y.mean()) < 0.02
        seen_val.extend(val_idx.tolist())
    assert sorted(seen_val) == list(range(len(y)))


def test_fit_logistic_recovers_separable_signal():
    rng = np.random.default_rng(123)
    X = rng.normal(size=(300, 3))
    logits = 2.0 * X[:, 0] - 1.5 * X[:, 1]
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(size=300) < probs).astype(float)

    fitted = fit_logistic(X, y, l2=0.5)
    assert fitted["converged"] is True
    assert fitted["w"][0] > 0.8
    assert fitted["w"][1] < -0.5
    pred = predict_logistic_proba(fitted, X)
    assert roc_auc_score(y, pred) > 0.85


def test_evaluate_nested_models_detects_terrain_and_directional_signal():
    H, slope_deg = load_terrain("nominal")
    gy, gx = np.gradient(H, 1.0)
    rng = np.random.default_rng(7)
    rows = []
    for i in range(240):
        tx = float(rng.uniform(30.0, 96.0))
        ty = float(rng.uniform(30.0, 96.0))
        vx = float(rng.uniform(-2.3, 2.3))
        vy = float(rng.uniform(-2.3, 2.3))
        vz_t = float(rng.uniform(1.0, 2.3))
        s = sample_grid(slope_deg, tx, ty)
        up_vel = vx * sample_grid(gx, tx, ty) + vy * sample_grid(gy, tx, ty)
        logit = -2.2 + 0.35 * (s - 6.0) - 4.0 * up_vel + 0.4 * (math.hypot(vx, vy) - 1.5)
        p = 1.0 / (1.0 + math.exp(-logit))
        fail = rng.uniform() < p
        rows.append(
            {
                "trial": str(i + 1),
                "x": f"{tx:.2f}",
                "y": f"{ty:.2f}",
                "vx": f"{vx:.3f}",
                "vy": f"{vy:.3f}",
                "peak_strut_force_N": "3500.0",
                "peak_stroke_m": "0.45",
                "tipped": "1" if fail else "0",
                "outcome": "tipped" if fail else "landed",
                "touchdown_x": f"{tx:.2f}",
                "touchdown_y": f"{ty:.2f}",
                "touchdown_vx": f"{vx:.3f}",
                "touchdown_vy": f"{vy:.3f}",
                "touchdown_vz": f"-{vz_t:.3f}",
                "touchdown_vz_target": f"{vz_t:.3f}",
                "init_tilt_deg": "1.0",
                "friction_scale": "1.0",
                "touchdown_tilt_deg": "3.0",
                "foot1_x": f"{tx - 2.0:.2f}",
                "foot1_y": f"{ty - 2.0:.2f}",
                "foot2_x": f"{tx + 2.0:.2f}",
                "foot2_y": f"{ty - 2.0:.2f}",
                "foot3_x": f"{tx - 2.0:.2f}",
                "foot3_y": f"{ty + 2.0:.2f}",
                "foot4_x": f"{tx + 2.0:.2f}",
                "foot4_y": f"{ty + 2.0:.2f}",
            }
        )

    res = evaluate_nested_models(rows, preset="nominal", k=5, seed=42)
    auc_m1 = res["models"]["M1_approach"]["cv_roc_auc_mean"]
    auc_m3 = res["models"]["M3_approach_plus_terrain"]["cv_roc_auc_mean"]
    auc_m4 = res["models"]["M4_full_with_directional"]["cv_roc_auc_mean"]
    assert auc_m3 > auc_m1 + 0.05
    assert auc_m4 >= auc_m3
    assert res["lr_test_m4_vs_m3_directional"]["lr_p_value"] < 0.05
