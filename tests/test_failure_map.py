"""Failure / tip-risk map: site selection, bootstrap, published-artifact isolation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lunar_lander.failure_map import (
    PUBLISHED_FIGURE,
    PUBLISHED_FORCE_BOOTSTRAP_SPREAD_M,
    PUBLISHED_FORCE_DOMAIN_SIDE_M,
    PUBLISHED_SUMMARY,
    PUBLISHED_V040_FIGURE_SHA256,
    PUBLISHED_V040_SUMMARY_SHA256,
    analyze_failure_map,
    load_failure_points,
    plot_failure_map,
    run_failure_map,
    trial_failed,
)
from lunar_lander.site_selection import (
    beta_binomial_risk_field,
    bootstrap_recommended_sites,
    bootstrap_spread_95pct,
    bootstrap_zone_stability,
    cross_seed_zone_stability,
    kernel_regression_field_with_eff,
    recommended_site,
    recommended_site_ucb,
    zone_jaccard_iou,
)
from lunar_lander.validate_results import SIGNAL_R_THRESHOLD

PROJECT = Path(__file__).resolve().parents[1]


def _synthetic_rows(n_safe=80, n_fail=40, seed=0):
    """Cluster safe landings in the SW and failures in the NE (touchdown coords)."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_safe):
        x = float(rng.uniform(25, 55))
        y = float(rng.uniform(25, 55))
        rows.append(
            {
                "x": f"{x:.2f}",
                "y": f"{y:.2f}",
                "vx": "0.5",
                "vy": "0.5",
                "peak_strut_force_N": "10000",
                "peak_contact_force_N": "10000",
                "peak_stroke_m": "0.4",
                "peak_accel_g": "1.0",
                "tipped": "0",
                "outcome": "landed",
                "fail_reason": "",
                "steps": "4000",
                "max_leg_force_N": "10000",
                "touchdown_x": f"{x:.2f}",
                "touchdown_y": f"{y:.2f}",
                "foot1_x": f"{x-1:.2f}",
                "foot1_y": f"{y-1:.2f}",
                "foot2_x": f"{x+1:.2f}",
                "foot2_y": f"{y-1:.2f}",
                "foot3_x": f"{x-1:.2f}",
                "foot3_y": f"{y+1:.2f}",
                "foot4_x": f"{x+1:.2f}",
                "foot4_y": f"{y+1:.2f}",
                "drawn_vx": "0.5",
                "drawn_vy": "0.5",
            }
        )
    for _ in range(n_fail):
        x = float(rng.uniform(70, 98))
        y = float(rng.uniform(70, 98))
        rows.append(
            {
                "x": f"{x:.2f}",
                "y": f"{y:.2f}",
                "vx": "1.5",
                "vy": "1.5",
                "peak_strut_force_N": "18000",
                "peak_contact_force_N": "18000",
                "peak_stroke_m": "0.6",
                "peak_accel_g": "1.5",
                "tipped": "1",
                "outcome": "tipped",
                "fail_reason": "tilt_exceeded",
                "steps": "3000",
                "max_leg_force_N": "18000",
                "touchdown_x": f"{x:.2f}",
                "touchdown_y": f"{y:.2f}",
                "foot1_x": f"{x-1:.2f}",
                "foot1_y": f"{y-1:.2f}",
                "foot2_x": f"{x+1:.2f}",
                "foot2_y": f"{y-1:.2f}",
                "foot3_x": f"{x-1:.2f}",
                "foot3_y": f"{y+1:.2f}",
                "foot4_x": f"{x+1:.2f}",
                "foot4_y": f"{y+1:.2f}",
                "drawn_vx": "1.5",
                "drawn_vy": "1.5",
            }
        )
    return rows


def test_signal_r_threshold_unchanged():
    assert SIGNAL_R_THRESHOLD == 0.2


def test_published_force_bootstrap_constant_matches_summary():
    summary = json.loads(PUBLISHED_SUMMARY.read_text())
    assert abs(summary["bootstrap_spread_95pct_m"] - PUBLISHED_FORCE_BOOTSTRAP_SPREAD_M) < 1e-9


def test_published_v040_baseline_frozen_on_disk():
    import hashlib

    assert PUBLISHED_FORCE_BOOTSTRAP_SPREAD_M == 54.95928977785042
    assert PUBLISHED_FORCE_DOMAIN_SIDE_M == 97.0
    assert hashlib.sha256(PUBLISHED_SUMMARY.read_bytes()).hexdigest() == PUBLISHED_V040_SUMMARY_SHA256
    assert hashlib.sha256(PUBLISHED_FIGURE.read_bytes()).hexdigest() == PUBLISHED_V040_FIGURE_SHA256


def test_trial_failed_matches_safe_landing_definition():
    assert not trial_failed({"outcome": "landed", "tipped": "0"})
    assert trial_failed({"outcome": "landed", "tipped": "1"})
    assert trial_failed({"outcome": "tipped", "tipped": "1"})
    assert trial_failed({"outcome": "timeout", "tipped": "0"})


def test_recommended_site_prefers_low_failure_region():
    rows = _synthetic_rows()
    xs, ys, risk = load_failure_points(rows, metric="failed")
    opt_x, opt_y = recommended_site(xs, ys, risk)
    assert opt_x is not None
    # Safe cluster is in [25,55]^2; recommended site should sit there.
    assert 20.0 <= opt_x <= 65.0
    assert 20.0 <= opt_y <= 65.0
    assert risk.mean() > 0.2


def test_bootstrap_on_clear_signal_beats_published_force_spread():
    rows = _synthetic_rows(n_safe=100, n_fail=50, seed=1)
    stats = analyze_failure_map(rows, metric="failed", n_boot=200, boot_seed=42)
    assert stats["recommended_x_m"] < 70.0
    assert stats["recommended_y_m"] < 70.0
    assert stats["bootstrap_spread_95pct_m"] is not None
    assert stats["bootstrap_spread_95pct_m"] < PUBLISHED_FORCE_BOOTSTRAP_SPREAD_M
    assert stats["failure_map_more_stable_than_force_map"] is True
    assert stats["signal_r_threshold"] == 0.2


def test_shared_bootstrap_helpers_agree():
    xs = np.array([30.0, 32.0, 35.0, 80.0, 85.0])
    ys = np.array([30.0, 33.0, 36.0, 80.0, 82.0])
    vals = np.array([0.0, 0.0, 0.0, 1.0, 1.0])
    bx, by = bootstrap_recommended_sites(xs, ys, vals, n_boot=100, seed=7)
    spread = bootstrap_spread_95pct(bx, by)
    assert len(bx) == len(by)
    assert spread is None or spread >= 0.0


def test_run_failure_map_isolates_published_artifacts(tmp_path):
    before_summary = PUBLISHED_SUMMARY.read_bytes()
    before_figure = PUBLISHED_FIGURE.read_bytes()

    # Write a tiny CSV the runner can load.
    rows = _synthetic_rows(n_safe=40, n_fail=20, seed=2)
    csv_path = tmp_path / "results.csv"
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        import csv

        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    out = tmp_path / "out"
    docs = tmp_path / "docs_failure_map"
    public = run_failure_map(
        csv_path,
        docs_dir=docs,
        output_root=out,
        metric="failed",
        n_boot=100,
        write_docs=True,
    )

    assert (out / "failure_tip_risk_zones.png").exists()
    assert (out / "failure_map_stats.json").exists()
    assert (docs / "failure_tip_risk_zones.png").exists()
    assert (docs / "report.json").exists()
    assert (docs / "README.md").exists()
    assert public["published_artifacts_unchanged"] is True
    assert public["signal_r_threshold"] == 0.2
    assert "open" in public["issue_3_status"].lower()

    assert PUBLISHED_SUMMARY.read_bytes() == before_summary
    assert PUBLISHED_FIGURE.read_bytes() == before_figure


def test_plot_failure_map_writes_png(tmp_path):
    rows = _synthetic_rows(n_safe=50, n_fail=25, seed=3)
    stats = analyze_failure_map(rows, n_boot=50)
    out = tmp_path / "map.png"
    plot_failure_map(stats, out)
    assert out.exists() and out.stat().st_size > 1000


@pytest.mark.slow
def test_failure_map_smoke_does_not_touch_published(tmp_path):
    """2-trial smoke cannot fill min_eff=5; it must still leave published artifacts alone."""
    before_summary = PUBLISHED_SUMMARY.read_bytes()
    before_figure = PUBLISHED_FIGURE.read_bytes()
    from lunar_lander.failure_map import main

    main(
        [
            "--trials",
            "2",
            "--seed",
            "42",
            "--output-root",
            str(tmp_path / "fm"),
            "--docs-dir",
            str(tmp_path / "docs"),
            "--n-boot",
            "50",
        ]
    )
    assert PUBLISHED_SUMMARY.read_bytes() == before_summary
    assert PUBLISHED_FIGURE.read_bytes() == before_figure
    # Campaign CSV is written even when the kernel map is skipped.
    assert (tmp_path / "fm" / "open1_smoke" / "nominal-remeasure" / "results.csv").exists()


def test_constant_boundary_mode_does_not_inflate_empty_corner_eff_n():
    # Single tight sample cluster near (x=30, y=30) on [25, 102] domain;
    # constant-zero boundary mode keeps corners strictly below interior.
    xs = np.full(10, 27.0)
    ys = np.full(10, 50.0)
    vals = np.zeros(10)
    _xi, _yi, _field, _mask, eff, n_dropped = kernel_regression_field_with_eff(
        xs, ys, vals, x_min=25.0, x_max=102.0, y_min=25.0, y_max=102.0, res=100, sigma_cells=6
    )
    assert n_dropped == 0
    # At y=50, x=25.0 edge has less kernel weight than center at (27, 50).
    assert eff[32, 0] < eff[32, 2]
    # Points outside domain are counted in n_dropped cleanly.
    _xi2, _yi2, _f2, _m2, _e2, drop2 = kernel_regression_field_with_eff(
        [10.0, 50.0], [10.0, 50.0], [0.0, 1.0], x_min=25.0, x_max=102.0, y_min=25.0, y_max=102.0
    )
    assert drop2 == 1


def test_beta_binomial_ucb_prefers_denser_safe_pocket():
    # Pocket A at (40, 40): 8 safe samples (0 failures).
    # Pocket B at (85, 85): 40 safe samples (0 failures).
    # Both tie at 0.0% raw mean; 95% UCB must pick denser Pocket B.
    xs = np.concatenate([np.full(8, 40.0), np.full(40, 85.0), np.full(10, 40.0)])
    ys = np.concatenate([np.full(8, 40.0), np.full(40, 85.0), np.full(10, 85.0)])
    risk = np.concatenate([np.zeros(48), np.ones(10)])
    _xi, _yi, _pm, ucb, mask, _eff, _drop = beta_binomial_risk_field(
        xs, ys, risk, x_min=0.0, x_max=127.0, y_min=0.0, y_max=127.0
    )
    assert np.any(mask)
    ux, uy = recommended_site_ucb(
        xs, ys, risk, x_min=0.0, x_max=127.0, y_min=0.0, y_max=127.0
    )
    assert ux is not None and uy is not None
    assert abs(ux - 85.0) < 3.0 and abs(uy - 85.0) < 3.0
    iy, ix = np.unravel_index(np.argmin(np.where(mask, ucb, np.inf)), ucb.shape)
    assert ucb[iy, ix] < 0.15


def test_touchdowns_near_edges_not_dropped_and_zone_iou_stability():
    # Include touchdowns near [10, 118] outside old [25, 102] spawn box.
    rows = _synthetic_rows(n_safe=70, n_fail=35, seed=5)
    rows[0]["touchdown_x"] = "11.50"
    rows[0]["touchdown_y"] = "18.00"
    rows[-1]["touchdown_x"] = "116.00"
    rows[-1]["touchdown_y"] = "112.00"

    stats = analyze_failure_map(rows, metric="failed", n_boot=100, boot_seed=42)
    assert stats["n_dropped_points"] == 0
    assert stats["domain_min_m"] == 0.0
    assert stats["domain_max_m"] == 127.0
    assert stats["zone_stability"]["safe_zone_iou_mean"] is not None
    assert 0.0 <= stats["zone_stability"]["safe_zone_iou_mean"] <= 1.0
    assert stats["zone_stability"]["hazard_zone_iou_mean"] is not None
    assert 0.0 <= stats["zone_stability"]["hazard_zone_iou_mean"] <= 1.0

    # Direct zone_jaccard_iou and cross_seed_zone_stability checks
    a = np.array([[True, True], [False, False]])
    b = np.array([[True, False], [True, False]])
    assert zone_jaccard_iou(a, b) == pytest.approx(1.0 / 3.0)
    assert zone_jaccard_iou(np.zeros((2, 2), dtype=bool), np.zeros((2, 2), dtype=bool)) is None

    xs, ys, risk = load_failure_points(rows, metric="failed")
    cs = cross_seed_zone_stability(
        {1: (xs, ys, risk), 2: (xs, ys, risk)},
        x_min=0.0,
        x_max=127.0,
        y_min=0.0,
        y_max=127.0,
    )
    assert cs["safe_zone_iou_mean"] == pytest.approx(1.0)
    assert cs["hazard_zone_iou_mean"] == pytest.approx(1.0)

    # Bootstrapped zone stability via helper preserves positive IoU on clustered signal
    zstab = bootstrap_zone_stability(
        xs, ys, risk, x_min=0.0, x_max=127.0, y_min=0.0, y_max=127.0, n_boot=30
    )
    assert zstab["safe_zone_iou_mean"] > 0.4

