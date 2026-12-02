"""Failure / tip-risk map: site selection, bootstrap, published-artifact isolation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lunar_lander.failure_map import (
    PUBLISHED_FIGURE,
    PUBLISHED_FORCE_BOOTSTRAP_SPREAD_M,
    PUBLISHED_SUMMARY,
    analyze_failure_map,
    load_failure_points,
    plot_failure_map,
    run_failure_map,
    trial_failed,
)
from lunar_lander.site_selection import (
    bootstrap_recommended_sites,
    bootstrap_spread_95pct,
    recommended_site,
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
        x = float(rng.uniform(70, 105))
        y = float(rng.uniform(70, 105))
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
    rows = _synthetic_rows(n_safe=30, n_fail=15, seed=3)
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
