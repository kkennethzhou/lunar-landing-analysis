"""Tests for isolated lander physics variants and published-artifact isolation."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from lunar_lander.generate_world import write_world
from lunar_lander.physics_variants import (
    PUBLISHED_FIGURE,
    PUBLISHED_SUMMARY,
    run_variants,
)
from lunar_lander.run_monte_carlo import run_trial, terrain_z_at


def _find_flat_xy(tmp_dir, *, engine_collision=False, enable_rcs=False, leg_mode="spring"):
    write_world(
        "nominal",
        tmp_dir,
        engine_collision=engine_collision,
        enable_rcs=enable_rcs,
        leg_mode=leg_mode,
    )
    model = mujoco.MjModel.from_xml_path(str(tmp_dir / "lunar_world.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    best_xy, best_grad = (64.0, 64.0), float("inf")
    for x in np.linspace(30.0, 96.0, 20):
        for y in np.linspace(30.0, 96.0, 20):
            zx0 = terrain_z_at(model, data, x - 2.0, y)
            zx1 = terrain_z_at(model, data, x + 2.0, y)
            zy0 = terrain_z_at(model, data, x, y - 2.0)
            zy1 = terrain_z_at(model, data, x, y + 2.0)
            grad = math.hypot((zx1 - zx0) / 4.0, (zy1 - zy0) / 4.0)
            if grad < best_grad:
                best_grad = grad
                best_xy = (float(x), float(y))
    return model, best_xy


def test_engine_collision_detects_belly_strike(tmp_path):
    # Central boulder ~0.85 m tall (1.4 m sigma) between the 4x4 m feet strikes the
    # engine bell (-1.30 m) while foot pads land on flanking ground (-2.12 m).
    xs = np.arange(128, dtype=float)
    ys = np.arange(128, dtype=float)
    xg, yg = np.meshgrid(xs, ys)
    mound = 0.90 * np.exp(-(((xg - 63.5) ** 2 + (yg - 63.5) ** 2) / (1.4**2)))
    mound_npy = tmp_path / "mound.npy"
    np.save(mound_npy, mound)

    write_world(
        "nominal",
        tmp_path,
        dem_path=mound_npy,
        hfield_format="float32",
        engine_collision=True,
    )
    model = mujoco.MjModel.from_xml_path(str(tmp_path / "lunar_world.xml"))
    data = mujoco.MjData(model)
    eng_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "engine")
    assert model.geom_contype[eng_gid] == 1
    assert model.geom_conaffinity[eng_gid] == 1

    res = run_trial(
        model,
        data,
        63.5,
        63.5,
        0.0,
        0.0,
        touchdown_vz_target=2.3,
        check_belly_contact=True,
    )
    assert res["outcome"] == "failed"
    assert res["fail_reason"] == "belly_or_engine_contact"


@pytest.mark.slow
def test_rcs_control_damps_horizontal_drift_and_tilt(tmp_path):
    model, (fx, fy) = _find_flat_xy(tmp_path, enable_rcs=True)
    data = mujoco.MjData(model)
    res = run_trial(
        model,
        data,
        fx,
        fy,
        2.0,
        -1.5,
        tilt_axis=(0.0, 1.0),
        tilt_deg=5.0,
        wx=0.05,
        wy=-0.05,
        rcs_control=True,
    )
    assert res["outcome"] == "landed"
    # Lateral braking reduces spawn->touchdown offset and horizontal speed far
    # below ballistic (~2.5 m/s * 9 s ~= 22 m); exponential decay yields ~0.3 m/s
    # while attitude PD holds tilt well below uncontrolled ~40 deg tumble.
    offset = math.hypot(res["touchdown_x"] - fx, res["touchdown_y"] - fy)
    assert offset < 7.0
    assert abs(res["touchdown_vx"]) < 0.5
    assert abs(res["touchdown_vy"]) < 0.5
    assert res["touchdown_tilt_deg"] < 3.5


@pytest.mark.slow
def test_honeycomb_crushes_irreversibly_and_settles_without_rebound(tmp_path):
    model, (fx, fy) = _find_flat_xy(tmp_path, leg_mode="honeycomb")
    data = mujoco.MjData(model)
    res = run_trial(
        model,
        data,
        fx,
        fy,
        0.0,
        0.0,
        touchdown_vz_target=2.0,
        leg_mode="honeycomb",
    )
    assert res["outcome"] == "landed"
    # Crush force plateau at 1800 N + small damping (far below elastic spring-damper 5-6 kN)
    assert 1500.0 <= res["peak_strut_force_N"] <= 2600.0
    assert res["peak_stroke_m"] < 0.65
    # Verify final settled strokes remained deformed (irreversible crush > 0.05 m vs 0.034 m elastic)
    final_strokes = [
        float(data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]])
        for j in ("leg1_slide", "leg2_slide", "leg3_slide", "leg4_slide")
    ]
    assert min(final_strokes) > 0.05


@pytest.mark.slow
def test_run_variants_smoke_isolates_published_artifacts(tmp_path):
    before_summary = PUBLISHED_SUMMARY.read_bytes()
    before_figure = PUBLISHED_FIGURE.read_bytes()

    report = run_variants(
        variants=["baseline", "honeycomb", "rcs_damped"],
        n_trials=2,
        seed=42,
        workers=1,
        output_root=tmp_path / "out",
        docs_dir=tmp_path / "docs",
        write_docs=True,
    )
    assert report["published_artifacts_unchanged"] is True
    assert (tmp_path / "docs" / "report.json").exists()
    assert (tmp_path / "docs" / "README.md").exists()
    assert PUBLISHED_SUMMARY.read_bytes() == before_summary
    assert PUBLISHED_FIGURE.read_bytes() == before_figure
