"""Regression tests for #2 simulation, domain, logging, and speedup fixes."""

from __future__ import annotations

import csv
import math

import mujoco
import numpy as np
import pytest

from lunar_lander.paths import XML_PATH
from lunar_lander.run_monte_carlo import (
    FRICTION_SCALE_MAX,
    FRICTION_SCALE_MIN,
    INIT_ANGVEL_MAX_RADPS,
    INIT_TILT_MAX_DEG,
    MAX_STEPS,
    TOUCHDOWN_VZ_MAX,
    TOUCHDOWN_VZ_MIN,
    VEL_RANGE,
    _HFieldSampler,
    run_campaign,
    run_trial,
    terrain_z_at,
)
from lunar_lander.validate_results import run_validation


def _require_model():
    if not XML_PATH.exists():
        pytest.skip(f"{XML_PATH.name} not found: run `make world` first")
    return mujoco.MjModel.from_xml_path(str(XML_PATH))


def test_hfield_sampler_matches_mj_ray():
    model = _require_model()
    data = mujoco.MjData(model)
    # Construct sampler BEFORE mj_forward to guard against zeroed geom_xpos.
    hf = _HFieldSampler(model, data)
    mujoco.mj_forward(model, data)

    rng = np.random.default_rng(0)
    pts = rng.uniform(0.5, 126.5, size=(200, 2))
    max_err = max(
        abs(hf.z_at(float(x), float(y)) - terrain_z_at(model, data, float(x), float(y)))
        for x, y in pts
    )
    assert max_err < 1e-11

    for bad_x, bad_y in ((-1.0, 50.0), (128.0, 50.0), (50.0, -0.5), (50.0, 127.5)):
        assert hf.z_at(bad_x, bad_y) == 0.0


@pytest.mark.slow
def test_two_diagonal_foot_static_landing_does_not_timeout():
    """Seed-42 legacy T423 settled motionless on 2 diagonal feet; must count as landed."""
    model = _require_model()
    data = mujoco.MjData(model)

    # Legacy v0.4.0 draw bounds (GRID_MARGIN=15) for seed 42, trial 423 (index 422).
    rng = np.random.default_rng(42)
    n = 500
    xs = rng.uniform(15.0, 112.0, n)
    ys = rng.uniform(15.0, 112.0, n)
    vxs = rng.uniform(-VEL_RANGE, VEL_RANGE, n)
    vys = rng.uniform(-VEL_RANGE, VEL_RANGE, n)
    tilt_degs = rng.uniform(0.0, INIT_TILT_MAX_DEG, n)
    tilt_angles = rng.uniform(0.0, 2 * math.pi, n)
    tilt_axes = np.stack([np.cos(tilt_angles), np.sin(tilt_angles)], axis=1)
    wxs = rng.uniform(-INIT_ANGVEL_MAX_RADPS, INIT_ANGVEL_MAX_RADPS, n)
    wys = rng.uniform(-INIT_ANGVEL_MAX_RADPS, INIT_ANGVEL_MAX_RADPS, n)
    wzs = rng.uniform(-INIT_ANGVEL_MAX_RADPS, INIT_ANGVEL_MAX_RADPS, n)
    friction_scales = rng.uniform(FRICTION_SCALE_MIN, FRICTION_SCALE_MAX, n)
    td_vzs = rng.uniform(TOUCHDOWN_VZ_MIN, TOUCHDOWN_VZ_MAX, n)

    idx = 422
    res = run_trial(
        model,
        data,
        float(xs[idx]),
        float(ys[idx]),
        float(vxs[idx]),
        float(vys[idx]),
        tilt_axis=(float(tilt_axes[idx, 0]), float(tilt_axes[idx, 1])),
        tilt_deg=float(tilt_degs[idx]),
        wx=float(wxs[idx]),
        wy=float(wys[idx]),
        wz=float(wzs[idx]),
        friction_scale=float(friction_scales[idx]),
        touchdown_vz_target=float(td_vzs[idx]),
    )
    assert res["outcome"] == "landed"
    assert res["steps"] < MAX_STEPS


@pytest.mark.slow
def test_multiprocessing_matches_sequential_bit_for_bit(tmp_path):
    model = _require_model()
    seq_csv = tmp_path / "seq.csv"
    par_csv = tmp_path / "par.csv"

    run_campaign(
        model,
        n_trials=6,
        seed=42,
        csv_path=seq_csv,
        progress=False,
        record_summary=False,
        workers=1,
    )
    run_campaign(
        model,
        n_trials=6,
        seed=42,
        csv_path=par_csv,
        progress=False,
        record_summary=False,
        workers=2,
        xml_path=XML_PATH,
    )
    assert seq_csv.read_bytes() == par_csv.read_bytes()


@pytest.mark.slow
def test_csv_logs_all_rng_draws_and_impact_kinematics(tmp_path):
    model = _require_model()
    out_csv = tmp_path / "results.csv"
    run_campaign(
        model,
        n_trials=15,
        seed=42,
        csv_path=out_csv,
        progress=False,
        record_summary=False,
        workers=2,
        xml_path=XML_PATH,
    )
    with open(out_csv) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 15

    expected_cols = (
        "init_tilt_deg",
        "init_wx",
        "init_wy",
        "init_wz",
        "friction_scale",
        "touchdown_vz_target",
        "touchdown_vx",
        "touchdown_vy",
        "touchdown_vz",
        "touchdown_tilt_deg",
    )
    for row in rows:
        for col in expected_cols:
            val = float(row[col])
            assert math.isfinite(val)
        assert 0.0 <= float(row["init_tilt_deg"]) <= INIT_TILT_MAX_DEG
        assert FRICTION_SCALE_MIN <= float(row["friction_scale"]) <= FRICTION_SCALE_MAX
        assert TOUCHDOWN_VZ_MIN <= float(row["touchdown_vz_target"]) <= TOUCHDOWN_VZ_MAX
        assert float(row["touchdown_vz"]) < 0.0

    _code, stats = run_validation(
        rows,
        preset="nominal",
        stats_out_path=tmp_path / "validation_stats.json",
        merge_summary=False,
    )
    assert stats["n_touchdown_out_of_world"] == 0
    assert math.isfinite(stats["approach_r2_force"])
    assert math.isfinite(stats["corr_force_td_vz_target_r"])
    assert math.isfinite(stats["corr_failed_upslope_vel_r"])


@pytest.mark.slow
def test_interactive_landing_headless_stable_drop():
    from lunar_lander.interactive_landing import COORD_MAX, COORD_MIN, FORCE_CRITICAL, main

    assert COORD_MIN == 25.0
    assert COORD_MAX == 102.0
    assert FORCE_CRITICAL == 50_000.0
    res = main(["--headless", "--mode", "1", "--x", "74", "--y", "35", "--vx", "0", "--vy", "0"])
    assert res["outcome"] == "landed"
    assert res["peak_strut_force_N"] < 10_000.0
    assert res["peak_stroke_m"] < 0.8
