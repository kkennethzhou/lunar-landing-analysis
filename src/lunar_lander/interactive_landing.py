"""Interactive lunar lander viewer synced with the current compression-leg simulation.

Usage:
    python -m lunar_lander.interactive_landing
    python -m lunar_lander.interactive_landing --headless --mode 1 --x 74 --y 26

1. Stable flight: you pick the XY target and an optional small Vx/Vy.
2. Stress test: tumble and cross-drift are filled in automatically.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import sys
import time

import mujoco
import numpy as np

from lunar_lander.paths import XML_PATH
from lunar_lander.run_monte_carlo import (
    ACCEL_LIMIT_G,
    ENGINE_MAX_THRUST,
    FOOT_GEOMS,
    HOVER_THRUST,
    LEG_FORCE_LIMIT_N,
    LEG_JOINTS,
    MAX_STEPS,
    SPAWN_HEIGHT,
    STROKE_LIMIT_M,
    TOUCHDOWN_VZ,
    _HFieldSampler,
    descent_thrust,
    get_contact_forces,
    get_strokes,
    get_strut_forces,
    terrain_z_at,
    vz_target_profile,
)
from lunar_lander.site_selection import DOMAIN_MAX, DOMAIN_MIN

# Physics constants (synced with run_monte_carlo.py)
SPAWN_ALTITUDE = SPAWN_HEIGHT
TIP_THRESH_DEG = 15.0
FORCE_CRITICAL = LEG_FORCE_LIMIT_N
STABLE_VZ = 0.02
STABLE_HVEL = 0.05
STABLE_ANGVEL = 0.05
STABLE_WINDOW = 150
MIN_SETTLE_FORCE = 0.8 * HOVER_THRUST
COORD_MIN, COORD_MAX = DOMAIN_MIN, DOMAIN_MAX

# Stress-test injection ranges
STRESS_DRIFT_MIN = 5.5
STRESS_DRIFT_MAX = 9.0
STRESS_TUMBLE_MIN = 2.0
STRESS_TUMBLE_MAX = 5.0

# ANSI palette
G = "\033[92m"
Y = "\033[93m"
R = "\033[91m"
C = "\033[96m"
M = "\033[95m"
W = "\033[97m"
B = "\033[1m"
DIM = "\033[2m"
RST = "\033[0m"
BOLD_RED = "\033[1;91m"


def banner():
    print("Lunar lander viewer")
    print("MuJoCo, gravity -1.62 m/s^2, powered descent + 3,000 N/m compression legs")


def mode_menu() -> int:
    """Return 1 (stable) or 2 (stress test)."""
    print("Flight mode")
    print(f"  {W}1{RST}  Stable flight. You pick the coordinates.")
    print(f"  {W}2{RST}  Stress test. Tumble and cross-drift are filled in.")
    print()
    while True:
        raw = input(f"  {W}Select mode [1/2]:{RST} ").strip()
        if raw in ("1", "2"):
            return int(raw)
        print(f"  {R}Enter 1 or 2.{RST}")


def prompt_float(label: str, lo: float, hi: float, default=None) -> float:
    dflt_str = f"  {DIM}[default {default}]{RST}" if default is not None else ""
    while True:
        raw = input(f"  {W}{label}{RST}{dflt_str}: ").strip()
        if raw == "" and default is not None:
            return float(default)
        try:
            v = float(raw)
            if lo <= v <= hi:
                return v
            print(f"  {R}Must be between {lo} and {hi}.{RST}")
        except ValueError:
            print(f"  {R}Please enter a number.{RST}")


def quat_tilt_deg(q) -> float:
    """Tilt from vertical (degrees) given wxyz quaternion."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    zz = w * w - x * x - y * y + z * z
    return math.degrees(math.acos(max(-1.0, min(1.0, zz))))


def body_zaxis_tilt_deg(model, data) -> float:
    """Cross-check tilt using the full 3x3 body orientation matrix (xmat)."""
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "lander_base")
    xmat = data.xmat[bid].reshape(3, 3)
    body_z_world = xmat[:, 2]
    cos_angle = float(np.clip(body_z_world[2], -1.0, 1.0))
    return math.degrees(math.acos(cos_angle))


def terrain_z(model, data, tx: float, ty: float) -> float:
    """Lookup terrain height at (tx, ty) via _HFieldSampler or raycast fallback."""
    try:
        return _HFieldSampler(model, data).z_at(tx, ty)
    except ValueError:
        return terrain_z_at(model, data, tx, ty)


def contact_forces_dict(model, data) -> dict[str, float]:
    return get_contact_forces(model, data)


def feet_on_ground(forces: dict, threshold: float = 1.0) -> int:
    return sum(1 for f in forces.values() if f > threshold)


def print_report(
    mode: int,
    tx: float,
    ty: float,
    tz: float,
    vx: float,
    vy: float,
    wx: float,
    wy: float,
    wz: float,
    peak_strut_force: float,
    peak_contact_force: float,
    peak_stroke: float,
    final_tilt_quat: float,
    final_tilt_xmat: float,
    report_step: int,
    timestep: float,
    outcome: str,
    fail_reason: str,
    *,
    headless: bool = False,
):
    """Print structural & landing evaluation report to the terminal."""
    final_tilt = max(final_tilt_quat, final_tilt_xmat)

    if outcome == "landed":
        verdict_str = f"{G}{B}landed{RST}"
    elif outcome == "tipped":
        verdict_str = f"{BOLD_RED}tip-over{RST}"
    elif outcome == "timeout":
        verdict_str = f"{Y}{B}timeout{RST}"
    else:
        verdict_str = f"{BOLD_RED}{outcome} ({fail_reason}){RST}"

    force_col = R if peak_strut_force >= FORCE_CRITICAL else G
    stroke_col = R if peak_stroke >= STROKE_LIMIT_M else G
    tilt_col = R if final_tilt > TIP_THRESH_DEG else G
    mode_str = (
        f"{G}Stable Flight{RST}" if mode == 1 else f"{M}{B}Unstable Stress Test{RST}"
    )

    print(f"\n{W}{B}Landing report{RST}")
    print(f"  Flight mode          : {mode_str}")
    print(f"  Target coordinates   : ({tx:.2f}, {ty:.2f}) m")
    print(f"  Terrain elevation    : {tz:.3f} m")
    print(f"  Linear disturbance   : Vx={vx:+.2f}  Vy={vy:+.2f} m/s")
    if mode == 2:
        print(f"  Angular injection    : wx={wx:+.3f}  wy={wy:+.3f}  wz={wz:+.3f} rad/s")
    print(f"  Sim time at event    : {report_step * timestep:.2f} s  ({report_step} steps)")
    print(
        f"  Peak strut force     : {force_col}{peak_strut_force/1000:.2f} kN{RST}  "
        f"{DIM}(limit {FORCE_CRITICAL/1000:.0f} kN · raw contact {peak_contact_force/1000:.2f} kN){RST}"
    )
    print(
        f"  Peak leg stroke      : {stroke_col}{peak_stroke:.4f} m{RST}  "
        f"{DIM}(limit {STROKE_LIMIT_M:.1f} m){RST}"
    )
    print(f"  Final tilt (quat)    : {tilt_col}{final_tilt_quat:.2f} deg{RST}")
    print(f"  Final tilt (xmat)    : {tilt_col}{final_tilt_xmat:.2f} deg{RST}")
    print(f"  Result               : {verdict_str}")
    if not headless:
        print(f"\n{DIM}Viewer is open. Close the window to continue.{RST}\n")


def get_stable_params() -> tuple[float, float, float, float]:
    """Prompt user for coordinates and optional gentle drift."""
    print("\nTarget coordinates")
    tx = prompt_float(f"X position ({COORD_MIN:.0f} - {COORD_MAX:.0f} m)", COORD_MIN, COORD_MAX)
    ty = prompt_float(f"Y position ({COORD_MIN:.0f} - {COORD_MAX:.0f} m)", COORD_MIN, COORD_MAX)
    print("\nDisturbance velocities (optional)")
    vx = prompt_float("Vx  horizontal kick  (-2.3 to +2.3 m/s)", -5.0, 5.0, default=0.0)
    vy = prompt_float("Vy  horizontal kick  (-2.3 to +2.3 m/s)", -5.0, 5.0, default=0.0)
    return tx, ty, vx, vy


def get_stress_params(
    rng: np.random.Generator,
) -> tuple[float, float, float, float, float, float, float]:
    """Prompt for target XY then inject randomized extreme velocities."""
    print("\nTarget coordinates")
    tx = prompt_float(f"X position ({COORD_MIN:.0f} - {COORD_MAX:.0f} m)", COORD_MIN, COORD_MAX)
    ty = prompt_float(f"Y position ({COORD_MIN:.0f} - {COORD_MAX:.0f} m)", COORD_MIN, COORD_MAX)

    drift_mag = float(rng.uniform(STRESS_DRIFT_MIN, STRESS_DRIFT_MAX))
    drift_angle = float(rng.uniform(0, 2 * math.pi))
    vx = drift_mag * math.cos(drift_angle)
    vy = drift_mag * math.sin(drift_angle)

    def rand_ang():
        mag = float(rng.uniform(STRESS_TUMBLE_MIN, STRESS_TUMBLE_MAX))
        sign = float(rng.choice([-1.0, 1.0]))
        return mag * sign

    wx, wy, wz = rand_ang(), rand_ang(), rand_ang()
    return tx, ty, vx, vy, wx, wy, wz


def run_simulation(
    model,
    data,
    mode: int,
    tx: float,
    ty: float,
    tz: float,
    spawn_z: float,
    vx: float,
    vy: float,
    wx: float = 0.0,
    wy: float = 0.0,
    wz: float = 0.0,
    *,
    headless: bool = False,
):
    """Run powered-descent simulation and optional viewer."""
    mujoco.mj_resetData(model, data)

    try:
        hf_sampler = _HFieldSampler(model, data)
    except ValueError:
        hf_sampler = None

    def _z_at(qx: float, qy: float) -> float:
        if hf_sampler is not None:
            return hf_sampler.z_at(qx, qy)
        return terrain_z_at(model, data, qx, qy)

    data.qpos[0] = tx
    data.qpos[1] = ty
    data.qpos[2] = spawn_z
    data.qpos[3] = 1.0
    data.qpos[4:7] = 0.0

    data.qvel[0] = vx
    data.qvel[1] = vy
    data.qvel[2] = 0.0
    data.qvel[3] = wx
    data.qvel[4] = wy
    data.qvel[5] = wz

    mujoco.mj_forward(model, data)

    dof_adrs = {}
    qpos_adrs = {}
    for jname in LEG_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        dof_adrs[jname] = model.jnt_dofadr[jid]
        qpos_adrs[jname] = model.jnt_qposadr[jid]

    foot_geom_ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in FOOT_GEOMS}
    foot_id_to_name = {gid: n for n, gid in foot_geom_ids.items()}
    cf_buf = np.zeros(6)
    limit_qfrc_buf = np.zeros(model.nv)
    FOOT_RADIUS = 0.12

    engine_act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "descent_engine")
    dt = model.opt.timestep
    ramp_steps = max(1, round(0.2 / dt))
    steps_since_touchdown = None
    prev_vz_err = 0.0
    vz_target_prev = vz_target_profile(SPAWN_ALTITUDE, TOUCHDOWN_VZ)
    contact_forces = get_contact_forces(model, data, foot_id_to_name=foot_id_to_name, cf_buf=cf_buf)

    peak_strut_force = 0.0
    peak_contact_force = 0.0
    peak_stroke = 0.0
    max_accel_g = 0.0
    tipped = False
    outcome = "timeout"
    fail_reason = ""
    report_step = 0
    settle_run = 0
    accel_history = []
    tip_runout = 500 if mode == 2 else 200
    tip_step = None

    viewer_ctx = contextlib.nullcontext(None)
    if not headless:
        import importlib

        viewer_mod = importlib.import_module("mujoco.viewer")
        viewer_ctx = viewer_mod.launch_passive(model, data)

    with viewer_ctx as viewer:
        if viewer is not None:
            viewer.cam.lookat[:] = [tx, ty, tz + 5]
            viewer.cam.distance = 70.0
            viewer.cam.elevation = -18.0
            viewer.cam.azimuth = 135.0

        for step in range(MAX_STEPS):
            mujoco.mj_kinematics(model, data)

            feet_down_now = feet_on_ground(contact_forces)
            if steps_since_touchdown is None and feet_down_now >= 3:
                steps_since_touchdown = 0

            clearances = [
                (data.geom_xpos[gid][2] - FOOT_RADIUS) - _z_at(data.geom_xpos[gid][0], data.geom_xpos[gid][1])
                for gid in foot_geom_ids.values()
            ]
            clearance = min(clearances)
            vz_target = vz_target_profile(clearance, TOUCHDOWN_VZ)
            thrust, prev_vz_err = descent_thrust(
                data.qvel[2], vz_target, prev_vz_err, vz_target_prev, dt
            )
            vz_target_prev = vz_target
            if steps_since_touchdown is not None:
                thrust *= max(0.0, 1.0 - steps_since_touchdown / ramp_steps)
                steps_since_touchdown += 1
            data.ctrl[engine_act] = min(float(thrust), ENGINE_MAX_THRUST)

            mujoco.mj_step(model, data)
            if viewer is not None:
                viewer.sync()

            tilt_deg = quat_tilt_deg(data.qpos[3:7])
            contact_forces = get_contact_forces(
                model, data, foot_id_to_name=foot_id_to_name, cf_buf=cf_buf
            )
            strut_forces = get_strut_forces(
                model, data, dof_adrs, limit_qfrc_buf=limit_qfrc_buf, qpos_adrs=qpos_adrs
            )
            strokes = get_strokes(data, qpos_adrs)

            peak_strut_force = max(peak_strut_force, max(strut_forces.values()))
            peak_contact_force = max(peak_contact_force, max(contact_forces.values()))
            peak_stroke = max(peak_stroke, max(strokes.values()))

            accel_mag = math.hypot(data.qacc[0], data.qacc[1], data.qacc[2])
            accel_history.append(accel_mag)
            if len(accel_history) > 10:
                accel_history.pop(0)
            accel_g = (sum(accel_history) / len(accel_history)) / 9.80665
            max_accel_g = max(max_accel_g, accel_g)

            if tilt_deg > TIP_THRESH_DEG and not tipped:
                tipped = True
                outcome = "tipped"
                fail_reason = "tilt_exceeded"
                report_step = step + 1
                tip_step = step
                if headless:
                    break

            if not tipped:
                if max(strut_forces.values()) > FORCE_CRITICAL:
                    outcome, fail_reason, report_step = "failed", "leg_force_exceeded", step + 1
                    break
                if max(strokes.values()) >= STROKE_LIMIT_M:
                    outcome, fail_reason, report_step = "failed", "leg_bottomed_out", step + 1
                    break
                if accel_g > ACCEL_LIMIT_G:
                    outcome, fail_reason, report_step = "failed", "accel_exceeded", step + 1
                    break

            feet_down = feet_on_ground(contact_forces)
            total_foot_contact = sum(contact_forces.values())
            ang_speed = math.hypot(data.qvel[3], data.qvel[4], data.qvel[5])
            thrust_off = (
                steps_since_touchdown is not None and steps_since_touchdown >= ramp_steps
            )
            if (
                not tipped
                and thrust_off
                and feet_down >= 2
                and total_foot_contact >= MIN_SETTLE_FORCE
                and abs(data.qvel[2]) < STABLE_VZ
                and abs(data.qvel[0]) < STABLE_HVEL
                and abs(data.qvel[1]) < STABLE_HVEL
                and ang_speed < STABLE_ANGVEL
            ):
                settle_run += 1
            else:
                settle_run = 0

            if settle_run >= STABLE_WINDOW:
                outcome = "landed"
                fail_reason = ""
                report_step = step + 1
                break

            if tipped and tip_step is not None and step > tip_step + tip_runout:
                break

        if report_step == 0:
            report_step = MAX_STEPS

        final_tilt_quat = quat_tilt_deg(data.qpos[3:7])
        final_tilt_xmat = body_zaxis_tilt_deg(model, data)

        print_report(
            mode,
            tx,
            ty,
            tz,
            vx,
            vy,
            wx,
            wy,
            wz,
            peak_strut_force,
            peak_contact_force,
            peak_stroke,
            final_tilt_quat,
            final_tilt_xmat,
            report_step,
            dt,
            outcome,
            fail_reason,
            headless=headless,
        )

        if viewer is not None:
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.016)

    return {
        "peak_strut_force_N": peak_strut_force,
        "peak_contact_force_N": peak_contact_force,
        "peak_stroke_m": peak_stroke,
        "peak_accel_g": max_accel_g,
        "final_tilt_quat_deg": final_tilt_quat,
        "final_tilt_xmat_deg": final_tilt_xmat,
        "tipped": tipped,
        "outcome": outcome,
        "fail_reason": fail_reason,
        "steps": report_step,
    }


def run_session(model, data, rng: np.random.Generator):
    banner()
    mode = mode_menu()
    wx = wy = wz = 0.0
    if mode == 1:
        tx, ty, vx, vy = get_stable_params()
    else:
        tx, ty, vx, vy, wx, wy, wz = get_stress_params(rng)

    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    tz = terrain_z(model, data, tx, ty)
    spawn_z = tz + SPAWN_ALTITUDE
    return run_simulation(
        model,
        data,
        mode,
        tx,
        ty,
        tz,
        spawn_z,
        vx,
        vy,
        wx,
        wy,
        wz,
        headless=False,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Interactive lunar lander viewer")
    parser.add_argument("--xml", type=str, default=str(XML_PATH))
    parser.add_argument("--headless", action="store_true", help="run without opening MuJoCo GUI")
    parser.add_argument("--mode", type=int, choices=(1, 2), default=1)
    parser.add_argument("--x", type=float, default=63.5)
    parser.add_argument("--y", type=float, default=63.5)
    parser.add_argument("--vx", type=float, default=0.0)
    parser.add_argument("--vy", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    try:
        model = mujoco.MjModel.from_xml_path(args.xml)
        data = mujoco.MjData(model)
    except Exception as e:
        print(f"{R}Failed to load model: {e}{RST}")
        sys.exit(1)

    rng = np.random.default_rng(args.seed)
    if args.headless:
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        tz = terrain_z(model, data, args.x, args.y)
        spawn_z = tz + SPAWN_ALTITUDE
        wx = wy = wz = 0.0
        if args.mode == 2:
            drift_mag = float(rng.uniform(STRESS_DRIFT_MIN, STRESS_DRIFT_MAX))
            ang = float(rng.uniform(0, 2 * math.pi))
            vx, vy = drift_mag * math.cos(ang), drift_mag * math.sin(ang)
            wx, wy, wz = (
                float(rng.uniform(STRESS_TUMBLE_MIN, STRESS_TUMBLE_MAX) * rng.choice([-1.0, 1.0]))
                for _ in range(3)
            )
        else:
            vx, vy = args.vx, args.vy
        return run_simulation(
            model,
            data,
            args.mode,
            args.x,
            args.y,
            tz,
            spawn_z,
            vx,
            vy,
            wx,
            wy,
            wz,
            headless=True,
        )

    while True:
        run_session(model, data, rng)
        again = input(f"\n{C}Run another landing? (y/n):{RST} ").strip().lower()
        if again != "y":
            print(f"\n{DIM}Session closed.{RST}\n")
            break


if __name__ == "__main__":
    main()
