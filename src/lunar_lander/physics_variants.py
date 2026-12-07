"""Isolated lander physics and terrain-representation variant studies.

Compares opt-in structural/guidance/absorber/DEM extensions against the
shipped v0.4.0+ baseline without altering nominal world generation, thresholds,
or published artifacts:
  1. baseline           — nominal 8-bit PNG terrain + spring-damper legs
  2. engine_collision   — nozzle/belly contact geom enabled & checked
  3. rcs_damped         — 3-axis attitude PD + lateral velocity braking thruster
  4. honeycomb          — irreversible elastic-plastic crushable strut absorber
  5. lunar_sfd_float32  — power-law crater SFD DEM in unquantized binary float32
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import mujoco

from lunar_lander.paths import PROJECT_ROOT
from lunar_lander.run_monte_carlo import run_campaign
from lunar_lander.validate_results import load_rows, run_validation

DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "output" / "variants"
DEFAULT_DOCS_DIR = PROJECT_ROOT / "docs" / "variants"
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

VARIANT_SPECS = {
    "baseline": dict(
        preset="nominal",
        hfield_format="png",
        engine_collision=False,
        enable_rcs=False,
        leg_mode="spring",
        check_belly_contact=False,
        rcs_control=False,
    ),
    "engine_collision": dict(
        preset="nominal",
        hfield_format="png",
        engine_collision=True,
        enable_rcs=False,
        leg_mode="spring",
        check_belly_contact=True,
        rcs_control=False,
    ),
    "rcs_damped": dict(
        preset="nominal",
        hfield_format="png",
        engine_collision=False,
        enable_rcs=True,
        leg_mode="spring",
        check_belly_contact=False,
        rcs_control=True,
    ),
    "honeycomb": dict(
        preset="nominal",
        hfield_format="png",
        engine_collision=False,
        enable_rcs=False,
        leg_mode="honeycomb",
        check_belly_contact=False,
        rcs_control=False,
    ),
    "lunar_sfd_float32": dict(
        preset="lunar_sfd",
        hfield_format="float32",
        engine_collision=False,
        enable_rcs=False,
        leg_mode="spring",
        check_belly_contact=False,
        rcs_control=False,
    ),
}


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _assert_published_untouched(before_summary: bytes | None, before_figure: bytes | None) -> None:
    after_summary = PUBLISHED_SUMMARY.read_bytes() if PUBLISHED_SUMMARY.exists() else None
    after_figure = PUBLISHED_FIGURE.read_bytes() if PUBLISHED_FIGURE.exists() else None
    if before_summary is not None and after_summary != before_summary:
        raise RuntimeError("physics_variants mutated published docs/summary_stats.json")
    if before_figure is not None and after_figure != before_figure:
        raise RuntimeError("physics_variants mutated published figures/optimal_landing_zones.png")


def run_one_variant(
    name: str,
    root: Path,
    *,
    n_trials: int,
    seed: int,
    workers: int,
) -> dict:
    from lunar_lander.generate_world import write_world

    spec = VARIANT_SPECS[name]
    vdir = root / name
    if vdir.exists():
        shutil.rmtree(vdir)
    vdir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Physics variant: {name} (trials={n_trials}, seed={seed}) ===")
    world = write_world(
        spec["preset"],
        vdir,
        hfield_format=spec["hfield_format"],
        engine_collision=spec["engine_collision"],
        enable_rcs=spec["enable_rcs"],
        leg_mode=spec["leg_mode"],
    )
    xml_path = vdir / "lunar_world.xml"
    csv_path = vdir / "results.csv"
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    records = run_campaign(
        model,
        n_trials=n_trials,
        seed=seed,
        csv_path=csv_path,
        progress=False,
        record_summary=False,
        workers=workers,
        xml_path=xml_path,
        check_belly_contact=spec["check_belly_contact"],
        rcs_control=spec["rcs_control"],
        leg_mode=spec["leg_mode"],
    )
    rows = load_rows(csv_path)
    _code, st = run_validation(
        rows,
        preset=spec["preset"],
        stats_out_path=vdir / "validation_stats.json",
        merge_summary=False,
    )
    safe_forces = [
        float(r["peak_strut_force_N"])
        for r in rows
        if r["outcome"] == "landed" and r["tipped"] == "0"
    ]
    all_forces = [float(r["peak_strut_force_N"]) for r in records]
    return {
        "variant": name,
        "preset": spec["preset"],
        "hfield_format": spec["hfield_format"],
        "engine_collision": spec["engine_collision"],
        "enable_rcs": spec["enable_rcs"],
        "leg_mode": spec["leg_mode"],
        "n_trials": int(n_trials),
        "seed": int(seed),
        "relief_m": float(world["relief_m"]),
        "slope_mean_deg": float(world["slope_mean_deg"]),
        "outcome_counts": dict(st["outcome_counts"]),
        "fail_reason_counts": dict(st["fail_reason_counts"]),
        "failure_rate_pct": float(st["failure_rate_pct"]),
        "n_bottomed_out": int(st["n_bottomed_out"]),
        "stroke_max_m": float(st["stroke_max_m"]),
        "n_touchdown_out_of_world": st.get("n_touchdown_out_of_world"),
        "force_min_N": float(min(safe_forces)) if safe_forces else float(min(all_forces)),
        "force_max_N": float(max(safe_forces)) if safe_forces else float(max(all_forces)),
        "force_mean_N": (
            float(sum(safe_forces) / len(safe_forces))
            if safe_forces
            else float(sum(all_forces) / len(all_forces))
        ),
        "mean_spawn_touchdown_offset_m": float(st["mean_spawn_touchdown_offset_m"]),
        "corr_force_touchdown_slope_r": st["corr_force_touchdown_slope_r"],
        "corr_force_touchdown_slope_p": st["corr_force_touchdown_slope_p"],
        "corr_failed_touchdown_slope_r": st["corr_failed_touchdown_slope_r"],
        "corr_failed_touchdown_slope_p": st["corr_failed_touchdown_slope_p"],
        "corr_failed_upslope_vel_r": st.get("corr_failed_upslope_vel_r"),
        "corr_failed_upslope_vel_p": st.get("corr_failed_upslope_vel_p"),
        "open1_signal_ok": bool(st["open1_signal_ok"]),
    }


def _docs_readme(report: dict) -> str:
    rows = []
    for name, v in report["variants"].items():
        rows.append(
            f"| {name} | {v['failure_rate_pct']:.1f}% | {v['stroke_max_m']:.4f} m | "
            f"{v['mean_spawn_touchdown_offset_m']:.2f} m | "
            f"{v['force_min_N']/1e3:.2f}-{v['force_max_N']/1e3:.2f} kN | "
            f"{v['corr_force_touchdown_slope_r']:+.3f} | "
            f"{v['corr_failed_touchdown_slope_r']:+.3f} |"
        )
    table = "\n".join(rows)
    return f"""# Isolated lander physics & terrain variants (post-v0.4.0 new campaign)

Opt-in sensitivity studies run against the same {report['n_trials']}-trial seed-{report['seed']}
draws on the new simulation configuration (`25–102 m` spawn box, BLOCKING-3 physical
DOF strut forces, 2-foot static settle detection) under isolated `output/variants/`.
Restored `v0.4.0` [`docs/summary_stats.json`](../summary_stats.json) and
[`figures/optimal_landing_zones.png`](../../figures/optimal_landing_zones.png)
remain untouched.

| Variant | Fail % | Max stroke | Mean offset | Safe strut force | r(force, td_slope) | r(fail, td_slope) |
|---|---:|---:|---:|---:|---:|---:|
{table}

## Interpretation notes

- **`honeycomb` (`49.2%` failure, `84` bottom-outs):** uses an undersized `1.8 kN` crush plateau—well below the baseline spring legs' `~3.73 kN` mean operating strut loads (`1.68–6.11 kN`)—so typical landings exhaust the `0.8 m` stroke and tip at much higher rates while capping safe loads at `1.88–2.57 kN`. Treat it as a crush-threshold sensitivity case, **not** a drop-in improvement over the baseline legs.
- **`rcs_damped` (`2.8%` failure):** adds active 3-axis attitude PD and horizontal velocity braking (`4.17 m` mean spawn-to-touchdown offset vs `12.41 m`).
- **`engine_collision` (`15.6%` failure):** enabling the nozzle/belly collider matches `baseline` on nominal terrain because legs clear the bell at typical strokes.
- **`lunar_sfd_float32` (`18.4%` failure):** power-law crater SFD DEM in unquantized `float32` gives stronger touchdown failure correlation (`r = +0.366`) while peak load remains below `|r| = 0.2` (`r = +0.088`).

Digest: [`report.json`](report.json).

## Reproduce

```bash
python -m lunar_lander.physics_variants --trials {report['n_trials']} --seed {report['seed']} --workers 4
```
"""


def run_variants(
    *,
    variants: list[str] | None = None,
    n_trials: int = 500,
    seed: int = 42,
    workers: int = 4,
    output_root: Path | None = None,
    docs_dir: Path | None = None,
    write_docs: bool = True,
) -> dict:
    before_summary = PUBLISHED_SUMMARY.read_bytes() if PUBLISHED_SUMMARY.exists() else None
    before_figure = PUBLISHED_FIGURE.read_bytes() if PUBLISHED_FIGURE.exists() else None
    before_summary_sha = _sha256(PUBLISHED_SUMMARY)
    before_figure_sha = _sha256(PUBLISHED_FIGURE)

    root = Path(output_root) if output_root is not None else DEFAULT_OUTPUT_ROOT
    d_dir = Path(docs_dir) if docs_dir is not None else DEFAULT_DOCS_DIR
    root.mkdir(parents=True, exist_ok=True)

    wanted = variants or list(VARIANT_SPECS.keys())
    results = {}
    for name in wanted:
        if name not in VARIANT_SPECS:
            raise ValueError(f"unknown variant {name!r}; expected one of {list(VARIANT_SPECS)}")
        results[name] = run_one_variant(
            name, root, n_trials=n_trials, seed=seed, workers=workers
        )
        _assert_published_untouched(before_summary, before_figure)

    report = {
        "description": "Isolated lander physics and DEM representation comparison",
        "campaign_label": CAMPAIGN_LABEL,
        "published_baseline_version": "v0.4.0",
        "n_trials": int(n_trials),
        "seed": int(seed),
        "published_artifacts_unchanged": True,
        "published_docs_summary_stats_sha256": PUBLISHED_V040_SUMMARY_SHA256,
        "published_figures_optimal_landing_zones_sha256": PUBLISHED_V040_FIGURE_SHA256,
        "published_v0_4_0_matches_on_disk": bool(
            before_summary_sha == PUBLISHED_V040_SUMMARY_SHA256
            and before_figure_sha == PUBLISHED_V040_FIGURE_SHA256
        ),
        "variants": results,
    }
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if write_docs:
        d_dir.mkdir(parents=True, exist_ok=True)
        (d_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        (d_dir / "README.md").write_text(_docs_readme(report))
        print(f"\nWrote {d_dir / 'report.json'}")

    _assert_published_untouched(before_summary, before_figure)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Isolated physics/DEM variant study")
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--variants",
        default=",".join(VARIANT_SPECS),
        help="comma-separated variant names",
    )
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--docs-dir", type=Path, default=None)
    parser.add_argument("--no-docs", action="store_true")
    args = parser.parse_args(argv)

    wanted = [v.strip() for v in args.variants.split(",") if v.strip()]
    return run_variants(
        variants=wanted,
        n_trials=args.trials,
        seed=args.seed,
        workers=args.workers,
        output_root=args.output_root,
        docs_dir=args.docs_dir,
        write_docs=not args.no_docs,
    )


if __name__ == "__main__":
    main()
