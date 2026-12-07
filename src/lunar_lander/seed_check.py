"""Reproducible multi-seed check for OPEN-1 touchdown failure-vs-slope stability.

Runs isolated nominal Monte Carlo campaigns for multiple RNG seeds (default
7, 123, 2026 alongside reference seed 42), validates each without touching
published artifacts, and writes a committed digest to docs/open1/seed_check.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import mujoco

from lunar_lander.generate_world import write_world
from lunar_lander.paths import PROJECT_ROOT
from lunar_lander.run_monte_carlo import run_campaign
from lunar_lander.validate_results import SIGNAL_R_THRESHOLD, load_rows, run_validation

DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "output" / "seed_check"
DEFAULT_DOCS_OUT = PROJECT_ROOT / "docs" / "open1" / "seed_check.json"
DEFAULT_OPEN1_NOMINAL_STATS = (
    PROJECT_ROOT / "output" / "open1" / "nominal-remeasure" / "validation_stats.json"
)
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
        raise RuntimeError("seed_check mutated published docs/summary_stats.json")
    if before_figure is not None and after_figure != before_figure:
        raise RuntimeError("seed_check mutated published figures/optimal_landing_zones.png")


def _extract_seed_entry(seed: int, stats: dict) -> dict:
    return {
        "seed": int(seed),
        "n_trials": int(stats.get("n_total", stats.get("n_trials", 0))),
        "outcome_counts": dict(stats["outcome_counts"]),
        "failure_rate_pct": float(stats["failure_rate_pct"]),
        "n_touchdown_out_of_world": stats.get("n_touchdown_out_of_world"),
        "n_bottomed_out": int(stats["n_bottomed_out"]),
        "stroke_max_m": float(stats["stroke_max_m"]),
        "corr_failed_touchdown_slope_r": float(stats["corr_failed_touchdown_slope_r"]),
        "corr_failed_touchdown_slope_p": float(stats["corr_failed_touchdown_slope_p"]),
        "failure_touchdown_signal_ok": bool(stats["failure_touchdown_signal_ok"]),
        "corr_failed_spawn_slope_r": float(stats["corr_failed_slope_r"]),
        "corr_failed_spawn_slope_p": float(stats["corr_failed_slope_p"]),
        "corr_force_touchdown_slope_r": float(stats["corr_force_touchdown_slope_r"]),
        "corr_force_touchdown_slope_p": float(stats["corr_force_touchdown_slope_p"]),
        "corr_force_spawn_slope_r": float(stats["corr_force_slope_r"]),
        "corr_force_drift_r": float(stats["corr_force_drift_r"]),
        "corr_force_td_vz_target_r": stats.get("corr_force_td_vz_target_r"),
        "partial_corr_force_touchdown_slope_given_approach_r": stats.get(
            "partial_corr_force_touchdown_slope_given_approach_r"
        ),
        "approach_r2_force": stats.get("approach_r2_force"),
        "approach_r2_stroke": stats.get("approach_r2_stroke"),
        "corr_failed_upslope_vel_r": stats.get("corr_failed_upslope_vel_r"),
        "corr_failed_upslope_vel_p": stats.get("corr_failed_upslope_vel_p"),
        "signal_r_threshold": float(stats.get("signal_r_threshold", SIGNAL_R_THRESHOLD)),
    }


def _run_and_validate_seed(
    seed: int,
    root: Path,
    *,
    preset: str,
    n_trials: int,
    workers: int,
    progress: bool = False,
) -> tuple[dict, dict]:
    seed_dir = root / f"seed_{seed}"
    if seed_dir.exists():
        shutil.rmtree(seed_dir)
    seed_dir.mkdir(parents=True, exist_ok=True)
    write_world(preset, seed_dir)
    xml_path = seed_dir / "lunar_world.xml"
    csv_path = seed_dir / "results.csv"
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    run_campaign(
        model,
        n_trials=n_trials,
        seed=seed,
        csv_path=csv_path,
        progress=progress,
        record_summary=False,
        workers=workers,
        xml_path=xml_path,
    )
    rows = load_rows(csv_path)
    _code, stats = run_validation(
        rows,
        preset=preset,
        stats_out_path=seed_dir / "validation_stats.json",
        merge_summary=False,
    )
    return _extract_seed_entry(seed, stats), stats


def run_seed_check(
    *,
    seeds: list[int] | None = None,
    ref_seed: int = 42,
    n_trials: int = 500,
    preset: str = "nominal",
    workers: int = 1,
    output_root: Path | None = None,
    docs_out: Path | None = None,
    write_docs: bool = True,
    include_ref: bool = False,
) -> dict:
    before_summary = PUBLISHED_SUMMARY.read_bytes() if PUBLISHED_SUMMARY.exists() else None
    before_figure = PUBLISHED_FIGURE.read_bytes() if PUBLISHED_FIGURE.exists() else None
    before_summary_sha = _sha256(PUBLISHED_SUMMARY)
    before_figure_sha = _sha256(PUBLISHED_FIGURE)

    target_seeds = list(seeds) if seeds is not None else [7, 123, 2026]
    root = Path(output_root) if output_root is not None else DEFAULT_OUTPUT_ROOT
    docs_path = Path(docs_out) if docs_out is not None else DEFAULT_DOCS_OUT
    root.mkdir(parents=True, exist_ok=True)

    # Load or run reference seed stats.
    ref_entry = None
    if (
        not include_ref
        and ref_seed == 42
        and preset == "nominal"
        and DEFAULT_OPEN1_NOMINAL_STATS.exists()
    ):
        cand = json.loads(DEFAULT_OPEN1_NOMINAL_STATS.read_text())
        if int(cand.get("n_total", cand.get("n_trials", 0))) == n_trials:
            ref_entry = _extract_seed_entry(ref_seed, cand)

    if ref_entry is None:
        ref_entry, _ = _run_and_validate_seed(
            ref_seed, root, preset=preset, n_trials=n_trials, workers=workers
        )
        _assert_published_untouched(before_summary, before_figure)

    entries = []
    for s in target_seeds:
        print(f"\n=== Seed check: seed={s} (preset={preset}, trials={n_trials}) ===")
        entry, _ = _run_and_validate_seed(
            s, root, preset=preset, n_trials=n_trials, workers=workers
        )
        _assert_published_untouched(before_summary, before_figure)
        entries.append(entry)

    all_entries = [ref_entry, *entries]
    fail_rates = [e["failure_rate_pct"] for e in all_entries]
    td_fail_rs = [e["corr_failed_touchdown_slope_r"] for e in all_entries]
    td_force_rs = [e["corr_force_touchdown_slope_r"] for e in all_entries]
    total_oow = sum(int(e.get("n_touchdown_out_of_world") or 0) for e in all_entries)
    total_timeouts = sum(int(e["outcome_counts"].get("timeout", 0)) for e in all_entries)
    total_bottomed = sum(int(e["n_bottomed_out"]) for e in all_entries)

    cross_seed_summary = {
        "seeds": [e["seed"] for e in all_entries],
        "failure_rate_pct_min": float(min(fail_rates)),
        "failure_rate_pct_max": float(max(fail_rates)),
        "failure_rate_pct_mean": float(sum(fail_rates) / len(fail_rates)),
        "corr_failed_touchdown_slope_r_min": float(min(td_fail_rs)),
        "corr_failed_touchdown_slope_r_max": float(max(td_fail_rs)),
        "all_seeds_hit_touchdown_failed_slope": bool(
            all(e["failure_touchdown_signal_ok"] for e in all_entries)
        ),
        "corr_force_touchdown_slope_r_min": float(min(td_force_rs)),
        "corr_force_touchdown_slope_r_max": float(max(td_force_rs)),
        "any_seed_hit_force_slope": bool(
            any(abs(r) >= SIGNAL_R_THRESHOLD for r in td_force_rs)
        ),
        "total_touchdowns_out_of_world": total_oow,
        "total_timeouts": total_timeouts,
        "total_bottomed_out": total_bottomed,
    }

    payload = {
        "question": "Does failure versus slope at touchdown hold off seed 42?",
        "campaign_label": CAMPAIGN_LABEL,
        "published_baseline_version": "v0.4.0",
        f"reference_seed_{ref_seed}_r": ref_entry["corr_failed_touchdown_slope_r"],
        "reference_seed": ref_entry,
        "n_trials": int(n_trials),
        "preset": preset,
        "signal_r_threshold_unchanged": SIGNAL_R_THRESHOLD,
        "published_artifacts_unchanged": True,
        "published_docs_summary_stats_sha256": PUBLISHED_V040_SUMMARY_SHA256,
        "published_figures_optimal_landing_zones_sha256": PUBLISHED_V040_FIGURE_SHA256,
        "published_v0_4_0_matches_on_disk": bool(
            before_summary_sha == PUBLISHED_V040_SUMMARY_SHA256
            and before_figure_sha == PUBLISHED_V040_FIGURE_SHA256
        ),
        "cross_seed_summary": cross_seed_summary,
        "seeds": entries,
    }

    (root / "seed_check.json").write_text(json.dumps(payload, indent=2) + "\n")
    if write_docs:
        docs_path.parent.mkdir(parents=True, exist_ok=True)
        docs_path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nWrote {docs_path}")

    _assert_published_untouched(before_summary, before_figure)
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description="Multi-seed OPEN-1 stability check")
    parser.add_argument("--seeds", default="7,123,2026", help="comma-separated seeds")
    parser.add_argument("--ref-seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--preset", default="nominal", choices=("nominal", "harsh"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--no-write-docs", action="store_true")
    parser.add_argument("--include-ref", action="store_true")
    args = parser.parse_args(argv)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    return run_seed_check(
        seeds=seeds,
        ref_seed=args.ref_seed,
        n_trials=args.trials,
        preset=args.preset,
        workers=args.workers,
        output_root=args.output_root,
        docs_out=args.out,
        write_docs=not args.no_write_docs,
        include_ref=args.include_ref,
    )


if __name__ == "__main__":
    main()
