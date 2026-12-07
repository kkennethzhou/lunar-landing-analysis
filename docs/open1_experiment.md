# OPEN-1 experiment (issue #3)

Approved plan testing whether peak leg load tracks terrain once touchdown measurement, controlled campaigns, simulation margins (`GRID_MARGIN = 25 m` -> `25–102 m` spawn box), 2-foot static settle detection, and physical DOF strut forces (`BLOCKING-3`) are applied. The `|r| = 0.2` bar is unchanged, and baseline stiffness, damping, stroke limit, and descent gains are never retuned to force a pass.

Adjacent feet are **4.0 m** apart in the MJCF (upper attachment ±1.1 m plus strut tip ±0.9 m).

## Provenance & Hard constraints

- Published `v0.4.0` baseline artifacts ([`docs/summary_stats.json`](summary_stats.json) and [`figures/optimal_landing_zones.png`](../figures/optimal_landing_zones.png): `19.0%` failed, `15–112 m` box, `55.0 m` spread) stay untouched and are hashed verbatim in every OPEN-1 digest (`b64a8876...`, `84c5021a...`); the verbatim `v0.4.0`-era OPEN-1 digests (`19.0% / 43.2% / 6.4%` + 4-seed check) are preserved in [`docs/campaign_v040_open1/`](campaign_v040_open1/).
- The results below represent a **new post-`v0.4.0` campaign** under the updated `25–102 m` box, `BLOCKING-3` DOF strut force definition, and 2-foot settle detector—not an edit of `v0.4.0`.
- All OPEN-1 outputs go under isolated `output/open1/` (or `$LUNAR_OUTPUT_DIR/open1`).
- A null force-slope result is valid; **issue #3 remains open**.

## Commands

```bash
# Smoke
python -m lunar_lander.open1_campaigns --trials 2 --seed 42

# Full approved 500-trial campaigns (--workers 4)
python -m lunar_lander.open1_campaigns --trials 500 --seed 42 --workers 4

# Multi-seed stability check (seeds 7, 123, 2026 alongside seed 42)
python -m lunar_lander.seed_check --seeds 7,123,2026 --trials 500 --workers 4
```

## Results (new post-`v0.4.0` campaign, 500 trials per campaign, seed 42)

Committed digests: [`docs/open1/report.json`](open1/report.json) and [`docs/open1/seed_check.json`](open1/seed_check.json).

| Campaign | Fail % | Max stroke | Mean spawn→TD offset | Force vs spawn slope | Force vs TD slope | Force vs feet slope | Failed vs spawn slope | Failed vs TD slope |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nominal-remeasure | 15.6 | 0.7558 m | 12.41 m | +0.004 | −0.006 | +0.040 | −0.025 | **+0.304** |
| harsh | 37.6 | 0.7874 m | 12.37 m | +0.077 | −0.078 | −0.058 | +0.078 | **+0.431** |
| low-drift | 3.8 | 0.6461 m | 1.17 m | +0.080 | +0.137 | +0.082 | **+0.444** | **+0.557** |

All three campaigns recorded **0 timeouts**, **0 bottom-outs**, and **0/1,500 out-of-world touchdowns**.

Key findings:

- **Peak strut force still does not track slope (`|r| < 0.2` everywhere):** approach draws (`touchdown_vz_target r = +0.706` nominal / `+0.841` low-drift, plus horizontal drift `r = +0.459`) explain `R^2 = 0.682–0.722` of peak passive load variance. Controlling for both drift and `touchdown_vz_target` leaves `partial(force ~ td_slope | approach)` at `+0.015` (nominal), `−0.015` (harsh), and `+0.157` (low-drift). **Issue #3 stays open.**
- **Touchdown failure tracks slope across all seeds (`42, 7, 123, 2026`):** `corr(failed, touchdown_slope)` holds at `+0.304` (42), `+0.400` (7), `+0.390` (123), and `+0.330` (2026), with `0/2000` timeouts and `0/2000` out-of-world touchdowns (`2` bottom-outs on seed 7 at `0.8012 m`).
- **Downslope drift elevates tip-over risk:** `corr(failed, upslope_velocity)` is consistently negative (`-0.091` on seed 42, `-0.193` on seed 7, `-0.109` on seed 123, `-0.162` on seed 2026; `-0.130` harsh, `-0.119` low-drift).
