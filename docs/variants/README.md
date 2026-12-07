# Isolated lander physics & terrain variants (post-v0.4.0 new campaign)

Opt-in sensitivity studies run against the same 500-trial seed-42
draws on the new simulation configuration (`25–102 m` spawn box, BLOCKING-3 physical
DOF strut forces, 2-foot static settle detection) under isolated `output/variants/`.
Restored `v0.4.0` [`docs/summary_stats.json`](../summary_stats.json) and
[`figures/optimal_landing_zones.png`](../../figures/optimal_landing_zones.png)
remain untouched.

| Variant | Fail % | Max stroke | Mean offset | Safe strut force | r(force, td_slope) | r(fail, td_slope) |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 15.6% | 0.7558 m | 12.41 m | 1.68-6.11 kN | -0.006 | +0.304 |
| engine_collision | 15.6% | 0.7558 m | 12.41 m | 1.68-6.11 kN | -0.006 | +0.304 |
| rcs_damped | 2.8% | 0.5398 m | 4.17 m | 1.37-3.86 kN | +0.141 | +0.427 |
| honeycomb | 49.2% | 0.8049 m | 11.41 m | 1.88-2.57 kN | -0.042 | +0.195 |
| lunar_sfd_float32 | 18.4% | 0.7995 m | 12.44 m | 1.58-6.15 kN | +0.088 | +0.366 |

## Interpretation notes

- **`honeycomb` (`49.2%` failure, `84` bottom-outs):** uses an undersized `1.8 kN` crush plateau—well below the baseline spring legs' `~3.73 kN` mean operating strut loads (`1.68–6.11 kN`)—so typical landings exhaust the `0.8 m` stroke and tip at much higher rates while capping safe loads at `1.88–2.57 kN`. Treat it as a crush-threshold sensitivity case, **not** a drop-in improvement over the baseline legs.
- **`rcs_damped` (`2.8%` failure):** adds active 3-axis attitude PD and horizontal velocity braking (`4.17 m` mean spawn-to-touchdown offset vs `12.41 m`).
- **`engine_collision` (`15.6%` failure):** enabling the nozzle/belly collider matches `baseline` on nominal terrain because legs clear the bell at typical strokes.
- **`lunar_sfd_float32` (`18.4%` failure):** power-law crater SFD DEM in unquantized `float32` gives stronger touchdown failure correlation (`r = +0.366`) while peak load remains below `|r| = 0.2` (`r = +0.088`).

Digest: [`report.json`](report.json).

## Reproduce

```bash
python -m lunar_lander.physics_variants --trials 500 --seed 42 --workers 4
```
