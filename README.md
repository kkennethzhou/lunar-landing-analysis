# Lunar landing site analysis

MuJoCo Monte Carlo landings on procedural or real DEM lunar terrain (default 127 m × 127 m). The pipeline computes a kernel-regression map over safe landings and then tests whether that map carries any genuine terrain signal or spatial stability. On both the published `v0.4.0` run and the new post-`v0.4.0` campaign, the peak-force map fails validation.

License: [MIT](LICENSE). Python 3.10+.

**Important provenance note:** Published [`docs/summary_stats.json`](docs/summary_stats.json) and [`figures/optimal_landing_zones.png`](figures/optimal_landing_zones.png) remain frozen at **`v0.4.0`** (`19.0%` failed, `15–112 m` / `97 m` window, pre-BLOCKING-3 `6.0–23.4 kN`, `55.0 m` spread), with the original `v0.4.0`-era OPEN-1 digests preserved in [`docs/campaign_v040_open1/`](docs/campaign_v040_open1/). Today's post-`v0.4.0` fixes and re-run (`15.6%` failures, smaller `25–102 m` / `77 m` box, and the physical DOF strut-force definition `1.68–6.11 kN`) are recorded separately as a **new campaign** in [`docs/campaign_v05/`](docs/campaign_v05/) and across [`docs/open1/`](docs/open1/), [`docs/failure_map/`](docs/failure_map/), [`docs/risk_model.json`](docs/risk_model.json), and [`docs/variants/`](docs/variants/). Neither the force-map argmin `(91.55, 35.83) m` nor the UCB argmin `(70.84, 75.31) m` is a recommended landing site—both are spatial diagnostics, and **issue #3 remains open**.

## What it does

The original plan was to reconstruct terrain from NASA LROC Narrow Angle Camera strips. That reconstruction failed (details in [docs/colmap-failure.md](docs/colmap-failure.md)), so the baseline simulation builds a procedural heightfield (layered sinusoids, craters, boulders), while [`dem_loader.py`](src/lunar_lander/dem_loader.py) also supports importing external DEMs (GeoTIFF, PDS3 `.img`, ESRI ASCII, `.npy`/`.npz`, plus a power-law crater SFD preset) into unquantized binary `float32` heightfields.

Pipeline:

1. Build the terrain and MuJoCo world (`lunar_world.xml`, `lunar_heightfield.png` or `lunar_heightfield.bin`).
2. Drop a 1,000 kg lander 500 times with randomized spawn position, horizontal drift, initial tilt/spin, regolith friction, and touchdown speed target (`1.0–2.3 m/s`).
3. Build kernel-regression maps (`mode="constant", cval=0.0`) on peak strut force (spawn) and binary failure risk + 95% Beta-binomial UCB (touchdown).
4. Validate signal correlations, multivariable ROC-AUC (`docs/risk_model.json`), drift/approach confounds, bootstrap point spread, and safe/hazard zone Jaccard IoU stability.

## Published `v0.4.0` baseline vs. new post-`v0.4.0` campaign

| Metric | Published `v0.4.0` (`docs/summary_stats.json`) | New campaign (`docs/campaign_v05/`) |
|---|---:|---:|
| Spawn box (`GRID_MARGIN`) | `15–112 m` (`97 × 97 m`, margin `15 m`) | **`25–102 m` (`77 × 77 m`, margin `25 m`)** |
| Force readout definition | `abs(qfrc_passive + qfrc_constraint)` | **`BLOCKING-3`: passive + upper `mjCNSTR_LIMIT_JOINT`** |
| Outcomes (`500` trials, `seed = 42`) | `405` landed, `91` tipped, `4` timeout (`19.0%` failed) | **`422` landed, `78` tipped, `0` timeout (`15.6%` failed)** |
| Bottom-outs / max stroke | `0` (`0.797 m` max) | **`0` (`0.7558 m` max)** |
| Safe-landing peak force | `6.04–23.43 kN` (mean `12.87 kN`) | **`1.68–6.11 kN` (mean `3.73 kN`)** |
| `corr(force, spawn_slope)` | `+0.060` (`p = 0.23`) | **`+0.004` (`p = 0.93`)** |
| `corr(force, horizontal_drift)` | `+0.539` (`p = 7.5e-32`) | **`+0.459` (`p = 2.4e-23`), `td_vz_target r = +0.706`** |
| Force-map bootstrap 95% spread | `55.0 m` (`97 m` window) | **`46.3 m` (`77 m` window)** |

Why force-vs-slope stays null even on the new campaign: logged approach covariates explain **`R^2 = 0.715`** of peak passive strut force (`corr(force, touchdown_vz_target) = +0.706`), leaving `corr(force, touchdown_slope) = -0.006` (`partial r = +0.015` controlling for approach). Meanwhile, binary failure at actual touchdown tracks slope across all four tested seeds (`42, 7, 123, 2026`: `r = +0.304 to +0.400`), and a pooled 2,000-trial logistic risk model lifts 5-fold stratified CV ROC-AUC from `0.728` (M1 approach, including first-contact `touchdown_tilt_deg`) to `0.852` (`+0.124`, `LR chi2_5 = 304.5, p = 1.1e-63`) when terrain features are added—driven primarily by local roughness rather than pointwise slope—while adding `upslope_vel_mps` (`v_h · grad H`, `LR chi2_1 = 21.6, p = 3.3e-6`) adds only `+0.002` to `0.854`.

New-campaign digest summary:

- **OPEN-1 (`docs/open1/report.json`, 500 trials, seed 42):** nominal remeasure (`15.6%` fail, `r(force, td_slope) = -0.006`, `r(failed, td_slope) = +0.304`), harsh (`8.77 m` relief, `37.6%` fail, `0` bottom-outs, `max stroke 0.7874 m`, `r(force, td_slope) = -0.078`, `r(failed, td_slope) = +0.431`), and low-drift (`3.8%` fail, `r(force, td_slope) = +0.137`, `r(failed, td_slope) = +0.557`). Peak leg force stays below `|r| = 0.2` everywhere, so issue #3 remains open.
- **Multi-seed check (`docs/open1/seed_check.json`, seeds `42, 7, 123, 2026`, 2,000 trials):** `0/2000` out-of-world touchdowns, `0` timeouts, `corr(failed, td_slope)` holds between `+0.304` and `+0.400`, `corr(failed, upslope_vel)` `-0.091` to `-0.193`, and force-vs-slope stays `-0.006` to `+0.052`.
- **Touchdown failure spatial stability check (`docs/failure_map/`):** evaluated over `[0, 127] m` (`0/500` dropped touchdowns, `41.9%` valid mask coverage). Used as a **spatial stability check**, not site certification: Beta-binomial 95% UCB argmin `(70.84, 75.31) m` (`UCB = 9.6%`, `neff = 19.4`) improves 4-seed argmin scatter vs raw argmin (`30.1 m` vs `52.4 m`), but bootstrap UCB spread is `42.9 m`, safe-zone (`<5%`) bootstrap IoU is `0.38` (`0.30` hazard `>25%`), and cross-seed IoU is only `0.10 / 0.11`. Neither `(91.55, 35.83) m` nor `(70.84, 75.31) m` is a recommended landing site.
- **Multivariable logistic risk model (`docs/risk_model.json`, 2,000 pooled trials):** 5-fold stratified CV ROC-AUC is `0.728` (M1 approach—note `touchdown_tilt_deg` is attitude at first contact, not a pre-descent RNG draw) vs `0.719` (M2 terrain only); adding terrain lifts AUC by `+0.124` to `0.852` (`M3`, `LR chi2_5 = 304.5, p = 1.1e-63`), and adding `upslope_vel_mps` (`v_h · grad H`, `LR chi2_1 = 21.6, p = 3.3e-6`) adds `+0.002` to `0.854` (`M4`). In M2/M3/M4, local roughness (`touchdown_local_roughness_m`, pooled M4 OR `3.47`/SD; M3 `3.38`/SD)—not the pointwise slope coefficient, whose partial OR flips below `1.0` (`0.65`/SD)—carries the terrain effect.
- **40-trial harshness probe (`docs/roughness_comparison.json`, seed 42):** raising relief from `4.44 m` to `8.77 m` increases failure from `17.5%` to `42.5%`; force vs touchdown slope stays null (`r = -0.121` nominal, `r = -0.142` harsh).
- **Isolated lander & DEM variants (`docs/variants/report.json`, 500 trials each):** active RCS attitude + lateral velocity damping cuts failure from `15.6%` to `2.8%` (`4.17 m` drift offset vs `12.41 m`, `r(failed, td_slope) = +0.427`); crushable `honeycomb` fails `49.2%` of trials (`84` bottom-outs, safe load capped at `1.88–2.57 kN`) because its `1.8 kN` crush setting is well below the `~3.73 kN` nominal operating loads—so it is an undersized-crush sensitivity check, not a drop-in improvement; engine-bell geometry matches baseline on nominal slopes; and power-law `lunar_sfd` in unquantized `float32` gives `18.4%` failure (`r(failed, td_slope) = +0.366`, force null `+0.088`).

## Bugs fixed

1. **Convex-hull mesh collision (`v0.2.0`):** `<geom type="mesh">` collided on the convex hull (`4.10 m` gap at the deepest crater, [`docs/convex_gap.json`](docs/convex_gap.json)). Fixed with `<hfield>`, plus optional binary `float32` encoding (`dem_loader.py`) to remove `1.74 cm` 8-bit PNG quantization.
2. **Undersized springs & inverted slide axis (`BLOCKING-1`, `v0.2.0/v0.4.0`):** raised `320 -> 3,000 N/m` (`1,200 N·s/m`) on slide axis `0 0 1` (`0.113 m` static sag).
3. **Post-touchdown thrust hover (`BLOCKING-2`, `v0.2.0`):** thrust ramps to zero over `0.2 s` once `>= 3` feet contact (`> 1 N`).
4. **Contact impulses in strut load (`BLOCKING-3`, post-`v0.4.0`):** `qfrc_constraint[adr]` included `mjCNSTR_CONTACT_PYRAMIDAL` ground contact projections (`6.0–23.4 kN`). Now sums passive force with compressive upper-stop `mjCNSTR_LIMIT_JOINT` only (`1.68–6.11 kN`).
5. **Two-foot diagonal settle timeouts & world-edge cliff drift (`post-v0.4.0`):** `settle_run` accepts motionless `>= 2`-foot weight-bearing rests (`0` timeouts), and `GRID_MARGIN = 25 m` stops ~22 m drifts from falling off `[0, 127] m` (`0/2,000` out-of-world touchdowns).
6. **KDE boundary reflection & dropped touchdowns (`post-v0.4.0`):** switched `gaussian_filter` to `mode="constant", cval=0.0`, expanded `failure_map.py` to `[0, 127] m` (`0` dropped), and added Beta-binomial UCB + Jaccard IoU stability diagnostics.

## Quick start

```bash
git clone https://github.com/kkennethzhou/lunar-landing-analysis.git
cd lunar-landing-analysis
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Core pipeline (~12 s simulation with 4 workers on M-series Mac;
# use LUNAR_OUTPUT_DIR=output/new_run to keep published docs/figures untouched)
LUNAR_OUTPUT_DIR=output/new_run python -m lunar_lander.generate_world
LUNAR_OUTPUT_DIR=output/new_run python -m lunar_lander.run_monte_carlo --workers 4
LUNAR_OUTPUT_DIR=output/new_run python -m lunar_lander.plot_landing_zones
LUNAR_OUTPUT_DIR=output/new_run python -m lunar_lander.validate_results

# Follow-up analyses (isolated outputs; published v0.4.0 artifacts stay untouched)
python -m lunar_lander.open1_campaigns --trials 500 --seed 42 --workers 4
python -m lunar_lander.seed_check --seeds 7,123,2026 --trials 500 --workers 4
python -m lunar_lander.failure_map --csv output/open1/nominal-remeasure/results.csv
python -m lunar_lander.risk_model
python -m lunar_lander.physics_variants --trials 500 --seed 42 --workers 4
python -m lunar_lander.compare_roughness --trials 40 --seed 42 --workers 4
python -m lunar_lander.convex_gap

# Interactive viewer (or --headless --mode 1 --x 74 --y 35)
python -m lunar_lander.interactive_landing
```

## Validation

Comparison of published **`v0.4.0`** ([`docs/summary_stats.json`](docs/summary_stats.json)) vs. the **new post-`v0.4.0` campaign** ([`docs/campaign_v05/summary_stats.json`](docs/campaign_v05/summary_stats.json)):

| Check | Question | `v0.4.0` (`15–112 m`) | New campaign (`25–102 m`, BLOCKING-3) |
|---|---|---|---|
| Signal | Does landing force correlate with spawn slope? | fail, `r=+0.060, p=0.23` | fail, `r=+0.004, p=0.93` |
| Partial correlation | Controlling for drift / approach reveals slope effect? | fail, `r=+0.041, p=0.41` | fail, `r=+0.015, p=0.76` |
| Failure vs terrain | Do spawn failures track slope? | fail, `r=+0.099` (TD `r=+0.268`) | fail at spawn `r=-0.025` (TD HIT `r=+0.304`) |
| Density confound | Does argmin move when forces are constant? | inconclusive (`99.4 m`) | inconclusive (`45.0 m`; signal failed) |
| Bootstrap | Is the force-map argmin coordinate stable? | fail, `55.0 m` spread | fail, `46.3 m` spread |
| Bottom-out | Did any leg hit the `0.8 m` stroke limit? | pass, `0.797 m` max | pass, `0.7558 m` max |

## Layout

```
src/lunar_lander/
  generate_world.py       terrain, PNG/float32 heightfield, MJCF variants
  dem_loader.py           GeoTIFF/PDS3/ASCII/npy DEM loader, float32 bin writer, lunar SFD
  run_monte_carlo.py      trials, fast heightfield sampler, multiprocessing, variant physics
  plot_landing_zones.py   spawn force kernel-regression map
  validate_results.py     signal, approach R^2, upslope velocity, confound, bootstrap checks
  site_selection.py       shared regression (mode="constant"), Beta-binomial UCB, Jaccard IoU
  open1_campaigns.py      OPEN-1 isolated 500-trial experiments (issue #3)
  seed_check.py           multi-seed stability check (42, 7, 123, 2026)
  failure_map.py          touchdown failure stability check, 95% UCB, cross-seed IoU
  risk_model.py           nested L2 logistic regression + stratified CV ROC-AUC
  physics_variants.py     isolated engine-collision, RCS, honeycomb, and lunar-SFD runs
  convex_gap.py           hull vs heightfield at crater floors
  compare_roughness.py    short probe on nominal vs harsher preset
  interactive_landing.py  synced interactive / headless viewer
  paths.py                output paths
  summary_stats.py        centralized JSON stats store

scripts/   NASA PDS3 converters and slide deck verification
tests/     unit and MuJoCo physics regression suites
docs/      methodology, known issues, restored v0.4.0 summary_stats, campaign_v040_open1/,
           campaign_v05/, open1/, failure_map/, risk_model.json, variants/
figures/   restored v0.4.0 published force safety map
```

Derivations are in [docs/methodology.md](docs/methodology.md) and full bug notes in [docs/known-issues.md](docs/known-issues.md).

## Contributing

Issues and pull requests are welcome, especially on OPEN-1. Please do not tune thresholds to make failing validation checks pass. Run `pytest` and `ruff check .` before a pull request (see [CONTRIBUTING.md](CONTRIBUTING.md)).

## Citation

```bibtex
@software{zhou_lunar_landing_2026,
  author = {Zhou, Kenneth},
  title  = {Lunar Landing Site Analysis: A MuJoCo Monte Carlo Pipeline},
  year   = {2026},
  url    = {https://github.com/kkennethzhou/lunar-landing-analysis}
}
```

## Data and license

Code is [MIT](LICENSE). LROC images are not redistributed ([DATA_LICENSE.md](DATA_LICENSE.md)). NASA/GSFC/ASU for LROC via PDS; physics in MuJoCo; failed SfM via COLMAP.
