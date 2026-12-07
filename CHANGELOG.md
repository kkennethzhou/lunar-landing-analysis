# Changelog

## Unreleased

- **Published `v0.4.0` baseline preserved; new post-`v0.4.0` campaign separated:**
  - Restored `docs/summary_stats.json` and `figures/optimal_landing_zones.png` to exact `v0.4.0` (`19.0%` failed, `15–112 m` box, `55.0 m` spread), preserved the `v0.4.0`-era OPEN-1 digests (`19.0% / 43.2% / 6.4%` + 4-seed check) in `docs/campaign_v040_open1/`, and froze those `v0.4.0` hashes and spread constants in `failure_map.py`, `open1_campaigns.py`, `seed_check.py`, `risk_model.py`, and `physics_variants.py`.
  - Recorded the post-`v0.4.0` re-run (`15.6%` failures — `422` landed, `78` tipped, `0` timeouts; smaller `25–102 m` / `77 m` spawn box; BLOCKING-3 physical DOF strut forces `1.68–6.11 kN`, mean `3.73 kN`) cleanly under `docs/campaign_v05/`, `docs/open1/`, `docs/failure_map/`, `docs/risk_model.json`, and `docs/variants/`. Issue #3 remains open; neither the force-map argmin `(91.55, 35.83) m` nor the UCB argmin `(70.84, 75.31) m` is treated as a recommended landing site.
- **Physics & simulation fixes:**
  - Fixed BLOCKING-3 (`get_strut_forces()`): excluded ground-contact constraint projections (`mjCNSTR_CONTACT_*`) and airborne `q = 0` lower-stop tension from `peak_strut_force_N`, keeping passive spring-damper forces plus compressive upper-stop `mjCNSTR_LIMIT_JOINT` reactions via `mj_mulJacTVec`. Added `solref`-invariance regression tests and read-only unsprung-mass audit (`tests/test_static_equilibrium.py`).
  - Fixed false-negative timeouts on motionless two-diagonal-foot static rests (`settle_run` checks engine cutoff + `>= 2` feet carrying `>= 80%` lunar weight + quiet velocities -> `0` timeouts across 2,000 trials).
  - Widened `GRID_MARGIN` from `15` to `25 m` (`25–102 m` spawn box -> `0/2,000` out-of-world touchdowns across seeds `42, 7, 123, 2026`).
  - Logged all randomized RNG draws (`init_tilt_deg`, `init_wx/y/z`, `friction_scale`, `touchdown_vz_target`) and pre-impact touchdown kinematics (`touchdown_vx/vy/vz`, `touchdown_tilt_deg`); expanded `validate_results.py` with approach OLS `R^2` (`0.715` nominal force), multi-covariate partial correlations, and directional `upslope_velocity` (`v_h · grad H`).
  - Added `_HFieldSampler` (matching `mj_ray` within `1e-11 m`, avoiding `5x/step` `mj_forward` + `mj_ray`) and `--workers` multiprocessing (`~12 s` per 500-trial campaign).
- **Spatial stability & multi-seed upgrades:**
  - Switched `site_selection.py` to `gaussian_filter(..., mode="constant", cval=0.0)` boundaries and vectorized grid binning.
  - Upgraded `failure_map.py` to cover the full `[0, 127] m` touchdown domain (`0` dropped points), added empirical-Bayes Beta-binomial 95% UCB ranking and bootstrap / 4-seed Jaccard IoU safe/hazard zone stability checks, and bounded callout placement.
  - Added reproducible `lunar-seed-check` (`src/lunar_lander/seed_check.py`) covering seeds `42, 7, 123, 2026` (`docs/open1/seed_check.json`).
- **Scientific extensions:**
  - Added `lunar-risk-model` (`src/lunar_lander/risk_model.py`, `docs/risk_model.json`) fitting nested L2 logistic models with 5-fold stratified CV ROC-AUC (pooled 2,000-trial AUC `0.728` M1 approach including first-contact `touchdown_tilt_deg` -> `0.852` M3 `+terrain` carried by `touchdown_local_roughness_m` with partial `touchdown_slope_deg` OR flipping below `1.0` -> `0.854` M4 `+0.002` from `upslope_vel_mps`, `p = 3.3e-6`).
  - Added `src/lunar_lander/dem_loader.py` supporting `.npy`/`.npz`, ESRI ASCII, GeoTIFF, NASA PDS3 `.img` DTMs, unquantized MuJoCo binary `float32` `.hfield` assets (`< 1e-4 m`), and power-law `lunar_sfd` terrain generation.
  - Added isolated physics variant comparison (`lunar-variants`, `src/lunar_lander/physics_variants.py`, `docs/variants/report.json`): engine-bell contact geometry, active RCS attitude + lateral braking (`15.6% -> 2.8%` failure), an undersized `1.8 kN` honeycomb crush sensitivity run (`49.2%` fail / `84` bottom-outs vs `~3.73 kN` nominal loads, not a drop-in improvement), and `lunar_sfd` float32 terrain.
- **Repository & viewer sync:**
  - Synced `interactive_landing.py` with powered-descent controller, BLOCKING-3 strut forces, `25–102 m` domain, and `--headless` smoke testing.
  - Updated `docs/roughness_comparison.json`, `README.md`, `Makefile`, `pyproject.toml`, presentation deck, and `APPLICATION_ANSWERS.md`.

## 0.4.0 (2026-11-27)

- Landing-leg slides use axis `0 0 1`. Positive q compresses the leg, so the spring holds the bus at rest.
- The 500-trial seed-42 campaign was rerun on that model. 19.0% did not land, maximum stroke was 0.797 m, and no leg bottomed out. The slope correlation is still absent. Numbers are in `docs/summary_stats.json`.
- CI installs `libgl1`, `libglib2.0-0`, and `libosmesa6` before generating terrain.
- The 10-trial fixture matches the compression-leg model.

## 0.3.0 (2026-11-18)

- Pipeline modules expose `main()` and no longer run when imported. `lunar-generate`, `lunar-simulate`, and `lunar-plot` call those functions.
- The validator samples the generator's heightmap instead of a second copy.
- `lunar-convex-gap` records the crater-floor error of a convex hull against the heightfield.
- `lunar-roughness` repeats a short seeded campaign on a rougher terrain preset.
- CI runs the engine-off settle test and the 10-trial fixture on Python 3.11. A failing smoke step fails the job.
- Docs match the 3,000 N/m gear and the thrust cutoff.

## 0.2.0 (2026-07-30)

- Leg stiffness raised to 3,000 N/m and thrust cut at touchdown.
- Partial correlation of landing force against slope, controlling for drift.
- Heightfield collision replaces the convex mesh collider.
