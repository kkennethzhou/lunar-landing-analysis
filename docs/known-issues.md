# Known issues

**Artifact provenance:** [`docs/summary_stats.json`](summary_stats.json) and [`figures/optimal_landing_zones.png`](../figures/optimal_landing_zones.png) remain frozen at the published **`v0.4.0`** release (`19.0%` failure rate, `15–112 m` / `97 m` spawn box, pre-BLOCKING-3 `6.0–23.4 kN` reported load, `55.0 m` spread), and the verbatim `v0.4.0`-era OPEN-1 digests (`19.0% / 43.2% / 6.4%` + 4-seed check) are archived in [`docs/campaign_v040_open1/`](campaign_v040_open1/). All post-`v0.4.0` fixes and re-runs are recorded as a **new campaign** in [`docs/campaign_v05/`](campaign_v05/), [`docs/open1/`](open1/), [`docs/failure_map/`](failure_map/), [`docs/risk_model.json`](risk_model.json), and [`docs/variants/`](variants/), referencing the frozen `v0.4.0` SHA-256 hashes (`b64a8876...` and `84c5021a...`) as the historical baseline.

## OPEN-1. No terrain signal in the peak-force safety map

Peak leg load (`peak_strut_force_N`) does not track terrain slope at `|r| >= 0.2` in either `v0.4.0` or the new post-`v0.4.0` campaign. **Issue #3 remains open.** Neither `(91.55, 35.83) m` (force-map argmin on the new campaign) nor `(70.84, 75.31) m` (UCB argmin in the failure stability check) is a recommended landing site.

Evidence on the **new post-`v0.4.0` campaign** (500 trials, `seed = 42`, `GRID_MARGIN = 25 m` / `25–102 m` spawn box, `3,000 N/m` compression legs on `0 0 1`, BLOCKING-3 physical DOF strut forces, 2-foot static settle fix: `422` landed, `78` tipped, `0` timeouts -> **`15.6%` failed**, `0` bottom-outs, `0/500` out-of-world touchdowns, safe strut load **`1.68–6.11 kN`**, mean **`3.73 kN`**; recorded in `docs/campaign_v05/summary_stats.json`):

```
corr(force, spawn_slope)                     = +0.004  (p = 0.93)
corr(force, elevation)                       = -0.034  (p = 0.49)
corr(force, |v_horizontal|)                  = +0.459  (p = 2.4e-23)
corr(force, touchdown_vz_target)             = +0.706  (p = 8.6e-65)
approach OLS R^2 (force / stroke)            = 0.715 / 0.616
corr(force, touchdown_slope | approach)      = +0.015  (p = 0.76)
corr(failed, spawn_slope)                    = -0.025  (p = 0.57)
corr(failed, touchdown_slope)                = +0.304  (p = 3.7e-12)
corr(failed, upslope_velocity)               = -0.091  (p = 0.041)
```

Bootstrap 95% spread on the new campaign's force-map argmin `(91.55, 35.83) m`: `46.3 m` across the `77 m` box (`25–102 m`), with density-confound distance `45.0 m` (`INCONCLUSIVE` because `signal_ok` is `False`). Approach dispersion (`touchdown_vz_target` over `1.0–2.3 m/s` plus horizontal drift) explains `71.5%` of safe-landing peak strut force variance; controlling for all logged approach covariates leaves force-vs-touchdown-slope near zero (`r = +0.015`).

Follow-ups on the new campaign configuration:

1. **OPEN-1 experiments (`docs/open1/report.json`, 500 trials, seed 42):** `nominal-remeasure` (`15.6%` fail, force vs TD slope `r = -0.006`, failed vs TD slope `r = +0.304`), `harsh` (`8.77 m` relief, `37.6%` fail, `0` bottom-outs, max stroke `0.7874 m`, force vs TD slope `r = -0.078`, failed vs TD slope `r = +0.431`), and `low-drift` (`vx=vy=0` after RNG draws: `3.8%` fail, `1.17 m` mean offset, force vs TD/feet slope `r = +0.137 / +0.082`, failed vs TD slope `r = +0.557`). Peak force misses `|r| >= 0.2` in every condition.
2. **Multi-seed check (`docs/open1/seed_check.json`, seeds `42, 7, 123, 2026`):** Across 2,000 trials (`500` per seed), `0/2000` touchdowns fall outside `[0, 127] m` and `0/2000` time out (`seed 7` had `2` bottom-outs at `0.8012 m`; `42/123/2026` had `0`). `corr(failed, touchdown_slope)` stays `+0.304 to +0.400` (`p <= 4.0e-12`) across all 4 seeds; `corr(failed, upslope_vel)` is negative on all 4 seeds (`-0.091` to `-0.193`); force-vs-touchdown-slope stays between `-0.006` and `+0.052`.
3. **Failure/tip-risk spatial stability check (`docs/failure_map/report.json`):** Evaluated over `[0, 127] m` (`0/500` dropped touchdowns, `41.9%` valid mask coverage, `mode="constant"` boundary handling). Raw argmin `(17.87, 67.01) m` ties near 0% failure and moves `68.9 m` (95% spread) vs the historical `v0.4.0` force-map spread `55.0 m` (`97 m` window). Conservative Beta-binomial 95% UCB argmin `(70.84, 75.31) m` (`9.6%` UCB, `n_eff = 19.4`) reduces 4-seed argmin spread (`30.1 m` vs raw `52.4 m`), while bootstrap safe-zone (`<5%`) Jaccard IoU is `0.38`, hazard-zone (`>25%`) IoU is `0.30`, and cross-seed IoU is `0.10 / 0.11`—showing UCB and Jaccard IoU quantify spatial stability but do **not** establish `(70.84, 75.31) m` as a recommended landing site.
4. **Multivariable logistic risk model (`docs/risk_model.json`):** Across 2,000 pooled trials, 5-fold stratified CV ROC-AUC progresses from `0.728` (M1 approach—where `touchdown_tilt_deg` is attitude at first contact, not a pre-descent RNG draw) and `0.719` (M2 terrain) to `0.852` (`M3`, adding terrain lifts AUC by `+0.124`, `LR chi2_5 = 304.5, p = 1.1e-63`), and `0.854` (`M4`, adding `upslope_vel_mps` adds `+0.002`, `LR chi2_1 = 21.6, p = 3.3e-6`). Within M2/M3/M4, local roughness (`touchdown_local_roughness_m`, pooled M4 OR `3.47`/SD; M3 `3.38`/SD) rather than the pointwise slope coefficient carries the terrain effect—conditional on roughness, the partial `touchdown_slope_deg` OR flips sign below `1.0` (`0.65`/SD).
5. **Short roughness probe (`docs/roughness_comparison.json`, 40 trials, seed 42):** Refreshed on the current model: nominal `17.5%` fail (max stroke `0.702 m`) vs harsh `42.5%` fail (max stroke `0.738 m`); force vs touchdown slope stays `-0.121` (nominal) / `-0.142` (harsh), while `corr(failed, touchdown_slope)` is `+0.542 / +0.498`.

## MINOR-2. Whole-domain tilt quoted as a slope

`relief / width = 4.44 / 127` is about 2°. That is the end-to-end tilt of the patch, not a cell slope. Per-cell gradient on nominal terrain: mean `6.46°`, median `5.94°`, p95 `12.73°`, max `27.77°`; `63.4%` exceed `5°`, `12.2%` exceed `10°`, and `3.4%` exceed the `15°` tip threshold.

## Fixed. Simulation margins, two-foot timeouts, and boundary reflection (post-v0.4.0)

1. **False-negative timeouts:** Landers resting motionless (`|v| < 0.0003 m/s`, thrust off) mainly on two diagonal feet with a lightly loaded third foot flickering across `1.0 N` previously timed out (`4` in `v0.4.0` nominal, `6` in legacy harsh). Requiring engine-off + `>= 2` feet carrying `>= 80%` lunar weight (`1,296 N`) + quiet linear/angular velocity eliminates all false timeouts (`0/2000` across seeds `42, 7, 123, 2026`; `0/500` harsh).
2. **Heightfield edge drift:** `GRID_MARGIN = 15 m` in `v0.4.0` allowed max ~22 m horizontal drifts to land outside `[0, 127] m` and tip off the cliff (`4` trials across legacy `seed_123`/`seed_2026`). Widening to `GRID_MARGIN = 25 m` (`25–102 m` spawn box) gives `0/2000` out-of-world touchdowns.
3. **KDE boundary reflection & dropped touchdowns:** `gaussian_filter(..., mode="reflect")` inflated edge `effective_n` and pulled argmin coordinates onto spawn edges. Switched to `mode="constant", cval=0.0` in `site_selection.py` and full `[0, 127] m` touchdown binning in `failure_map.py`.

## Fixed. Strut force included ground-contact solver impulses (BLOCKING-3, post-v0.4.0)

`get_strut_forces()` in `v0.4.0` computed `abs(data.qfrc_passive[adr] + data.qfrc_constraint[adr])`. Because `qfrc_constraint` includes `mjCNSTR_CONTACT_PYRAMIDAL` ground-foot contact impulses, `v0.4.0` reported `6.0–23.4 kN` (mean `12.87 kN`) tracking contact `solref` (`10.1x` variation across `0.005 / 0.020 / 0.050 s` on seed-42 trial 1, with zero joint-limit force active). Projecting only `mjCNSTR_LIMIT_JOINT` via `mj_mulJacTVec` and keeping compressive upper-stop reactions removes solver sensitivity (`3.99 / 3.80 / 3.60 kN` across that `solref` sweep; safe-landing load `1.68–6.11 kN`, mean `3.73 kN`). Guarded by `tests/test_static_equilibrium.py::test_strut_force_excludes_contact_and_lower_stop` and `test_strut_force_invariant_to_contact_solref`.

Unsprung-mass audit (read-only check; `generate_world.py` kept at `840/160 kg` baseline): `4 × (30 kg strut + 10 kg foot) = 160 kg` sits below the slide joints. Moving struts onto the bus (`960/40 kg`) reduces peak ground-contact spikes by ~2.5–3.2x while slightly raising passive strut compression (`1360.8 -> 1555.2 N` static).

## Fixed. Landing gear could not hold the vehicle (BLOCKING-1, v0.2.0/v0.4.0)

`LEG_STIFFNESS` was `320 N/m` on downward slide axis `0 0 -1` (unable to hold `405 N/leg` static load inside `0.8 m` stroke). Raised to `3,000 N/m` and `LEG_DAMPING = 1,200 N·s/m` (`zeta ≈ 0.7`) on `0 0 1` (`0.113 m` parked sag on flat ground).

## Fixed. Thrust never cut at touchdown (BLOCKING-2, v0.2.0)

`HOVER_THRUST = m*g` remained active after contact until settle. Now ramps to zero over `0.2 s` once at least three footpads exceed `1 N`.

## Fixed. Two different density-confound numbers

Both `validate_results.py` and `plot_landing_zones.py` share `site_selection.py` using constant-force argmin and report `INCONCLUSIVE` whenever the signal test fails.

## Fixed. Mesh collision was the convex hull

Replaced `<geom type="mesh">` terrain collision with `<hfield>` (`docs/convex_gap.json`: `4.10 m` crater gap fixed). `dem_loader.py` adds native binary `float32` heightfields for arbitrary DEMs without `1.74 cm` PNG quantization.

## Fixed. Peak forces were solver artifacts

Under the old `320 N/m` gear, bottoming-out hits produced `356–1,203 kN` following `solref="0.005 1"`. Strut load is now measured on the slide DOF and reaching `0.8 m` stroke fails the check.

## Fixed. Mass was 960 kg, not 1,000 kg

Removed explicit `<inertial>` override on `lander_base`; mass (`1,000.000 kg` subtree) and inertia derive directly from geom primitives.
