# Methodology

## 1. Imagery

40 LROC Narrow Angle Camera EDR strips were requested from the NASA PDS archive. 38 came back. All are Left NAC (`LE`) products from 2011–2020. NAC is a pushbroom line scanner, so each scanline has a different camera centre (see [colmap-failure.md](colmap-failure.md)).

## 2. Procedural & external DEM terrain

Baseline procedural terrain: `128 × 128` vertices at `1 m` spacing (`127 m × 127 m`), combining 4 sinusoidal octaves, 7 craters (parabolic/Gaussian bowl + ejecta rim), and 4 boulders (`nominal` relief `4.44 m`; `harsh` relief `8.77 m`; per-cell gradient slopes: nominal mean `6.46°`, p95 `12.73°`, max `27.77°`).

Terrain contact uses `<hfield>` (`<geom type="mesh">` collides against the convex hull, erasing craters by up to `4.10 m`, `docs/convex_gap.json`). Baseline presets encode height as 8-bit PNG (`1.74 cm` step); `dem_loader.py` also supports importing `.npy`/`.npz`, ESRI `.asc`/`.grd`, float/int GeoTIFF, NASA PDS3 `.img` DTMs, and a power-law crater SFD preset (`lunar_sfd`) into unquantized MuJoCo binary `float32` `.bin` heightfields (`< 1e-4 m` vertical error).

Per-step altitude and foot-clearance queries use `_HFieldSampler`, reproducing MuJoCo's triangle split identically (`< 1e-11 m` vs `mj_ray`) without calling `mj_forward` per step.

## 3. Lander

- Mass: `1,000.000 kg` subtree (`590 kg` bus, `200 kg` tank, `50 kg` engine, `4 × 30 kg` struts, `4 × 10 kg` feet), inertia derived from geoms.
- Gravity: `-1.62 m/s^2`; timestep `0.002 s`.
- Legs: 4 independent slide joints (`axis="0 0 1"`, `0.8 m` stroke, `3,000 N/m` stiffness, `1,200 N·s/m` damping; parked flat sag `0.113 m`). Adjacent feet are `4.0 m` apart.
- Strut load readout (`get_strut_forces()`):
  - **Published `v0.4.0` definition:** `abs(qfrc_passive[adr] + qfrc_constraint[adr])` (`6.0–23.4 kN`, included ground contact solver impulses).
  - **New post-`v0.4.0` definition (`BLOCKING-3` fix):** sums passive spring-damper force with compressive upper-stop `mjCNSTR_LIMIT_JOINT` reactions only via `mj_mulJacTVec`, excluding `mjCNSTR_CONTACT_*` contact impulses and airborne lower-stop tension (`1.68–6.11 kN`, mean `3.73 kN`).
- Engine: `5,000 N` max vertical actuator (`vz_target(agl) = -sqrt(v_td^2 + 2*a*agl)` below `25 m` AGL, feed-forward + PD, ramping to zero over `0.2 s` after `>= 3` feet contact).
- Opt-in isolated physics variants (`physics_variants.py`): engine-bell contact geometry (`contype=1`), active 3-axis attitude + horizontal-velocity RCS damping (`2.8%` failure), and irreversible crushable honeycomb struts (`k_e = 10,000 N/m`, `1,800 N` crush plateau—deliberately below the baseline legs' `~3.73 kN` nominal operating load, causing `84` bottom-outs and `49.2%` failure as a crush-threshold sensitivity test rather than a drop-in improvement).

## 4. Monte Carlo & Validation

Published `v0.4.0` (`docs/summary_stats.json`, `figures/optimal_landing_zones.png`) used `GRID_MARGIN = 15 m` (`15–112 m` spawn box, `97 × 97 m`; `19.0%` failed: `405` landed, `91` tipped, `4` timeout).

In the **new post-`v0.4.0` campaign** (`docs/campaign_v05/`), `GRID_MARGIN = 25 m` narrows the spawn box to `[25, 102]^2` m (`77 × 77 m`), preventing ~22 m horizontal drifts (`vx, vy` in `±2.3 m/s`) from exiting `[0, 127] m` (`0/2,000` out-of-world touchdowns across seeds `42, 7, 123, 2026`). Each trial draws initial tilt (`0–2°`), spin (`±0.02 rad/s`), friction multiplier (`0.7–1.3`), and touchdown speed target (`1.0–2.3 m/s`), logging all draws and pre-impact kinematics to CSV.

Safe landing in the new campaign requires engine cutoff finished, `>= 2` feet carrying `>= 80%` lunar weight (`1,296 N`), and quiet linear (`|vz| < 0.02`, `|vx|, |vy| < 0.05 m/s`) / angular (`< 0.05 rad/s`) velocities for `150` consecutive steps (`0.3 s`), eliminating false timeouts on two-diagonal-foot static rests (`422` landed, `78` tipped, `0` timeout, `15.6%` failed). Failures occur on tilt `> 15°`, strut force `> 50 kN`, stroke `>= 0.8 m`, or smoothed body acceleration `> 10 g`.

Spatial fields use Nadaraya-Watson kernel regression with `mode="constant", cval=0.0` boundaries (avoiding border-reflection inflation) masked at `effective_n >= 5.0`. For touchdown failure maps (`failure_map.py`, `[0, 127] m` full terrain), conservative Beta-binomial 95% upper confidence bounds and bootstrap / cross-seed Jaccard IoU (`<5%` safe, `>25%` hazard) serve as a **spatial stability check** alongside historical `v0.4.0` (`55.0 m` spread, `97 m` box); neither the force-map argmin `(91.55, 35.83) m` nor the UCB argmin `(70.84, 75.31) m` is treated as a recommended landing site. Nested L2 logistic regression (`risk_model.py`) evaluates 5-fold stratified CV ROC-AUC across M1 (approach, where `touchdown_tilt_deg` is attitude at first contact), M2 (terrain), M3 (adding terrain lifts pooled AUC `0.728 -> 0.852`, `+0.124`), and M4 (adding `upslope_vel_mps = v_h · grad H` adds `+0.002` to `0.854`), with `touchdown_local_roughness_m` carrying the terrain effect while conditional `touchdown_slope_deg` flips sign (`OR < 1`).
