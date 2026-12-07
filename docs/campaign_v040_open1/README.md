# Archived `v0.4.0`-Era OPEN-1 Digests (`15–112 m` spawn box, pre-BLOCKING-3)

This directory preserves the verbatim `v0.4.0`-era OPEN-1 digests from git commit `3f194d0` (`docs/open1/*.json`) alongside the restored `v0.4.0` baseline in [`docs/summary_stats.json`](../summary_stats.json) and [`figures/optimal_landing_zones.png`](../../figures/optimal_landing_zones.png), so the original `19.0% / 43.2% / 6.4%` OPEN-1 record remains directly browsable without digging through git history.

For the new post-`v0.4.0` campaign (`25–102 m` spawn box, BLOCKING-3 physical DOF strut forces, 2-foot static settle detection), see [`docs/campaign_v05/`](../campaign_v05/) and [`docs/open1/`](../open1/).

## Summary (`500` trials per campaign)

| Campaign / Seed | Fail % | Bottom-outs (`0.8 m`) | Force vs TD slope | Failed vs spawn slope | Failed vs TD slope |
|---|---:|---:|---:|---:|---:|
| `nominal-remeasure` (`seed=42`) | 19.0 | 0 (`0.797 m`) | -0.043 | +0.099 | **+0.268** |
| `harsh` (`seed=42`) | 43.2 | 1 (`0.8002 m`) | -0.045 | +0.192 | **+0.406** |
| `low-drift` (`seed=42`) | 6.4 | 0 (`0.6436 m`) | +0.079 | **+0.545** | **+0.632** |
| `seed=7` (`nominal`) | 18.0 | 1 (`0.802 m`) | +0.068 | +0.004 | **+0.517** |
| `seed=123` (`nominal`) | 16.4 | 1 (`0.8002 m`) | -0.106 | +0.096 | **+0.415** |
| `seed=2026` (`nominal`) | 19.6 | 0 (`0.751 m`) | +0.032 | +0.083 | **+0.336** |

Files (verbatim from `git show 3f194d0:docs/open1/<file>`):
- [`report.json`](report.json)
- [`nominal_remeasure.json`](nominal_remeasure.json)
- [`harsh.json`](harsh.json)
- [`low_drift.json`](low_drift.json)
- [`seed_check.json`](seed_check.json)
