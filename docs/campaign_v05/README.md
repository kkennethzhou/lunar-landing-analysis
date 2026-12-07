# Post-v0.4.0 New Nominal Campaign (`25–102 m` spawn box, BLOCKING-3 strut forces)

This directory archives the new 500-trial (`seed = 42`) nominal campaign run
after `v0.4.0`. It is **separate from** the restored `v0.4.0` baseline artifacts
in [`docs/summary_stats.json`](../summary_stats.json) and
[`figures/optimal_landing_zones.png`](../../figures/optimal_landing_zones.png), or the archived
`v0.4.0`-era OPEN-1 digests in [`docs/campaign_v040_open1/`](../campaign_v040_open1/).

## What changed relative to published `v0.4.0`

| Difference | Published `v0.4.0` baseline | This new post-`v0.4.0` campaign |
|---|---|---|
| Spawn window | `15–112 m` (`97 × 97 m`, `GRID_MARGIN = 15 m`) | **`25–102 m` (`77 × 77 m`, `GRID_MARGIN = 25 m`)** |
| Strut-force definition | `abs(qfrc_passive + qfrc_constraint)` (`6.0–23.4 kN`, solver contact-spike artifact) | **`BLOCKING-3`: passive + upper `mjCNSTR_LIMIT_JOINT` only (`1.68–6.11 kN`, mean `3.73 kN`)** |
| Settle detector | `>= 3` individual feet `> 1.0 N` (`4` false timeouts) | **`thrust_off` + `>= 2` feet >= 80% weight (`0` timeouts)** |
| KDE boundary handling | `gaussian_filter(..., mode="reflect")` | **`mode="constant", cval=0.0`** |
| Outcomes (`n = 500`) | `405` landed, `91` tipped, `4` timeout (**`19.0%` failed**) | **`422` landed, `78` tipped, `0` timeout (`15.6%` failed)** |
| Max leg stroke | `0.797 m` (`0` bottom-outs) | **`0.7558 m` (`0` bottom-outs)** |
| Force vs spawn slope | `r = +0.060` (`p = 0.23`) | **`r = +0.004` (`p = 0.93`)** |
| Force vs drift / approach | `r = +0.539` (drift) | **`r = +0.459` (drift), `r = +0.706` (`td_vz_target`), `approach R^2 = 0.715`** |
| Force-map bootstrap 95% spread | `55.0 m` (`97 m` box) | **`46.3 m` (`77 m` box)** |

## Diagnostic note

The force-map global minimum at `(91.55, 35.83) m` in
[`optimal_landing_zones.png`](optimal_landing_zones.png) is a **noise diagnostic,
not a recommended landing site**: the terrain-signal check fails (`r = +0.004`),
controlling for approach leaves `r = +0.015`, the density-confound check is
`INCONCLUSIVE` (`45.0 m`), and bootstrap resamples scatter over a `46.3 m` radius.
Issue #3 remains open.

Files:
- [`summary_stats.json`](summary_stats.json)
- [`optimal_landing_zones.png`](optimal_landing_zones.png)
