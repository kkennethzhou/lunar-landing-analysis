# Failure / tip-risk spatial stability check (post-v0.4.0 new campaign)

Isolated follow-up on the **new post-v0.4.0 campaign** (`25–102 m` spawn box,
BLOCKING-3 physical DOF strut forces, 2-foot static settle detection,
`mode="constant"` kernel boundaries), evaluated over the full `127 × 127 m`
touchdown domain (`0` dropped points). Does **not** overwrite restored `v0.4.0`
[`docs/summary_stats.json`](../summary_stats.json) or
[`figures/optimal_landing_zones.png`](../../figures/optimal_landing_zones.png),
and does **not** close issue #3.

The 95% Beta-binomial UCB surface and Jaccard IoU metrics below are reported as
a **spatial stability check**. Neither the raw argmin `(17.87, 67.01) m`
nor the UCB argmin `(70.84, 75.31) m`
is a recommended landing site (UCB bootstrap 95% spread is `42.9 m`,
and 4-seed cross-seed Jaccard IoU is only ~0.10–0.11).

## Result (new post-v0.4.0 nominal-remeasure, 500 trials, seed 42)

| Quantity | Value |
|---|---|
| Raw min fail-rate argmin (diagnostic) | (17.87, 67.01) m (rate 0.0%) |
| 95% UCB argmin (stability check only) | (70.84, 75.31) m (UCB 9.6%, n_eff=19.4) |
| Dropped touchdowns | 0 / 500 |
| Valid mask coverage | 41.9% |
| Failed vs touchdown slope | r=+0.304, p=3.69e-12 |
| Raw bootstrap 95% spread | 68.9 m |
| UCB bootstrap 95% spread | 42.9 m |
| Bootstrap Jaccard IoU | safe(<5%) 0.38 · hazard(>25%) 0.30 |
| Cross-seed IoU (7,42,123,2026) | safe 0.10 · hazard 0.11 |
| Historical v0.4.0 force-map spread (97 m box) | 55.0 m |

Figure: [`failure_tip_risk_zones.png`](failure_tip_risk_zones.png). Digest: [`report.json`](report.json).

## Reproduce

```bash
python -m lunar_lander.open1_campaigns --trials 500 --seed 42 \
  --campaigns nominal-remeasure --workers 4
python -m lunar_lander.failure_map \
  --csv output/open1/nominal-remeasure/results.csv
```

Live outputs go under `output/failure_map/` (gitignored). Committed digests
stay under `docs/failure_map/`. Published `docs/summary_stats.json` and
`figures/optimal_landing_zones.png` are left alone.
