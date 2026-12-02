# Failure / tip-risk landing-site map

Isolated follow-up to OPEN-1. Builds a Nadaraya-Watson map of **failure rate
at touchdown**, not peak strut force at spawn. Does **not** close issue #3 and
does **not** change the force–slope `|r| = 0.2` bar or overwrite the published
force map.

## Result (nominal-remeasure, 500 trials, seed 42)

| Quantity | Value |
|---|---|
| Recommended site (min local fail rate) | (15.00, 106.15) m |
| Local failure rate at site | 0.0% |
| Failed vs touchdown slope | r=+0.268, p=1.14e-09 |
| Bootstrap 95% spread | 76.7 m |
| Published force-map bootstrap spread | 55.0 m |
| More stable than force map? | no |
| Tip-only recommended site | (15.00, 106.15) m |
| Tip-only bootstrap 95% spread | 73.8 m |

The failure-based argmin sits near the domain edge with a zero local failure
rate in this campaign, but the bootstrap centroid is far from that point and
the 95% radius (76.7 m) is larger than the published force-map spread
(55.0 m). Failure tracks
touchdown slope; the coordinate itself does not stay put.

Figure: [`failure_tip_risk_zones.png`](failure_tip_risk_zones.png). Digest: [`report.json`](report.json).

## Reproduce

```bash
python -m lunar_lander.open1_campaigns --trials 500 --seed 42 \
  --campaigns nominal-remeasure --output-root output/failure_map_src/open1
python -m lunar_lander.failure_map \
  --csv output/failure_map_src/open1/nominal-remeasure/results.csv
# or smoke: python -m lunar_lander.failure_map --trials 2 --seed 42
```

Live outputs go under `output/failure_map/` (gitignored). Committed digests
stay under `docs/failure_map/`. Published `docs/summary_stats.json` and
`figures/optimal_landing_zones.png` are left alone.
