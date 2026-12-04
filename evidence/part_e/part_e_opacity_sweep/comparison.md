**Splat opacity sensitivity**

| Opacity cutoff | Retained Gaussians | Missed collisions % | False alarms % | Geometry F-score % | Query ms | Query memory MiB |
|---|---|---|---|---|---|---|
| 0.1 | 19363 | 9.5109 | 51.3449 | 22.9066 | 0.6797 | 1.7727 |
| 0.3 | 1496 | 66.712 | 6.6456 | 6.1998 | 0.0582 | 0.137 |
| 0.5 | 89 | 95.1087 | 0.2373 | 0.6601 | 0.009 | 0.0081 |

_Conditions: scannetpp_a08dda47a8_cv; 16 views; same 2000 queries; radius=0.15 m; seed=42; no refitting; CPU query timing best of 3_

Only opacity cutoff varies; the same floater-filter procedure is reapplied. This is evaluation-set sensitivity, not an independently validated threshold selection.
