**Part E collision comparison**

| Representation | Geometry F-score | Query memory MiB | Build/load s | Query ms | False-negative rate | False-positive rate |
|---|---|---|---|---|---|---|
| segmentation | 0.4832 | 1.0401 | 2.2556 | 0.0021 | 0.144 | 0.1464 |
| 3dgs | 0.2291 | 1.7727 | 0.0996 | 0.4467 | 0.0951 | 0.5134 |
| vggt | 0.638 | 135.1484 | 0.7962 | 0.0789 | 0.0856 | 0.2318 |
| tsdf | 0.5321 | 39.5029 | 0.1676 | 0.0002756 | 0.2188 | 0.106 |

_Conditions: scannetpp_a08dda47a8_cv; 16 common views; 2000 observed queries; radius=0.15 m; seed=42; one trial; CPU occupancy timing best of 3; GPU build=NVIDIA GeForce RTX 4090; geometry threshold=0.05 m_

Build/load time excludes prior B training, C fitting and D inference. Query payload memory excludes training networks and Python wrappers. A lower FN rate alone can reward an overly conservative method: also inspect FP.
