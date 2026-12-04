# ROB 498/599 Lab 1 — ScanNet++ experiments

This submission compares learned segmentation, 3D Gaussian splatting, VGGT,
and a TSDF baseline for spherical-robot collision checking.

The final experiments use **ScanNet++**, seed **42**, and an **RTX 4090 with
24 GB VRAM**. Part B uses 20 training scenes and 10 validation scenes, capped
at 200,000 sampled points per scene. Parts C–E use scene **a08dda47a8**,
excluded from both B splits. All results are from one trial per setting.

## What is included

- `lab1/`: models, training, reconstruction and collision queries.
- `rob498/`: provided conventions, metrics and reporting utilities.
- `scripts/`: data preparation, summaries, diagnostics and packaging.
- `configs/reported_runs.json`: exact B scene IDs, 100 class names, exported
  train/test frame IDs, and D selections for 4/8/12/16 views.
- `configs/segmentation_preparation.json`: original B preparation record.
- `evidence/`: unchanged saved manifests, configurations, histories, per-class
  tables, C/D/E metrics, and selected report figures. Original machine paths
  and commit IDs remain in these records for provenance.
- `docs/DEVELOPMENT_HISTORY.md`: previous instructions, including superseded
  ScanNet v2 development runs. **Use this README for the final experiments.**

The archive does not include raw datasets, pretrained VGGT weights, B checkpoints,
or large reconstructed clouds. Recreate those with the commands below. Evidence
records document the measured runs; they are not replacement inputs to Part E.
The report PDF is submitted separately.

## Environment

Run from this repository on Linux with an NVIDIA GPU:

```bash
conda env create -f environment.yml
conda activate rob498
python -m pip install -e .
```

FFmpeg and FFprobe must be on PATH for scene preparation. A CUDA toolkit with
`nvcc` is needed for gsplat's first compilation. The environment pins PyTorch
2.5.1, torchvision 0.20.1, Open3D 0.18.0, gsplat 1.5.3, spconv-cu121 2.3.8,
LPIPS 0.1.4, and a VGGT source revision. The saved runs record Python 3.11.18,
NumPy 1.26.4 and, for C metrics, scikit-image 0.26.0. Remaining dependencies
are version ranges, so `environment.yml` is not a complete measured-machine lock.
VGGT and AlexNet/LPIPS weights download on first use.

## Dataset access and preparation

Access ScanNet++ under its terms, or use the authorized course copy on Great
Lakes. Do not redistribute the raw dataset in the code archive. The shared root
contains `segmentation/` and `scannet_plus_plus/metadata/semantic_benchmark/`.
Raw evaluation-scene files needed are iPhone RGB video, measured depth and
`pose_intrinsic_imu.json`, plus `scans/mesh_aligned_0.05.ply`.

Set paths for your machine. Prepared-data and result directories must be new:

```bash
export SHARED_ROOT=/scratch/rob498_rob598s002f26_class_root/rob498_rob598s002f26_class/shared_data
export RAW_SCENE="$HOME/ROB599/raw/scannetpp/a08dda47a8"
export B_DATA="$HOME/ROB599/data/scannetpp100_small"
export SCENE_DATA="$HOME/ROB599/data/scannetpp_a08dda47a8_cv"
export RUN_ROOT="$HOME/ROB599/results/reproduce_lab1_seed42"
```

Prepare B where the shared files are accessible. On Great Lakes, request a CPU
job and use `/home/szlin/mamba_envs/rob498/bin/python` if `python` is not on the
compute node's PATH. Copy the prepared folder to the GPU computer afterwards.

```bash
python scripts/prepare_scannetpp100.py \
  --source "$SHARED_ROOT" --out "$B_DATA" \
  --train-scenes 20 --val-scenes 10 --exclude-scene a08dda47a8 \
  --max-points 200000 --seed 42
```

The script maps raw names through `map_benchmark.csv` to `top100.txt`; other
labels become -100. Source RGB is a class palette and is never used as a feature.
Prepared colors are zero placeholders. Scene-specific random sampling is fixed
before training and applies to validation too. Scores describe this sampled
subset, not the full-resolution benchmark.

Prepare the evaluation scene on the GPU computer:

```bash
python scripts/prepare_scannetpp_scene.py \
  --scene-dir "$RAW_SCENE" --out "$SCENE_DATA" \
  --max-frames 200 --frame-step 10 --test-every 8 \
  --width 640 --height 480 --pose-convention opencv
python scripts/verify_report_selection.py --b-data "$B_DATA" --scene-data "$SCENE_DATA"
```

This exports 175 training and 25 held-out views. It uses measured iPhone depth,
nearest-neighbour depth resampling and aligned camera-to-world OpenCV poses.
GT mesh geometry is used for evaluation, never to generate sensor depth. Old
exports with the extra Y/Z flip must be corrected before use; the current
exporter already uses the corrected convention. The selection check reads only
metadata and refuses a mismatch with the reported scene/frame selections.
Changing the available source scenes can change seeded selection; do not label
a different selection as the original experiment.

## Part B — training and voxel-size comparison

Train the three models independently from scratch:

```bash
for size in 0.02 0.05 0.10; do
  python -u -m lab1.part_b \
    --data "$B_DATA" --out "$RUN_ROOT/scannetpp100_seed42" \
    --features xyz --voxel-size "$size" --epochs 50 \
    --lr 0.001 --weight-decay 0.0001 --patience 10 \
    --channels 32 64 128 256 --seed 42 || break
done
python scripts/summarize_part_b.py \
  --runs "$RUN_ROOT/scannetpp100_seed42" \
  --task-classes wall floor ceiling table door cabinet chair sofa bed
```

This is a compact residual sparse U-Net implemented with spconv, not an exact
MinkUNet34 reproduction. One scene gives one optimizer update. The best
validation-mIoU checkpoint is restored; patience is 10 epochs. Training mIoU
is measured online and validation mIoU at the end of each epoch. No validation
loss was recorded.

The run folders contain `metrics.json`, `per_class_iou.csv`, `history.json`,
`training_curves.png`, checkpoints and exact configs. The summary produces the
B2 mIoU/latency plot and per-class changes, and B3 selected-class IoU. B inference
latency measures only forward time after one warm-up; preprocessing, transfers
and remapping are excluded. Saved B measurements are under
`evidence/part_b/scannetpp100_seed42/`.

## Part D — RGB-only VGGT and alignment

Run D first so the C comparison can use its exact 16 frame IDs:

```bash
for views in 4 8 12 16; do
  python -u -m lab1.feedforward \
    --data "$SCENE_DATA" --out "$RUN_ROOT/d_${views}views" \
    --n-views "$views" --confidence-threshold 0 \
    --evaluate --recon-threshold 0.05 --gt-points 200000 --seed 42 || break
done
```

VGGT uses released `facebook/VGGT-1B` weights and the official resize/centre-crop
loader. Inputs are RGB only. View selections are evenly spaced, not nested.
After inference, one camera-centre Umeyama Sim(3) aligns the predicted cameras
to GT, and the same transform maps geometry to world metres. Scale is
GT-assisted, not an independently metric prediction. ATE is RMS aligned
camera-centre error; rotation error is measured after applying global rotation.

Each folder contains D1 timing/memory in `manifest.json`, D2 errors/scale in
`alignment.json`, D3 in `geometry_metrics.json`, plus aligned clouds and errors.
Timing excludes weight loading and D2/D3 evaluation; peak memory includes
model weights and measures PyTorch allocated CUDA memory. Original saved D
records and the measured scaling CSV are under `evidence/part_d/`.

## Part C — 100 versus 10,000 optimization steps

Use D's 16 selected training views for both fits:

```bash
for steps in 100 10000; do
  python -u -m lab1.splatting \
    --data "$SCENE_DATA" --views-from "$RUN_ROOT/d_16views/predictions.npz" \
    --out "$RUN_ROOT/c_16views_${steps}steps" \
    --iterations "$steps" --max-gaussians 20000 --stride 4 \
    --voxel-size 0.05 --lr 0.001 --seed 42 --log-every 500 \
    --opacity-threshold 0.1 --max-scale-m 0.5 \
    --k-neighbors 8 --max-neighbor-dist-m 0.3 \
    --evaluate --geometry --recon-threshold 0.05 --gt-points 200000 || break
done
```

Training RGB-D initializes 20,000 Gaussians; RGB L1 optimization updates their
position, scale, rotation, opacity and degree-zero SH color. Count is fixed;
there is no densification. C uses measured depth and calibrated cameras.
The 25 held-out RGB images are never used in optimization.

C1 scores average per-view PSNR, SSIM and AlexNet LPIPS over all pixels, without
an opacity mask. C2 keeps opacity > 0.1, longest axis < 0.5 m and mean eight-
neighbour distance <= 0.3 m when enough candidates remain. Extraction outputs
centres, ignoring ellipsoid extent/orientation. C3 reports both directional
distances and F-score at 5 cm against 200,000 seeded GT surface samples.
Outputs are in `rendering/`, `geometry/` and `manifest.json`.

For an optional separate 175-view development fit, omit `--views-from` and use
a new output folder. Those scores must not replace the matched 16-view results.

## Part E — matched collision comparison and opacity sensitivity

```bash
python -u -m lab1.part_e \
  --data "$SCENE_DATA" \
  --b-run "$RUN_ROOT/scannetpp100_seed42/voxel_5cm" \
  --c-run "$RUN_ROOT/c_16views_10000steps" --d-run "$RUN_ROOT/d_16views" \
  --out "$RUN_ROOT/part_e_seed42" \
  --n-queries 2000 --robot-radius 0.15 --seed 42 \
  --opacity-threshold 0.1 --sensor-stride 4 --sensor-voxel 0.05 \
  --tsdf-voxel 0.04 --sdf-trunc 0.3 --recon-threshold 0.05 \
  --obstacle-classes wall floor ceiling table door cabinet chair sofa bed \
  --fp-budget 0.1 --memory-budget-mib 1024 --latency-budget-ms 1.0
python scripts/sweep_splat_opacity.py \
  --e-run "$RUN_ROOT/part_e_seed42" --c-run "$RUN_ROOT/c_16views_10000steps" \
  --out "$RUN_ROOT/part_e_opacity_sweep" --thresholds 0.1 0.3 0.5
```

All representations use the same 16 frames and 2,000 observed queries. GT
collision is unsigned mesh distance <= 0.15 m. All mesh surfaces count.
Segmentation and TSDF use measured depth/cameras; VGGT receives RGB only.
The original supplied sampling and evaluation harness is retained.

- Segmentation keeps predicted obstacle classes, then uses a radius KD-tree.
  Physical objects outside those classes still count as collisions in GT.
- Splats use filtered, oriented ellipsoids inflated by covariance + r²I.
  This is an approximation to robot clearance, not an exact Minkowski sum.
- VGGT uses a KD-tree on Sim(3)-aligned points.
- TSDF uses trilinear signed-distance queries; unknown space is occupied.

`comparison.csv`/`.md` supply the central table, `collision_metrics.json`
contains FN/FP rates, `geometry_fidelity.json` contains common geometry scores,
and the manifest records setup times. `ranking_flips.json`,
`recommendation_evidence.json` and `b3_task_classes.json` support E3/E4 and B3.
The FP/memory/latency budgets are declared experimental choices.

**Query setup time** includes segmentation inference and TSDF fusion. Gaussian
and VGGT query construction reuse saved reconstructions, excluding C fitting
and D inference. Query memory counts resident payload buffers, not networks or
Python wrappers. CPU query latency is best of three batches divided by count.

The opacity sweep reuses the fitted model and saved queries, reapplying the
floater filter. It is post-hoc sensitivity, not independent threshold selection.
The 0.1 baseline was timed again: 0.6797 ms in the sweep versus 0.446720 ms in
the main comparison. The predictions agree exactly; these are separate timing
runs. Exact timings need not reproduce across executions or machines.

## Recreating tables and figures

The B summary command above regenerates learning/ablation tables and plots.
Saved final C, D and E tables are in their `evidence/` subdirectories; decimals
in the report are rounded from these JSON/CSV files.

```bash
# Replot saved D runtime/memory and assemble the saved C RGB comparison:
python evidence/part_d/plot_vggt.py
python evidence/part_c/comparisons/make_iteration_comparison.py
```

The optional `evidence/part_d/comparisons/plot_view_geometry.py` and
`evidence/part_e/inspect_part_e.py` are included with the original figures.
They need large saved NPZ/PLY files omitted from this archive. To rerun them,
copy the regenerated D outputs into the corresponding original run-name folders
under `evidence/part_d/`, and E outputs into `evidence/part_e/part_e_seed42/`.
The original D names and counts are in `configs/reported_runs.json` and the
saved manifests. Never substitute clouds from another scene/export.

## Packaging and verification

```bash
python scripts/package_submission.py --out ../submission/ROB599_Lab1_Code.zip
```

This packages implementation files, dependencies, docs, exact configs and
selected evidence. It excludes `.git`, environments, raw data, checkpoints and
large reconstructed arrays. `ARCHIVE_CONTENTS.json` records each included file's
SHA-256 and size. The packager reads the ZIP back to check file integrity; it
does not run tests, training, inference or evaluation.

The commands describe the saved experimental settings. CUDA operations can be
nondeterministic, and timing/peak allocation depend on the machine and runtime.
The preparation metadata and recorded scene/frame lists allow checking the
data selection before reproducing results. No full-benchmark or multi-seed
claim is made. The final model experiments were run by the student on the remote
4090; preparing this submission did not rerun them.

## Substantial AI assistance

OpenAI Codex/ChatGPT was used substantially for:

- Part B sparse U-Net, model factory, training/evaluation, checkpoint handling,
  voxel ablation, scene/label preparation and reporting scripts.
- ScanNet and ScanNet++ RGB-D exporters, depth decoding, camera-convention
  diagnostics and correction utilities.
- Part C Gaussian initialization, gsplat rendering/optimization, extraction,
  held-out image metrics, geometry evaluation and comparison figures.
- Part D VGGT integration, pose decoding, Sim(3) alignment, geometry evaluation,
  runtime/memory plots and view-count comparisons.
- Part E occupancy implementations, TSDF integration, common-input runner,
  result inspection, opacity sensitivity and reporting utilities.
- Reproduction documentation, submission packaging, and assistance with report
  explanations, LaTeX, tables and figure layout.

The student ran the experiments and is responsible for the submitted code,
reported measurements and explanations. The course-provided `rob498` utilities
and starter evaluation harness are distinct from the implemented algorithms.
Earlier model smoke tests are included as code; no tests were run while
preparing this submission update.
