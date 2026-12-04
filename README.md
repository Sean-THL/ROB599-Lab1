# ROB 498/599 — Lab 1

Compare segmentation, 3D Gaussian splatting, VGGT and TSDF for collision checking.

**Data:** ScanNet++; 20 training / 10 validation scenes for B, top-100 classes,
XYZ features, 200,000 sampled points per scene. **Evaluation:** a08dda47a8,
excluded from B; 16 common input views for C/D/E, 25 held-out views for C.
**Hardware:** RTX 4090, 24 GB VRAM. **Seed:** 42; one trial per setting.

## Setup and data

```bash
conda env create -f environment.yml
conda activate rob498
python -m pip install -e .
```

Scene export needs FFmpeg/FFprobe; gsplat compilation needs a CUDA toolkit.
Access the authorized ScanNet++ copy and prepare the data using the exact
[preparation commands](docs/REPRODUCTION.md#dataset-access-and-preparation).
That guide also explains camera conventions and verifies scene/frame selections.
Raw datasets, checkpoints and large clouds are excluded from the ZIP.

Set paths after preparation; use a new results directory:

```bash
export B_DATA="$HOME/ROB599/data/scannetpp100_small"
export SCENE_DATA="$HOME/ROB599/data/scannetpp_a08dda47a8_cv"
export RUN_ROOT="$HOME/ROB599/results/reproduce_lab1_seed42"
```

## Reproduce the experiments

Run from the repository root, in this order. Commands use the recorded defaults;
full parameter settings and measurement definitions are in
[the reproduction guide](docs/REPRODUCTION.md).

```bash
# B: independent models at 2, 5 and 10 cm; B1/B2/B3 tables and plots.
for size in 0.02 0.05 0.10; do
  python -u -m lab1.part_b --data "$B_DATA" \
    --out "$RUN_ROOT/scannetpp100_seed42" --features xyz \
    --voxel-size "$size" --epochs 50 --seed 42 || break
done
python scripts/summarize_part_b.py --runs "$RUN_ROOT/scannetpp100_seed42" \
  --task-classes wall floor ceiling table door cabinet chair sofa bed

# D: RGB-only VGGT, then camera alignment and geometry evaluation.
for views in 4 8 12 16; do
  python -u -m lab1.feedforward --data "$SCENE_DATA" \
    --out "$RUN_ROOT/d_${views}views" --n-views "$views" \
    --evaluate --recon-threshold 0.05 --seed 42 || break
done

# C: fit both budgets using D's exact 16 training frames.
for steps in 100 10000; do
  python -u -m lab1.splatting --data "$SCENE_DATA" \
    --views-from "$RUN_ROOT/d_16views/predictions.npz" \
    --out "$RUN_ROOT/c_16views_${steps}steps" --iterations "$steps" \
    --evaluate --geometry --opacity-threshold 0.1 --seed 42 || break
done

# E: common collision queries, followed by the opacity sensitivity study.
python -u -m lab1.part_e --data "$SCENE_DATA" \
  --b-run "$RUN_ROOT/scannetpp100_seed42/voxel_5cm" \
  --c-run "$RUN_ROOT/c_16views_10000steps" --d-run "$RUN_ROOT/d_16views" \
  --out "$RUN_ROOT/part_e_seed42" --robot-radius 0.15 --seed 42
python scripts/sweep_splat_opacity.py --e-run "$RUN_ROOT/part_e_seed42" \
  --c-run "$RUN_ROOT/c_16views_10000steps" \
  --out "$RUN_ROOT/part_e_opacity_sweep" --thresholds 0.1 0.3 0.5
```

## Results and submission

- `configs/`: exact scene/frame selections, class order and preparation settings.
- `evidence/`: original B–E metrics, histories, manifests and selected figures;
  see its [index](evidence/README.md) for the source of each reported result.
- [Reproduction guide](docs/REPRODUCTION.md#recreating-tables-and-figures): figure
  commands, timing definitions, limitations and omitted large-file inputs.

Results describe the sampled subset and one evaluation scene. CUDA and timing
variation can change repeated measurements. VGGT scale is GT-assisted.

Package the code with `python scripts/package_submission.py --out ../submission/ROB599_Lab1_Code.zip`
(use a new filename if it exists). Submit the report PDF separately.

You can also run the B–E commands above with
`bash scripts/reproduce_report.sh` after preparing the data.

## AI assistance

OpenAI Codex/ChatGPT substantially assisted with B–E implementations, data
preparation, camera/depth debugging, evaluation integration, plots, documentation,
packaging, and report explanations/LaTeX/layout. I ran the experiments and am
responsible for understanding the submitted code and results. The supplied
course utilities and evaluation harness are retained separately from my
implementations. No tests or experiments were rerun during submission packaging.
