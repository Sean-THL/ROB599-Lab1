#!/usr/bin/env bash
# Run B-D-C-E on prepared ScanNet++ data; all output folders must be new.
set -euo pipefail
cd "$(dirname "$0")/.."
export B_DATA="${B_DATA:-$HOME/ROB599/data/scannetpp100_small}"
export SCENE_DATA="${SCENE_DATA:-$HOME/ROB599/data/scannetpp_a08dda47a8_cv}"
export RUN_ROOT="${RUN_ROOT:-$HOME/ROB599/results/reproduce_lab1_seed42}"

# B: independent models at 2, 5 and 10 cm; B1/B2/B3 tables and plots.
for size in 0.02 0.05 0.10; do
  python -u -m lab1.part_b --data "$B_DATA" \
    --out "$RUN_ROOT/scannetpp100_seed42" --features xyz \
    --voxel-size "$size" --epochs 50 --seed 42
done
python scripts/summarize_part_b.py --runs "$RUN_ROOT/scannetpp100_seed42" \
  --task-classes wall floor ceiling table door cabinet chair sofa bed

# D: RGB-only VGGT, then camera alignment and geometry evaluation.
for views in 4 8 12 16; do
  python -u -m lab1.feedforward --data "$SCENE_DATA" \
    --out "$RUN_ROOT/d_${views}views" --n-views "$views" \
    --evaluate --recon-threshold 0.05 --seed 42
done

# C: fit both budgets using D's exact 16 training frames.
for steps in 100 10000; do
  python -u -m lab1.splatting --data "$SCENE_DATA" \
    --views-from "$RUN_ROOT/d_16views/predictions.npz" \
    --out "$RUN_ROOT/c_16views_${steps}steps" --iterations "$steps" \
    --evaluate --geometry --opacity-threshold 0.1 --seed 42
done

# E: common collision queries, followed by the opacity sensitivity study.
python -u -m lab1.part_e --data "$SCENE_DATA" \
  --b-run "$RUN_ROOT/scannetpp100_seed42/voxel_5cm" \
  --c-run "$RUN_ROOT/c_16views_10000steps" --d-run "$RUN_ROOT/d_16views" \
  --out "$RUN_ROOT/part_e_seed42" --robot-radius 0.15 --seed 42
python scripts/sweep_splat_opacity.py --e-run "$RUN_ROOT/part_e_seed42" \
  --c-run "$RUN_ROOT/c_16views_10000steps" \
  --out "$RUN_ROOT/part_e_opacity_sweep" --thresholds 0.1 0.3 0.5
