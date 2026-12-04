"""Opacity sensitivity on SAVED Part E queries, without retraining any model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab1.downstream import SplatOccupancy, evaluate_representations
from lab1.splatting import load_splats
from lab1.part_b import save_json
from rob498.metrics import accuracy_completeness
from rob498.report import Table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--e-run', type=Path, required=True, help='Original Part E result folder')
    parser.add_argument('--c-run', type=Path, help='Override location of the SAME original C fit')
    parser.add_argument('--out', type=Path, required=True, help='NEW output directory')
    parser.add_argument('--thresholds', nargs='+', type=float, default=[0.1, 0.3, 0.5])
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Output exists; choose a new --out')
    if not args.thresholds or any(not np.isfinite(t) or not 0 <= t <= 1 for t in args.thresholds):
        parser.error('Thresholds must be finite and between 0 and 1')
    original = json.loads((args.e_run / 'manifest.json').read_text())
    params = original['params']
    baseline_threshold = float(params['opacity_threshold'])
    thresholds = sorted(set([baseline_threshold, *args.thresholds]))
    c_run = args.c_run or Path(params['c_run'])
    c_params = json.loads((c_run / 'manifest.json').read_text())['params']
    if c_params['data_root'] != params['data'] or set(c_params['training_views']) != set(params['view_ids']):
        parser.error('C fit must use the SAME corrected scene and input views as the original E run')
    with np.load(args.e_run / 'query_ground_truth.npz', allow_pickle=False) as saved:
        points, gt = saved['points'], saved['occupied']
        radius = float(saved['robot_radius_m'])
    if not np.isclose(radius, params['robot_radius']):
        parser.error('Saved query radius differs from the original manifest')
    with np.load(args.e_run / 'query_predictions.npz', allow_pickle=False) as saved:
        original_prediction = saved['3dgs']
    with np.load(args.e_run / 'gt_samples.npz', allow_pickle=False) as saved:
        gt_points = saved['points']
    model = load_splats(c_run / 'splats.npz')

    # Check the original baseline FIRST: prevents comparing against another fit.
    baseline_query = SplatOccupancy(model, radius, opacity_threshold=baseline_threshold)
    if not np.array_equal(baseline_query.is_occupied(points), original_prediction):
        raise ValueError('Baseline predictions differ from saved E: check model and filter settings before sweeping')
    args.out.mkdir(parents=True)
    conditions = {
        'original_e_run': str(args.e_run.resolve()), 'c_run': str(c_run.resolve()),
        'thresholds': thresholds, 'baseline_threshold': baseline_threshold,
        'robot_radius_m': radius, 'n_queries': len(points), 'seed': params['seed'],
        'view_ids': params['view_ids'], 'scene': params['data'],
        'max_scale_m': 0.5, 'k_neighbors': 8, 'max_neighbor_dist_m': 0.3,
        'filter_order': 'opacity/scale filter, then recompute neighbour filter among survivors',
        'scope': 'post-hoc sensitivity on the SAME saved evaluation queries; no independent tuning/validation split',
        'baseline_predictions_match': True,
    }
    save_json(args.out / 'conditions.json', conditions)
    table = Table('Splat opacity sensitivity',
                  ['Opacity cutoff', 'Retained Gaussians', 'Missed collisions %',
                   'False alarms %', 'Geometry F-score %', 'Query ms', 'Query memory MiB'])
    rows = []
    for threshold in thresholds:
        query = baseline_query if threshold == baseline_threshold else SplatOccupancy(
            model, radius, opacity_threshold=threshold)
        metrics = evaluate_representations([query], points, gt)['3dgs']
        prediction = query.is_occupied(points)
        geometry = (accuracy_completeness(query.means, gt_points,
                                         threshold=params['recon_threshold']).summary()
                    if len(query.means) else None)
        metrics.update(opacity_threshold=threshold, retained_gaussians=len(query.means),
                       geometry=geometry)
        rows.append(metrics)
        np.savez_compressed(args.out / f'predictions_opacity_{threshold:g}.npz',
                            occupied=prediction)
        table.add_row([threshold, len(query.means), 100 * metrics['false_negative_rate'],
                       100 * metrics['false_positive_rate'],
                       100 * geometry['f_score'] if geometry else None,
                       metrics['query_latency_ms'], metrics['memory_mb']])
        save_json(args.out / 'metrics.json', rows)
        print(f"Opacity > {threshold:g}: {len(query.means)} Gaussians | "
              f"FN {100 * metrics['false_negative_rate']:.2f}% | "
              f"FP {100 * metrics['false_positive_rate']:.2f}%", flush=True)
    table.conditions = (f"{Path(params['data']).name}; {len(params['view_ids'])} views; "
                        f"same {len(points)} queries; radius={radius} m; seed={params['seed']}; "
                        'no refitting; CPU query timing best of 3')
    table.notes = ('Only opacity cutoff varies; the same floater-filter procedure is reapplied. '
                   'This is evaluation-set sensitivity, not an independently validated threshold selection.')
    (args.out / 'comparison.md').write_text(table.to_markdown() + '\n')
    table.to_csv(args.out / 'comparison.csv')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = [row['opacity_threshold'] for row in rows]
    axes[0].plot(x, [100 * row['false_negative_rate'] for row in rows], 'o-',
                 color='#c43c39', label='Missed collisions')
    axes[0].plot(x, [100 * row['false_positive_rate'] for row in rows], 'o-',
                 color='#2868ad', label='False alarms')
    axes[0].set_ylabel('Rate (%)')
    axes[0].legend()
    axes[1].plot(x, [row['retained_gaussians'] for row in rows], 'o-', color='#388477')
    axes[1].set_ylabel('Retained Gaussians')
    for axis in axes:
        axis.set_xlabel('Opacity cutoff (keep opacity > cutoff)')
        axis.set_xticks(x)
        axis.grid(alpha=0.25)
    fig.suptitle('Opacity sensitivity | same fitted model, robot radius and saved queries')
    fig.tight_layout()
    fig.savefig(args.out / 'opacity_sensitivity.png', dpi=180)
    fig.savefig(args.out / 'opacity_sensitivity.pdf')
    plt.close(fig)
    print(table.to_markdown(), flush=True)
    print(f'Saved sensitivity results to {args.out.resolve()}', flush=True)


if __name__ == '__main__':
    main()
