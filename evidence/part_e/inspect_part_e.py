"""Inspect saved E artifacts only: no model inference or experimental reruns."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent / 'part_e_seed42'
metrics = json.loads((root / 'collision_metrics.json').read_text())
manifest = json.loads((root / 'manifest.json').read_text())
with np.load(root / 'query_ground_truth.npz') as data:
    queries, gt = data['points'], data['occupied']
    radius = float(data['robot_radius_m'])
with np.load(root / 'query_predictions.npz') as data:
    predictions = {name: data[name] for name in data.files}
with np.load(root / 'gt_samples.npz') as data:
    gt_surface = data['points']
with np.load(root / 'segmented_sensor.npz') as data:
    sensor, labels = data['points'], data['labels']


def read_surface(name):
    # These uncolored binary XYZ PLYs were written by rob498.io3d.write_ply_points.
    with (root / f'surface_{name}.ply').open('rb') as stream:
        lines = []
        while True:
            line = stream.readline()
            if not line:
                raise ValueError('Truncated PLY header')
            lines.append(line.decode('ascii').strip())
            if lines[-1] == 'end_header':
                break
        if 'format binary_little_endian 1.0' not in lines:
            raise ValueError('Unexpected PLY format')
        properties = [line for line in lines if line.startswith('property ')]
        if properties != ['property float x', 'property float y', 'property float z']:
            raise ValueError('Expected the exported XYZ-only surface')
        count = int(next(line for line in lines if line.startswith('element vertex ')).split()[-1])
        return np.fromfile(stream, dtype='<f4', count=3 * count).reshape(count, 3)


summary = {'n_queries': len(gt), 'gt_collisions': int(gt.sum()),
           'gt_free': int((~gt).sum()), 'robot_radius_m': radius,
           'scope': 'inspection of saved arrays; no model or harness reruns',
           'segmentation': {}, 'tsdf': {}, '3dgs': {}, 'budgets': {}}
all_distances, nearest = cKDTree(sensor).query(queries)
fn = gt & ~predictions['segmentation']
removed_by_classes = fn & (all_distances <= radius)
coverage_misses = fn & (all_distances > radius)
class_names = json.loads((Path(__file__).resolve().parents[1] / 'part_b' /
                          'scannetpp100_seed42' / 'voxel_5cm' / 'run_config.json').read_text())['class_names']
ids, counts = np.unique(labels[nearest[removed_by_classes]], return_counts=True)
summary['segmentation'] = {
    'sensor_points': len(sensor), 'retained_obstacle_points': len(read_surface('segmentation')),
    'false_negatives': int(fn.sum()),
    'fn_with_sensor_point_in_radius_but_excluded_class': int(removed_by_classes.sum()),
    'fn_with_no_sensor_point_in_radius': int(coverage_misses.sum()),
    'nearest_excluded_predicted_classes': {class_names[int(i)]: int(n) for i, n in zip(ids, counts)},
    'interpretation': 'Predicted classes, not GT object identities. Coverage misses can include depth noise and downsampling.',
}

# Reconstruct only the TSDF interpolation quantities from the saved grid for diagnosis.
with np.load(root / 'tsdf_grid.npz') as data:
    tsdf, weights = data['tsdf'], data['weights']
    origin = data['origin']
    voxel, trunc = float(data['voxel_size_m']), float(data['sdf_trunc'])
grid = (queries - origin) / voxel - 0.5
low = np.floor(grid).astype(int)
in_bounds = ((low >= 0) & (low < np.array(tsdf.shape) - 1)).all(axis=1)
rows = np.flatnonzero(in_bounds)
fraction = grid[rows] - low[rows]
known = np.zeros(len(queries), dtype=bool)
valid_corners = np.ones(len(rows), dtype=bool)
field = np.full(len(queries), np.nan)
interpolated = np.zeros(len(rows))
for x in (0, 1):
    for y in (0, 1):
        for z in (0, 1):
            offset = np.array([x, y, z])
            indices = tuple((low[rows] + offset).T)
            coefficient = np.prod(np.where(offset, fraction, 1 - fraction), axis=1)
            interpolated += coefficient * tsdf[indices] * trunc
            valid_corners &= weights[indices] > 0
known[rows] = valid_corners
field[rows] = interpolated
fp = ~gt & predictions['tsdf']
fn = gt & ~predictions['tsdf']
summary['tsdf'] = {
    'grid_shape': list(tsdf.shape), 'voxel_m': voxel,
    'known_queries': int(known.sum()), 'unknown_queries': int((~known).sum()),
    'fp_total': int(fp.sum()), 'fp_in_unknown_space': int((fp & ~known).sum()),
    'fp_in_observed_grid': int((fp & known).sum()),
    'fn_total': int(fn.sum()), 'fn_in_unknown_space': int((fn & ~known).sum()),
    'fn_interpolated_distance_m_percentiles_0_50_100': np.percentile(field[fn], [0, 50, 100]).tolist(),
    'interpretation': 'Misses in known cells show clearance overestimation versus GT; this alone cannot distinguish fusion noise, resolution and sensor error.',
}

centres = read_surface('3dgs')
centre_distance, _ = cKDTree(centres).query(queries)
fp = ~gt & predictions['3dgs']
summary['3dgs'] = {
    'retained_gaussians': len(centres), 'fp_total': int(fp.sum()),
    'fp_with_nearest_retained_centre_beyond_robot_radius': int((fp & (centre_distance > radius)).sum()),
    'fp_centre_distance_m_percentiles_0_50_100': np.percentile(centre_distance[fp], [0, 50, 100]).tolist(),
    'interpretation': 'Flags the contribution of finite ellipsoid extent/inflation compared with a centre-only radius rule, not a new experiment or ground-truth-based filter.',
}
for name, row in metrics.items():
    summary['budgets'][name] = {
        'fp_pass': row['false_positive_rate'] <= manifest['params']['fp_budget'],
        'memory_pass': row['memory_mb'] <= manifest['params']['memory_budget_mib'],
        'latency_pass': row['query_latency_ms'] <= manifest['params']['latency_budget_ms'],
    }
summary['balanced_accuracy'] = {name: row['balanced_accuracy'] for name, row in metrics.items()}
(root / 'inspection.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))

# Visual evidence: identical XY/XZ projections; depth overlap limits interpretation.
rng = np.random.default_rng(42)
visible = gt_surface[rng.choice(len(gt_surface), min(20000, len(gt_surface)), replace=False)]
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
pretty = {'segmentation': 'Segmentation', '3dgs': 'Gaussians', 'vggt': 'VGGT', 'tsdf': 'TSDF'}
for column, name in enumerate(metrics):
    pred = predictions[name]
    for row, (a, b) in enumerate([(0, 1), (0, 2)]):
        axis = axes[row, column]
        axis.scatter(visible[:, a], visible[:, b], s=1, color='lightgray', rasterized=True)
        axis.scatter(queries[~gt & pred, a], queries[~gt & pred, b], s=10, color='#2563b0',
                     alpha=0.7, label=f'False positive ({int((~gt & pred).sum())})')
        axis.scatter(queries[gt & ~pred, a], queries[gt & ~pred, b], s=18, color='#d62728',
                     label=f'Missed collision ({int((gt & ~pred).sum())})')
        axis.set_xlabel('xyz'[a] + ' (m)')
        axis.set_ylabel('xyz'[b] + ' (m)')
        axis.set_aspect('equal', adjustable='box')
        if row == 0:
            axis.set_title(pretty[name])
            axis.legend(fontsize=7, loc='upper right')
fig.suptitle('Part E: query errors against GT mesh samples | same 16 views, 15 cm robot', fontsize=14)
fig.text(0.5, 0.015, 'Gray: GT surface samples. Projections hide depth; use the saved 3D PLYs to identify individual objects.',
         ha='center', fontsize=10)
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
fig.savefig(root / 'collision_error_locations.png', dpi=180)
fig.savefig(root / 'collision_error_locations.pdf')
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
names = list(metrics)
x = np.arange(len(names))
axes[0].bar(x - 0.18, [metrics[n]['false_negative_rate'] * 100 for n in names], 0.36,
            label='Missed collisions (FN)', color='#d34a40')
axes[0].bar(x + 0.18, [metrics[n]['false_positive_rate'] * 100 for n in names], 0.36,
            label='False alarms (FP)', color='#387bb4')
axes[0].axhline(10, color='gray', linestyle='--', linewidth=1, label='Chosen FP limit: 10%')
axes[0].set_ylabel('Rate (%)')
axes[0].set_title('Collision errors: lower is better')
axes[0].legend(fontsize=8)
latency_us = [metrics[n]['query_latency_ms'] * 1000 for n in names]
axes[1].plot(x, latency_us, marker='o', linewidth=2, color='#36877a')
for position, value in zip(x, latency_us):
    axes[1].annotate(f'{value:.3f}', (position, value), xytext=(0, 8),
                     textcoords='offset points', ha='center', fontsize=9)
axes[1].set_ylim(0.15, 1000)
axes[1].set_yscale('log')
axes[1].set_ylabel('CPU latency per query (microseconds; log scale)')
axes[1].set_title('Query latency: best of three batches')
for axis in axes:
    axis.set_xticks(x, [pretty[n] for n in names])
    axis.grid(axis='y', alpha=0.2)
fig.suptitle('Part E | 2,000 fixed queries: 736 collision, 1,264 free | seed 42')
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(root / 'collision_comparison.png', dpi=180)
fig.savefig(root / 'collision_comparison.pdf')
plt.close(fig)
