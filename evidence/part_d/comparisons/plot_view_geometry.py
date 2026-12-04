"""Compare SAVED aligned VGGT geometry; no inference or evaluation reruns."""
from pathlib import Path
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

out = Path(__file__).resolve().parent
root = out.parent
runs = [root / 'd1_20261127_160928_478917', root / 'd1_20261127_161148_288738']
rng = np.random.default_rng(42)
panels = []
metrics = []
all_bounds = []
for run in runs:
    with np.load(run / 'predictions.npz', allow_pickle=False) as saved:
        raw = saved['points']
        count = int(saved['n_views'])
    S = np.load(run / 'sim3.npy', allow_pickle=False)
    world = raw @ S[:3, :3].T + S[:3, 3]
    with np.load(run / 'geometry_distances.npz', allow_pickle=False) as saved:
        errors = saved['dist_pred_to_gt']
    with np.load(run / 'gt_samples.npz', allow_pickle=False) as saved:
        gt = saved['points']
    if panels and not np.array_equal(gt, reference):
        raise ValueError('Runs use different ground-truth samples')
    reference = gt
    indices = rng.choice(len(world), min(50000, len(world)), replace=False)
    panels.append((count, world[indices], errors[indices]))
    metrics.append(json.loads((run / 'geometry_metrics.json').read_text()))
    all_bounds.extend([world.min(0), world.max(0)])
all_bounds.extend([reference.min(0), reference.max(0)])
lo = np.min(all_bounds, axis=0) - 0.15
hi = np.max(all_bounds, axis=0) + 0.15
reference = reference[rng.choice(len(reference), min(50000, len(reference)), replace=False)]

plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42})
fig, axes = plt.subplots(2, 3, figsize=(12, 7))
norm = Normalize(0, 0.15)
cmap = plt.get_cmap('RdYlBu_r')
for row, (a, b) in enumerate([(0, 1), (0, 2)]):
    axes[row, 0].scatter(reference[:, a], reference[:, b], s=0.5, c='#999999', rasterized=True)
    for col, (_, points, errors) in enumerate(panels, start=1):
        axes[row, col].scatter(points[:, a], points[:, b], c=errors, s=0.5,
                               cmap=cmap, norm=norm, rasterized=True)
    for axis in axes[row]:
        axis.set(xlim=(lo[a], hi[a]), ylim=(lo[b], hi[b]),
                 xlabel='xyz'[a] + ' (m)', ylabel='xyz'[b] + ' (m)')
        axis.set_aspect('equal', adjustable='box')
        axis.grid(alpha=0.15)
axes[0, 0].set_title('Ground-truth mesh samples')
for col, ((views, _, _), result) in enumerate(zip(panels, metrics), start=1):
    axes[0, col].set_title(f'{views} views | F-score {100 * result["f_score"]:.2f}%')
fig.suptitle('VGGT geometry: 4 versus 16 views\nScanNet++ a08dda47a8 | camera-derived Sim(3) alignment', fontsize=14)
fig.subplots_adjust(left=0.055, right=0.985, bottom=0.23, top=0.85, wspace=0.25, hspace=0.33)
color_axis = fig.add_axes([0.43, 0.12, 0.48, 0.022])
bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=color_axis, orientation='horizontal')
bar.set_ticks([0, 0.05, 0.10, 0.15])
bar.set_ticklabels(['0', '0.05', '0.10', '0.15+'])
bar.set_label('Predicted-point-to-GT error (m); colours capped at 0.15 m', fontsize=9)
fig.text(0.5, 0.015, 'Same axes and 50,000 displayed points per panel. Top: XY; bottom: XZ.\n'
         'Geometry scores use full clouds at a 5 cm threshold. View selections are evenly spaced, not nested.',
         ha='center', fontsize=9)
for suffix in ['png', 'pdf']:
    path = out / f'vggt_4_vs_16_geometry.{suffix}'
    fig.savefig(path, dpi=200)
    print(path)
plt.close(fig)
