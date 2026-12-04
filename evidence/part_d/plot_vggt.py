"""Recreate the D1 report figure from the user's reported VGGT runs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
with (root / 'vggt_comparison.csv').open(newline='') as handle:
    rows = list(csv.DictReader(handle))
views = [int(row['n_views']) for row in rows]
runtime = [float(row['runtime_s']) for row in rows]
memory = [float(row['peak_gpu_mib']) / 1024 for row in rows]

plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42})
fig, axes = plt.subplots(1, 2, figsize=(10, 4.7))
for axis, values, color, title, ylabel, limit in zip(
        axes, [runtime, memory], ['#2563a6', '#c46a16'],
        ['Reconstruction runtime', 'Peak allocated GPU memory'],
        ['Time (seconds)', 'GPU memory (GiB)'], [1.7, 10]):
    axis.plot(views, values, marker='o', linewidth=2, color=color)
    axis.set(title=title, xlabel='Number of input views', ylabel=ylabel,
             xticks=views, xlim=(3, 17), ylim=(0, limit))
    axis.grid(axis='y', alpha=0.25)
    for x, y in zip(views, values):
        axis.annotate(f'{y:.3f}' if axis is axes[0] else f'{y:.2f}',
                      (x, y), xytext=(0, 9), textcoords='offset points',
                      ha='center', fontsize=10)
fig.suptitle('VGGT on ScanNet++ a08dda47a8 | NVIDIA RTX 4090', fontsize=13)
fig.text(0.5, 0.055, 'One run per view count; uniformly spaced training frames; selections are not nested.',
         ha='center', fontsize=9)
fig.text(0.5, 0.018, 'Time excludes weight loading and D2/D3 evaluation. Memory includes model weights; PyTorch allocation only.',
         ha='center', fontsize=8)
fig.tight_layout(rect=(0, 0.10, 1, 0.95))
fig.savefig(root / 'vggt_scaling.png', dpi=200)
fig.savefig(root / 'vggt_scaling.pdf')
plt.close(fig)
print(root / 'vggt_scaling.png')
print(root / 'vggt_scaling.pdf')
