"""Assemble measured images without changing their pixels or appearance."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

out = Path(__file__).resolve().parent
root = out.parent
frame = 'frame_010250'
short = root / 'scannetpp_c_16views_100steps'
long = root / 'scannetpp_c_16views'
short_steps = json.loads((short / 'manifest.json').read_text())['params']['iterations']
long_steps = json.loads((long / 'manifest.json').read_text())['params']['iterations']
reference = plt.imread(long / 'rendering/reference' / f'{frame}.png')
short_reference = plt.imread(short / 'rendering/reference' / f'{frame}.png')
if not np.array_equal(reference, short_reference):
    raise ValueError('The two runs do not share identical reference pixels')
images = [reference,
          plt.imread(short / 'rendering/rendered' / f'{frame}.png'),
          plt.imread(long / 'rendering/rendered' / f'{frame}.png')]
if len({image.shape for image in images}) != 1:
    raise ValueError('Panel image shapes differ')
plt.rcParams['pdf.fonttype'] = 42
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for axis, picture, title in zip(axes, images,
                               ['Ground-truth RGB', f'{short_steps:,} iterations', f'{long_steps:,} iterations']):
    axis.imshow(picture, interpolation='none')
    axis.set_title(title, fontsize=15, pad=10)
    axis.axis('off')
fig.subplots_adjust(left=0, right=1, bottom=0, top=0.90, wspace=0.015)
for extension in ['png', 'pdf']:
    path = out / f'{frame}_gt_100_10000.{extension}'
    fig.savefig(path, dpi=200, bbox_inches='tight', pad_inches=0.04)
    print(path)
plt.close(fig)
