"""Check prepared scene/frame selections against the submitted run records.

Reads JSON and filenames only; no model imports or experimental evaluation.
"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--b-data', type=Path, required=True)
    parser.add_argument('--scene-data', type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    expected = json.loads((repo / 'configs/reported_runs.json').read_text())
    for split in ('train', 'val'):
        actual = sorted(p.stem for p in (args.b_data / 'segmentation' / split).glob('*.npz'))
        if actual != sorted(expected['part_b'][split + '_scenes']):
            parser.error(f'B {split} scene IDs differ from the reported selection')
    classes = (args.b_data / 'segmentation/classes.txt').read_text().splitlines()
    if [name.strip() for name in classes if name.strip()] != expected['part_b']['class_names']:
        parser.error('B class order differs from the reported top-100 order')
    preparation = json.loads((args.b_data / 'preparation.json').read_text())
    recorded = json.loads((repo / 'configs/segmentation_preparation.json').read_text())
    for key in ('seed', 'max_points_per_scene', 'feature_mode', 'excluded_scenes', 'scenes'):
        if preparation[key] != recorded[key]:
            parser.error(f'B preparation differs: {key}')
    scene = json.loads((args.scene_data / 'eval_scene/cameras.json').read_text())
    for key in ('train', 'test', 'width', 'height'):
        if scene[key] != expected['scene_export'][key]:
            parser.error(f'Evaluation scene differs: {key}')
    scene_meta = json.loads((args.scene_data / 'scene_preparation.json').read_text())
    if scene_meta.get('scene_id') != expected['scene_id']:
        parser.error('Evaluation scene ID differs')
    if scene_meta.get('pose_convention') != 'opencv':
        parser.error('Expected an OpenCV pose export; inspect old export corrections')
    for count, names in expected['d_views'].items():
        # Same evenly spaced index rule as lab1.feedforward.main, without numpy.
        last = len(scene['train']) - 1
        selected = [scene['train'][int(i * last / (int(count) - 1))]
                    for i in range(int(count))]
        if selected != names:
            parser.error(f'{count}-view selection differs from the reported VGGT input')
    print('Prepared B scenes/classes/counts and C/D/E frame selections match the report records.')
    print('Metadata check only: file contents, camera alignment and model results were not evaluated.')


if __name__ == '__main__':
    main()
