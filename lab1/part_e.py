"""Part E runner: same scene, input views, query positions and robot radius.

Loads saved B/C/D results; does not retrain B or rerun VGGT. The only network
inference here labels measured sensor points using the trained B checkpoint.
The provided sampling/timing/evaluation/ranking harness is called unchanged.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from lab1.dataset import SegScene, load_eval_scene
from lab1.downstream import (
    TSDFOccupancy, SplatOccupancy, FeedForwardOccupancy, SegmentationOccupancy,
    sample_task_configurations, label_ground_truth_occupancy,
    evaluate_representations, find_ranking_flip,
)
from lab1.feedforward import FeedForwardResult
from lab1.part_b import save_json
from lab1.splatting import load_splats, extract_surface
from rob498.config import RunManifest
from rob498.io3d import write_ply_points
from rob498.metrics import accuracy_completeness
from rob498.report import Table


# A geometric collision task, not a class-specific GT mesh. These nine classes
# are an explicit semantic obstacle proxy; missed/excluded objects still count
# as GT collisions. This limitation is part of the result, not hidden filtering.
DEFAULT_OBSTACLES = ['wall', 'floor', 'ceiling', 'table', 'door',
                     'cabinet', 'chair', 'sofa', 'bed']


def read_json(path):
    return json.loads(Path(path).read_text())


def same_scene(params, scene, data):
    """Check recorded inputs, including cameras, before combining artifacts."""
    if params.get('data_root') != str(data.resolve()):
        raise ValueError('Saved C/D data_root differs from --data; use the corrected SAME scene')
    if 'resolution' in params and params['resolution'] != [scene.width, scene.height]:
        raise ValueError('Saved image resolution differs from this scene')


def segment_sensor_points(points, colors, b_run):
    """Use B's saved voxel size, feature mode and weights; no GT point labels."""
    import torch
    from lab1.segmentation import build_model, _prepare_scene

    if not torch.cuda.is_available():
        raise RuntimeError('Activate rob498 on the NVIDIA computer for segmentation inference')
    config = read_json(b_run / 'run_config.json')
    model = build_model(num_classes=len(config['class_names']),
                        in_channels=config['in_channels'], channels=tuple(config['channels']))
    model.feature_mode = config.get('feature_mode', 'rgb')
    if model.feature_mode != 'xyz':
        raise ValueError('Use the ScanNet++ XYZ-trained checkpoint, not the old ScanNet20 RGB model')
    saved = torch.load(b_run / 'best.pth', map_location='cpu', weights_only=False)
    model.load_state_dict(saved['model_state_dict'])
    model = model.cuda().eval()
    sensor = SegScene('eval_sensor', points, colors, np.full(len(points), -100))
    with torch.inference_mode():
        features, coordinates, inverse, labels = _prepare_scene(
            sensor, config['voxel_size_m'], 'cuda', feature_mode=model.feature_mode)
        logits = model(features, coordinates)
        predictions = logits.argmax(dim=1)[inverse].cpu().numpy()
    torch.cuda.synchronize()
    del model, saved, features, coordinates, inverse, labels, logits
    torch.cuda.empty_cache()
    return predictions


def save_b3(b_run, class_names, obstacle_names, out):
    """Reuse the saved validation per-class IoUs, not labels from the E scene."""
    metrics = read_json(b_run / 'metrics.json')
    indices = [class_names.index(name) for name in obstacle_names]
    values = [metrics['per_class_iou'][index] for index in indices]
    defined = [value for value in values if value is not None and np.isfinite(value)]
    result = {'classes': obstacle_names, 'class_ids': indices, 'per_class_iou': values,
              'subset_miou': float(np.mean(defined)) if defined else None,
              'overall_miou': metrics['miou'], 'source': str(b_run / 'metrics.json'),
              'scope': 'Part B prepared validation subset; absent IoUs excluded from mean'}
    save_json(out / 'b3_task_classes.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--b-run', type=Path, required=True, help='B voxel_5cm directory')
    parser.add_argument('--c-run', type=Path, required=True, help='C directory with splats.npz')
    parser.add_argument('--d-run', type=Path, required=True, help='D directory with predictions.npz and sim3.npy')
    parser.add_argument('--out', type=Path, required=True, help='NEW result directory')
    parser.add_argument('--robot-radius', type=float, default=0.15)
    parser.add_argument('--n-queries', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--opacity-threshold', type=float, default=0.1)
    parser.add_argument('--obstacle-classes', nargs='+', default=DEFAULT_OBSTACLES)
    parser.add_argument('--sensor-stride', type=int, default=4)
    parser.add_argument('--sensor-voxel', type=float, default=0.05)
    parser.add_argument('--tsdf-voxel', type=float, default=0.04)
    parser.add_argument('--sdf-trunc', type=float, default=0.3)
    parser.add_argument('--unknown-free', action='store_true', help='Default TSDF unknown policy is occupied')
    parser.add_argument('--recon-threshold', type=float, default=0.05)
    parser.add_argument('--fp-budget', type=float, default=0.1)
    parser.add_argument('--memory-budget-mib', type=float, default=1024)
    parser.add_argument('--latency-budget-ms', type=float, default=1.0)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error('Output exists; choose a new --out')
    for value in (args.robot_radius, args.opacity_threshold, args.fp_budget):
        if not np.isfinite(value) or value < 0:
            parser.error('Radius/opacity/FP budget must be finite and nonnegative')
    if args.opacity_threshold > 1 or args.fp_budget > 1:
        parser.error('Opacity and FP budget must be at most 1')
    for value in (args.sensor_voxel, args.tsdf_voxel, args.recon_threshold,
                  args.memory_budget_mib, args.latency_budget_ms):
        if not np.isfinite(value) or value <= 0:
            parser.error('Voxel sizes, reconstruction threshold and budgets must be positive')
    if not np.isfinite(args.sdf_trunc) or args.sdf_trunc <= args.robot_radius:
        parser.error('sdf-trunc must exceed robot-radius')
    if args.n_queries < 1 or args.sensor_stride < 1:
        parser.error('n-queries and sensor-stride must be positive')

    # 1. Validate model provenance and common input frames before doing GPU work.
    scene = load_eval_scene(args.data)
    b_config = read_json(args.b_run / 'run_config.json')
    class_names = b_config['class_names']
    obstacle_names = list(args.obstacle_classes)
    if len(set(obstacle_names)) != len(obstacle_names) or not set(obstacle_names) <= set(class_names):
        parser.error('Obstacle classes must be distinct names from B class_names')
    obstacle_ids = [class_names.index(name) for name in obstacle_names]
    c_manifest = read_json(args.c_run / 'manifest.json')
    d_manifest = read_json(args.d_run / 'manifest.json')
    same_scene(c_manifest['params'], scene, args.data)
    same_scene(d_manifest['params'], scene, args.data)
    d_load_start = time.perf_counter()
    with np.load(args.d_run / 'predictions.npz', allow_pickle=False) as saved:
        fields = {name: saved[name] for name in FeedForwardResult.__dataclass_fields__}
    fields['n_views'] = int(fields['n_views'])
    fields['wall_clock_s'] = float(fields['wall_clock_s'])
    fields['peak_gpu_mb'] = float(fields['peak_gpu_mb'])
    d = FeedForwardResult(**fields)
    d_load_s = time.perf_counter() - d_load_start
    names = d.view_ids.tolist()
    if (len(set(names)) != len(names) or not set(names) <= set(scene.train)
            or len(names) != int(d.n_views) or d.poses.shape != (len(names), 4, 4)):
        parser.error('D must contain distinct, matching training view IDs and poses')
    if d_manifest['params'].get('view_ids') != names:
        parser.error('D manifest and prediction view IDs differ')
    c_names = c_manifest['params']['training_views']
    if len(c_names) != len(names) or set(c_names) != set(names):
        parser.error('C/D input views differ. Refit C with --views-from D_RUN/predictions.npz first')
    b_scenes = b_config['train_scenes'] + b_config['val_scenes']
    preparation_path = args.data / 'scene_preparation.json'
    if preparation_path.exists() and read_json(preparation_path).get('scene_id') in b_scenes:
        parser.error('Evaluation scene occurs in B training/validation; fix the scene split')
    d_load_start = time.perf_counter()
    S = np.load(args.d_run / 'sim3.npy', allow_pickle=False)
    d_load_s += time.perf_counter() - d_load_start
    # Check that the transform is still the one estimated for these GT cameras.
    from lab1.feedforward import align_to_ground_truth
    expected = align_to_ground_truth(d.poses, scene.poses(names))['sim3']
    if not np.allclose(S, expected, rtol=1e-5, atol=1e-6):
        parser.error('Saved D Sim(3) does not match the selected scene cameras')

    args.out.mkdir(parents=True)
    manifest = RunManifest(run_name='part_e', seed=args.seed)
    for name, value in vars(args).items():
        manifest.add_param(name, str(value) if isinstance(value, Path) else value)
    manifest.add_param('view_ids', names)
    manifest.add_param('trials', 1)
    manifest.add_param('query_timing_repeats', 3)
    manifest.add_param('task', 'sphere; GT unsigned mesh distance <= robot_radius; every mesh surface counts')
    manifest.add_param('segmentation_policy', 'only explicit predicted obstacle classes retained; other physical objects still count in GT')
    manifest.add_param('memory_scope', 'resident collision payload arrays/tree buffers in MiB; excludes Python wrappers, training networks and temporary workspace')
    manifest.add_param('build_time_scope', 'per-representation preparation/load/query construction; C fitting and D inference recorded separately')
    manifest.save(args.out)

    # 2. E1: one set of observed query positions and one set of GT answers.
    print('Sampling observed robot positions and labelling GT collisions', flush=True)
    test_points = sample_task_configurations(scene, n=args.n_queries, seed=args.seed,
                                            robot_radius_m=args.robot_radius, cameras=names)
    vertices, faces = scene.gt_mesh()
    gt_occupied = label_ground_truth_occupancy(test_points, vertices, faces, args.robot_radius)
    np.savez_compressed(args.out / 'query_ground_truth.npz', points=test_points,
                        occupied=gt_occupied, view_ids=names, robot_radius_m=args.robot_radius)
    if gt_occupied.all() or not gt_occupied.any():
        raise ValueError('Queries need both collision and free examples; do not interpret one-class rates')
    manifest.add_result('gt_collision_count', int(gt_occupied.sum()))
    manifest.add_result('gt_free_count', int((~gt_occupied).sum()))
    manifest.save(args.out)

    # 3. Build B's representation from these views' measured RGB-D, not GT points.
    timings = {}
    start = time.perf_counter()
    sensor_points, sensor_colors = scene.fused_points(names=names, stride=args.sensor_stride,
                                                     voxel=args.sensor_voxel)
    if not len(sensor_points):
        raise ValueError('No valid measured depth points')
    labels = segment_sensor_points(sensor_points, sensor_colors, args.b_run)
    segmentation = SegmentationOccupancy(sensor_points, labels, obstacle_ids, args.robot_radius)
    timings['segmentation'] = time.perf_counter() - start
    np.savez_compressed(args.out / 'segmented_sensor.npz', points=sensor_points, labels=labels)
    b3 = save_b3(args.b_run, class_names, obstacle_names, args.out)

    # 4. Load C and D without refitting them. D must be put in metric world space.
    start = time.perf_counter()
    splats = load_splats(args.c_run / 'splats.npz')
    gaussian = SplatOccupancy(splats, args.robot_radius, opacity_threshold=args.opacity_threshold)
    timings['3dgs'] = time.perf_counter() - start
    start = time.perf_counter()
    vggt = FeedForwardOccupancy(d, S, args.robot_radius)
    timings['vggt'] = time.perf_counter() - start + d_load_s

    # 5. Baseline: fuse the SAME measured views, with GT poses and intrinsics.
    start = time.perf_counter()
    depths = np.stack([scene.depth(name) for name in names])
    tsdf = TSDFOccupancy(depths, scene.poses(names), scene.K,
                         voxel_size_m=args.tsdf_voxel, robot_radius_m=args.robot_radius,
                         sdf_trunc=args.sdf_trunc, unknown_occupied=not args.unknown_free)
    timings['tsdf'] = time.perf_counter() - start
    # Persist the grid; release the auxiliary fidelity cloud before timing memory.
    np.savez_compressed(args.out / 'tsdf_grid.npz', tsdf=tsdf.tsdf, weights=tsdf.weights,
                        origin=tsdf.origin, voxel_size_m=tsdf.voxel_size_m, sdf_trunc=tsdf.sdf_trunc)
    surfaces = {'segmentation': segmentation.points,
                '3dgs': extract_surface(splats, opacity_threshold=args.opacity_threshold),
                'vggt': vggt.points, 'tsdf': tsdf.surface_points}
    del tsdf.surface_points
    print('Comparing collision answers with the unchanged provided harness', flush=True)
    queries = [segmentation, gaussian, vggt, tsdf]
    results = evaluate_representations(queries, test_points, gt_occupied)
    for name, values in results.items():
        values['build_time_s'] = timings[name]
        values['balanced_accuracy'] = 1 - (values['false_negative_rate'] + values['false_positive_rate']) / 2
    save_json(args.out / 'collision_metrics.json', results)

    # Same geometric fidelity definition for ALL rows, not PSNR versus mIoU.
    gt_file = args.c_run / 'geometry' / 'gt_samples.npz'
    if gt_file.exists():
        with np.load(gt_file, allow_pickle=False) as saved:
            gt_points = saved['points']
    else:
        gt_points = scene.gt_points(n=200000, seed=args.seed)
    np.savez_compressed(args.out / 'gt_samples.npz', points=gt_points)
    fidelity = {}
    for name, points in surfaces.items():
        if len(points):
            fidelity[name] = accuracy_completeness(points, gt_points, args.recon_threshold).summary()
        else:
            fidelity[name] = {'f_score': None, 'reason': 'empty extracted surface; no geometry score'}
        write_ply_points(args.out / f'surface_{name}.ply', points)
    save_json(args.out / 'geometry_fidelity.json', fidelity)

    # 6. E3: detect disagreements; do not force a flip or invent its mechanism.
    fidelity_scores = {name: item['f_score'] for name, item in fidelity.items() if item['f_score'] is not None}
    task_scores = {name: item['false_negative_rate'] for name, item in results.items()}
    flips = find_ranking_flip(fidelity_scores, task_scores, higher_is_better_task=False)
    save_json(args.out / 'ranking_flips.json', {
        'fidelity': 'geometry F-score at the shared threshold (higher better)',
        'task': 'false-negative rate (lower better); inspect FP rates alongside it',
        'pairs': flips, 'forced_flip': False,
    })
    predictions = {}
    for query in queries:
        prediction = query.is_occupied(test_points)
        predictions[query.name] = prediction
        # TP green, TN gray, FP blue, FN red. Red locations need discussion.
        colors = np.full((len(test_points), 3), 160, dtype=np.uint8)
        colors[prediction & gt_occupied] = [40, 180, 70]
        colors[prediction & ~gt_occupied] = [40, 90, 230]
        colors[~prediction & gt_occupied] = [230, 40, 40]
        write_ply_points(args.out / f'queries_{query.name}.ply', test_points, colors)
    np.savez_compressed(args.out / 'query_predictions.npz', **predictions)

    table = Table('Part E collision comparison',
                  ['Representation', 'Geometry F-score', 'Query memory MiB',
                   'Build/load s', 'Query ms', 'False-negative rate', 'False-positive rate'])
    for name, values in results.items():
        table.add_row([name, fidelity[name]['f_score'], values['memory_mb'],
                       values['build_time_s'], values['query_latency_ms'],
                       values['false_negative_rate'], values['false_positive_rate']])
    table.conditions = (f'{args.data.name}; {len(names)} common views; {args.n_queries} observed queries; '
                        f'radius={args.robot_radius} m; seed={args.seed}; one trial; '
                        f'CPU occupancy timing best of 3; GPU build={manifest.gpu}; geometry threshold={args.recon_threshold} m')
    table.notes = ('Build/load time excludes prior B training, C fitting and D inference. '
                   'Query payload memory excludes training networks and Python wrappers. '
                   'A lower FN rate alone can reward an overly conservative method: also inspect FP.')
    (args.out / 'comparison.md').write_text(table.to_markdown() + '\n')
    table.to_csv(args.out / 'comparison.csv')

    # 7. E4 evidence: pick lowest FN only among methods satisfying stated budgets.
    eligible = [name for name, values in results.items()
                if values['false_positive_rate'] <= args.fp_budget
                and values['memory_mb'] <= args.memory_budget_mib
                and values['query_latency_ms'] <= args.latency_budget_ms]
    recommendation = min(eligible, key=lambda name: (results[name]['false_negative_rate'],
                                                    results[name]['false_positive_rate'])) if eligible else None
    save_json(args.out / 'recommendation_evidence.json', {
        'fp_budget': args.fp_budget, 'memory_budget_mib': args.memory_budget_mib,
        'latency_budget_ms': args.latency_budget_ms, 'eligible': eligible,
        'lowest_fn_within_budgets': recommendation,
        'limitations': ['one scene/trial', 'GT-assisted VGGT scale',
                       'segmentation excludes nonselected physical classes',
                       'TSDF unknown policy and Gaussian occupancy boundary are modelling choices'],
    })
    manifest.add_result('collision', results)
    manifest.add_result('geometry', fidelity)
    manifest.add_result('ranking_flips', flips)
    manifest.add_result('b3', b3)
    manifest.add_result('budget_recommendation', recommendation)
    manifest.add_result('prior_c_fit', splats.summary())
    manifest.add_result('prior_d_inference', d.summary())
    manifest.save(args.out)
    print(table.to_markdown(), flush=True)
    print(f'Ranking flips: {flips}; budget-eligible recommendation: {recommendation}', flush=True)
    print(f'Saved Part E results to {args.out.resolve()}', flush=True)
    print('Inspect red FN positions and source surfaces; explain mechanisms and write E4 using the measured evidence.')
    return {'collision': results, 'geometry': fidelity, 'output': str(args.out.resolve())}


if __name__ == '__main__':
    main()
