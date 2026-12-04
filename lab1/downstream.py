"""Lab 1 Part E -- The downstream task.  [40 pts]

THE TRAP IN THIS LAB, restated: three pipelines and a table of PSNR values,
concluding that the highest number wins, fails this part -- 40 of the lab's 100
points. The question is not which representation reconstructs best. It is which
one a robot can use.

The query harness below is PROVIDED and you should not modify it. E2 requires
the query procedure held fixed across representations so the comparison is about
the representation and not your query code. If each representation gets its own
bespoke query implementation, the comparison measures your three implementations
and the finding is worthless. What you implement is one `occupancy_query`
per representation behind a common interface.

The three representations are the ones Parts B-D built -- the segmented sensor
point cloud (B), the splats (C), and the feed-forward reconstruction (D) -- plus
a TSDF fused from the same depth, as the baseline every row is read against.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class OccupancyQuery(ABC):
    """One representation's answer to "is the point x occupied?".

    This interface is the whole lab in miniature. "Is the point x occupied?" has
    a different procedure and a different asymptotic cost for each of the three
    representations, and for a splat model the answer is not even well defined
    -- a Gaussian has support everywhere, so any occupancy answer depends on a
    threshold you chose. Implement one subclass per representation, and state in
    your report what each is really thresholding and what it costs per query.

    ROBOT RADIUS. Every subclass takes ``robot_radius_m``. With r > 0,
    ``is_occupied(x)`` asks whether a sphere of radius r centred at x touches
    the scene -- the configuration-space obstacle of a spherical robot, which is
    what collision checking needs. With r = 0 it is point occupancy. Use the SAME
    r for every representation and for :func:`label_ground_truth_occupancy`.
    """

    name: str = "unnamed"

    @abstractmethod
    def is_occupied(self, points: np.ndarray) -> np.ndarray:
        """(N, 3) points -> (N,) boolean occupancy."""

    @abstractmethod
    def memory_mb(self) -> float:
        """Resident size of the representation, in MB. Measure, do not estimate."""

    def describe(self) -> str:
        """One sentence on what is being thresholded. Quote it in E2 and E4."""
        return f"{self.name}: no description provided"


@dataclass
class QueryTiming:
    """Latency of a batch of queries, for the summary table's latency column."""

    total_s: float
    n_queries: int

    @property
    def per_query_ms(self) -> float:
        return 1000.0 * self.total_s / max(self.n_queries, 1)


def time_queries(q: OccupancyQuery, points: np.ndarray, repeats: int = 3) -> QueryTiming:
    """PROVIDED. Time a batch of occupancy queries, best of `repeats`.

    Best-of rather than mean, to reduce the effect of an unlucky GC pause or a
    competing job on the cluster. Say `repeats` in your report.
    """
    import time

    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        q.is_occupied(points)
        best = min(best, time.perf_counter() - t0)
    return QueryTiming(total_s=best, n_queries=len(points))


def sample_configurations(
    bounds_min: np.ndarray, bounds_max: np.ndarray, n: int = 2000, seed: int = 0
) -> np.ndarray:
    """PROVIDED. Uniformly sample (n, 3) positions in an axis-aligned box.

    Provided so that every student queries the SAME distribution of points given
    the same seed, which makes your false-negative rates comparable to a
    classmate's. Report the seed.
    """
    rng = np.random.default_rng(seed)
    lo = np.asarray(bounds_min, dtype=float)
    hi = np.asarray(bounds_max, dtype=float)
    return rng.uniform(lo, hi, size=(n, 3))


def _raycasting_scene(vertices, faces):
    import open3d as o3d

    tm = o3d.t.geometry.TriangleMesh()
    tm.vertex.positions = o3d.core.Tensor(np.asarray(vertices, np.float32))
    tm.triangle.indices = o3d.core.Tensor(np.asarray(faces, np.int32))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(tm)
    return scene


def observed_mask(points, poses, K, width, height, gt_mesh_vertices, gt_mesh_faces,
                  robot_radius_m: float = 0.0) -> np.ndarray:
    """PROVIDED. (N,) True where some camera saw the point.  [E1]

    A point counts as observed when it projects into at least one of the given
    camera views and lies no further from that camera than the ground-truth
    surface at that pixel, plus ``robot_radius_m``. Everything else -- behind a
    wall, inside a cabinet, outside every view -- is unobserved. No
    representation built from these images can know anything about unobserved
    space, so scoring it would measure luck, not the representation.
    """
    import open3d as o3d

    from rob498.se3 import inverse

    scene = _raycasting_scene(gt_mesh_vertices, gt_mesh_faces)
    pts = np.asarray(points, float)
    seen = np.zeros(len(pts), bool)
    u, v = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    dirs_c = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
    for T in poses:
        dirs = dirs_c @ T[:3, :3].T
        rays = np.hstack([np.broadcast_to(T[:3, 3], dirs.shape), dirs]).astype(np.float32)
        depth = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().reshape(height, width)
        pc = pts @ inverse(T)[:3, :3].T + inverse(T)[:3, 3]
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            px = np.round(K[0, 0] * pc[:, 0] / z + K[0, 2]).astype(int)
            py = np.round(K[1, 1] * pc[:, 1] / z + K[1, 2]).astype(int)
        ok = (z > 0) & (px >= 0) & (px < width) & (py >= 0) & (py < height)
        dd = np.full(len(pts), -np.inf)
        dd[ok] = depth[py[ok], px[ok]]
        seen |= ok & (z <= dd + robot_radius_m)
    return seen


def sample_task_configurations(scene, n: int = 2000, seed: int = 0, robot_radius_m: float = 0.15,
                               cameras: list[str] | None = None, oversample: int = 10) -> np.ndarray:
    """PROVIDED. The (n, 3) configurations Part E is evaluated on.  [E1]

    Draws candidates with :func:`sample_configurations` in ``scene.bounds()``
    and keeps the first ``n`` that :func:`observed_mask` accepts, so everyone
    with the same seed and radius gets the same points. ``scene`` is a
    :class:`dataset.EvalScene`. Pass these points to
    :func:`label_ground_truth_occupancy` and :func:`evaluate_representations`,
    and report the seed and radius.
    """
    v, f = scene.gt_mesh()
    lo, hi = scene.bounds()
    cams = scene.names if cameras is None else cameras
    for factor in (oversample, oversample * 5):
        cand = sample_configurations(lo, hi, n=n * factor, seed=seed)
        keep = observed_mask(cand, scene.poses(cams), scene.K, scene.width, scene.height, v, f,
                             robot_radius_m)
        if keep.sum() >= n:
            return cand[keep][:n]
    raise RuntimeError(f"only {int(keep.sum())} of {n * factor} samples are in observed space")


def evaluate_representations(
    queries: list[OccupancyQuery],
    test_points: np.ndarray,
    gt_occupied: np.ndarray,
) -> dict[str, dict]:
    """PROVIDED. Run the identical evaluation across every representation.

    This is the fixed procedure E2 requires. Returns a dict keyed by
    representation name, each holding the binary rates from
    ``rob498.metrics.binary_rates`` plus latency and memory.

    Read the false-NEGATIVE rate first. For collision checking a false negative
    is a collision and a false positive is a detour, and E1 asks you to say what
    each costs. They are not symmetric and a single accuracy number hides it.
    """
    from rob498.metrics import binary_rates

    gt = np.asarray(gt_occupied).astype(bool)
    if len(gt) != len(test_points):
        raise ValueError(f"{len(gt)} labels for {len(test_points)} points")

    out: dict[str, dict] = {}
    for q in queries:
        pred = np.asarray(q.is_occupied(test_points)).astype(bool)
        if pred.shape != gt.shape:
            raise ValueError(
                f"{q.name}.is_occupied returned {pred.shape}, expected {gt.shape}")
        rates = binary_rates(pred, gt)
        timing = time_queries(q, test_points)
        out[q.name] = {
            **rates,
            "query_latency_ms": timing.per_query_ms,
            "memory_mb": q.memory_mb(),
            "description": q.describe(),
        }
    return out


def find_ranking_flip(
    fidelity: dict[str, float], task: dict[str, float], higher_is_better_task: bool = True
) -> list[tuple[str, str]]:
    """PROVIDED. Find pairs whose fidelity and task rankings disagree.  [E3]

    Args:
        fidelity: representation name -> fidelity score (higher is better).
        task: representation name -> task metric.

    Returns:
        Pairs (a, b) where a beats b on fidelity but loses on the task. A tie on
        either metric is not a flip.

    This finds the flip mechanically; it does not explain it, and E3 is graded
    on the explanation. If the list comes back empty, that is a reportable
    result -- E3 gives full credit for a well-supported negative -- but check
    first that your fidelity metric is the one that should rank things (PSNR
    ranks rendering, not geometry) before concluding no flip exists.
    """
    flips = []
    for a in fidelity:
        for b in fidelity:
            if a == b or a not in task or b not in task:
                continue
            better_fid = fidelity[a] > fidelity[b]
            worse_task = task[a] < task[b] if higher_is_better_task else task[a] > task[b]
            if better_fid and worse_task:
                flips.append((a, b))
    return flips


# --------------------------------------------------------------------------- #
# YOU WRITE THESE -- one subclass per representation
# --------------------------------------------------------------------------- #
def _query_points(points):
    """Shared input validation for our queries, not a change to the harness."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1:] != (3,) or not np.isfinite(points).all():
        raise ValueError("Need finite (N, 3) world points in metres")
    return points


def _robot_radius(radius):
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("Robot radius must be finite and nonnegative")
    return float(radius)


class _PointCloudQuery(OccupancyQuery):
    """Common nearest-surface-point rule for the two point-cloud representations."""

    def _build(self, points, robot_radius_m):
        from scipy.spatial import cKDTree
        self.robot_radius_m = _robot_radius(robot_radius_m)
        self.points = _query_points(points).copy()
        self.tree = cKDTree(self.points) if len(self.points) else None
        # The tree state exposes node, point, index and bounding-box buffers.
        # Sum payload sizes once; querying does not serialize the tree.
        self._memory_bytes = (sum(item.nbytes for item in self.tree.__getstate__()
                                  if isinstance(item, np.ndarray))
                              if self.tree is not None else self.points.nbytes)

    def is_occupied(self, points):
        points = _query_points(points)
        if self.tree is None:
            return np.zeros(len(points), dtype=bool)
        distances, _ = self.tree.query(points, k=1)
        return distances <= self.robot_radius_m

    def memory_mb(self):
        # Array/native-node payload, excluding Python wrappers and query workspace.
        return self._memory_bytes / 1024 ** 2


class TSDFOccupancy(OccupancyQuery):
    """Occupancy from a TSDF baseline.  [E2]

    Fuse the TSDF from the dataset's training-view depth and poses with Open3D's
    ``open3d.pipelines.integration.UniformTSDFVolume``. That is permitted: the
    TSDF is the baseline here, not the thing assessed. The occupancy query on it
    is yours. ``extract_volume_tsdf()`` returns the dense grid -- (res**3, 2)
    rows of (tsdf, weight), x-major, tsdf normalised by ``sdf_trunc`` -- and
    trilinear interpolation of it at the query point, compared against the
    robot radius, is O(1) per query: the honest advantage of a grid, and worth
    saying out loud. (``ScalableTSDFVolume`` is the right class for extracting
    a mesh, but it does not expose its voxels for querying.)

    Three conventions bite here. ``integrate`` takes the WORLD-TO-CAMERA
    extrinsic, the inverse of the ``T_wc`` the dataset gives you. Voxels with
    weight 0 were never observed, and their tsdf of 0 is not "on the surface" --
    decide whether unobserved space is occupied, and say so. And the truncation
    distance must exceed the robot radius, or every query beyond it reads as free.
    """

    name = "tsdf"

    def __init__(self, depths, poses, intrinsics, voxel_size_m: float = 0.04,
                 robot_radius_m: float = 0.0, **kwargs):
        """`depths` (V, H, W) metres, `poses` (V, 4, 4) camera-to-world."""
        import open3d as o3d
        from rob498.io3d import depth_to_points
        from rob498.se3 import inverse, transform_points

        self.robot_radius_m = _robot_radius(robot_radius_m)
        self.sdf_trunc = float(kwargs.pop("sdf_trunc", max(0.3, 2 * robot_radius_m)))
        self.unknown_occupied = bool(kwargs.pop("unknown_occupied", True))
        max_depth = float(kwargs.pop("max_depth", 8.0))
        bounds = kwargs.pop("bounds", None)
        max_resolution = kwargs.pop("max_resolution", 384)
        if kwargs:
            raise TypeError(f"Unknown TSDF settings: {sorted(kwargs)}")
        if not np.isfinite(voxel_size_m) or voxel_size_m <= 0:
            raise ValueError("voxel_size_m must be positive and finite")
        if not np.isfinite(self.sdf_trunc) or self.sdf_trunc <= robot_radius_m:
            raise ValueError("sdf_trunc must exceed the robot radius")
        if not np.isfinite(max_depth) or max_depth <= 0:
            raise ValueError("max_depth must be positive and finite")
        depths = np.asarray(depths, dtype=np.float32)
        poses, K = np.asarray(poses, float), np.asarray(intrinsics, float)
        if depths.ndim != 3 or not len(depths) or poses.shape != (len(depths), 4, 4):
            raise ValueError("Need depths (V,H,W) and matching camera-to-world poses (V,4,4)")
        if K.shape != (3, 3) or not np.isfinite(K).all() or not np.isfinite(poses).all():
            raise ValueError("Need finite poses and a shared (3,3) intrinsic matrix")
        depths = np.where(np.isfinite(depths) & (depths > 0) & (depths < max_depth), depths, 0)

        # Size the cube from measured depth/camera positions, never GT geometry.
        if bounds is None:
            pieces = [poses[:, :3, 3]]
            small_K = K.copy()
            small_K[:2] /= 8
            for depth, pose in zip(depths, poses):
                points, _ = depth_to_points(depth[::8, ::8], small_K,
                                             depth_scale=1.0, max_depth=max_depth)
                pieces.append(transform_points(pose, points))
            sensor_points = np.concatenate(pieces)
            lo, hi = sensor_points.min(axis=0), sensor_points.max(axis=0)
        else:
            lo, hi = np.asarray(bounds, float)
        if lo.shape != (3,) or hi.shape != (3,) or not np.isfinite([lo, hi]).all() or np.any(hi <= lo):
            raise ValueError("TSDF bounds need finite minimum/maximum corners")
        padding = self.sdf_trunc + robot_radius_m + 2 * voxel_size_m
        length = float(np.max(hi - lo) + 2 * padding)
        self.resolution = max(2, int(np.ceil(length / voxel_size_m)))
        if self.resolution > max_resolution:
            raise ValueError(f"TSDF needs resolution {self.resolution}; increase voxel size or max_resolution")
        length = self.resolution * voxel_size_m
        self.origin = (lo + hi) / 2 - length / 2
        self.voxel_size_m = float(voxel_size_m)
        volume = o3d.pipelines.integration.UniformTSDFVolume(
            length=length, resolution=self.resolution, sdf_trunc=self.sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
            origin=self.origin,
        )
        height, width = depths.shape[1:]
        camera = o3d.camera.PinholeCameraIntrinsic(width, height, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
        color = o3d.geometry.Image(np.zeros((height, width, 3), dtype=np.uint8))
        for index, (depth, pose) in enumerate(zip(depths, poses)):
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color, o3d.geometry.Image(np.ascontiguousarray(depth)),
                depth_scale=1.0, depth_trunc=max_depth, convert_rgb_to_intensity=False,
            )
            volume.integrate(rgbd, camera, inverse(pose))
            print(f"TSDF fused {index + 1}/{len(depths)} views", flush=True)
        # Open3D stores x-major, then y, then z; centres have a half-voxel offset.
        values = np.asarray(volume.extract_volume_tsdf())
        shape = (self.resolution,) * 3
        self.tsdf = values[:, 0].astype(np.float32).reshape(shape)
        self.weights = values[:, 1].astype(np.float32).reshape(shape)
        # Save a surface for fidelity reporting; not needed for timed queries.
        self.surface_points = np.asarray(volume.extract_point_cloud().points).copy()
        del volume

    def is_occupied(self, points: np.ndarray) -> np.ndarray:
        points = _query_points(points)
        occupied = np.full(len(points), self.unknown_occupied, dtype=bool)
        grid = (points - self.origin) / self.voxel_size_m - 0.5
        low = np.floor(grid).astype(np.int64)
        valid = ((low >= 0) & (low < self.resolution - 1)).all(axis=1)
        rows = np.flatnonzero(valid)
        fraction = grid[rows] - low[rows]
        distance = np.zeros(len(rows), dtype=float)
        observed = np.ones(len(rows), dtype=bool)
        # Trilinear interpolation: a fixed eight neighbours, O(1) per query.
        for x in (0, 1):
            for y in (0, 1):
                for z in (0, 1):
                    offset = np.array([x, y, z])
                    indices = low[rows] + offset
                    key = tuple(indices.T)
                    coefficient = np.prod(np.where(offset, fraction, 1 - fraction), axis=1)
                    distance += coefficient * self.tsdf[key] * self.sdf_trunc
                    observed &= self.weights[key] > 0
        occupied[rows[observed]] = distance[observed] <= self.robot_radius_m
        return occupied

    def memory_mb(self) -> float:
        # Keep only arrays actually needed by the collision query.
        return (self.tsdf.nbytes + self.weights.nbytes + self.origin.nbytes) / 1024 ** 2

    def describe(self):
        return (f"Trilinear signed TSDF <= {self.robot_radius_m:g} m; "
                f"voxel {self.voxel_size_m:g} m, truncation {self.sdf_trunc:g} m; "
                f"all eight interpolation corners must be observed; "
                f"outside/unobserved is {'occupied' if self.unknown_occupied else 'free'}. "
                "Projective signed distance approximates surface clearance; O(1) query; "
                "memory is resident query arrays in MiB.")


class SplatOccupancy(OccupancyQuery):
    """Occupancy from your 3DGS model.  [E2 -- and the crux of E3]

    State precisely what quantity you are thresholding, and why the answer is
    not well defined. A Gaussian has support everywhere, so any occupancy answer
    depends on a threshold you chose;
    accumulated opacity along a ray, density at the point, and distance to the
    nearest Gaussian centre scaled by its covariance are all defensible and they
    disagree. Pick one, define it in an equation, and note what the others would
    have given.

    The robot radius has a clean form here: a sphere of radius r swept against a
    Gaussian with covariance Sigma behaves, to second order, like a Gaussian with
    covariance ``Sigma + r**2 I``.
    """

    name = "3dgs"

    def __init__(self, model, robot_radius_m: float = 0.0, **kwargs):
        """`model` is a :class:`splatting.SplatModel`, floaters handled your way."""
        from rob498.se3 import quat_to_rot
        from lab1.splatting import filter_floaters

        self.opacity_threshold = kwargs.pop("opacity_threshold", 0.1)
        self.max_scale_m = kwargs.pop("max_scale_m", 0.5)
        self.k_neighbors = kwargs.pop("k_neighbors", 8)
        self.max_neighbor_dist_m = kwargs.pop("max_neighbor_dist_m", 0.3)
        if kwargs:
            raise TypeError(f"Unknown splat occupancy options: {sorted(kwargs)}")
        if not np.isfinite(robot_radius_m) or robot_radius_m < 0:
            raise ValueError("robot_radius_m must be finite and nonnegative")
        if not np.isfinite(self.opacity_threshold) or not 0 <= self.opacity_threshold <= 1:
            raise ValueError("opacity_threshold must be in [0, 1]")
        for value in (self.max_scale_m, self.max_neighbor_dist_m):
            if not np.isfinite(value) or value <= 0:
                raise ValueError("Floater distance/scale limits must be positive and finite")
        if not isinstance(self.k_neighbors, int) or self.k_neighbors < 1:
            raise ValueError("k_neighbors must be a positive integer")
        model.validate()
        for array in (model.means, model.scales, model.rotations, model.opacities):
            if not np.isfinite(array).all():
                raise ValueError("Gaussian parameters must be finite")
        self.robot_radius_m = float(robot_radius_m)

        # 1. Reuse C2's filter. Opacity <= 0.1 is removed by default.
        keep = filter_floaters(
            model, opacity_threshold=self.opacity_threshold,
            max_scale_m=self.max_scale_m, k_neighbors=self.k_neighbors,
            max_neighbor_dist_m=self.max_neighbor_dist_m,
        )
        self.means = np.asarray(model.means, dtype=np.float64)[keep].copy()
        self.n_before = model.n_gaussians

        # 2. Covariance is R diag(scales**2) R.T; stored quaternions are xyzw.
        # Approximate robot inflation: Sigma_r = Sigma + r**2 I.
        # This is NOT the exact sphere/ellipsoid Minkowski sum.
        rotations = np.array([quat_to_rot(q) for q in model.rotations[keep]])
        if len(self.means):
            variances = np.asarray(model.scales[keep], dtype=float) ** 2 + robot_radius_m ** 2
            self.inverse_covariances = (
                rotations / variances[:, None, :]
            ) @ rotations.transpose(0, 2, 1)
        else:
            self.inverse_covariances = np.empty((0, 3, 3), dtype=float)

    def is_occupied(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1:] != (3,) or not np.isfinite(points).all():
            raise ValueError("Query points must be a finite (N, 3) array in world metres")
        occupied = np.zeros(len(points), dtype=bool)

        # 3. Collision if inside ANY retained, inflated one-sigma ellipsoid:
        # (x - mean).T @ inv(Sigma_r) @ (x - mean) <= 1.
        # Loop over queries to avoid a large (queries, Gaussians, 3) allocation.
        # Cost: O(G) per query, where G is the number of retained Gaussians.
        for index, point in enumerate(points):
            offset = point - self.means
            squared_distance = np.einsum(
                "ni,nij,nj->n", offset, self.inverse_covariances, offset
            )
            occupied[index] = np.any(squared_distance <= 1.0)
        return occupied

    def memory_mb(self) -> float:
        # Resident collision-representation array buffers; no training tensors.
        # Excludes Python object overhead and temporary query workspace.
        return (self.means.nbytes + self.inverse_covariances.nbytes) / 1024 ** 2

    def describe(self) -> str:
        return (
            f"Keep opacity > {self.opacity_threshold:g}, max axis < {self.max_scale_m:g} m, "
            f"mean {self.k_neighbors}-neighbor distance <= {self.max_neighbor_dist_m:g} m "
            f"(neighbor filter only when enough candidates exist); "
            f"{len(self.means)}/{self.n_before} Gaussians retained. "
            f"Occupied if min Mahalanobis distance squared <= 1 using "
            f"Sigma + ({self.robot_radius_m:g} m)^2 I: approximate robot inflation, "
            f"not exact collision geometry; O(G) per query. "
            f"Memory counts resident NumPy array buffers in MiB."
        )


class FeedForwardOccupancy(_PointCloudQuery):
    """Occupancy from the VGGT reconstruction.  [E2]

    Remember D2's scale factor. If you aligned with Sim(3) to report ATE, the
    raw geometry is NOT in metres, and a collision check in the wrong units will
    look like a catastrophic failure of the representation when it is actually a
    units bug in your query. Fix the scale, then evaluate, and say in the report
    that you did -- a robot that needs metric distances cannot apply a scale it
    learns from ground truth it does not have, which is itself the finding.
    """

    name = "vggt"

    def __init__(self, result, sim3, robot_radius_m: float = 0.0, **kwargs):
        """`result` is a :class:`feedforward.FeedForwardResult`; `sim3` is
        ``align_to_ground_truth(...)["sim3"]``, which puts it in metres."""
        from lab1.feedforward import apply_sim3
        if kwargs:
            raise TypeError(f"Unknown feed-forward settings: {sorted(kwargs)}")
        S = np.asarray(sim3, dtype=float)
        if S.shape != (4, 4) or not np.isfinite(S).all() or not np.allclose(S[3], [0, 0, 0, 1]):
            raise ValueError("Need a finite camera-derived (4,4) Sim(3)")
        self._build(apply_sim3(S, result.points), robot_radius_m)

    def is_occupied(self, points: np.ndarray) -> np.ndarray:
        return super().is_occupied(points)

    def memory_mb(self) -> float:
        return super().memory_mb()

    def describe(self):
        return (f"Nearest Sim(3)-aligned VGGT point within {self.robot_radius_m:g} m; "
                "KD-tree query, typical O(log N); missing geometry treated as free; "
                "memory includes tree buffers in MiB, not pretrained network weights.")


class SegmentationOccupancy(_PointCloudQuery):
    """Occupancy from the Part B representation: the segmented sensor cloud.  [E2]

    The sensor's own points (back-projected training-view depth,
    ``dataset.EvalScene.fused_points``), labelled by your Part B model. Which
    predicted classes count as obstacles is part of your E1 definition: for a
    robot that drives on the floor the floor is not an obstacle, and this is
    the row where B3's "did mIoU measure what the task needed?" gets answered
    with a number.
    """

    name = "segmentation"

    def __init__(self, points, labels, obstacle_classes, robot_radius_m: float = 0.0,
                 **kwargs):
        """`points` (N, 3) world frame, metres; `labels` (N,) predicted classes."""
        if kwargs:
            raise TypeError(f"Unknown segmentation settings: {sorted(kwargs)}")
        points = _query_points(points)
        labels = np.asarray(labels)
        if labels.shape != (len(points),):
            raise ValueError("Need one predicted class ID per sensor point")
        self.obstacle_classes = np.asarray(list(obstacle_classes), dtype=int)
        keep = np.isin(labels, self.obstacle_classes)
        self._build(points[keep], robot_radius_m)

    def is_occupied(self, points: np.ndarray) -> np.ndarray:
        return super().is_occupied(points)

    def memory_mb(self) -> float:
        return super().memory_mb() + self.obstacle_classes.nbytes / 1024 ** 2

    def describe(self):
        return (f"Nearest sensor point predicted as obstacle class {self.obstacle_classes.tolist()} "
                f"within {self.robot_radius_m:g} m; KD-tree, typical O(log N); "
                "excluded classes and missing geometry treated as free; memory is tree payload MiB.")


def label_ground_truth_occupancy(
    points: np.ndarray, gt_mesh_vertices: np.ndarray, gt_mesh_faces: np.ndarray,
    robot_radius_m: float = 0.0,
) -> np.ndarray:
    """Label sampled configurations against the ground-truth mesh.  [E1, 8 pts]

    Returns (N,) boolean, True = in collision.

    E1 asks you to define your metric formally BEFORE running anything, and this
    function is where the definition lives. Decisions to state explicitly: is a
    point inside the mesh in collision, or within `robot_radius_m` of the
    surface? What happens for a query outside the scanned volume -- collision,
    free, or excluded? Those choices move the numbers more than the choice of
    representation does, which is exactly why they belong in the report.

    A scanned room mesh is not watertight, so an inside/outside test on it
    (ray parity, or the sign of Open3D's ``compute_signed_distance``) is not
    reliable: a closed room makes all of its free space read as "inside".
    Unsigned distance to the surface, compared against ``robot_radius_m``, is
    always well defined; restricting the sampled configurations to observed
    space keeps the interiors of furniture out of the count, and
    :func:`sample_task_configurations` already does that for you.
    """
    import open3d as o3d
    points = _query_points(points)
    radius = _robot_radius(robot_radius_m)
    vertices = _query_points(gt_mesh_vertices)
    faces = np.asarray(gt_mesh_faces)
    if not len(vertices) or faces.ndim != 2 or faces.shape[1:] != (3,) or not len(faces):
        raise ValueError("Need a nonempty triangle mesh")
    if not np.issubdtype(faces.dtype, np.integer) or np.any(faces < 0) or np.any(faces >= len(vertices)):
        raise ValueError("Triangle indices must be valid vertex indices")
    if not len(points):
        return np.zeros(0, dtype=bool)
    mesh = _raycasting_scene(vertices, faces)
    distance = mesh.compute_distance(o3d.core.Tensor(points.astype(np.float32))).numpy()
    # Unsigned distance: floor/walls count too; never use inside/outside parity.
    # Excluding unobserved/outside queries is the provided sampler's job.
    return distance <= radius
