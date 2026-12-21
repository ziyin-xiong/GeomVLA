#!/usr/bin/env python3
"""Compute GeomVLA normalization statistics.

This script is the single entry point for training-time normalization stats:

1. scene_trajectory:
   Percentile normalization for SceneTrajectoryDenoiser motion annotations.
   The output schema is consumed directly by the scene-model YAML configs.

2. action:
   rel_action statistics and normalization ranges for action-denoiser training.
   The benchmark conventions are:
     calvin    : xyz + XYZ Euler + gripper
     libero    : xyz + axis-angle + signed gripper command
     robotwin2 : anchor-relative xyz + relative quat_wxyz + binary openness

3. joint_action:
   Symmetric per-joint normalization of anchor-relative arm-joint deltas.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATS_DIR = REPO_ROOT / "stats"
DEFAULT_SCENE_PERCENTILES = (0.5, 99.5)
DEFAULT_ACTION_PERCENTILES = (0.05, 99.95, 0.1, 99.9, 1.0, 99.0)
DEFAULT_NUM_BINS = 131072
DEFAULT_CHUNK_SIZE = 2048

BENCHMARKS = ("calvin", "libero", "robotwin2")
MODES = ("scene_trajectory", "action", "joint_action")


class StreamingStats:
    """Two-pass per-axis statistics with histogram percentiles."""

    def __init__(self, dim: int):
        self.dim = int(dim)
        self.count = 0
        self.min = np.full(self.dim, np.inf, dtype=np.float64)
        self.max = np.full(self.dim, -np.inf, dtype=np.float64)
        self.sum = np.zeros(self.dim, dtype=np.float64)
        self.sum_sq = np.zeros(self.dim, dtype=np.float64)
        self.sum_abs = np.zeros(self.dim, dtype=np.float64)
        self.sum_abs_sq = np.zeros(self.dim, dtype=np.float64)
        self.hist: Optional[np.ndarray] = None

    def _finite_rows(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values)
        if values.size == 0:
            return np.empty((0, self.dim), dtype=np.float64)
        values = values.reshape(-1, self.dim).astype(np.float64, copy=False)
        finite = np.isfinite(values).all(axis=1)
        if not finite.any():
            return np.empty((0, self.dim), dtype=np.float64)
        return values[finite]

    def update_extent(self, values: np.ndarray) -> int:
        values = self._finite_rows(values)
        if values.size == 0:
            return 0
        self.count += int(values.shape[0])
        self.min[:] = np.minimum(self.min, values.min(axis=0))
        self.max[:] = np.maximum(self.max, values.max(axis=0))
        self.sum += values.sum(axis=0)
        self.sum_sq += (values * values).sum(axis=0)
        abs_values = np.abs(values)
        self.sum_abs += abs_values.sum(axis=0)
        self.sum_abs_sq += (abs_values * abs_values).sum(axis=0)
        return int(values.shape[0])

    def init_histogram(self, num_bins: int) -> None:
        if self.count <= 0:
            raise RuntimeError("Cannot initialize histogram before any values are accumulated.")
        if num_bins <= 1:
            raise ValueError("num_bins must be greater than 1.")
        self.hist = np.zeros((self.dim, int(num_bins)), dtype=np.int64)

    def update_histogram(self, values: np.ndarray) -> None:
        if self.hist is None:
            raise RuntimeError("Histogram has not been initialized.")
        values = self._finite_rows(values)
        if values.size == 0:
            return
        num_bins = self.hist.shape[1]
        for axis in range(self.dim):
            axis_min = float(self.min[axis])
            axis_max = float(self.max[axis])
            axis_values = values[:, axis]
            if axis_max <= axis_min:
                self.hist[axis, 0] += axis_values.shape[0]
                continue
            bin_width = (axis_max - axis_min) / float(num_bins)
            indices = np.floor((axis_values - axis_min) / bin_width).astype(np.int64)
            indices = np.clip(indices, 0, num_bins - 1)
            self.hist[axis] += np.bincount(indices, minlength=num_bins)

    def percentile(self, percentile: float) -> np.ndarray:
        if self.hist is None:
            raise RuntimeError("Histogram has not been initialized.")
        out = np.zeros(self.dim, dtype=np.float64)
        num_bins = self.hist.shape[1]
        for axis in range(self.dim):
            axis_min = float(self.min[axis])
            axis_max = float(self.max[axis])
            if axis_max <= axis_min:
                out[axis] = axis_min
                continue
            cdf = np.cumsum(self.hist[axis], dtype=np.int64)
            target_rank = percentile / 100.0 * float(self.count - 1)
            target_index = int(np.floor(target_rank)) + 1
            bin_idx = int(np.searchsorted(cdf, target_index, side="left"))
            bin_idx = min(max(bin_idx, 0), num_bins - 1)
            prev_cum = int(cdf[bin_idx - 1]) if bin_idx > 0 else 0
            bin_count = int(self.hist[axis, bin_idx])
            bin_width = (axis_max - axis_min) / float(num_bins)
            left = axis_min + bin_idx * bin_width
            right = axis_max if bin_idx == num_bins - 1 else left + bin_width
            if bin_count <= 0:
                out[axis] = left
                continue
            frac = (target_rank - prev_cum) / float(bin_count)
            out[axis] = left + min(max(frac, 0.0), 1.0) * (right - left)
        return out

    def mean(self) -> np.ndarray:
        return self.sum / float(self.count)

    def std(self) -> np.ndarray:
        mean = self.mean()
        return np.sqrt(np.maximum(self.sum_sq / float(self.count) - mean * mean, 0.0))

    def abs_mean(self) -> np.ndarray:
        return self.sum_abs / float(self.count)

    def abs_std(self) -> np.ndarray:
        mean = self.abs_mean()
        return np.sqrt(np.maximum(self.sum_abs_sq / float(self.count) - mean * mean, 0.0))


def _import_zarr():
    try:
        import zarr  # type: ignore
    except ImportError as exc:
        raise RuntimeError("zarr is required for zarr-backed datasets.") from exc
    return zarr


def _is_zarr_store(path: Path) -> bool:
    return path.is_dir() and (
        path.suffix == ".zarr" or (path / ".zgroup").exists() or (path / "zarr.json").exists()
    )


def _contains_zarr_store(path: Path) -> bool:
    if _is_zarr_store(path):
        return True
    if _is_zarr_store(path / "train.zarr") or _is_zarr_store(path / "val.zarr"):
        return True
    return any(_is_zarr_store(child) for child in path.glob("*.zarr"))


def _percentile_key(percentile: float) -> str:
    text = f"{percentile:g}"
    return f"p{text}"


def _as_jsonable(obj):
    if hasattr(obj, "__dict__"):
        return obj.__dict__
    return obj


def _iter_calvin_npz_files(source_root: Path, max_files: Optional[int]) -> Iterator[Path]:
    count = 0
    units_root = source_root / "units"
    if units_root.exists():
        for unit_dir in sorted(p for p in units_root.iterdir() if p.is_dir()):
            ann_dir = unit_dir / "annotations"
            if not ann_dir.exists():
                continue
            for path in sorted(ann_dir.glob("*.npz")):
                yield path
                count += 1
                if max_files is not None and count >= int(max_files):
                    return
    if count > 0:
        return
    for path in sorted(source_root.rglob("*.npz")):
        yield path
        count += 1
        if max_files is not None and count >= int(max_files):
            return


def _iter_zarr_stores(
    source_root: Path,
    *,
    split: Optional[str] = None,
    recursive_train: bool = False,
) -> List[Path]:
    if _is_zarr_store(source_root):
        return [source_root]

    candidates: List[Path] = []
    if split:
        direct = source_root / f"{split}.zarr"
        if _is_zarr_store(direct):
            candidates.append(direct)
        if recursive_train and split == "train":
            candidates.extend(
                p for p in sorted(source_root.rglob("train.zarr")) if _is_zarr_store(p)
            )
    if not candidates:
        candidates.extend(p for p in sorted(source_root.glob("*.zarr")) if _is_zarr_store(p))
    if not candidates:
        raise RuntimeError(f"No zarr stores found under {source_root}.")

    out: List[Path] = []
    seen = set()
    for path in candidates:
        key = str(path.resolve())
        if key in seen:
            continue
        seen.add(key)
        out.append(path)
    return out


def _center_finite_query_xyz(query_world_xyz: np.ndarray) -> np.ndarray:
    query = np.asarray(query_world_xyz, dtype=np.float32).reshape(-1, 3)
    finite = np.isfinite(query).all(axis=1)
    if not finite.any():
        return np.empty((0, 3), dtype=np.float32)
    query = query[finite]
    return query - query.mean(axis=0, keepdims=True)


def _valid_traj_xyz(traj_3d_xyz: np.ndarray, mask: np.ndarray) -> np.ndarray:
    traj = np.asarray(traj_3d_xyz, dtype=np.float32)
    if traj.shape[-1] != 3:
        raise ValueError(f"Expected traj_3d_xyz to end with XYZ dim 3, got {traj.shape}.")
    traj = traj.reshape(-1, traj.shape[-2], 3)

    mask = np.asarray(mask).astype(bool)
    if mask.shape == np.asarray(traj_3d_xyz).shape:
        mask = mask.all(axis=-1)
    mask = mask.reshape(traj.shape[0], traj.shape[1])
    finite = np.isfinite(traj).all(axis=-1)
    values = traj[mask & finite]
    if values.size == 0:
        return np.empty((0, 3), dtype=np.float32)
    return values


def _scene_npz_value_blocks(
    source_root: Path,
    *,
    max_files: Optional[int],
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    found = False
    for npz_path in _iter_calvin_npz_files(source_root, max_files=max_files):
        found = True
        with np.load(npz_path, allow_pickle=False) as data:
            for key in ("query_world_xyz", "traj_3d_xyz", "valid_mask"):
                if key not in data:
                    raise KeyError(f"Missing key {key!r} in {npz_path}.")
            yield (
                _center_finite_query_xyz(data["query_world_xyz"]),
                _valid_traj_xyz(data["traj_3d_xyz"], data["valid_mask"]),
            )
    if not found:
        raise RuntimeError(f"No NPZ annotation files found under {source_root}.")


def _scene_zarr_value_blocks(
    stores: Sequence[Path],
    *,
    chunk_size: int,
    max_samples: Optional[int],
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    zarr = _import_zarr()
    remaining = None if max_samples is None else int(max_samples)
    for store in stores:
        if remaining is not None and remaining <= 0:
            break
        root = zarr.open_group(str(store), mode="r")
        for key in ("query_world_xyz", "traj_3d_xyz"):
            if key not in root:
                raise KeyError(f"Missing key {key!r} in {store}.")
        mask_key = "traj_mask" if "traj_mask" in root else "valid_mask"
        if mask_key not in root:
            raise KeyError(f"Missing traj_mask/valid_mask in {store}.")

        query_arr = root["query_world_xyz"]
        traj_arr = root["traj_3d_xyz"]
        mask_arr = root[mask_key]
        store_len = int(query_arr.shape[0])
        if remaining is not None:
            store_len = min(store_len, remaining)
        for start in range(0, store_len, chunk_size):
            end = min(start + chunk_size, store_len)
            query = np.asarray(query_arr[start:end], dtype=np.float32)
            traj = np.asarray(traj_arr[start:end], dtype=np.float32)
            mask = np.asarray(mask_arr[start:end])

            query = query.reshape(query.shape[0], -1, 3)
            traj = traj.reshape(traj.shape[0], -1, traj.shape[-2], 3)

            centered_query: List[np.ndarray] = []
            valid_traj: List[np.ndarray] = []
            for i in range(query.shape[0]):
                centered_query.append(_center_finite_query_xyz(query[i]))
                valid_traj.append(_valid_traj_xyz(traj[i], mask[i]))
            yield (
                np.concatenate(centered_query, axis=0) if centered_query else np.empty((0, 3), dtype=np.float32),
                np.concatenate(valid_traj, axis=0) if valid_traj else np.empty((0, 3), dtype=np.float32),
            )
        if remaining is not None:
            remaining -= store_len


def _run_two_pass(
    value_blocks: Callable[[], Iterator[np.ndarray]],
    *,
    dim: int,
    percentiles: Sequence[float],
    num_bins: int,
) -> StreamingStats:
    stats = StreamingStats(dim)
    for values in value_blocks():
        stats.update_extent(values)
    if stats.count <= 0:
        raise RuntimeError("No valid finite values were found.")
    stats.init_histogram(num_bins)
    for values in value_blocks():
        stats.update_histogram(values)
    for percentile in percentiles:
        stats.percentile(float(percentile))
    return stats


def _finalize_scene_summary(
    stats: StreamingStats,
    percentiles: Tuple[float, float],
) -> Dict[str, object]:
    p_lo = stats.percentile(percentiles[0])
    p_hi = stats.percentile(percentiles[1])
    center = (p_lo + p_hi) / 2.0
    scale = np.maximum((p_hi - p_lo) / 2.0, 1e-6)

    def key(value: float) -> str:
        # Preserve the existing p005/p995 schema for the default 0.5/99.5
        # percentiles while still labeling custom percentile choices correctly.
        if value == 0.5:
            return "p005"
        if value == 99.5:
            return "p995"
        return _percentile_key(value)

    return {
        "count": int(stats.count),
        "min": stats.min.tolist(),
        "max": stats.max.tolist(),
        key(percentiles[0]): p_lo.tolist(),
        key(percentiles[1]): p_hi.tolist(),
        "center": center.tolist(),
        "scale": scale.tolist(),
    }


def compute_scene_trajectory_stats(args: argparse.Namespace) -> Dict[str, object]:
    source_root = Path(args.source_root)
    if not source_root.exists():
        raise FileNotFoundError(f"source root does not exist: {source_root}")
    percentiles = (float(args.percentile_low), float(args.percentile_high))

    source_kind = args.source_kind
    if source_kind == "auto":
        source_kind = "npz" if args.benchmark == "calvin" and not _contains_zarr_store(source_root) else "zarr"

    num_samples = 0
    stores: List[Path] = []
    if source_kind == "npz":
        if args.benchmark != "calvin":
            raise ValueError("NPZ scene stats are only supported for CALVIN annotations.")
        files = list(_iter_calvin_npz_files(source_root, max_files=args.max_files))
        num_samples = len(files)

        def query_blocks() -> Iterator[np.ndarray]:
            for query, _traj in _scene_npz_value_blocks(source_root, max_files=args.max_files):
                yield query

        def traj_blocks() -> Iterator[np.ndarray]:
            for _query, traj in _scene_npz_value_blocks(source_root, max_files=args.max_files):
                yield traj

        source_meta: Dict[str, object] = {"source_root": str(source_root), "num_files": int(num_samples)}
    else:
        stores = _iter_zarr_stores(source_root)
        zarr = _import_zarr()
        remaining = None if args.max_samples is None else int(args.max_samples)
        for store in stores:
            if remaining is not None and remaining <= 0:
                break
            root = zarr.open_group(str(store), mode="r")
            take = int(root["query_world_xyz"].shape[0])
            if remaining is not None:
                take = min(take, remaining)
                remaining -= take
            num_samples += take

        def query_blocks() -> Iterator[np.ndarray]:
            for query, _traj in _scene_zarr_value_blocks(
                stores,
                chunk_size=int(args.chunk_size),
                max_samples=args.max_samples,
            ):
                yield query

        def traj_blocks() -> Iterator[np.ndarray]:
            for _query, traj in _scene_zarr_value_blocks(
                stores,
                chunk_size=int(args.chunk_size),
                max_samples=args.max_samples,
            ):
                yield traj

        source_meta = {
            "source_root": str(source_root),
            "source_zarr_paths": [str(p) for p in stores],
            "num_files": int(num_samples),
            "num_stores": int(len(stores)),
        }

    query_stats = _run_two_pass(
        query_blocks,
        dim=3,
        percentiles=percentiles,
        num_bins=int(args.num_bins),
    )
    traj_stats = _run_two_pass(
        traj_blocks,
        dim=3,
        percentiles=percentiles,
        num_bins=int(args.num_bins),
    )
    result: Dict[str, object] = {
        **source_meta,
        "percentile_range": [float(percentiles[0]), float(percentiles[1])],
        "estimation_method": {
            "type": "two_pass_histogram",
            "num_bins": int(args.num_bins),
        },
        "query_centered_xyz": _as_jsonable(_finalize_scene_summary(query_stats, percentiles)),
        "traj_delta_xyz": _as_jsonable(_finalize_scene_summary(traj_stats, percentiles)),
    }
    if source_kind == "zarr":
        result["estimation_method"]["chunk_size"] = int(args.chunk_size)  # type: ignore[index]
        result["estimation_method"]["note"] = (
            "query_world_xyz is centered per sample before accumulating statistics; "
            "traj_delta_xyz contains finite traj_3d_xyz values selected by traj_mask/valid_mask."
        )
    return result


def compute_scene_trajectory_normalization_stats(
    *,
    benchmark: str,
    source_root: Path,
    source_kind: str = "auto",
    percentiles: Tuple[float, float] = DEFAULT_SCENE_PERCENTILES,
    num_bins: int = DEFAULT_NUM_BINS,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    max_samples: Optional[int] = None,
    max_files: Optional[int] = None,
) -> Dict[str, object]:
    """Compute scene-trajectory motion normalization stats for one benchmark."""
    args = argparse.Namespace(
        benchmark=benchmark,
        source_root=Path(source_root),
        source_kind=source_kind,
        percentile_low=float(percentiles[0]),
        percentile_high=float(percentiles[1]),
        num_bins=int(num_bins),
        chunk_size=int(chunk_size),
        max_samples=max_samples,
        max_files=max_files,
    )
    return compute_scene_trajectory_stats(args)


def compute_calvin_normalization_stats(
    source_root: Path,
    percentiles: Tuple[float, float] = DEFAULT_SCENE_PERCENTILES,
    num_bins: int = DEFAULT_NUM_BINS,
    max_files: Optional[int] = None,
) -> Dict[str, object]:
    return compute_scene_trajectory_normalization_stats(
        benchmark="calvin",
        source_root=Path(source_root),
        source_kind="npz",
        percentiles=percentiles,
        num_bins=num_bins,
        max_files=max_files,
    )


def compute_zarr_percentile_stats(
    zarr_paths: Sequence[str],
    percentiles: Tuple[float, float] = DEFAULT_SCENE_PERCENTILES,
    num_bins: int = DEFAULT_NUM_BINS,
    mem_limit_gb: float = 16.0,
    chunk_size: int = 512,
    max_samples: Optional[int] = None,
) -> Dict[str, object]:
    """Compute percentile scene-trajectory stats from one or more zarr stores."""
    del mem_limit_gb  # zarr is streamed chunk-by-chunk; no explicit cache is used here.
    stores = [Path(path) for path in zarr_paths]
    percentiles = (float(percentiles[0]), float(percentiles[1]))

    def query_blocks() -> Iterator[np.ndarray]:
        for query, _traj in _scene_zarr_value_blocks(
            stores,
            chunk_size=int(chunk_size),
            max_samples=max_samples,
        ):
            yield query

    def traj_blocks() -> Iterator[np.ndarray]:
        for _query, traj in _scene_zarr_value_blocks(
            stores,
            chunk_size=int(chunk_size),
            max_samples=max_samples,
        ):
            yield traj

    query_stats = _run_two_pass(
        query_blocks,
        dim=3,
        percentiles=percentiles,
        num_bins=int(num_bins),
    )
    traj_stats = _run_two_pass(
        traj_blocks,
        dim=3,
        percentiles=percentiles,
        num_bins=int(num_bins),
    )
    return {
        "source_zarr_paths": [str(path) for path in stores],
        "max_samples": None if max_samples is None else int(max_samples),
        "percentile_range": [float(percentiles[0]), float(percentiles[1])],
        "estimation_method": {
            "type": "two_pass_histogram",
            "num_bins": int(num_bins),
            "chunk_size": int(chunk_size),
            "source": "zarr",
        },
        "query_centered_xyz": _as_jsonable(_finalize_scene_summary(query_stats, percentiles)),
        "traj_delta_xyz": _as_jsonable(_finalize_scene_summary(traj_stats, percentiles)),
    }


def save_normalization_stats(stats: Dict[str, object], output_json: Path) -> None:
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")


def load_normalization_stats(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def extract_scene_trajectory_normalization_tensors(
    stats: Dict[str, object],
    zero_centered_geometry: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    query = stats["query_centered_xyz"]
    traj = stats["traj_delta_xyz"]
    query_center = np.asarray(query["center"], dtype=np.float32)
    traj_center = np.asarray(traj["center"], dtype=np.float32)
    if zero_centered_geometry:
        query_center = np.zeros_like(query_center)
        traj_center = np.zeros_like(traj_center)
    return (
        query_center,
        np.asarray(query["scale"], dtype=np.float32),
        traj_center,
        np.asarray(traj["scale"], dtype=np.float32),
    )


def _quat_wxyz_to_euler_xyz(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-10)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m20 = 2.0 * (x * z - w * y)
    m21 = 2.0 * (w * x + y * z)
    m22 = 1.0 - 2.0 * (x * x + y * y)
    m10 = 2.0 * (x * y + w * z)
    m00 = 1.0 - 2.0 * (y * y + z * z)
    m11 = 1.0 - 2.0 * (x * x + z * z)
    m12 = 2.0 * (y * z - w * x)
    sy = np.sqrt(m00 * m00 + m10 * m10)
    singular = sy < 1e-6
    ex = np.where(singular, np.arctan2(-m12, m11), np.arctan2(m21, m22))
    ey = np.arctan2(-m20, sy)
    ez = np.where(singular, np.zeros_like(m10), np.arctan2(m10, m00))
    return np.stack([ex, ey, ez], axis=-1).astype(np.float32)


def _flatten_rel_action(rel_action: np.ndarray) -> np.ndarray:
    data = np.asarray(rel_action, dtype=np.float32)
    if data.ndim == 5 and data.shape[2] == 1:
        data = data.squeeze(2)
    if data.ndim == 4:
        n, horizon, hands, dim = data.shape
        return data.reshape(n * horizon, hands, dim)
    if data.ndim == 3:
        n, horizon, dim = data.shape
        return data.reshape(n * horizon, 1, dim)
    if data.ndim == 2:
        return data[:, None, :]
    raise ValueError(f"Unexpected rel_action shape: {data.shape}")


def _iter_action_blocks(
    stores: Sequence[Path],
    *,
    chunk_size: int,
    max_samples: Optional[int],
) -> Iterator[np.ndarray]:
    zarr = _import_zarr()
    remaining = None if max_samples is None else int(max_samples)
    for store in stores:
        if remaining is not None and remaining <= 0:
            break
        root = zarr.open_group(str(store), mode="r")
        if "rel_action" not in root:
            raise KeyError(f"Missing rel_action in {store}.")
        arr = root["rel_action"]
        store_len = int(arr.shape[0])
        if remaining is not None:
            store_len = min(store_len, remaining)
        for start in range(0, store_len, chunk_size):
            end = min(start + chunk_size, store_len)
            yield _flatten_rel_action(np.asarray(arr[start:end], dtype=np.float32))
        if remaining is not None:
            remaining -= store_len


def compute_joint_normalization_stats(
    *,
    benchmark: str,
    source_root: Path,
    split: str = "train",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    num_bins: int = DEFAULT_NUM_BINS,
    max_samples: Optional[int] = None,
) -> Dict[str, object]:
    """Compute symmetric joint ranges from the 99.9th percentile of absolute deltas."""
    dim = 6 if benchmark == "robotwin2" else 7
    source_root = Path(source_root)
    stores = _iter_zarr_stores(source_root, split=split, recursive_train=True)
    if not _is_zarr_store(source_root):
        stores = [store for store in stores if store.name.startswith(split)]
    if not stores:
        raise ValueError(f"No {split} joint zarr stores under {source_root}.")
    zarr = _import_zarr()

    def blocks():
        remaining = max_samples
        for store in stores:
            if remaining is not None and remaining <= 0:
                break
            root = zarr.open_group(str(store), mode="r")
            arr = root["rel_joint_action"]
            if arr.ndim != 4 or arr.shape[-1] != dim + 1:
                raise ValueError(
                    f"Expected {dim} joints plus gripper in {store}, got {arr.shape}."
                )
            count = len(arr) if remaining is None else min(len(arr), remaining)
            for start in range(0, count, chunk_size):
                values = arr[start:min(start + chunk_size, count), ..., :dim]
                yield np.abs(values).reshape(-1, dim)
            if remaining is not None:
                remaining -= count

    stats = _run_two_pass(blocks, dim=dim, percentiles=(99.9,), num_bins=num_bins)
    hi = np.maximum(stats.percentile(99.9) * 1.15, 1e-6)
    return {
        "benchmark": benchmark,
        "source_zarr_paths": [str(store) for store in stores],
        "count": stats.count,
        "percentile": 99.9,
        "margin": 1.15,
        "suggested_normalizer": {"lo": (-hi).tolist(), "hi": hi.tolist()},
    }


def _action_dim_names(benchmark: str, fmt: str) -> List[str]:
    if fmt == "quat_wxyz":
        return ["dx", "dy", "dz", "qw", "qx", "qy", "qz", "openness"]
    if benchmark == "libero":
        return ["dx", "dy", "dz", "dax", "day", "daz", "gripper_action"]
    return ["dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"]


def _transform_action_format(actions: np.ndarray, benchmark: str, fmt: str) -> np.ndarray:
    if fmt == "quat_wxyz":
        return actions
    if benchmark == "robotwin2" and fmt == "euler_xyz":
        euler = _quat_wxyz_to_euler_xyz(actions[..., 3:7].reshape(-1, 4))
        euler = euler.reshape(actions.shape[:-1] + (3,))
        return np.concatenate([actions[..., :3], euler, actions[..., 7:8]], axis=-1)
    return actions


def _finalize_dim_stats(
    stats: StreamingStats,
    dim_names: Sequence[str],
    percentiles: Sequence[float],
    indices: Optional[Sequence[int]] = None,
) -> Dict[str, Dict[str, float]]:
    mean = stats.mean()
    std = stats.std()
    abs_mean = stats.abs_mean()
    abs_std = stats.abs_std()
    percentile_values = {
        _percentile_key(float(p)): stats.percentile(float(p)) for p in percentiles
    }
    out: Dict[str, Dict[str, float]] = {}
    selected = list(range(len(dim_names))) if indices is None else list(indices)
    for name_i, stat_i in enumerate(selected):
        name = dim_names[name_i]
        item: Dict[str, float] = {
            "min": float(stats.min[stat_i]),
            "max": float(stats.max[stat_i]),
            "mean": float(mean[stat_i]),
            "std": float(std[stat_i]),
            "abs_mean": float(abs_mean[stat_i]),
            "abs_std": float(abs_std[stat_i]),
            "count": int(stats.count),
        }
        for key, values in percentile_values.items():
            item[key] = float(values[stat_i])
        out[name] = item
    return out


def _range_with_buffer(lo: float, hi: float, buffer: float) -> Tuple[float, float]:
    pad = max((hi - lo) * buffer, 1e-4)
    return float(lo - pad), float(hi + pad)


def _suggest_single_arm_range(
    dim_stats: Dict[str, Dict[str, float]],
    dim_names: Sequence[str],
    *,
    percentile_low: str,
    percentile_high: str,
    buffer: float,
) -> Dict[str, List[float]]:
    lows = []
    highs = []
    for name in dim_names:
        lo, hi = _range_with_buffer(
            dim_stats[name][percentile_low],
            dim_stats[name][percentile_high],
            buffer,
        )
        lows.append(lo)
        highs.append(hi)
    return {"min": lows, "max": highs}


def _training_action_range(
    benchmark: str,
    stats_payload: Dict[str, object],
    *,
    buffer: float,
) -> Dict[str, object]:
    p_lo = "p0.05"
    p_hi = "p99.95"
    current = {
        "calvin": {
            "rotation_format": "euler",
            "workspace_min": [-0.02, -0.02, -0.02, -0.05, -0.05, -0.05],
            "workspace_max": [0.02, 0.02, 0.02, 0.05, 0.05, 0.05],
            "gripper": "absolute channel passed through separately",
        },
        "libero": {
            "rotation_format": "axisangle",
            "workspace_min": [-0.05, -0.05, -0.05, -0.2, -0.2, -0.2],
            "workspace_max": [0.05, 0.05, 0.05, 0.2, 0.2, 0.2],
            "gripper": "signed binary command passed through separately",
        },
        "robotwin2": {
            "rotation_format": "quat_wxyz",
            "workspace_min": [-0.28, -0.26, -0.20],
            "workspace_max": [0.28, 0.26, 0.20],
            "openness_min": 0.0,
            "openness_max": 1.0,
            "note": "Released checkpoints use this fixed xyz range; the stats JSON is for auditing or selecting ranges for new checkpoints.",
        },
    }[benchmark]

    train = stats_payload["train"]  # type: ignore[index]
    suggested: Dict[str, object]
    if benchmark == "robotwin2":
        quat = train["quat_wxyz"]  # type: ignore[index]
        xyz_lows = []
        xyz_highs = []
        for dim in ("dx", "dy", "dz"):
            lo = min(float(quat[arm][dim][p_lo]) for arm in quat)
            hi = max(float(quat[arm][dim][p_hi]) for arm in quat)
            padded_lo, padded_hi = _range_with_buffer(lo, hi, buffer)
            xyz_lows.append(padded_lo)
            xyz_highs.append(padded_hi)
        suggested = {
            "from_percentiles": [0.05, 99.95],
            "buffer_fraction": float(buffer),
            "workspace_min": xyz_lows,
            "workspace_max": xyz_highs,
        }
    else:
        dims = ["dx", "dy", "dz"]
        dims += ["dax", "day", "daz"] if benchmark == "libero" else ["droll", "dpitch", "dyaw"]
        action_stats = train["axisangle"] if benchmark == "libero" else train["euler_xyz"]  # type: ignore[index]
        suggested = {
            "from_percentiles": [0.05, 99.95],
            "buffer_fraction": float(buffer),
            **_suggest_single_arm_range(
                action_stats, dims, percentile_low=p_lo, percentile_high=p_hi, buffer=buffer
            ),
        }
    return {
        "current_trainer_range": current,
        "suggested_from_stats": suggested,
    }


def compute_action_stats(args: argparse.Namespace) -> Dict[str, object]:
    source_root = Path(args.source_root)
    if not source_root.exists():
        raise FileNotFoundError(f"source root does not exist: {source_root}")
    stores = _iter_zarr_stores(
        source_root,
        split=args.split,
        recursive_train=args.benchmark == "robotwin2",
    )
    percentiles = tuple(float(x) for x in DEFAULT_ACTION_PERCENTILES)
    formats = ["quat_wxyz", "euler_xyz"] if args.benchmark == "robotwin2" else [
        "axisangle" if args.benchmark == "libero" else "euler_xyz"
    ]

    # Determine hand count and action dim from the first block.
    first_block = next(
        _iter_action_blocks(stores, chunk_size=int(args.chunk_size), max_samples=args.max_samples),
        None,
    )
    if first_block is None:
        raise RuntimeError("No rel_action rows were found.")
    _, num_hands, action_dim = first_block.shape
    expected_shape = {
        "calvin": (1, 7),
        "libero": (1, 7),
        "robotwin2": (2, 8),
    }[args.benchmark]
    if (num_hands, action_dim) != expected_shape:
        raise ValueError(
            f"{args.benchmark} rel_action must have (hands, dim)={expected_shape}, "
            f"got {(num_hands, action_dim)}."
        )

    def action_blocks_for_format(fmt: str) -> Iterator[np.ndarray]:
        for block in _iter_action_blocks(
            stores,
            chunk_size=int(args.chunk_size),
            max_samples=args.max_samples,
        ):
            transformed = _transform_action_format(block, args.benchmark, fmt)
            yield transformed

    train_stats: Dict[str, object] = {}
    total_tokens = 0
    for fmt in formats:
        fmt_dim = 8 if fmt == "quat_wxyz" else 7
        dim_names = _action_dim_names(args.benchmark, fmt)
        fmt_stats: Dict[str, object] = {}

        def fmt_blocks() -> Iterator[np.ndarray]:
            for block in action_blocks_for_format(fmt):
                yield block[:, :, :fmt_dim].reshape(block.shape[0], num_hands * fmt_dim)

        stats = _run_two_pass(
            fmt_blocks,
            dim=num_hands * fmt_dim,
            percentiles=percentiles,
            num_bins=int(args.num_bins),
        )
        total_tokens = int(stats.count)
        for hand_i in range(num_hands):
            hand_name = ("left", "right")[hand_i] if num_hands == 2 else f"arm{hand_i}"
            indices = [hand_i * fmt_dim + i for i in range(fmt_dim)]
            dim_stats = _finalize_dim_stats(
                stats,
                dim_names,
                percentiles,
                indices=indices,
            )
            if args.benchmark == "robotwin2":
                fmt_stats[hand_name] = dim_stats
            else:
                fmt_stats = dim_stats
        train_stats[fmt] = fmt_stats

    result: Dict[str, object] = {
        "split": args.split,
        "benchmark": args.benchmark,
        "root": str(source_root),
        "source_zarr_paths": [str(p) for p in stores],
        "action_shape": {
            "num_hands": int(num_hands),
            "input_action_dim": int(action_dim),
        },
        args.split: {
            "total_tokens": int(total_tokens),
            **train_stats,
        },
    }
    if args.split == "train":
        result["training_normalization_range"] = _training_action_range(
            args.benchmark,
            result,
            buffer=float(args.range_buffer),
        )
    return result


def _default_output_path(benchmark: str, mode: str) -> Path:
    return DEFAULT_STATS_DIR / f"{benchmark}_{mode}_normalization_stats.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help="Dataset root, a single .zarr store, or CALVIN motion-annotation NPZ root.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Output path. Defaults to stats/<benchmark>_<mode>_normalization_stats.json.",
    )
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--num-bins", type=int, default=DEFAULT_NUM_BINS)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="CALVIN NPZ scene_trajectory smoke-test cap.",
    )
    parser.add_argument(
        "--source-kind",
        choices=("auto", "npz", "zarr"),
        default="auto",
        help="Only affects scene_trajectory mode. CALVIN can use NPZ or zarr.",
    )
    parser.add_argument(
        "--percentile-low",
        type=float,
        default=DEFAULT_SCENE_PERCENTILES[0],
        help="Low percentile for scene_trajectory center/scale.",
    )
    parser.add_argument(
        "--percentile-high",
        type=float,
        default=DEFAULT_SCENE_PERCENTILES[1],
        help="High percentile for scene_trajectory center/scale.",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val"),
        default="train",
        help="Split used by action and joint_action modes when --source-root is a dataset root.",
    )
    parser.add_argument(
        "--range-buffer",
        type=float,
        default=0.20,
        help="Buffer fraction for suggested action normalization ranges.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if int(args.chunk_size) <= 0:
        raise ValueError("--chunk-size must be positive.")
    if args.max_samples is not None and int(args.max_samples) <= 0:
        raise ValueError("--max-samples must be positive when provided.")
    if args.max_files is not None and int(args.max_files) <= 0:
        raise ValueError("--max-files must be positive when provided.")
    if int(args.num_bins) <= 1:
        raise ValueError("--num-bins must be greater than 1.")
    if not 0.0 <= args.percentile_low < args.percentile_high <= 100.0:
        raise ValueError(
            "Expected 0 <= --percentile-low < --percentile-high <= 100."
        )

    if args.mode == "scene_trajectory":
        stats = compute_scene_trajectory_stats(args)
    elif args.mode == "joint_action":
        stats = compute_joint_normalization_stats(
            benchmark=args.benchmark,
            source_root=args.source_root,
            split=args.split,
            chunk_size=args.chunk_size,
            num_bins=args.num_bins,
            max_samples=args.max_samples,
        )
    else:
        stats = compute_action_stats(args)

    output_json = args.output_json or _default_output_path(args.benchmark, args.mode)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"Wrote {output_json}")


if __name__ == "__main__":
    main()
