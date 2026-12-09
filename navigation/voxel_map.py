"""PersistedVoxelMap -- closes the gap that made standalone navigation
planning impossible: scene_graph/storage/serializer.py never persisted the
fusion pipeline's ViewDataset (bounds + occupied-voxel index/color map), only
the scene graph and node centroids, because the voxel map only exists
in-memory during a single pipeline run.

This is a deliberately minimal reimplementation of just the read-only
voxel-index API that navigation/core/occupancy.py and
navigation/core/path_facade.py need (`bounds`, `indexes_colors_mapping_dict`,
`index_to_point`, `index_to_pcd`) -- NOT a general ViewDataset replacement.
The encode/decode formulas below are copied from
Scene-Graph-Generation/dovsg/memory/view_dataset.py's
point_to_voxel/voxel_to_point/voxel_to_index/index_to_voxel, so a
PersistedVoxelMap decodes indexes produced by the real ViewDataset
identically.

Kept in sync by contract with scene_graph/storage/serializer.py's
`voxel_map` pickle block (see `build_voxel_map_snapshot` there) -- if either
side's encoding changes, the other must change with it. The block holds the
voxels as two arrays (voxel_indexes, voxel_colors); pickles saved before
2026-12-09 hold the dict itself (indexes_colors_mapping_dict) and still load.
In memory the map is always the dict.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from navigation.core.bounds import Bounds


class VoxelMapNotPersistedError(Exception):
    """Raised when a saved scene graph .pkl predates voxel_map persistence
    (or otherwise has no voxel_map block), so navigation can't run against
    it -- the scene must be re-saved via a fresh fusion + save_scene_graph
    run first."""


@dataclass
class PersistedVoxelMap:
    resolution: float
    bounds: Bounds
    indexes_colors_mapping_dict: dict[int, tuple[float, float, float]]
    voxel_num: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.voxel_num = (
            (self.bounds.higher_bound - self.bounds.lower_bound) / self.resolution
        ).astype(np.int32)

    def point_to_voxel(self, points) -> np.ndarray:
        points = np.asarray(points)
        return np.floor((points - self.bounds.lower_bound) / self.resolution).astype(np.int32)

    def voxel_to_point(self, voxels) -> np.ndarray:
        voxels = np.asarray(voxels)
        return voxels * self.resolution + self.bounds.lower_bound

    def voxel_to_index(self, voxels) -> np.ndarray:
        voxels = np.asarray(voxels)
        return (
            voxels[..., 0] * self.voxel_num[1] * self.voxel_num[2]
            + voxels[..., 1] * self.voxel_num[2]
            + voxels[..., 2]
        )

    def index_to_voxel(self, indexes) -> np.ndarray:
        indexes = np.asarray(indexes)
        voxels = np.zeros(indexes.shape + (3,), dtype=np.int32)
        voxels[..., 2] = indexes % self.voxel_num[2]
        indexes = indexes // self.voxel_num[2]
        voxels[..., 1] = indexes % self.voxel_num[1]
        voxels[..., 0] = indexes // self.voxel_num[1]
        return voxels

    def point_to_index(self, points) -> np.ndarray:
        return self.voxel_to_index(self.point_to_voxel(points))

    def index_to_point(self, indexes) -> np.ndarray:
        return self.voxel_to_point(self.index_to_voxel(indexes))

    def index_to_pcd(self, indexes):
        """Only used by the optional 3D Open3D visualization path -- lazy
        import so open3d isn't a hard dependency of navigation/ otherwise."""
        import open3d as o3d

        points = self.index_to_point(indexes)
        colors = np.array([self.indexes_colors_mapping_dict[idx] for idx in indexes])
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        return pcd

    def voxel_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """(voxel indexes (N,) int64, colours (N, 3) float32) of the map. For a map loaded from the array format and
        never edited since, the loaded arrays; otherwise read from the dict."""
        frozen = getattr(self, "_frozen_arrays", None)
        d = self.indexes_colors_mapping_dict
        if frozen is not None and d is frozen[2] and not d.written:
            return frozen[0], frozen[1]
        return voxel_dict_to_arrays(d)

    @classmethod
    def from_dict(cls, d: dict | None) -> "PersistedVoxelMap":
        if d is None:
            raise VoxelMapNotPersistedError(
                "This scene graph .pkl has no persisted voxel_map -- it was saved before "
                "navigation support was added, or by a caller that didn't pass view_dataset "
                "to save_scene_graph(). Re-run the fusion pipeline and save the scene again."
            )
        xmin, xmax, ymin, ymax, zmin, zmax = d["bounds"]
        bounds = Bounds(xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, zmin=zmin, zmax=zmax)
        if "voxel_indexes" in d:            # array format (serializer.build_voxel_map_snapshot)
            idx = np.asarray(d["voxel_indexes"], dtype=np.int64)
            cols = np.asarray(d["voxel_colors"], dtype=np.float32)
            colours = WriteTrackingDict(zip(idx.tolist(), cols))
            vm = cls(resolution=d["resolution"], bounds=bounds, indexes_colors_mapping_dict=colours)
            vm._frozen_arrays = (idx, cols, colours)      # valid while this dict is the map's and unwritten
            return vm
        return cls(                         # dict format: pickles saved before 2026-12-09
            resolution=d["resolution"],
            bounds=bounds,
            indexes_colors_mapping_dict=d["indexes_colors_mapping_dict"],
        )


def _noting_write(name: str):
    base = getattr(dict, name)

    def method(self, *a, **k):
        self.written = True
        return base(self, *a, **k)
    method.__name__ = name
    return method


class WriteTrackingDict(dict):
    """A dict that notes any write (written = True), so arrays it was built from are known to be stale. Reads are
    the plain dict's."""
    written = False
    __setitem__ = _noting_write("__setitem__")
    __delitem__ = _noting_write("__delitem__")
    pop = _noting_write("pop")
    popitem = _noting_write("popitem")
    update = _noting_write("update")
    setdefault = _noting_write("setdefault")
    clear = _noting_write("clear")

    def __reduce__(self):                   # pickles as a plain dict
        return dict, (dict(self),)


def voxel_dict_to_arrays(colours) -> tuple[np.ndarray, np.ndarray]:
    """{voxel index: colour} -> (indexes (N,) int64, colours (N, 3) float32). A missing colour (None) becomes grey."""
    n = len(colours)
    idx = np.fromiter(colours.keys(), dtype=np.int64, count=n)
    try:
        cols = np.fromiter(colours.values(), dtype=np.dtype((np.float64, 3)), count=n).astype(np.float32)
    except (TypeError, ValueError):         # colours of another shape, or scalars
        cols = np.array([(np.nan,) * 3 if c is None else np.broadcast_to(np.asarray(c, np.float64).ravel()[:3], 3)
                         for c in colours.values()], dtype=np.float32).reshape(n, 3)
    cols[np.isnan(cols).any(1)] = 0.5       # fromiter reads None as NaN
    return idx, cols
