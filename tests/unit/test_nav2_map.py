import numpy as np
import pytest

from navigation.nav2_map import occupancy_grid, write_nav2_map


def _flat_table(z=0.45, x=(1.0, 1.5), y=(2.0, 2.3), step=0.01):
    """One layer of 1 cm voxels, like a tabletop in the voxel map."""
    xs, ys = np.meshgrid(np.arange(*x, step), np.arange(*y, step))
    return np.c_[xs.ravel(), ys.ravel(), np.full(xs.size, z)]


def test_flat_table_is_occupied_at_default_threshold():
    pts = np.vstack([_flat_table(), [[0.0, 0.0, 0.0], [3.0, 3.0, 0.0]]])   # floor points set the extent
    grid, (ox, oy) = occupancy_grid(pts, resolution=0.05)
    cx, cy = int((1.25 - ox) / 0.05), int((2.15 - oy) / 0.05)
    assert grid[cy, cx]
    assert not grid[int((0.5 - oy) / 0.05), int((0.5 - ox) / 0.05)]


def test_flat_table_dropped_at_astar_threshold():
    pts = np.vstack([_flat_table(), [[0.0, 0.0, 0.0], [3.0, 3.0, 0.0]]])
    grid, _ = occupancy_grid(pts, resolution=0.05, occ_threshold=100)
    assert not grid.any()


def test_height_band():
    floor = _flat_table(z=0.05)          # below min_height
    ceiling = _flat_table(z=1.6)         # above max_height
    grid, _ = occupancy_grid(np.vstack([floor, ceiling]), resolution=0.05)
    assert not grid.any()


def test_rows_are_y_and_cols_are_x():
    pts = np.vstack([_flat_table(x=(2.0, 2.2), y=(0.0, 0.05)), [[0.0, 0.0, 0.0], [2.2, 1.0, 0.0]]])
    grid, (ox, oy) = occupancy_grid(pts, resolution=0.05, margin=0.0)
    rows, cols = np.nonzero(grid)
    assert ox + cols.min() * 0.05 >= 1.95
    assert oy + rows.max() * 0.05 <= 0.1


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        occupancy_grid(np.zeros((0, 3)))
    with pytest.raises(ValueError):
        occupancy_grid(np.zeros((5, 2)))


def test_write_nav2_map(tmp_path):
    grid = np.zeros((4, 6), bool)
    grid[0, 0] = True                    # lowest y, lowest x
    yaml_path = write_nav2_map(grid, (-1.0, 2.0), 0.05, tmp_path, "room")
    text = yaml_path.read_text()
    assert "image: room.pgm" in text and "origin: [-1.0000, 2.0000, 0.0]" in text
    raw = (tmp_path / "room.pgm").read_bytes()
    header = b"P5\n6 4\n255\n"
    assert raw.startswith(header)
    img = np.frombuffer(raw[len(header):], np.uint8).reshape(4, 6)
    assert img[3, 0] == 0                # bottom-left pixel = grid[0, 0], occupied
    assert (img == 254).sum() == 23
