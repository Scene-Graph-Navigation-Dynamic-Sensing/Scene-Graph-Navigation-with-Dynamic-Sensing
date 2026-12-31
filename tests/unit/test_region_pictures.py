import numpy as np

from task_planning.hypothesis_memory import first_region
from task_planning.region_pictures import intrinsics_of, region_views, score_regions, window


def flat(z=2.0, f=100.0, h=80, w=120):
    v, u = np.mgrid[:h, :w]
    return np.stack([(u - w / 2) * z / f, (v - h / 2) * z / f, np.full((h, w), z)], -1)


def test_window_needs_a_clear_view():
    p = flat()
    K = intrinsics_of(p)
    assert np.allclose(K, (100, 100, 60, 40), atol=1e-6)
    d, (x0, y0, x1, y1) = window((0, 0, 2.0), np.eye(4), K, p, 0.5)
    assert d == 2.0 and np.allclose((x0, y0, x1, y1), (47.5, 27.5, 72.5, 52.5))
    assert window((0, 0, 3.0), np.eye(4), K, p, 0.5) is None         # something stands in front
    assert window((0, 0, -2.0), np.eye(4), K, p, 0.5) is None        # behind the camera
    assert window((3.0, 0, 2.0), np.eye(4), K, p, 0.5) is None       # outside the picture


def test_scores_from_a_visit(tmp_path):
    from PIL import Image
    for d in ("poses", "point", "rgb"):
        (tmp_path / d).mkdir()
    for i in range(4):
        np.savetxt(tmp_path / "poses" / f"{i:06d}.txt", np.eye(4))
        np.save(tmp_path / "point" / f"{i:06d}.npy", flat())
        Image.fromarray(np.full((160, 240, 3), 50 * i, np.uint8)).save(tmp_path / "rgb" / f"{i:06d}.jpg", quality=100)
    R = {"a": {"centroid": [0, 0, 2], "extent": [.1, .1, .1]}, "b": {"centroid": [0, 0, 9], "extent": [.1, .1, .1]}}
    views = region_views(tmp_path, R)
    assert len(views["a"]) == 4 and views["b"] == []
    s = score_regions(tmp_path, views, lambda rgb, w: [rgb.mean() / 255], top=2)
    assert abs(s["a"] - 125 / 255) < 0.01 and s["b"] == 0.0


def test_first_region():
    n = lambda x: {"class": "unknown object", "centroid": [x, 0, 0], "P": 0.9, "kind": "appeared", "size_m": 0.2, "support": "floor_0"}
    left = {"near": n(0.5), "far": n(5.0)}
    assert first_region("jar", left, (0, 0)) == "near"
    assert first_region("jar", left, (0, 0), {"near": 0.02, "far": 0.7}) == "far"
    assert first_region("jar", left, (0, 0), {"near": 0.02, "far": 0.1}) == "near"      # none looks like it


def test_best_guess_of_the_search_script(tmp_path):
    import json
    import re
    import subprocess
    from pathlib import Path
    repo = Path(__file__).resolve().parents[2]
    fn = re.search(r"^best_guess\(\) \{\n.*?^\}\n", (repo / "scripts" / "sim_go_to.sh").read_text(), re.S | re.M).group(0)
    f = tmp_path / "s.json"

    def guess(scores, guessed="1"):
        f.write_text(json.dumps(scores))
        return subprocess.run(["bash", "-c", f"python() {{ python3 \"$@\"; }}\nset -euo pipefail\nGUESSED={guessed}\nTASK_REGION_SCORES={f}\n{fn}\n"
                               "best_guess 'appeared_0 1.5,2.0,0.1' 'appeared_1 -3.0,0.5,0.2'"],
                              capture_output=True, text=True, check=True, cwd=repo).stdout.split()
    assert guess({"appeared_0": 0.01, "appeared_1": 0.4}) == ["appeared_1", "-3.0", "0.5", "0.2"]
    assert guess({"appeared_0": 0.01, "appeared_1": 0.05}) == [] and guess({"appeared_1": 0.9}, "''") == []
