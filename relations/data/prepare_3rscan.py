#!/usr/bin/env python3
"""3RScan + 3DSSG -> relation training / test data (scene_graph env: open3d, plyfile).

Per scan, the same frames as evaluation/relations/prepare_3rscan.py on main (every 2nd frame,
the GT instance mesh ray-cast from the frame's pose for an object-id image, both turned upright),
but read straight from sequence.zip: nothing is extracted into the dataset folder. Also saved:

  points.npz   every object's surface points (mesh vertices + about one sample per 2 x 2 cm,
               thinned to a 2 cm grid), floor shifted to z = 0: the 3D side of stage 2
  meta.json    camera, objects, frames, 3DSSG relations; for the scans main's evaluation used,
               also its voxel-geometry relations (copied from its meta.json) for the baseline

The split is by room (3RScan reference scan): main's 60 evaluation scans are the test set and
no training scan is a rescan of a test room.

    python relations/data/prepare_3rscan.py --out /mnt/.../relations_data [--workers 8]
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

SCANS = Path("/mnt/ravindu/rvk_HDD/Ravindu/datasets/3rscan/3rscan_data")     # the team's download (read only)
OWN_SCANS = Path("/mnt/ravindu/rvk_HDD/Piumal_sgn_unified/3rscan")           # relations/data/download_3rscan.py


def scan_dir(scan: str) -> Path:
    """Where a scan's data is: our own download if it is complete there, else the team's folder.
    Zero-byte files (placeholders of an unfinished download) count as missing."""
    for root in (OWN_SCANS, SCANS):
        d = root / scan
        ply = d / "labels.instances.annotated.v2.ply"
        z = d / "sequence.zip"
        if ply.exists() and ply.stat().st_size > 0 and (
                (z.exists() and z.stat().st_size > 0)
                or ((d / "sequence" / "_info.txt").exists() and (d / "sequence" / "_info.txt").stat().st_size > 0)):
            return d
    return SCANS / scan
META_3RSCAN = Path("/mnt/ravindu/rvk_HDD/Ravindu/datasets/3rscan/meta/3RScan.json")
SSG = Path("/home/ravindu/SceneGraphNav/datasets/3dssg")
MAIN_EVAL = Path("/home/ravindu/SceneGraphNav/results/relations_3dssg")   # main's prepared test scans (read only)
log = logging.getLogger("prepare")


def split(n_val_rooms: int = 8, seed: int = 0) -> dict:
    """{"train", "val", "test"}: scan ids, disjoint by room."""
    rooms = {}
    for r in json.load(open(META_3RSCAN)):
        rooms[r["reference"]] = r["reference"]
        for s in r["scans"]:
            rooms[s["reference"]] = r["reference"]
    rel = {s["scan"] for s in json.load(open(SSG / "relationships.json"))["scans"]}
    cand = sorted(s for s in rel if (MAIN_EVAL / s / "meta.json").exists() or scan_dir(s).parent == OWN_SCANS)
    test = sorted(s for s in cand if (MAIN_EVAL / s / "meta.json").exists())
    test_rooms = {rooms[s] for s in test}
    rest = [s for s in cand if s not in test and rooms[s] not in test_rooms]
    rest_rooms = sorted({rooms[s] for s in rest})
    val_rooms = set(np.random.default_rng(seed).choice(rest_rooms, n_val_rooms, replace=False).tolist())
    return {"train": [s for s in rest if rooms[s] not in val_rooms],
            "val": [s for s in rest if rooms[s] in val_rooms], "test": test}


class Sequence:
    """sequence/ if it was extracted, else sequence.zip, read in place."""

    def __init__(self, sdir: Path):
        self.dir = sdir / "sequence"
        self.zip = None if (self.dir / "_info.txt").exists() else zipfile.ZipFile(sdir / "sequence.zip")

    def names(self):
        files = self.zip.namelist() if self.zip else [p.name for p in self.dir.iterdir()]
        return sorted(Path(f).name.split(".")[0] for f in files if f.endswith(".pose.txt"))

    def read(self, name: str) -> bytes:
        return self.zip.read(name) if self.zip else (self.dir / name).read_bytes()

    def info(self) -> dict:
        info = dict(l.split("=", 1) for l in self.read("_info.txt").decode().splitlines() if "=" in l)
        info = {k.strip(): v.strip() for k, v in info.items()}
        K = np.array(info["m_calibrationColorIntrinsic"].split(), float).reshape(4, 4)[:3, :3]
        return {"K": K, "W": int(info["m_colorWidth"]), "H": int(info["m_colorHeight"])}


def prepare(scan: str, out_root: str, frame_stride: int = 2) -> str:
    import open3d as o3d
    from plyfile import PlyData
    from evaluation.relations.prepare_3rscan import sample_surface, upright_k

    out = Path(out_root) / scan
    if (out / "meta.json").exists() and json.loads((out / "meta.json").read_text())["frames"]:
        return f"{scan}: done already"
    seq = Sequence(scan_dir(scan))
    try:
        info = seq.info()
    except KeyError:                  # _info.txt is empty in some extracted sequences: main's meta.json has the camera
        m = json.loads((MAIN_EVAL / scan / "meta.json").read_text())
        info = {"K": np.asarray(m["K"]), "W": m["W"], "H": m["H"]}
    ply = PlyData.read(str(scan_dir(scan) / "labels.instances.annotated.v2.ply"))
    v = ply["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    vid = np.asarray(v["objectId"], np.int64)
    faces = np.vstack(ply["face"]["vertex_indices"]).astype(np.int64)
    face_obj = vid[faces[:, 0]]

    objs = {s["scan"]: s for s in json.load(open(SSG / "objects.json"))["scans"]}[scan]
    labels = {str(int(o["id"])): o["label"] for o in objs["objects"]}
    rels = {s["scan"]: s for s in json.load(open(SSG / "relationships.json"))["scans"]}[scan]
    gt = [[str(s), str(o), p] for s, o, _, p in rels["relationships"]]

    mesh = o3d.t.geometry.TriangleMesh()
    mesh.vertex.positions = o3d.core.Tensor(xyz.astype(np.float32))
    mesh.triangle.indices = o3d.core.Tensor(faces.astype(np.int32))
    rc = o3d.t.geometry.RaycastingScene()
    rc.add_triangles(mesh)

    (out / "frames").mkdir(parents=True, exist_ok=True)
    frames = []
    for name in seq.names()[::frame_stride]:
        try:
            c2w = np.loadtxt(io.StringIO(seq.read(f"{name}.pose.txt").decode()))
        except ValueError:            # a few pose files in the downloads are zero bytes
            continue
        if c2w.shape != (4, 4) or not np.isfinite(c2w).all():
            continue
        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
            o3d.core.Tensor(info["K"]), o3d.core.Tensor(np.linalg.inv(c2w)), info["W"], info["H"])
        prim = rc.cast_rays(rays)["primitive_ids"].numpy().astype(np.int64)
        ids = np.zeros(prim.shape, np.uint16)
        ok = prim != o3d.t.geometry.RaycastingScene.INVALID_ID
        ids[ok] = face_obj[prim[ok]]
        k = upright_k(c2w)
        rgb = cv2.imdecode(np.frombuffer(seq.read(f"{name}.color.jpg"), np.uint8), cv2.IMREAD_COLOR)
        cv2.imwrite(str(out / "frames" / f"{name}.jpg"), np.ascontiguousarray(np.rot90(rgb, k)),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(out / "frames" / f"{name}.ids.png"), np.ascontiguousarray(np.rot90(ids, k)))
        frames.append({"name": name, "rot_k": int(k), "c2w": c2w.tolist()})

    if not frames and (MAIN_EVAL / scan / "meta.json").exists():
        # The raw frames of some scans are zero-byte files now; main's evaluation rendered them before,
        # with the same code (checked pixel-identical where both exist), so its copies are used.
        import shutil
        for f in json.loads((MAIN_EVAL / scan / "meta.json").read_text())["frames"]:
            for ext in (".jpg", ".ids.png"):
                shutil.copyfile(MAIN_EVAL / scan / "frames" / f"{f['name']}{ext}", out / "frames" / f"{f['name']}{ext}")
            frames.append({"name": f["name"], "rot_k": f["rot_k"], "c2w": None, "from_main": True})
    if not frames:
        raise RuntimeError("no readable frames")

    # object surface points, floor at z = 0 (as main's prepare does for its geometry relations)
    dense, dense_id = sample_surface(xyz, vid, faces, face_obj)
    floor = np.isin(vid, [int(i) for i, l in labels.items() if l == "floor"])
    z0 = float(np.percentile(xyz[floor, 2], 2) if floor.sum() > 100 else np.percentile(xyz[:, 2], 1))
    dense = dense - np.array([0.0, 0.0, z0])
    cell = np.floor(dense / 0.02).astype(np.int64)
    _, keep = np.unique(np.concatenate([cell, dense_id[:, None]], 1), axis=0, return_index=True)
    keep = np.sort(keep)
    np.savez_compressed(out / "points.npz", points=dense[keep].astype(np.float32),
                        ids=dense_id[keep].astype(np.int32), z0=z0)

    meta = {"scan": scan, "K": info["K"].tolist(), "W": info["W"], "H": info["H"], "z0": z0,
            "objects": labels, "frames": frames, "gt": gt}
    main_meta = MAIN_EVAL / scan / "meta.json"
    if main_meta.exists():
        m = json.loads(main_meta.read_text())
        for key in ("voxel_tree", "voxel_next_to", "voxel_extra"):
            if key in m:
                meta[key] = m[key]
    (out / "meta.json").write_text(json.dumps(meta))
    return f"{scan}: {len(frames)} frames, {len(labels)} objects, {len(gt)} GT relations, {len(keep)} points"


def prepare_safe(scan: str, out_root: str) -> str:
    try:
        return prepare(scan, out_root)
    except Exception as e:            # a broken download: the scan is left out, and said so
        return f"{scan}: FAILED ({type(e).__name__}: {e})"[:300]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first N scans (a quick check)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    sp = split()
    scans = sp["test"] + sp["val"] + sp["train"]
    scans = scans[:args.limit] if args.limit else scans
    log.info("train %d / val %d / test %d scans; preparing %d",
             len(sp["train"]), len(sp["val"]), len(sp["test"]), len(scans))
    with ProcessPoolExecutor(args.workers) as ex:
        for i, msg in enumerate(ex.map(prepare_safe, scans, [str(args.out)] * len(scans))):
            log.info("[%d/%d] %s", i + 1, len(scans), msg)
    # keep only the scans that were prepared, and the cross-validation folds of an earlier run
    old = json.loads((args.out / "split.json").read_text()) if (args.out / "split.json").exists() else {}
    ok = lambda s: (args.out / s / "meta.json").exists() and json.loads((args.out / s / "meta.json").read_text())["frames"]  # noqa: E731
    sp = {k: [s for s in v if ok(s)] for k, v in sp.items()}
    if "folds" in old:
        sp["folds"] = old["folds"]
    (args.out / "split.json").write_text(json.dumps(sp, indent=1))
    log.info("prepared: train %d / val %d / test %d scans", len(sp["train"]), len(sp["val"]), len(sp["test"]))


if __name__ == "__main__":
    main()
