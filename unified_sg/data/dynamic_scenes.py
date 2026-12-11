"""Reader for the dynamic Infinigen episodes (/mnt/ravindu/rvk_HDD/Ravindu/dynamic_scenes/<ROOM>_epNNN).

Layout (see that folder's README): rgb/NNNNNN.png, depth/NNNNNN.npy (metres, 0 = none), instance/NNNNNN.png (uint16
object id, 0 = none), poses/NNNNNN.txt (camera-to-world, OpenCV axes), camera.yaml, camera_path.json (per-frame pass),
events.json, scene_graphs/state_KK.json + timeline.json (which state holds for which frames).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import yaml

DEFAULT_ROOT = "/mnt/ravindu/rvk_HDD/Ravindu/dynamic_scenes"


class Episode:
    def __init__(self, path: str):
        self.path = Path(path)
        cam = yaml.safe_load(open(self.path / "camera.yaml"))
        self.K = np.array([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1]], np.float64)
        self.W, self.H = int(cam["width"]), int(cam["height"])
        self.frames_meta = json.load(open(self.path / "camera_path.json"))["frames"]
        self.n_frames = len(self.frames_meta)
        self.timeline = json.load(open(self.path / "scene_graphs" / "timeline.json"))["states"]
        self.events = json.load(open(self.path / "events.json"))["events"]

    @property
    def name(self) -> str:
        return self.path.name

    def pass_of(self, i: int) -> int:
        return int(self.frames_meta[i]["pass"])

    def rgb(self, i: int) -> np.ndarray:
        return cv2.cvtColor(cv2.imread(str(self.path / "rgb" / f"{i:06d}.png")), cv2.COLOR_BGR2RGB)

    def depth(self, i: int) -> np.ndarray:
        return np.load(self.path / "depth" / f"{i:06d}.npy").astype(np.float32)

    def instance(self, i: int) -> np.ndarray:
        return cv2.imread(str(self.path / "instance" / f"{i:06d}.png"), cv2.IMREAD_UNCHANGED)

    def pose(self, i: int) -> np.ndarray:
        return np.loadtxt(self.path / "poses" / f"{i:06d}.txt").reshape(4, 4)

    def state_index(self, i: int) -> int:
        for s in self.timeline:
            if s["start_frame"] <= i < s["end_frame"]:
                return s["state"]
        return self.timeline[-1]["state"]

    @lru_cache(maxsize=32)
    def graph(self, state: int) -> dict:
        f = next(s["file"] for s in self.timeline if s["state"] == state)
        return json.load(open(self.path / "scene_graphs" / f))

    def nodes(self, i: int) -> dict:
        """{object id (int): node} for the scene graph valid at frame i (objects only, not rooms or bulbs)."""
        return {n["id"]: n for n in self.graph(self.state_index(i))["nodes"] if isinstance(n["id"], int)}

    def changed_objects(self) -> dict:
        """{object id: event type} for objects moved, carried or removed during the episode."""
        out = {}
        for e in self.events:
            if e["type"] in ("move", "carry", "remove"):
                for o in e["objects"]:
                    out[int(o)] = e["type"]
        return out

    def object_masks(self, i: int, kinds=("countable",), min_px: int = 300):
        """(ids [N], masks [N, H, W] bool) of the frame's objects of the given scene-graph kinds."""
        inst = self.instance(i)
        nodes = self.nodes(i)
        ids, masks = [], []
        for o in np.unique(inst):
            o = int(o)
            if o == 0 or o not in nodes or nodes[o]["kind"] not in kinds:
                continue
            m = inst == o
            if m.sum() >= min_px:
                ids.append(o)
                masks.append(m)
        return np.array(ids, np.int64), (np.stack(masks) if masks else np.zeros((0, self.H, self.W), bool))
