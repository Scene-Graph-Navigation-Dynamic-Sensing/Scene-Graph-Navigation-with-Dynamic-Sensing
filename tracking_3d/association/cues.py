"""Evidence for every (detection, node) pair of a frame.

Each node's shape points are projected into the current camera and tested against the current depth:
  inview      share of its points inside the image and in front of the camera
  visible     share of its points in view and not hidden behind the observed surface
Per pair (arrays [Nd, Nm]):
  proj_in_mask   share of the node's visible projected points that fall inside the detection's mask
  hull_iou       2D IoU of the detection's mask with the convex hull of those points
  dist           3D distance between centroids (m)
  size_diff      sum over the 3 axes of |log extent ratio|
  fit            relative shape fit of the view's points on the node's shape (geometry/shape.py)
  fit_aligned    the same after the best turn + shift (location-free); computed only for nodes that may have moved
                 (dormant, or mostly out of view) and only for each detection's ALIGN_TOP best-looking of them,
                 FIT_FAR elsewhere
  app_dino       best cosine between the detection's DINOv3 token and the node's token bank
  app_sig        best cosine between the detection's SigLIP embedding and the node's SigLIP bank (app_dino if missing)
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..geometry import batched, shape
from ..memory import DORMANT, Node
from ..structures import Detection, Frame

OCC_TOL_M, OCC_TOL_REL = 0.10, 0.05     # a point is hidden if it lies this far behind the observed surface
ALIGN_TOP = 5                           # aligned fit: per detection, for its 5 best-looking candidate nodes
ALIGN_INVIEW = 0.3                      # candidates: dormant nodes and nodes with less than this share in view
FIT_FAR = 5.0                           # aligned fit of the pairs where it is not computed
FIT_POINTS = 64                         # view points used in the shape tests (a well-spread prefix of dense)


def unpack(mask_q: np.ndarray, shape_hw) -> np.ndarray:
    return np.unpackbits(mask_q)[: shape_hw[0] * shape_hw[1]].reshape(shape_hw).astype(bool)


@dataclass
class PairCues:
    proj_in_mask: np.ndarray
    hull_iou: np.ndarray
    dist: np.ndarray
    size_diff: np.ndarray
    fit: np.ndarray
    fit_aligned: np.ndarray
    app_dino: np.ndarray
    app_sig: np.ndarray
    inview: np.ndarray                  # [Nm]
    visible: np.ndarray                 # [Nm]
    dormant: np.ndarray                 # [Nm] bool

    def appearance(self, sig_weight: float) -> np.ndarray:
        return (1 - sig_weight) * self.app_dino + sig_weight * self.app_sig


def project_node(n: Node, frame: Frame):
    """(u, v) of the node's visible points at 1/q resolution, and its inview / visible shares."""
    ui, vi, inimg, vis = shape.project_points(n.V, frame.c2w, frame.K, frame.depth_q, frame.q, OCC_TOL_M, OCC_TOL_REL)
    return ui[vis], vi[vis], float(inimg.mean()), float(vis.mean())


def node_visibility(nodes: list[Node], frame: Frame) -> np.ndarray:
    """[Nm, 2] (inview, visible) of every node."""
    return np.array([project_node(n, frame)[2:] for n in nodes], np.float32).reshape(len(nodes), 2)


def pair_cues(dets: list[Detection], nodes: list[Node], frame: Frame) -> PairCues:
    Nd, Nm = len(dets), len(nodes)
    hw = frame.shape
    proj = [project_node(n, frame) for n in nodes]
    dm = np.stack([unpack(d.mask_q, hw) for d in dets])                         # [Nd, h, w]
    proj_in_mask = np.zeros((Nd, Nm), np.float32)
    hull = np.zeros((Nm,) + tuple(hw), np.uint8)
    for j, (u, v, _, _) in enumerate(proj):
        if len(u) >= 3:
            proj_in_mask[:, j] = dm[:, v, u].mean(1)
            cv2.fillConvexPoly(hull[j], cv2.convexHull(np.stack([u, v], 1).astype(np.int32)), 1)
    hf = hull.reshape(Nm, -1).astype(np.float32)
    inter = dm.reshape(Nd, -1).astype(np.float32) @ hf.T
    hull_iou = inter / np.maximum(dm.sum((1, 2))[:, None] + hf.sum(1)[None] - inter, 1)

    dc = np.stack([d.centroid for d in dets]); nc = np.stack([n.centroid for n in nodes])
    de = np.stack([d.extent for d in dets]); ne = np.stack([n.extent for n in nodes])
    dist = np.linalg.norm(dc[:, None] - nc[None], axis=-1)
    size_diff = np.abs(np.log(np.maximum(de, 0.01))[:, None] - np.log(np.maximum(ne, 0.01))[None]).sum(-1)

    P = np.stack([d.dense[:FIT_POINTS] for d in dets])                         # [Nd, 64, 3]
    Vs, sps = shape.pad_stack([n.V for n in nodes]), np.array([n.sp for n in nodes], np.float32)
    fit = batched.fit_matrix(P, Vs, sps)

    dt = np.stack([d.token for d in dets])
    app_dino = np.stack([(dt @ np.stack(n.bank).T).max(1) for n in nodes], 1).astype(np.float32)
    app_sig = app_dino.copy()
    if dets[0].sig is not None:
        ds = np.stack([d.sig for d in dets]).astype(np.float32)
        for j, n in enumerate(nodes):
            if n.sbank:
                app_sig[:, j] = (ds @ np.stack(n.sbank).astype(np.float32).T).max(1)

    inview = np.array([p[2] for p in proj], np.float32)
    visible = np.array([p[3] for p in proj], np.float32)
    dormant = np.array([n.state == DORMANT for n in nodes])

    # location-free shape test, for nodes that may have moved: all pairs of the frame in one batch
    cand = dormant | (inview < ALIGN_INVIEW)
    fit_aligned = np.where(cand[None], FIT_FAR, fit).astype(np.float32)
    cj = np.nonzero(cand)[0]
    if len(cj):
        looks = app_dino[:, cj] + app_sig[:, cj]
        pairs = [(i, j) for i in range(Nd) for j in cj[np.argsort(-looks[i])[:ALIGN_TOP]]]
        ii, jj = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
        fit_aligned[ii, jj] = batched.align_batch(P[ii], shape.pad_stack([nodes[j].V for j in jj]),
                                                  np.array([nodes[j].sp for j in jj], np.float32))
    return PairCues(proj_in_mask, hull_iou, dist, size_diff, fit, fit_aligned, app_dino, app_sig,
                    inview, visible, dormant)
