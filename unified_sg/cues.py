"""2D/3D pair cues between this frame's detections and the memory nodes (M2).

Per memory node (its vertex model projected into the current camera and tested against the current depth):
  inview   share of its points inside the image, in front of the camera
  visible  share of its points in view and not behind the observed surface
Per pair (detection i, node j), the columns of E [Nd, Nm, C]:
"""
from __future__ import annotations

import cv2
import numpy as np

from unified_sg import gpu_ops, vertex_model as vm

CUE_NAMES = ["last_mask_iou", "proj_in_mask", "proj_box_iou", "visible", "inview", "dist3d", "dist3d_rel", "size_diff",
             "shape_fit", "cos_max", "cos_mean", "dt", "hits", "dormant", "tentative", "depth_valid",
             "shape_fit_al", "hull_iou", "sig_max", "mean_dist", "node_diag", "size_up"]
__doc__ += "\n".join(f"  {i:2d} {n}" for i, n in enumerate(CUE_NAMES))
C = len(CUE_NAMES)
OCC_TOL_M, OCC_TOL_REL = 0.10, 0.05
ALIGN_TOP = 5              # aligned shape fit: for each detection's 5 most similar-looking relocatable nodes
RELOC_INVIEW = 0.3         # relocatable = dormant, or less than this share of its vertices in view (it can't be "here")
FIT_FAR = 5.0              # relative fit given to pairs where it is not computed


def unpack(mask_q: np.ndarray, shape) -> np.ndarray:
    return np.unpackbits(mask_q)[: shape[0] * shape[1]].reshape(shape).astype(bool)


def project(nodes, c2w, K, depth_q, Q, shape):
    """Per node: (u, v) of its visible vertices at 1/Q resolution, inview share, visible share."""
    out = []
    for n in nodes:
        ui, vi, inimg, vis = vm.project_points(n.V, c2w, K, depth_q, Q, shape, OCC_TOL_M, OCC_TOL_REL)
        out.append((ui[vis], vi[vis], inimg.mean(), vis.mean()))
    return out


def _box_iou(a, b):
    """a [Na, 4], b [Nb, 4] xyxy -> [Na, Nb]."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None] - inter, 1e-6)


def pair_cues(dets: list, nodes: list, fi: int, c2w, K, depth_q, Q, shape):
    """-> E [Nd, Nm, C] float32, node_vis [Nm, 2] (inview, visible)."""
    Nd, Nm = len(dets), len(nodes)
    E = np.zeros((Nd, Nm, C), np.float32)
    if Nd == 0 or Nm == 0:
        return E, np.zeros((Nm, 2), np.float32)
    proj = project(nodes, c2w, K, depth_q, Q, shape)
    dm = np.stack([unpack(d["mask_q"], shape) for d in dets])                      # [Nd, h, w]
    nm = np.stack([unpack(n.mask_q, shape) for n in nodes])
    inter = dm.reshape(Nd, -1).astype(np.float32) @ nm.reshape(Nm, -1).T.astype(np.float32)
    E[..., 0] = inter / np.maximum(dm.sum((1, 2))[:, None] + nm.sum((1, 2))[None] - inter, 1)
    pboxes = np.zeros((Nm, 4), np.float32)
    hull = np.zeros((Nm,) + tuple(shape), np.uint8)
    for j, (u, v, inview, vis) in enumerate(proj):
        if len(u) >= 3:
            E[:, j, 1] = dm[:, v, u].mean(1)
            pboxes[j] = [u.min(), v.min(), u.max() + 1, v.max() + 1]
            cv2.fillConvexPoly(hull[j], cv2.convexHull(np.stack([u, v], 1).astype(np.int32)), 1)
        E[:, j, 3], E[:, j, 4] = vis, inview
    hf = hull.reshape(Nm, -1).astype(np.float32)
    hi = dm.reshape(Nd, -1).astype(np.float32) @ hf.T
    E[..., 17] = hi / np.maximum(dm.sum((1, 2))[:, None] + hf.sum(1)[None] - hi, 1)
    E[..., 2] = _box_iou(np.stack([d["box_q"] for d in dets]), pboxes)
    dc = np.stack([d["centroid"] for d in dets]); nc = np.stack([n.centroid for n in nodes])
    dist = np.linalg.norm(dc[:, None] - nc[None], axis=-1)
    ne = np.stack([n.extent for n in nodes]); de = np.stack([d["extent"] for d in dets])
    E[..., 5] = np.log1p(dist)
    E[..., 6] = np.log1p(dist / (0.5 * np.linalg.norm(ne, axis=1)[None] + 0.05))
    E[..., 7] = np.abs(np.log(np.maximum(de, 0.01))[:, None] - np.log(np.maximum(ne, 0.01))[None]).sum(-1)
    P = np.stack([d["dense"][:64] for d in dets])                                  # [Nd, 64, 3] this view's points
    fit = gpu_ops.fit_matrix(P, vm.pad_stack([n.V for n in nodes]), np.array([n.sp for n in nodes], np.float32))
    E[..., 8] = np.log1p(fit)
    sp = np.array([n.sp for n in nodes], np.float32)
    E[..., 19] = fit * sp[None]                                   # mean distance (m), view points -> nearest node point
    E[..., 20] = np.linalg.norm(ne, axis=1)[None]                # node size (extent diagonal, m)
    E[..., 21] = np.maximum(np.log(np.maximum(de, 0.01))[:, None] - np.log(np.maximum(ne, 0.01))[None], 0).sum(-1)
    dt = np.stack([d["token"] for d in dets])
    E[..., 9] = np.stack([(dt @ np.stack(n.bank).T).max(1) for n in nodes], 1)
    E[..., 10] = dt @ np.stack([n.token for n in nodes]).T
    # SigLIP (second appearance embedding, when the cache has it): best match over the node's SigLIP bank, else DINO's
    E[..., 18] = E[..., 9]
    if dets[0].get("sig") is not None:
        ds = np.stack([d["sig"] for d in dets]).astype(np.float32)
        for j, n in enumerate(nodes):
            if n.sbank:
                E[:, j, 18] = (ds @ np.stack(n.sbank).astype(np.float32).T).max(1)
    E[..., 11] = np.log1p(np.array([fi - n.last_seen for n in nodes]))[None]
    E[..., 12] = np.log1p(np.array([n.hits for n in nodes]))[None]
    E[..., 13] = np.array([n.state == 2 for n in nodes], np.float32)[None]
    E[..., 14] = np.array([n.state == 0 for n in nodes], np.float32)[None]
    E[..., 15] = np.array([d["depth_valid"] for d in dets])[:, None]
    # aligned fit (best turn about the vertical + shift): location-free shape check for relocatable nodes
    reloc = (E[0, :, 13] > 0) | (E[0, :, 4] < RELOC_INVIEW)
    fal = np.where(reloc[None], FIT_FAR, fit)
    dorm = np.nonzero(reloc)[0]
    if len(dorm):                         # all (detection, candidate node) alignments of the frame in one batch
        pairs = [(i, j) for i in range(Nd) for j in dorm[np.argsort(-(E[i, dorm, 9] + E[i, dorm, 18]))[:ALIGN_TOP]]]
        ii, jj = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
        cost, _ = gpu_ops.align_batch(P[ii], vm.pad_stack([nodes[j].V for j in jj]),
                                      np.array([nodes[j].sp for j in jj], np.float32))
        fal[ii, jj] = cost
    E[..., 16] = np.log1p(fal)
    node_vis = np.array([[p[2], p[3]] for p in proj], np.float32)
    return E, node_vis


PRES_TOL_M, PRES_TOL_REL = 0.10, 0.05


def region_feature(fmap, weight):
    """fmap [G, G, d] float16, weight [G, G] -> unit mean feature (None if empty)."""
    w = weight.astype(np.float32)
    if w.sum() < 1e-3:
        return None
    f = np.tensordot(w, fmap.astype(np.float32), axes=([0, 1], [0, 1])) / w.sum()
    return f / max(float(np.linalg.norm(f)), 1e-8)


def mask_weight(mask, G):
    """Boolean mask (any resolution) -> share of each of the G x G cells it covers."""
    return cv2.resize(mask.astype(np.float32), (G, G), interpolation=cv2.INTER_AREA)


def presence(node, c2w, K, depth_q, Q, shape, fmap):
    """Is an undetected node still there? -> (appearance cos of the features inside its projected outline vs its
    reference, share of its visible vertices that sit on the observed surface (not in front of a farther one))."""
    ui, vi, inimg, vis = vm.project_points(node.V, c2w, K, depth_q, Q, shape, OCC_TOL_M, OCC_TOL_REL)
    if vis.sum() < 3 or node.pref is None:
        return 0.0, 0.0
    w2c = np.linalg.inv(c2w)
    z = (node.V[vis] @ w2c[:3, :3].T + w2c[:3, 3])[:, 2]
    d = depth_q[vi[vis], ui[vis]].astype(np.float32)
    on = (d > 0) & (np.abs(d - z) < np.maximum(PRES_TOL_M, PRES_TOL_REL * z))
    hull = np.zeros(tuple(shape), np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.stack([ui[vis], vi[vis]], 1).astype(np.int32)), 1)
    f = region_feature(fmap, mask_weight(hull, fmap.shape[0]))
    return (float(f @ node.pref) if f is not None else 0.0), float(on.mean())
