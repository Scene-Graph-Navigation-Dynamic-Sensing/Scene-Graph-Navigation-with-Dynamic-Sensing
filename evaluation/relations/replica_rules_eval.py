#!/usr/bin/env python3
"""The relation rules on several annotated Replica scenes at once (ground-truth objects, and optionally a run's
objects), for tuning on some scenes and testing on others.

    python evaluation/relations/replica_rules_eval.py --scenes room_0 room_1 ... [--pipeline] [--errors]
        [--set KEY=VALUE ...] [--out report.json]

Annotations are normalised as in replica_gt_eval.py. Two scores:
  strict   every annotated triple must be predicted
  fair     the graph gives an object one support and calls it "above floor" only when nothing holds it, so
           - of several annotated supports of one object (chair on rug, chair on floor) one is enough,
           - "above floor" is not required of an object annotated "attached to" something.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from evaluation.relations import replica_relations as rr  # noqa: E402
from evaluation.relations.replica_gt_eval import GT_DIR, PREDICATES, canon, triples  # noqa: E402

SUPPORT = ("on", "inside", "belong")
RESULTS = Path("/home/ravindu/SceneGraphNav/results/replica_yoloe_main")


_ORIGINAL: dict = {}


def _shape(job):
    compute, points, alpha = job
    np.random.seed(0)           # the footprint is jittered: same points, same shape
    return compute(points, alpha)


class FootprintCache:
    """dovsg_relations._footprint, kept on disk by the points' hash: the alpha shapes take ~97% of the time and do
    not depend on any setting tuned here but alphashape_alpha (part of the key)."""

    def __init__(self, path: Path):
        import pickle

        from scene_graph.builder import dovsg_relations as dr
        self.path, self.pickle, self.new = path, pickle, 0
        self.compute = _ORIGINAL.setdefault("f", dr._footprint)
        self.d = pickle.loads(path.read_bytes()) if path.exists() else {}

    def install(self):
        from scene_graph.builder import dovsg_relations as dr
        dr._footprint = self

    @staticmethod
    def key(points, alpha):
        import hashlib
        return hashlib.sha1(np.ascontiguousarray(points).tobytes()).hexdigest() + f"_{alpha}"

    def __call__(self, points, alpha):
        k = self.key(points, alpha)
        if k not in self.d:
            self.d[k], self.new = _shape((self.compute, points, alpha)), self.new + 1
        return self.d[k]

    def fill(self, clouds, alpha, workers):
        from multiprocessing import get_context
        jobs = {self.key(p, alpha): (self.compute, p, alpha) for p in clouds}
        jobs = {k: j for k, j in jobs.items() if k not in self.d}
        if jobs:
            with get_context("fork").Pool(workers) as pool:
                for k, s in zip(jobs, pool.imap(_shape, jobs.values())):
                    self.d[k] = s
            self.new += len(jobs)

    def save(self):
        if self.new:
            self.path.write_bytes(self.pickle.dumps(self.d))


class Scene:
    """Ground-truth objects of a scene in the pipeline's gravity-aligned frame, thinned to `resolution`."""

    def __init__(self, scene, resolution, tag="yoloe_main", results=RESULTS, cache: Path | None = None):
        self.scene, self.name, self.results = scene, f"replica_{scene}_{tag}", results / scene
        f = cache / f"{scene}_{resolution}.npz" if cache else None
        rows = list(csv.DictReader(open(self.results / "gt_objects.csv")))
        self.visible = {int(r["gt_object_id"]) for r in rows if r["kind"] == "countable" and r["visible"] == "True"}
        self.shapes = FootprintCache(cache / f"{scene}_footprints.pkl") if cache else None
        if f and f.exists():
            z = np.load(f, allow_pickle=True)
            self.pts, self.oid, self.labels = z["pts"], z["oid"], json.loads(str(z["labels"]))
        else:
            from evaluation.replica_gt import load_replica_gt
            T = np.asarray(json.loads((REPO / "data/processed" / self.name / "gravity_alignment.json")
                                      .read_text())["transform"])
            gt = load_replica_gt(rr.GT_ROOT / scene)
            p = gt.xyz @ T[:3, :3].T + T[:3, 3]
            keep = rr.grid(p, resolution)
            self.pts, self.oid = p[keep], gt.object_id[keep]
            self.labels = {str(o): str(v["class"]) for o, v in gt.objects.items()}
            if f:
                cache.mkdir(parents=True, exist_ok=True)
                np.savez(f, pts=self.pts, oid=self.oid, labels=json.dumps(self.labels))
        floor = [int(o) for o, c in self.labels.items() if c == "floor"]
        fp = self.pts[np.isin(self.oid, floor)]
        self.floor_z = float(np.median(fp[:, 2])) if len(fp) else 0.0

    def label(self, o):
        return o if o in ("floor", "wall") else f"{self.labels.get(str(o), '?')}({o})"

    def rules(self, sg, root):
        """The rules on the ground-truth objects -> graph"""
        inst = []
        for o in sorted(self.visible):
            idx = np.nonzero(self.oid == o)[0]
            if len(idx) >= 20:
                inst.append({"class_id": str(o), "class_name": self.labels[str(o)], "indexes": idx})
        pts = self.pts

        class _VD:
            @staticmethod
            def index_to_point(i):
                return pts[np.asarray(i)]
        np.random.seed(0)           # the footprints are jittered
        return rr.build(_VD(), inst, sg, root, scene_points=pts)

    def fused(self):
        from navigation.voxel_map import PersistedVoxelMap
        from scene_graph.storage.serializer import load_scene_graph
        payload = load_scene_graph(self.results / "scene_graph" / f"{self.name}.pkl")
        return PersistedVoxelMap.from_dict(payload["voxel_map"]), payload["instance_objects"]

    def pipeline(self, sg, root):
        """The rules on the run's fused objects -> (triples in ground-truth ids, found ids)"""
        vm, objs = self.fused()
        np.random.seed(0)
        g = rr.build(vm, objs, sg, root)
        m = {r["node_id"]: r["gt_object_id"] for r in csv.DictReader(open(self.results / "nodes.csv"))
             if r["gt_object_id"] and int(r["gt_object_id"]) in self.visible}
        return triples(g, lambda x: m.get(x)), set(m.values())

    def annotation(self, contact_m=0.03, floor_contact_m=0.10):
        raw = json.loads((GT_DIR / f"{self.scene}_raw.json").read_text())
        out, changes, trees = set(), [], {}
        for r in raw["relations"]:
            s, p, o = canon(r)
            sp = self.pts[self.oid == int(s)]
            if p in ("on", "above") and o != "wall" and len(sp):
                if o == "floor":
                    gap = max(0.0, float(sp[:, 2].min()) - self.floor_z)
                    q = "on" if p == "on" or gap < floor_contact_m else "above"
                else:
                    if o not in trees:
                        trees[o] = cKDTree(self.pts[self.oid == int(o)])
                    gap = float(trees[o].query(sp)[0].min())
                    q = "on" if gap <= contact_m else "above"
                if q != p:
                    changes.append((self.label(s), p, q, self.label(o), round(gap, 3)))
                p = q
            out.add((s, p, o))
        return out, {canon(r) for r in raw["rejected"]} - out, changes


def compare(P: set, G: set, fair: bool):
    """-> (true positives, false positives, false negatives) as sets"""
    tp, fp, fn = P & G, P - G, G - P
    if fair:
        sup = defaultdict(set)
        for t in G:
            if t[1] in SUPPORT:
                sup[t[0]].add(t)
        held = {t[0] for t in G if t[1] == "attached to"}
        fn = {t for t in fn if not (t[1] in SUPPORT and sup[t[0]] & P)
              and not (t[1:] == ("above", "floor") and t[0] in held)}
    return tp, fp, fn


def tally(per_scene, fair):
    C = {p: Counter() for p in PREDICATES + ("all",)}
    for P, G in per_scene:
        for k, S in zip(("tp", "fp", "fn"), compare(P, G, fair)):
            for t in S:
                C[t[1]][k] += 1
                C["all"][k] += 1
    out = {}
    for p, c in C.items():
        if sum(c.values()):
            pr = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
            re = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
            out[p] = dict(c, precision=pr, recall=re, f1=2 * pr * re / (pr + re) if pr + re else 0.0)
    return out


def show(title, res):
    print(f"\n{title}\n{'':<16}{'P':>6}{'R':>6}{'F1':>6}   tp/fp/fn")
    for p, r in res.items():
        print(f"{p:<16}{100*r['precision']:5.0f}%{100*r['recall']:5.0f}%{100*r['f1']:5.0f}%"
              f"   {r.get('tp', 0)}/{r.get('fp', 0)}/{r.get('fn', 0)}")


def settings(cfg, overrides):
    sg = cfg["scene_graph"]
    for kv in overrides:
        k, v = kv.split("=", 1)
        *path, leaf = k.split(".")
        d = sg
        for part in path:
            d = d.setdefault(part, {})
        d[leaf] = yaml.safe_load(v)
    return sg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--config", default=str(REPO / "configs" / "pipeline.yaml"))
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--pipeline", action="store_true", help="also the run's fused objects")
    ap.add_argument("--errors", action="store_true")
    ap.add_argument("--predict", type=Path, metavar="DIR",
                    help="no scoring: write the predicted relations of each scene to DIR/<scene>_predicted.json")
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--fill_cache", type=int, metavar="WORKERS", help="only compute the footprints into --cache")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    for n in ("scene_graph.builder.dovsg_relations", "scene_graph.builder.extra_relations"):
        logging.getLogger(n).setLevel(logging.ERROR)
    cfg = yaml.safe_load(open(a.config))
    root = cfg["external"]["scene_graph_generation_root"]
    from object_fusion._dovsg_import import ensure_dovsg_importable
    ensure_dovsg_importable(root)
    sg = settings(cfg, a.set)
    sides, report = defaultdict(list), {"scenes": a.scenes, "set": a.set, "per_scene": {}}
    for s in a.scenes:
        sc = Scene(s, sg["resolution"], cache=a.cache)
        if a.fill_cache:
            clouds = [sc.pts[sc.oid == o] for o in sorted(sc.visible) if (sc.oid == o).sum() >= 20]
            vm, objs = sc.fused()
            clouds += [vm.index_to_point(o["indexes"]) for o in objs]
            sc.shapes.fill(clouds, sg["alphashape_alpha"], a.fill_cache)
            sc.shapes.save()
            print(s, len(sc.shapes.d), "footprints cached")
            continue
        if sc.shapes:
            sc.shapes.install()
        if a.predict:
            a.predict.mkdir(parents=True, exist_ok=True)
            P = sorted(triples(sc.rules(sg, root)), key=lambda t: (int(t[0]), t[1], t[2]))
            (a.predict / f"{s}_predicted.json").write_text(json.dumps(
                {"scene": s, "source": "relation rules on the ground-truth objects; not checked by a person",
                 "relations": [{"s": x, "s_class": sc.labels[x], "p": p, "o": o, "o_class": sc.labels.get(o, o)}
                               for x, p, o in P]}, indent=1))
            print(s, len(P), "relations", dict(Counter(t[1] for t in P)))
            continue
        G, rejected, changes = sc.annotation()
        for c in changes:
            print(f"{s}: annotation {c[0]} {c[1]} -> {c[2]} {c[3]} (gap {c[4]} m)")
        P = triples(sc.rules(sg, root))
        sides["rules"].append((P, G))
        report["per_scene"][s] = {"rules": tally([(P, G)], True)}
        if a.errors:
            _, fp, fn = compare(P, G, True)
            for k, S in (("FP", fp), ("FN", fn)):
                for t in sorted(S, key=lambda t: (t[1], t[0])):
                    note = "" if k == "FN" else " [rejected]" if t in rejected else " [not in the suggestions]"
                    print(f"{s} {k} {sc.label(t[0])} {t[1]} {sc.label(t[2])}{note}")
        if a.pipeline:
            PP, found = sc.pipeline(sg, root)
            ok = lambda t: t[0] in found and (t[2] in found or t[2] in ("floor", "wall"))  # noqa: E731
            sides["pipeline"].append((PP, G))
            sides["pipeline_found"].append(({t for t in PP if ok(t)}, {t for t in G if ok(t)}))
            report["per_scene"][s]["pipeline"] = tally([(PP, G)], True)
        if sc.shapes:
            sc.shapes.save()
    if a.fill_cache or a.predict:
        return
    for k, v in sides.items():
        for fair in (True, False):
            r = tally(v, fair)
            report[f"{k}_{'fair' if fair else 'strict'}"] = r
            show(f"{k}, {'fair' if fair else 'strict'}: {' '.join(a.scenes)}", r)
    print("\nper scene (rules, fair) " + "  ".join(
        f"{s}: F1 {100*r['rules']['all']['f1']:.0f}%" for s, r in report["per_scene"].items()))
    if a.out:
        a.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
