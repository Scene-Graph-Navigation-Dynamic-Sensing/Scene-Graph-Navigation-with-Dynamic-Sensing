#!/usr/bin/env python3
"""Keep the online change detection running through a whole search, fed one recording at a time.

run_covis_live.py replays one video from a fresh process: ~48 s to load the memory, the localizer
bank and the detector, and the search re-fed it every recording so far after each place. This
server loads once and keeps the engine, its alignment to the memory, the beliefs and the detector
between requests, so each place only costs its own new keyframes.

    python dynamic_updates/covis_gate/online/covis_server.py --config CFG --memory SCENE --dir DIR

Requests are JSON files DIR/req_<anything>.json, handled in name order:
    {"dataset_dir": "data/processed/<a --pose_only run>"}            push its keyframes
    {"dataset_dir": ... or null, "name": "<scene name>"}             push, then decide and save the graph
A request with a name ends like run_covis_live.py: the open detection windows finish, detections are
associated with the memory, the graph is saved as outputs/scene_graphs/<name>.pkl and the summary as
outputs/covis_live/<name>/summary.json (same keys). The answer is DIR/res_<same>.json. DIR/ready.json
is written once the server is up; touch DIR/stop to end it. Keyframes keep running numbers across
requests; each decision allows detect_max_windows new detection windows. The move rates are not
learned (one search is not one visit per request).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_covis_live import REPO_ROOT, load_keyframes  # noqa: E402  (also sets sys.path)

logger = logging.getLogger("covis_gate")


def rename_vocab(memory: str) -> list:
    """Names a detection window's objects are renamed to: the memory's own classes plus common household things."""
    from task_planning.object_search import EXTRA_CLASSES

    names = set(EXTRA_CLASSES) | {"stool", "vase", "ottoman", "bed", "side table", "coffee table", "plant pot"}
    path = REPO_ROOT / "outputs" / "scene_graphs" / f"{memory}.json"
    if path.exists():
        todo = [json.loads(path.read_text())]          # the support tree: a node holds its children
        while todo:
            n = todo.pop()
            names.add(n["node_class"])
            todo += n.get("children", [])
    return sorted(names - {"floor", "wall", "ceiling", "person", "unknown"})


class Server:
    def __init__(self, args):
        from scripts.run_static_scene_graph import load_config

        self.args = args
        cfg = load_config(REPO_ROOT / args.config)
        import run_covis_update as RC
        from engine import ONLINE_DEFAULTS, MemoryModel, OnlineCovis
        from observe import OBSERVE_DEFAULTS, ObservationManager

        ccfg = RC.covis_config(cfg, ONLINE_DEFAULTS, OBSERVE_DEFAULTS)
        for kv in args.set:
            k, v = kv.split("=", 1)
            if k not in ccfg:
                sys.exit(f"unknown setting {k}")
            ccfg[k] = ((v.lower() in ("1", "true", "yes", "on")) if isinstance(ccfg[k], bool)
                       else v if ccfg[k] is None else type(ccfg[k])(v))
        if not ccfg["observe"]:
            sys.exit("the server needs the detector (covis_update.observe)")
        self.ccfg = ccfg
        from object_fusion._dovsg_import import ensure_dovsg_importable

        ensure_dovsg_importable(cfg["external"]["scene_graph_generation_root"])
        import selective
        import torch
        import update_graph as UG
        import warm_detect
        from ace_utils import read_K

        self.UG = UG
        cam_dir = REPO_ROOT / "data" / "processed" / (args.memory_data or args.memory)   # same sim camera
        self.K = read_K(cam_dir)
        t = time.time()
        job_root = Path(ccfg["job_dir"])
        job_root.mkdir(parents=True, exist_ok=True)
        wcfg = warm_detect.run_config(cfg, job_root / "viz")
        wcfg["outputs"]["window_debug_frames"] = bool(ccfg["window_debug_frames"])
        if ccfg["rename_detections"]:
            wcfg["rename_vocab"] = rename_vocab(args.memory)
        if ccfg["detect_min_name_score"] >= 0:
            wcfg["label_mapper"]["min_name_score"] = ccfg["detect_min_name_score"]
        # a window's graph is read only for what each object stands on (observe._load): walls, "attached to",
        # "above" were 5.2 of its 10 s (dyn6 replay)
        wcfg["scene_graph"]["extra_relations"] = {**(wcfg["scene_graph"].get("extra_relations") or {}), "enabled": False}
        # the workers are spawned here: they see detect_gpu as their only GPU (cuda:0); this process keeps its own
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if ccfg.get("detect_gpu") is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(ccfg["detect_gpu"])
            if ccfg.get("embed_gpu") is not None and ccfg["embed_gpu"] != ccfg["detect_gpu"]:
                # the workers see both: YOLOE on cuda:0 (detect_gpu), CLIP on cuda:1 (embed_gpu)
                os.environ["CUDA_VISIBLE_DEVICES"] = f"{ccfg['detect_gpu']},{ccfg['embed_gpu']}"
                wcfg["semantic_decoding"]["device"] = "cuda:1"
        try:
            self.worker = selective.WorkerPool(ccfg["observe_workers"], wcfg, job_root,
                                               {"every": ccfg["embed_every"], "growth": ccfg["embed_growth"],
                                                "fast_voxel_map": True})
        finally:
            if visible is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = visible
        prof_dir = os.environ.get("COVIS_PROFILE_DIR")       # cProfile the memory load (speed work)
        if prof_dir:
            import cProfile

            prof = cProfile.Profile()
            self.model = prof.runcall(MemoryModel, REPO_ROOT, cfg, ccfg, args.memory, "cuda", args.memory_data)
            Path(prof_dir).mkdir(parents=True, exist_ok=True)
            prof.dump_stats(str(Path(prof_dir) / "memory_load.prof"))
        else:
            self.model = MemoryModel(REPO_ROOT, cfg, ccfg, args.memory, "cuda", args.memory_data)
        self.engine = OnlineCovis(self.model, ccfg, self.K)
        # source_dir None: the rgb of a window is written from the keyframe (names repeat across requests)
        self.manager = ObservationManager(self.model, self.engine, self.worker, ccfg, self.K,
                                          json.loads((cam_dir / "metadata.json").read_text()), source_dir=None)
        self.worker.wait_loaded()
        torch.cuda.synchronize()
        self.startup_s = round(time.time() - t, 1)
        logger.info(f"[startup] memory {self.model.load_s}s, engine {self.engine.setup_s}s, detector ready ({self.startup_s}s in all)")
        self.publisher = UG.GraphWorker(REPO_ROOT, args.config, args.memory, ccfg["save_changes_only"])
        if args.live_name:
            self.publisher.go_live(args.live_name, self.model.sg_dir)
        self._changed = False           # a removal was committed or taken back since the last live request
        self._live_written = 0
        self.next_idx, self.last_idx, self.batches = 0, 0, 0
        self.n_timings = 0
        self.n_log = 0             # detection-job log entries reported by earlier places

    def push(self, dataset_dir: Path) -> dict:
        t = time.perf_counter()
        frames, K = load_keyframes(dataset_dir)
        if not np.allclose(K, self.K, atol=1e-3):
            logger.warning(f"{dataset_dir}: intrinsics differ from the memory's camera")
        self.batches += 1
        load_s = time.perf_counter() - t
        t = time.perf_counter()
        for i, kf in enumerate(frames):
            while self.args.push_rate > 0 and time.perf_counter() < t + i / self.args.push_rate:
                self.idle()             # replay: the robot has not taken this keyframe yet
                time.sleep(0.01)
            kf.idx += self.next_idx
            kf.name = f"r{self.batches:03d}_{kf.name}"
            kf.t_arrival = time.perf_counter()
            rec = self.engine.push(kf)
            for e in rec["events"]:
                logger.info(f"[frame {e['frame']:4d}] {e['object']}: {e['previous']} -> {e['label']} "
                            f"(P {e['P']}, coverage {e['coverage']}, {e['evidence_frames']} evidence frames)")
            self.manager.on_events(rec["events"], kf.idx)
            self._changed |= any("absent" in (e["label"], e["previous"]) for e in rec["events"])
            self.last_idx = kf.idx
            self.idle()
        if frames:
            self.next_idx = self.last_idx + 1
        return {"keyframes": len(frames), "load_s": round(load_s, 2), "push_s": round(time.perf_counter() - t, 2)}

    def _decisions(self) -> tuple[list, dict | None, dict]:
        """(labels, association, final label per memory object) with what is known now. The engine is not changed."""
        m, eng, man = self.model, self.engine, self.manager
        weak = [n for n, c in enumerate(m.names) if eng.coverage[n] < self.ccfg["weak_max_coverage"]
                and eng.committed.get(c, {}).get("label") != "present"]
        near = [n for n in range(len(m.names)) if n not in weak and eng.coverage[n] < self.ccfg["near_max_coverage"]]
        labels = list(eng.labels)
        # a removal needs P well under the absent line: room_0's sofa_4 (static) flipped absent / present four
        # times and ended "absent" at P 0.15; the objects really gone ended at P 0.0003
        for n in range(len(m.names)):
            if labels[n] == "absent" and eng.sol["P"][n] > self.ccfg["remove_max_p"]:
                labels[n] = "deferred"
        assoc = man.associate(labels, self.ccfg, weak=weak, near=near) if man.observed else None
        return labels, assoc, self.UG.decisions(m, labels, assoc)

    def _live_update(self, jobs: list):
        """--live_name: a new graph version when a detection window finished, or a removal changed and no window is
        on its way. Built and saved in the graph process; nothing here waits for it."""
        if jobs or (self._changed and self.manager.settled()):
            self._changed = False
            t = time.perf_counter()
            _, assoc, final = self._decisions()
            self.publisher.request(final, assoc)
            logger.info(f"[live] keyframe {self.last_idx}: graph requested after "
                        f"{'job ' + ', '.join(str(j.id) for j in jobs) if jobs else 'a removal'} "
                        f"(decided in {time.perf_counter() - t:.2f}s)")
        self.publisher.poll()
        versions = self.publisher.live_versions
        if len(versions) > self._live_written:
            self._live_written = len(versions)
            v = versions[-1]
            logger.info(f"[live] version {v['version']} saved at keyframe {self.last_idx}: removed {v['removed']}, "
                        f"moved {list(v['moved'])}, added {v['added']} (build {v['seconds']}s)")
            tmp = self.args.dir / "live.json.tmp"
            tmp.write_text(json.dumps({"scene": self.args.live_name, "keyframe": self.last_idx, **v}, default=str))
            tmp.rename(self.args.dir / "live.json")

    def decide(self, name: str) -> dict:
        m, eng, man, UG = self.model, self.engine, self.manager, self.UG
        t_fin = time.perf_counter()
        for e in eng.finish():
            logger.info(f"[flush frame {e['frame']:4d}] {e['object']}: {e['previous']} -> {e['label']} (P {e['P']}, coverage {e['coverage']})")
            man.on_events([e], self.last_idx)
        finish_s = time.perf_counter() - t_fin
        # the windows of objects still undecided go in before the last region check, which submits what is due:
        # scheduled after it they waited for the first job and ran as a second one (dyn6 replay: +14 s)
        for i in range(m.n_obj):
            if eng.labels[i] == "deferred" and eng.best_frame[i] >= 0:
                man._schedule(int(eng.best_frame[i]), f"deferred {m.names[i]}", self.last_idx)
        man.final_regions(self.last_idx)
        man.step(self.last_idx, flush=True)
        t_wait = time.perf_counter()
        while not man.settled() or man.triggers:
            man.step(self.last_idx, flush=True)
            time.sleep(0.05)
            if time.perf_counter() - t_wait > 300:
                logger.error("[observe] jobs did not finish in 300 s")
                break
        jobs_wait_s = time.perf_counter() - t_wait
        t_up = time.perf_counter()
        labels, assoc, final = self._decisions()
        eng.labels[:] = labels
        t_assoc = time.perf_counter()
        n_hist = len(self.publisher.history)
        busy = self.publisher.running is not None        # a build from an earlier request still running
        self.publisher.request(final, assoc)
        self.publisher.wait()
        t_built = time.perf_counter()
        saved = self.publisher.save(name, m.sg_dir)
        t_saved = time.perf_counter()
        builds = self.publisher.history[n_hist:]
        graph_timing = {"associate_s": round(t_assoc - t_up, 2), "associate_split_s": (assoc or {}).get("seconds"), "build_wait_s": round(t_built - t_assoc, 2),
                        "earlier_build_running": busy, "builds": builds,
                        "save_s": round(t_saved - t_built, 2), "save_split_s": saved.get("seconds")}
        logger.info(f"[graph {name}] {graph_timing}")
        man.windows_used = 0                       # the next place gets its own detection windows
        timings = eng.timings[self.n_timings:]
        self.n_timings = len(eng.timings)
        walls = np.array([r["wall_s"] for r in timings] or [0.0]) * 1000
        P = eng.sol["P"]
        pmin = np.min(np.stack(eng.p_history), axis=0) if eng.p_history else P
        summary = {
            "memory": self.args.memory, "server": True, "keyframes": len(timings), "keyframes_total": self.next_idx,
            "startup_s": self.startup_s, "finish_s": round(finish_s, 2),
            "per_keyframe_ms": {"mean": round(float(walls.mean()), 2), "median": round(float(np.median(walls)), 2),
                                "p95": round(float(np.percentile(walls, 95)), 2), "max": round(float(walls.max()), 2)},
            "evidence_frames": eng.belief.F,
            "objects": {c: {"label": eng.labels[n], "P": round(float(P[n]), 4), "P_min_over_time": round(float(pmin[n]), 4),
                            "coverage": round(float(eng.coverage[n]), 3),
                            "committed": eng.committed.get(c, {}).get("label"),
                            "committed_at_frame": eng.committed.get(c, {}).get("frame"),
                            "judged_voxels": int(m.judged[n])}
                        for n, c in enumerate(m.names)},
            "final": {"labels": final, "removed": [c for c, l in final.items() if l == "removed"],
                      "moved": {c: assoc["rows"][u]["centroid"] for c, u in (assoc["moved"] if assoc else {}).items()},
                      "added": [o["class_id"] for o in saved["added"]], "deferred": [c for c, l in final.items() if l == "deferred"],
                      "saved": saved["saved"]},
            "update": {"jobs_wait_s": round(jobs_wait_s, 2), "graph_wait_s": round(time.perf_counter() - t_up, 2),
                       "graph": graph_timing,
                       # detection jobs of this place; "t" = seconds since the server started, last keyframe at t_last_keyframe
                       "t_last_keyframe": round(t_fin - eng.t_start, 2), "jobs": man.log[self.n_log:],
                       "after_last_keyframe_s": round(time.perf_counter() - t_fin, 2)},
            # what each detected object was taken for: explains <memory id> / moved / added / tentative / ignored /
            # in the memory map already, with the scores behind it
            "associations": [{k: v for k, v in r.items() if k != "index"} for r in assoc["rows"]] if assoc else [],
            # memory object x new object scores of the moved matching (decide.associate), best first
            "pair_scores": sorted(assoc["pair_scores"], key=lambda r: -r["s"])[:40] if assoc else [],
            "observed_objects": [{"uid": o.uid, "name": o.raw.get("class_name"), "detections": o.n_det,
                                  "centroid": np.round(o.pts.mean(0), 3).tolist()} for o in man.observed],
            "settings": self.ccfg,
        }
        out = REPO_ROOT / "outputs" / "covis_live" / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        self.n_log = len(man.log)
        for c, l in final.items():
            if l != "present":
                logger.info(f"[final {name}] {c}: {l}")
        return {"summary": str(out / "summary.json"), "after_last_keyframe_s": summary["update"]["after_last_keyframe_s"]}

    def idle(self):
        """Between requests: let running detection jobs finish and graph builds run."""
        jobs = self.manager.step(self.last_idx)
        if self.args.live_name:
            self._live_update(jobs)
        else:
            self.publisher.poll()

    def close(self):
        self.engine.close()
        self.publisher.close()
        self.worker.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--memory", required=True)
    ap.add_argument("--memory_data", help="data/processed folder of the memory's frames when not named like the memory")
    ap.add_argument("--dir", required=True, type=Path, help="request / answer folder")
    ap.add_argument("--live_name", help="update the graph during the session: a new version of outputs/scene_graphs/<live_name> "
                                        "after every detection window, described in DIR/live.json")
    ap.add_argument("--push_rate", type=float, default=0.0,
                    help="replays: take a recording's keyframes at this many per second, as a walking robot would (0: at once)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    sys.setswitchinterval(0.0002)
    args.dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.dir / "server.log")])
    import signal

    # kill (sim_go_to.sh's exit trap) must still close the detector's worker processes: they outlived a
    # killed server once and held 5 GB of a GPU
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    srv = Server(args)
    (args.dir / "ready.json").write_text(json.dumps({"startup_s": srv.startup_s}))
    done = set()
    try:
        while not (args.dir / "stop").exists():
            reqs = sorted(p for p in args.dir.glob("req_*.json") if p.name not in done)
            if not reqs:
                srv.idle()
                time.sleep(0.2)
                continue
            req = reqs[0]
            done.add(req.name)
            res = args.dir / req.name.replace("req_", "res_", 1)
            t = time.perf_counter()
            try:
                r = json.loads(req.read_text())
                out = {"ok": True}
                if r.get("dataset_dir"):
                    d = Path(r["dataset_dir"])
                    out["push"] = srv.push(d if d.is_absolute() else REPO_ROOT / d)
                if r.get("name"):
                    out.update(srv.decide(r["name"]))
            except Exception as e:  # noqa: BLE001 -- answer the client, keep serving
                logger.exception(f"{req.name} failed")
                out = {"ok": False, "error": repr(e)}
            out["seconds"] = round(time.perf_counter() - t, 2)
            tmp = res.with_suffix(".tmp")
            tmp.write_text(json.dumps(out))
            tmp.rename(res)
            logger.info(f"{req.name}: {out}")
    finally:
        srv.close()


if __name__ == "__main__":
    main()
