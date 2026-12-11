"""Tracker variants on ground-truth episodes (IDF1, switches, decisions), presence check on.
python -m unified_sg.checks.fix_sweep [--head ckpt] episode ...
"""
import argparse
import numpy as np
import os
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

VARIANTS_K = {"K32": dict(same_place=True, n_vert=32), "K64": dict(same_place=True, n_vert=64),
              "K128": dict(same_place=True, n_vert=128)}
VARIANTS_EXT = {"ext0": dict(same_place=True, n_vert=32, _ext=0.0), "ext1.0": dict(same_place=True, n_vert=32, _ext=1.0), "ext0.99": dict(same_place=True, n_vert=32, _ext=0.99),
                "ext0.97": dict(same_place=True, n_vert=32, _ext=0.97), "ext0.9": dict(same_place=True, n_vert=32, _ext=0.9)}
VARIANTS_SHAPE = {"K32": dict(same_place=True, n_vert=32), "K64": dict(same_place=True, n_vert=64),
                  "K128": dict(same_place=True, n_vert=128), "vox64": dict(same_place=True, n_vert="vox64"),
                  "vox128": dict(same_place=True, n_vert="vox128"), "vox256": dict(same_place=True, n_vert="vox256"),
                  "K32+solid": dict(same_place=True, n_vert=32, solid=True)}
VARIANTS_CLEAN = {"vox256": dict(same_place=True, n_vert="vox256", _clean=False),
                  "vox256+clean": dict(same_place=True, n_vert="vox256", _clean=True)}
_B = dict(same_place=True)
VARIANTS_MOVE = {"vox256_2cm": dict(_B, n_vert="vox256", _min_s=0.02, _sig=False),
                 "vox512_1cm": dict(_B, n_vert="vox512", _min_s=0.01, _sig=False),
                 "vox512+sig": dict(_B, n_vert="vox512", _min_s=0.01, _sig=True),
                 "vox512+sig+reloc2": dict(_B, n_vert="vox512", _min_s=0.01, _sig=True, _reloc2=True),
                 "vox512+sig+merge": dict(_B, n_vert="vox512", _min_s=0.01, _sig=True, merge=True),
                 "vox512+sig+reloc2+merge": dict(_B, n_vert="vox512", _min_s=0.01, _sig=True, _reloc2=True, merge=True)}
_S = dict(_B, n_vert="vox512", _min_s=0.01, _sig=True, _sp_min=0.02)
VARIANTS_MOVE2 = {"vox512+sig+sp2": dict(_S),
                  "+merge": dict(_S, merge=True),
                  "+merge2": dict(_S, merge=True, _merge=dict(cos=0.6, fit=1.0, size=1.0), _margin=0.03),
                  "+merge2+reloc_in": dict(_S, merge=True, _merge=dict(cos=0.6, fit=1.0, size=1.0), _margin=0.03,
                                           _reloc2=True, _r2_app_out=9.0),
                  "+reloc_in": dict(_S, _reloc2=True, _r2_app_out=9.0),
                  "+merge2+reloc_all": dict(_S, merge=True, _merge=dict(cos=0.6, fit=1.0, size=1.0), _margin=0.03,
                                            _reloc2=True)}
_M2 = dict(_S, merge=True, _merge=dict(cos=0.6, fit=1.0, size=1.0), _margin=0.03)
VARIANTS_MOVE3 = {"+merge2+pres3": dict(_M2, _pres_max=3),
                  "+merge2+pres3+reloc_in": dict(_M2, _pres_max=3, _reloc2=True, _r2_app_out=9.0),
                  "+merge2+pres6+reloc_in": dict(_M2, _pres_max=6, _reloc2=True, _r2_app_out=9.0),
                  "+merge2+pres3+reloc_all": dict(_M2, _pres_max=3, _reloc2=True)}
_D = dict(_M2, _reloc2=True, _r2_app_out=9.0)          # current default (rule v1)
_SP2 = dict(cos=0.8, dist=0.5, dist_rel=0.5, size=1.5, fit=1.5)
VARIANTS_V2 = {"v1_default": dict(_D),
               "v2_t0.40": dict(_D, rule_version=2, _u=dict(thr=0.40)),
               "v2_t0.45": dict(_D, rule_version=2, _u=dict(thr=0.45)),
               "v2_t0.50": dict(_D, rule_version=2, _u=dict(thr=0.50)),
               "v2_t0.45+sp2": dict(_D, rule_version=2, _u=dict(thr=0.45), _sp_v2=_SP2),
               "v2_t0.45+sp2+retry": dict(_D, rule_version=2, _u=dict(thr=0.45), _sp_v2=_SP2, _retry=10),
               "v2_t0.45+sp2+retry+free0.7": dict(_D, rule_version=2, _u=dict(thr=0.45, thr_free=0.7), _sp_v2=_SP2, _retry=10),
               "v1+sp2+retry": dict(_D, _sp_v2=_SP2, _retry=10),
               "v2_t0.35": dict(_D, rule_version=2, _u=dict(thr=0.35)),
               "v2_t0.40+sp2+retry": dict(_D, rule_version=2, _u=dict(thr=0.40), _sp_v2=_SP2, _retry=10)}
_N = dict(_D, _sp_v2=_SP2, _retry=10)          # the current default (v1 + DINO/SigLIP same-place merge + retry)
VARIANTS_LOCK = {"default": dict(_N),
                 "lock_dt2_iou0.5": dict(_N, _lock=dict(on=True)),
                 "lock_dt1_iou0.5": dict(_N, _lock=dict(on=True, dt=1)),
                 "lock_dt4_iou0.5": dict(_N, _lock=dict(on=True, dt=4)),
                 "lock_dt2_iou0.3": dict(_N, _lock=dict(on=True, iou=0.3)),
                 "lock_dt2_iou0.7": dict(_N, _lock=dict(on=True, iou=0.7)),
                 "lock_dt2_iou0.5_app0.7": dict(_N, _lock=dict(on=True, app=0.7)),
                 "lock_dt2_iou0.5_base0.45": dict(_N, _lock=dict(on=True, base=0.45))}
VARIANTS = {"base": {}, "cont0.05": dict(continuity=0.05), "cont0.1": dict(continuity=0.1),
            "same_place": dict(same_place=True), "cont0.1+same_place": dict(continuity=0.1, same_place=True)}


def job(arg):
    from unified_sg.checks.decisions import decisions, load_head
    from unified_sg.data.dynamic_scenes import DEFAULT_ROOT, Episode
    from unified_sg.metrics_track import evaluate
    from unified_sg.tracker import PRESENCE, EpisodeCache, run
    from unified_sg.train_track import cache_path
    name, var, head_path = arg
    import time
    t0 = time.perf_counter()
    kw = dict({**VARIANTS, **VARIANTS_K, **VARIANTS_EXT, **VARIANTS_SHAPE, **VARIANTS_CLEAN, **VARIANTS_MOVE, **VARIANTS_MOVE2, **VARIANTS_MOVE3, **VARIANTS_V2, **VARIANTS_LOCK}[var.split(":")[1]])
    import unified_sg.tracker as T
    import unified_sg.voxels as VX
    VX.MIN_S = kw.pop("_min_s", VX.MIN_S)
    T.USE_SIG = kw.pop("_sig", T.USE_SIG)
    import unified_sg.memory as M
    M.SP_MIN = kw.pop("_sp_min", 0.0)
    T.MERGE.update(dict(cos=0.5, fit=0.8, size=0.8), **kw.pop("_merge", {}))     # workers are reused: reset defaults
    T.RELOC2.update(on=False, app=0.72, app_out=0.8, fit=1.5, size=1.5, top=8)
    T.MERGE_MARGIN = kw.pop("_margin", 0.0)
    T.PRES_MAX = kw.pop("_pres_max", 10 ** 9)
    T.U.update({"thr": 0.45, "thr_free": 0.75, **kw.pop("_u", {})})
    T.MASK_LOCK.update(dict(on=False, dt=2, iou=0.5, app=0.5, base=0.6), **kw.pop("_lock", {}))
    T.SP_V2 = kw.pop("_sp_v2", None)
    T.MERGE_RETRY = kw.pop("_retry", 0)
    rv = kw.pop("rule_version", 1)
    T.RELOC2["on"] = kw.pop("_reloc2", False)
    for k in [k for k in kw if k.startswith("_r2_")]:
        T.RELOC2[k[4:]] = kw.pop(k)
    import unified_sg.memory as M
    M.VOX_CLEAN = kw.pop("_clean", M.VOX_CLEAN)
    if "_ext" in kw:
        import unified_sg.memory as M
        M.EXT_SHRINK = kw.pop("_ext")
    ep = EpisodeCache(cache_path("outputs/unified_sg/cache", name, "dinov3-vits16plus_672"))   # after USE_SIG is set
    if var.startswith("head"):
        if "continuity" in kw:
            return name, var, None
        pred, mem, _ = run(ep, "head", load_head(head_path), gate=1.0, presence_check=PRESENCE, **kw)
    else:
        pred, mem, _ = run(ep, "rule", rule_version=rv, rule_thr=0.3, presence_check=PRESENCE, **kw)
    events = ep.events if ep.events is not None else Episode(f"{DEFAULT_ROOT}/{name}").events
    if os.environ.get("SAVE_PRED"):                  # per-detection ids, for checks/compare_main.py
        from unified_sg.data.sources import file_name
        os.makedirs(os.environ["SAVE_PRED"], exist_ok=True)
        np.save(f"{os.environ['SAVE_PRED']}/{file_name(name)}__{var.split(':')[1]}.npy", np.asarray(pred))
    r = evaluate(ep, pred, mem, events)
    d = decisions(ep, pred, mem)
    out = {k: r[k] for k in ["idf1", "id_switches", "n_tracks", "removed_dormant", "moved_kept", "false_dormant"]}
    out.update({k: d.get(k) for k in ["new_object_acc", "new_node_acc", "revival_acc", "return_acc"]})
    out["merges"] = sum(1 for e in mem.events if e[2] == "merged")
    out["sec"] = round(time.perf_counter() - t0, 1)
    return name, var, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", nargs="+")
    ap.add_argument("--head", default="outputs/unified_sg/m2/track_head_dinov3-vits16plus_672_mixed_pair_v32.pt")
    ap.add_argument("--out", default="outputs/unified_sg/m2/fix_sweep.json")
    ap.add_argument("--k_sweep", action="store_true", help="vertex count 32 / 64 / 128 (same-place merge on)")
    ap.add_argument("--shape_sweep", action="store_true", help="vertices K vs adaptive voxels M, + carved solid")
    ap.add_argument("--ext_sweep", action="store_true", help="node extent shrink limit (K=32, same-place on)")
    ap.add_argument("--clean_sweep", action="store_true", help="vox256 with / without the per-view main-cluster filter")
    ap.add_argument("--move2_sweep", action="store_true", help="fit-scale floor, merge thresholds, relocation scope")
    ap.add_argument("--move3_sweep", action="store_true", help="presence-check cap with merging / relocation")
    ap.add_argument("--lock_sweep", action="store_true", help="short-gap 2D mask lock in rule v1")
    ap.add_argument("--v2_sweep", action="store_true", help="rule v2 (one weighted score) vs v1, merge changes")
    ap.add_argument("--move_sweep", action="store_true", help="vox512 / 1 cm, SigLIP, second-pass relocation, merging")
    ap.add_argument("--workers", type=int, default=16, help="parallel tracker processes (GPU ops when UNIFIED_SG_DEVICE=cuda)")
    a = ap.parse_args()
    vs = VARIANTS_LOCK if a.lock_sweep else VARIANTS_V2 if a.v2_sweep else VARIANTS_MOVE3 if a.move3_sweep else VARIANTS_MOVE2 if a.move2_sweep else VARIANTS_MOVE if a.move_sweep else VARIANTS_CLEAN if a.clean_sweep else VARIANTS_K if a.k_sweep else VARIANTS_EXT if a.ext_sweep else VARIANTS_SHAPE if a.shape_sweep else VARIANTS
    jobs = [(e, f"rule:{v}", a.head) for e in a.episodes for v in vs]      # rule tracker only
    from concurrent.futures import as_completed
    out = {}
    with ProcessPoolExecutor(min(len(jobs), a.workers), mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(job, j): j for j in jobs}
        for f in as_completed(futs):                     # save as each run finishes; a failed run does not stop the rest
            name, var = futs[f][0], futs[f][1]
            try:
                k = f.result()[2]
            except Exception as e:
                k = {"error": repr(e)[:300]}
            out.setdefault(name, {})[var] = k
            print(name[:40].ljust(40), var.ljust(26), json.dumps(k), flush=True)
            json.dump(out, open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
