"""Evaluate rule v0 / rule v1 / GT assignments on one cached episode (thresholds from the validation runs).
python -m unified_sg.checks.eval_episode <episode> [n_vert]
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

TAG = "dinov3-vits16plus_672_s3"


def job(arg):
    from unified_sg.data.dynamic_scenes import DEFAULT_ROOT, Episode
    from unified_sg.metrics_track import evaluate
    from unified_sg.tracker import EpisodeCache, run
    name, mode, kw = arg
    ep = EpisodeCache(f"outputs/unified_sg/cache/{name}_{TAG}.npz")
    pred, mem, _ = run(ep, mode, **kw)
    r = evaluate(ep, pred, mem, Episode(f"{DEFAULT_ROOT}/{name}").events)
    return mode + str(kw.get("rule_version", "")) + ("+merge" if kw.get("merge") else ""), r


if __name__ == "__main__":
    name = sys.argv[1]; nv = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    jobs = [(name, "rule", dict(rule_version=0, rule_thr=0.3, n_vert=nv)),
            (name, "rule", dict(rule_version=1, rule_thr=0.3, n_vert=nv)),
            (name, "rule", dict(rule_version=1, rule_thr=0.3, n_vert=nv, merge=True)),
            (name, "gt", dict(n_vert=nv))]
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(job, jobs))
    for k, r in res.items():
        print(k, json.dumps({m: (round(v, 3) if isinstance(v, float) else v) for m, v in r.items()}), flush=True)
    json.dump(res, open(f"outputs/unified_sg/m2/eval_{name}_v{nv}.json", "w"), indent=1)
