"""Presence check thresholds: rule v1 with the check off / on at several appearance thresholds, per episode.
python -m unified_sg.checks.presence_sweep [--mode rule|head --head ckpt] episode ...
"""
import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

SETTINGS = [None, (0.5, 0.5), (0.6, 0.5), (0.7, 0.5), (0.8, 0.5)]


def job(arg):
    from unified_sg.checks.decisions import decisions, load_head
    from unified_sg.data.dynamic_scenes import DEFAULT_ROOT, Episode
    from unified_sg.metrics_track import evaluate
    from unified_sg.tracker import EpisodeCache, run
    from unified_sg.train_track import cache_path
    name, setting, mode, head_path = arg
    ep = EpisodeCache(cache_path("outputs/unified_sg/cache", name, "dinov3-vits16plus_672"))
    pres = dict(cos=setting[0], depth=setting[1]) if setting else None
    if mode == "head":
        pred, mem, _ = run(ep, "head", load_head(head_path), gate=1.0, presence_check=pres)
    else:
        pred, mem, _ = run(ep, "rule", rule_version=1, rule_thr=0.3, presence_check=pres)
    events = ep.events if ep.events is not None else Episode(f"{DEFAULT_ROOT}/{name}").events
    r = evaluate(ep, pred, mem, events)
    d = decisions(ep, pred, mem)
    keep = {k: r[k] for k in ["idf1", "id_switches", "n_tracks", "removed_dormant", "false_dormant"]}
    keep.update({k: d.get(k) for k in ["new_object_acc", "new_node_acc", "revival_acc", "return_acc", "missed_revival"]})
    keep["present"] = sum(n.present for n in mem.nodes)
    return name, str(setting), keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", nargs="+")
    ap.add_argument("--mode", default="rule")
    ap.add_argument("--head", default=None)
    ap.add_argument("--out", default="outputs/unified_sg/m2/presence_sweep.json")
    a = ap.parse_args()
    jobs = [(e, s, a.mode, a.head) for e in a.episodes for s in SETTINGS]
    with ProcessPoolExecutor(min(len(jobs), 30), mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(job, jobs))
    out = {}
    for name, s, k in res:
        out.setdefault(name, {})[s] = k
        print(name[:50].ljust(50), s.ljust(11), json.dumps(k), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
