#!/usr/bin/env python3
"""Relation accuracy against 3DSSG for one or more prediction sets (relations/predict.py output).

Scores are pooled per ordered object pair over the frames that scored it (mean), with floor
segments merged as main's score_relations.py does. Then:

  A  support parent: for objects 3DSSG says stand / lie on or sit in something (not a wall or
     ceiling), the argmax over objects of the best on-group / in-group score is a GT parent
     (main's table A; "on" counts in the on group when the vocabulary has it)
  B  per predicate: for every 3DSSG pair with that predicate, is it in the pooled top-1 / top-3
     of the pair? Over co-visible pairs (the pair was scored in at least one frame). mR is the mean
     over predicates with at least --min_pairs pairs.

    python relations/evaluate.py --root DATA --split test --tags original stage1 [--out report.md]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from relations.vocab import IN, LABELS, ON, PHRASE  # noqa: E402

TO_LABEL = {v: k for k, v in PHRASE.items()}
# The three relations of the Infinigen scene graphs we care about, as 3DSSG predicates.
GROUPS = {"on": {"standing on", "lying on", "supported by"}, "near": {"close by"},
          "mounted_on": {"attached to", "hanging on"}}
NOT_FLOOR = {"wall", "ceiling"}


def pooled(npz: Path, lab: dict):
    d = np.load(npz)
    vocab = [TO_LABEL.get(str(v), str(v)) for v in d["vocab"]]
    acc, cnt = defaultdict(float), defaultdict(int)
    for s, o, sc in zip(d["sub"], d["obj"], d["scores"].astype(np.float32)):
        acc[(str(s), str(o))] = acc[(str(s), str(o))] + sc
        cnt[(str(s), str(o))] += 1
    canon = lambda i: "floor" if lab.get(i) == "floor" else i   # noqa: E731
    P = {}
    for k in acc:
        sc = acc[k] / cnt[k]
        c = (canon(k[0]), canon(k[1]))
        if c not in P or sc.max() > P[c].max():
            P[c] = sc
    return P, vocab


def score(root: Path, scans: list[str], tag: str, min_pairs: int) -> dict:
    A = defaultdict(int)
    B = defaultdict(lambda: defaultdict(int))
    G = defaultdict(lambda: defaultdict(float))
    for name in scans:
        meta = json.loads((root / name / "meta.json").read_text())
        lab = meta["objects"]
        canon = lambda i: "floor" if lab.get(i) == "floor" else i   # noqa: E731
        P, vocab = pooled(root / name / f"ra_{tag}.npz", lab)
        on_i = [i for i, v in enumerate(vocab) if v in ON or v == "on"]
        in_i = [i for i, v in enumerate(vocab) if v in IN]
        gt_par = defaultdict(dict)
        for s, o, p in meta["gt"]:
            if lab.get(s) in NOT_FLOOR | {"floor"} or lab.get(o) in NOT_FLOOR:
                continue
            if p in ON or p in IN:
                gt_par[s][canon(o)] = "on" if p in ON else "in"
        for s, parents in gt_par.items():
            A["n"] += 1
            cands = [(max(sc[on_i].max(), sc[in_i].max()), o, "on" if sc[on_i].max() >= sc[in_i].max() else "in")
                     for (ss, o), sc in P.items() if ss == s and lab.get(o) not in NOT_FLOOR]
            A["covered"] += any(o in parents for _, o, _ in cands)
            if cands:
                _, rp, rt = max(cands)
                A["parent"] += rp in parents
                A["full"] += rp in parents and parents[rp] == rt
        seen = set()
        for s, o, p in meta["gt"]:
            if p not in LABELS or p not in vocab or (s, o, p) in seen:
                continue
            seen.add((s, o, p))
            b = B[p]
            b["n"] += 1
            sc = P.get((canon(s), canon(o)))
            if sc is None:
                continue
            b["cov"] += 1
            top = [vocab[i] for i in np.argsort(-sc)[:3]]
            b["r1"] += top[0] == p
            b["r3"] += p in top
        # C: the three groups. (1) labelled pair: is its best predicate in the right group?
        # (2) all pairs: rank every co-visible pair by its best score in the group; R-precision = share of
        #     the scan's GT pairs of the group among the top-n, n = their number (3DSSG labels only some
        #     pairs, so unlabelled true pairs count against this: a lower bound)
        gi = {g: [i for i, v in enumerate(vocab) if v in ps] for g, ps in GROUPS.items()}
        best_g = {k: max(gi, key=lambda g: sc[gi[g]].max() if gi[g] else -1) for k, sc in P.items()}
        for g, ps in GROUPS.items():
            if not gi[g]:
                continue
            gt = {(canon(s), canon(o)) for s, o, p in meta["gt"] if p in ps and s != o}
            for k in gt:
                G[g]["n"] += 1
                if k in P:
                    G[g]["cov"] += 1
                    G[g]["top1"] += best_g[k] == g
            ranked = sorted(P, key=lambda k: -P[k][gi[g]].max())[:len(gt)]
            G[g]["rprec_hits"] += len(set(ranked) & gt)
    per = {p: {"n": b["n"], "covered": b["cov"] / max(b["n"], 1), "R@1": b["r1"] / max(b["cov"], 1),
               "R@3": b["r3"] / max(b["cov"], 1)} for p, b in B.items()}
    big = [p for p in per if per[p]["n"] >= min_pairs]
    cov = sum(b["cov"] for b in B.values())
    C = {g: {"pairs": int(v["n"]), "group_top1": v["top1"] / max(v["cov"], 1),
             "R-precision": v["rprec_hits"] / max(v["n"], 1)} for g, v in G.items()}
    return {"C": C, "A": {"subjects": A["n"], "parent": A["parent"] / max(A["n"], 1), "full": A["full"] / max(A["n"], 1),
                  "covered": A["covered"] / max(A["n"], 1)},
            "B": per,
            "mR@1": float(np.mean([per[p]["R@1"] for p in big])) if big else 0.0,
            "mR@3": float(np.mean([per[p]["R@3"] for p in big])) if big else 0.0,
            "R@1": sum(b["r1"] for b in B.values()) / max(cov, 1),
            "mR_predicates": sorted(big)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--min_pairs", type=int, default=20)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    scans = json.loads((args.root / "split.json").read_text())[args.split]
    res = {t: score(args.root, scans, t, args.min_pairs) for t in args.tags}
    pct = lambda x: f"{100 * x:.1f}%"   # noqa: E731
    L = [f"# Relations on 3RScan ({args.split}: {len(scans)} scans), GT objects, against 3DSSG", "",
         "## A. Support parent", "", "| Model | Subjects | Right parent | Right parent and type |", "|---|---:|---:|---:|"]
    L += [f"| {t} | {r['A']['subjects']} | {pct(r['A']['parent'])} | {pct(r['A']['full'])} |" for t, r in res.items()]
    L += ["", "## C. on / near / mounted_on (Infinigen's relations as 3DSSG groups)", "",
          "Labelled pairs: the best predicate is in the right group. All pairs: R-precision of the group over "
          "every co-visible pair (no hint which pairs are related; unlabelled true pairs count as wrong).", "",
          "| Model | " + " | ".join(f"{g}: labelled / all pairs" for g in GROUPS) + " |", "|---|" + "---:|" * len(GROUPS)]
    L += [f"| {t} | " + " | ".join(f"{pct(r['C'][g]['group_top1'])} / {pct(r['C'][g]['R-precision'])}"
                                   if g in r["C"] else "n/a" for g in GROUPS) + " |" for t, r in res.items()]
    L += ["", f"## B. Per-predicate recall over co-visible pairs (mR over predicates with >= {args.min_pairs} pairs)", "",
          "| Model | R@1 (all pairs) | mR@1 | mR@3 |", "|---|---:|---:|---:|"]
    L += [f"| {t} | {pct(r['R@1'])} | {pct(r['mR@1'])} | {pct(r['mR@3'])} |" for t, r in res.items()]
    preds = sorted({p for r in res.values() for p in r["B"]}, key=lambda p: -max(r["B"].get(p, {"n": 0})["n"]
                                                                                for r in res.values()))
    L += ["", "Per predicate: R@1 / R@3 over co-visible pairs (co-visible share in brackets: the pair was among "
          "the pairs the model's sampler scored in at least one frame).", "",
          "| Predicate | Pairs | " + " | ".join(f"{t}" for t in res) + " |", "|---|---:|" + "---:|" * len(res)]
    for p in preds:
        n = next(r["B"][p]["n"] for r in res.values() if p in r["B"])
        L.append(f"| {p} | {n} | " + " | ".join(
            (f"{pct(r['B'][p]['R@1'])} / {pct(r['B'][p]['R@3'])} ({pct(r['B'][p]['covered'])})" if p in r["B"]
             else "n/a") for r in res.values()) + " |")
    text = "\n".join(L) + "\n"
    print(text)
    if args.out:
        args.out.write_text(text)
        args.out.with_suffix(".json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
