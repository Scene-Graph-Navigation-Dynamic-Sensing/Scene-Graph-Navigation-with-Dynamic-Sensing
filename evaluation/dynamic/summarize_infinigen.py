#!/usr/bin/env python3
"""One table over many Infinigen episodes from score_infinigen_update.py's JSON files.

    python evaluation/dynamic/summarize_infinigen.py /mnt/ravindu/rvk_HDD/Ravindu/infinigen_benchmark/*.json

Per update method (the part of the scene name after the episode, e.g. covis / dovsg) and per kind of
ground-truth change: how many of the changed objects that the memory holds were handled right (moved with
the id kept; removed), lost their id (removed and re-added), were removed though they had moved, were
missed (left in place) or got another wrong outcome; plus false changes on unchanged objects, duplicates and support accuracy.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

OUTCOMES = ("right", "id lost", "removed", "missed", "wrong")


def main():
    files = [Path(f) for f in sys.argv[1:] if f.endswith(".json")]
    if not files:
        sys.exit(__doc__)
    per = defaultdict(lambda: defaultdict(Counter))      # method -> change -> outcome counts
    extra = defaultdict(Counter)
    mem = Counter()
    for f in files:
        d = json.loads(f.read_text())
        mem["episodes"] += 1
        mem["matched"] += d["memory_matched_gt"]
        mem["countable"] += d["gt_countable"]
        mem["support_ok"] += d["memory_support"][0]
        mem["support_n"] += d["memory_support"][1]
        for scene, r in d["methods"].items():
            method = scene.rsplit("_", 1)[-1]
            for row in r["rows"]:
                per[method][row["change"]][row["outcome"]] += 1
            extra[method]["false"] += len(r["false"])
            extra[method]["dup"] += len(r["dup"])
            extra[method]["support_ok"] += r["support"][0]
            extra[method]["support_n"] += r["support"][1]
    pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "-"   # noqa: E731
    lines = [f"# Scene updates on {mem['episodes']} Infinigen episodes", "",
             f"Memory graphs hold {mem['matched']} of {mem['countable']} countable ground-truth objects "
             f"({pct(mem['matched'], mem['countable'])}); support parent right for "
             f"{pct(mem['support_ok'], mem['support_n'])} of {mem['support_n']}.", "",
             "Changed objects the memory holds, by what the update did:", "",
             "| Method | Change | n | " + " | ".join(OUTCOMES) + " | not in memory |",
             "|---|---|---:|" + "---:|" * (len(OUTCOMES) + 1)]
    for method in sorted(per):
        for change in sorted(per[method]):
            c = per[method][change]
            n = sum(c[o] for o in OUTCOMES)
            lines.append(f"| {method} | {change} | {n} | " + " | ".join(f"{c[o]} ({pct(c[o], n)})" for o in OUTCOMES)
                         + f" | {c['not in memory']} |")
    lines += ["", "| Method | False changes on unchanged objects | Duplicated GT objects | Support parent right |",
              "|---|---:|---:|---:|"]
    for method in sorted(extra):
        e = extra[method]
        lines.append(f"| {method} | {e['false']} | {e['dup']} | {pct(e['support_ok'], e['support_n'])} "
                     f"of {e['support_n']} |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
