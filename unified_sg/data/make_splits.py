"""Train / val / test episodes for the track head across datasets -> outputs/unified_sg/splits_mixed.json.

train: Infinigen living_room ep000-003, Replica office_0-3 + room_0-1, 3RScan pairs and single scans of "train" rooms
val:   Infinigen living_room ep004-005, Replica office_4 + room_2, 3RScan pairs of "validation" rooms
test:  Infinigen house_s7003_ep000, house_s7003_v2_ep000 (never used for training or choices)
"""
import json
import os

import numpy as np

from unified_sg.data.sources import RSCAN_ROOT, rscan_meta

N_SINGLE = 60


def usable(d) -> bool:
    """A scan with real files: an interrupted download left many scans with 0-byte frames, _info.txt and labels."""
    info, ply = d / "sequence" / "_info.txt", d / "labels.instances.annotated.v2.ply"
    f0 = d / "sequence" / "frame-000000.color.jpg"
    return all(p.exists() and p.stat().st_size > 0 for p in (info, ply, f0))


def main():
    moved, split, rescans = rscan_meta()
    have = {s for s in os.listdir(RSCAN_ROOT / "3rscan_data") if usable(RSCAN_ROOT / "3rscan_data" / s)}
    pairs = [(r, s) for r, ss in rescans.items() if r in have for s in ss if s in have]
    in_pairs = {x for p in pairs for x in p}
    singles = sorted(r for r in have if r not in in_pairs and split.get(r) == "train")
    rng = np.random.default_rng(0)
    singles = sorted(rng.choice(singles, min(N_SINGLE, len(singles)), replace=False).tolist())
    sp = {"train": [f"living_room_s0_ep{i:03d}" for i in range(4)]
                   + [f"replica:{s}" for s in ["office_0", "office_1", "office_2", "office_3", "room_0", "room_1"]]
                   + [f"3rscan:{r}+{s}" for r, s in pairs if split.get(r) == "train"]
                   + [f"3rscan:{r}" for r in singles],
          "val": ["living_room_s0_ep004", "living_room_s0_ep005", "replica:office_4", "replica:room_2"]
                 + [f"3rscan:{r}+{s}" for r, s in pairs if split.get(r) != "train"],
          "test": ["house_s7003_ep000", "house_s7003_v2_ep000"]}
    json.dump(sp, open("outputs/unified_sg/splits_mixed.json", "w"), indent=1)
    print({k: len(v) for k, v in sp.items()})


if __name__ == "__main__":
    main()
