"""Run-to-run spread of one tracker variant (GPU vs CPU ops): python -m unified_sg.checks.repeat_runs <episode> [variant]"""
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor


def one(arg):
    dev, ep, var = arg
    os.environ["UNIFIED_SG_DEVICE"] = dev
    from unified_sg.checks.fix_sweep import job
    r = job((ep, f"rule:{var}", None))[2]
    return dev, r["idf1"], r["id_switches"], r["n_tracks"]


if __name__ == "__main__":
    ep = sys.argv[1]; var = sys.argv[2] if len(sys.argv) > 2 else "ext1.0"
    with ProcessPoolExecutor(6, mp_context=mp.get_context("spawn")) as ex:
        for r in ex.map(one, [("cuda", ep, var)] * 3 + [("cpu", ep, var)] * 3):
            print(*r, flush=True)
