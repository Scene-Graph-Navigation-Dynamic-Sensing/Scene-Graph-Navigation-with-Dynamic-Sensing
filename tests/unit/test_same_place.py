"""sim_go_to.sh: regions that are one spot count as one place of a search."""
import re
import subprocess
from pathlib import Path

SH = (Path(__file__).resolve().parents[2] / "scripts" / "sim_go_to.sh").read_text()
FN = re.search(r"^same_place\(\) \{\n.*?^\}\n", SH, re.S | re.M).group(0)


def same(node, regions):
    arr = " ".join(f'"{r}"' for r in regions)
    r = subprocess.run(["bash", "-c", f"set -euo pipefail\nREGIONS=({arr})\n{FN}\nsame_place {node}\necho end"],
                       capture_output=True, text=True, check=True)
    return r.stdout.split()[:-1]


def test_same_place():
    # the four regions of h3cL1
    R = ["appeared_1 2.104,2.057,0.111", "appeared_3 2.138,2.106,0.206", "appeared_2 5.905,2.515,0.113",
         "appeared_0 4.519,0.657,0.297"]
    assert same("appeared_1", R) == ["appeared_3"] and same("appeared_3", R) == ["appeared_1"]
    assert same("appeared_2", R) == [] and same("stool_0", R) == [] and same("stool_0", []) == []
