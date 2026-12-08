"""A* baseline plans (navigation/planner.py, the repo's own settings) for each
task, written in the waypoint follower's plan format. Usage:
    astar_plan.py SCENE OUT_DIR name:sx,sy:gx,gy ..."""
import json, os, sys
import yaml
from pathlib import Path
CODE = Path(os.environ.get("SGN_CODE", Path.home() / "SceneGraphNav/code"))
sys.path.insert(0, str(CODE))
from navigation.planner import plan_navigation

scene, out = sys.argv[1], Path(sys.argv[2])
margin = None
if sys.argv[3].startswith("--margin="):
    margin = float(sys.argv.pop(3).split("=")[1])
code = CODE
nav_cfg = yaml.safe_load((code / "configs/pipeline.yaml").read_text())["navigation"]
if margin is not None:
    nav_cfg["occ_avoid_radius"] = margin
tag = "" if margin is None else f"_m{margin:g}"
for spec in sys.argv[3:]:
    name, s, g = spec.split(":")
    s = [float(v) for v in s.split(",")] + [0.0]
    g = [float(v) for v in g.split(",")] + [0.0]
    plan = plan_navigation(code / f"outputs/scene_graphs/{scene}.pkl", goal_xyz=g, start_xyz=s, navigation_cfg=nav_cfg,
                           room=scene, visualize=False, output_dir=out / "astar_tmp")
    d = plan.to_dict()
    (out / f"plan_{name}{tag}.json").write_text(json.dumps(d, indent=1))
    wp = d.get("waypoints")
    end = wp[-1] if wp else None
    short = ((end[0] - g[0]) ** 2 + (end[1] - g[1]) ** 2) ** 0.5 if wp else None
    print(name + tag, "ok" if wp else "FAILED", f"ends {short:.2f} m from goal" if wp else "", len(wp or []), "waypoints:",
          " ".join(f"({w[0]:.2f},{w[1]:.2f})" for w in (wp or [])))
