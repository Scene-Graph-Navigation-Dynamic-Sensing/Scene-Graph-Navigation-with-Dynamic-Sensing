"""Was each unnamed change visible to the robot? For one Infinigen episode: in how many of the new visit's frames the
object's OLD place is in clear view (inside the picture, within 5 m, nothing nearer in the simulator's depth). The check
column says how often the projected centre lands on the object's own mask in the memory visit.

    python evaluation/dynamic/visible_changes.py living_room_s0_ep003      (from the repo root, on the server)
"""
import json,sys,numpy as np,cv2
from pathlib import Path
sys.path[:0]=[".","evaluation/dynamic"]
S=Path("/mnt/ravindu/rvk_HDD/Ravindu/dynamic_scenes"); W=Path("/mnt/ravindu/rvk_HDD/Ravindu/infinigen_benchmark_main3647"); ep=sys.argv[1]
import importlib; H=importlib.import_module("score_hypotheses"); ST=H.S
rows=[r for r in json.load(open(W/f"{ep}_ep25fit.json"))["rows"] if not r["in_memory"]]
src={v:json.load(open(W/"raw"/f"{ep}_{v}"/"source.json")) for v in ("memory","new")}
gm,_=ST.load_state(S/ep,max(src["memory"]["states"]))
cam=json.load(open(S/ep/"camera_path.json")); K=[cam[k] for k in("fx","fy","cx","cy")]
def get(d,i):
    f=sorted((S/ep/d).glob(f"*{i:04d}.*"))[0]
    return np.load(f) if f.suffix==".npy" else cv2.imread(str(f),cv2.IMREAD_UNCHANGED)
def pose(i): return np.loadtxt(sorted((S/ep/"poses").glob(f"*{i:04d}.*"))[0]).reshape(4,4)
P={i:pose(i) for v in src for i in src[v]["frames"]}
def look(i,c):
    p=np.linalg.inv(P[i])@np.r_[c,1]
    if p[2]<.2 or p[2]>5: return None
    u,v=K[0]*p[0]/p[2]+K[2],K[1]*p[1]/p[2]+K[3]
    return (int(u),int(v),p[2]) if 5<u<cam["width"]-5 and 5<v<cam["height"]-5 else None
for r in rows:
    c=np.array(gm[r["gt"]]["obb"]["center"],float); hit=tot=0
    for i in src["memory"]["frames"][::3]:
        q=look(i,c)
        if q:
            a=get("instance",i); a=a if a.ndim==2 else a[...,0]
            if (a==int(r["gt"])).sum()>=100: tot+=1; hit+=int((a[q[1]-5:q[1]+6,q[0]-5:q[0]+6]==int(r["gt"])).any())
    seen=0
    for i in src["new"]["frames"]:
        q=look(i,c)
        if q:
            d=get("depth",i).astype(float); d=d/1000 if d.max()>100 else d
            seen+=int(np.median(d[q[1]-2:q[1]+3,q[0]-2:q[0]+3])>q[2]-.05)
    print(ep,r["gt"],r["class"],"caught" if r["caught"] else "missed","| projection check",f"{hit}/{tot}","| old place in clear view, frames within 5 m:",seen,"of",len(src["new"]["frames"]),flush=True)
