"""Quasi-static full-body tests of G1 Dex3 support under the three regulation loads."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from sports_bench.gym.aft import ArmyAFT
from sports_bench.gym.dex3 import CLOSE, DIGITS, SIDES
from sports_bench.gym.nfl import NFLCombine
from tools.aft_hex_probe import fitted_grasp
from tools.load_path_feasibility import checkpoints, station
from tools.nfl_bench_probe import fitted_setup
from tools.whole_body_equilibrium import contacts_for, equilibrate


# Wrist-frame x points through the fingers. The palm faces -y on the left.
MODES = {"opposed": (0, 0, .099, .044), "hook": (70, 0, .149, .041),
         "cradle": (-65, 0, .107, .039), "palm_bearing": (-90, 0, .087, .036)}


def seat_fingers(m,d,r,hand,handle,side,mode):
    sign = 1 if side=="left" else -1
    targets=CLOSE.copy()
    if mode=="hook":
        targets[:3]=0.
    if mode=="palm_bearing":
        targets*=.25
    for digit,angle in zip(DIGITS,targets):
        if not angle:
            continue
        jid=m.joint(f"c1/{side}_hand_{digit}_joint").id
        addr=m.jnt_qposadr[jid]
        digit_group=[g for g in hand.digits if m.geom(g).name.startswith(f"c1/{side}_hand_{digit.split('_')[0]}_")]
        relevant = [g for g in digit_group if m.geom_bodyid[g] == m.jnt_bodyid[jid]
                    or m.body_parentid[m.geom_bodyid[g]] == m.jnt_bodyid[jid]]
        for fraction in np.linspace(0,1,21):
            d.qpos[addr]=fraction*sign*angle
            mujoco.mj_kinematics(m,d)
            if min(mujoco.mj_geomDistance(m,d,g,handle,.30,None) for g in relevant)<=-.00025:
                break


def sample(a,event,mode,checkpoint):
    a.reset(seed=0)
    m,d,r=a.model,a.data,a.robot
    feet,loads,supports,eligible=station(a,event)
    observer=a.instruments if event=="bench" else a.observer
    hands=observer.hands
    if event=="bench":
        handles=[observer.shaft]*2
    else:
        handles=[next(iter(g)) for g in (observer.handles[150] if event=="mdl" else observer.bell_grips)]
    label,dz,dy=checkpoint
    for b in loads:
        q=m.jnt_qposadr[m.body_jntadr[b]]
        d.qpos[q+1:q+3]+=[dy,dz]
    mujoco.mj_forward(m,d)
    angle,twist,x,y=MODES[mode]
    # For a horizontal straight bar a +90 degree bench approach turns the palms upward.
    if event=="bench":
        angle = -angle
    for side,site in enumerate(observer.grip_sites):
        m.site_pos[site]=[x,(-1 if side==0 else 1)*y,0.]
    if event=="bench":
        fitted_setup(a,socket_angle=angle,grip_twist=twist,clear_pad=True,
                     phase={"over_chest":"lock","descent_5":"chest"}.get(label))
    else:
        fitted_grasp(a,d.xpos[loads].mean(axis=0),d.geom_xpos[handles[0]].copy(),
                     knee_target=.071,grip_angle=angle,grip_twist=twist,
                     upright=label in ("lift_5","raise_5"))
    d.joint("c1/floating_base_joint").qpos[2]-=.00045
    for hand,handle,side in zip(hands,handles,SIDES):
        seat_fingers(m,d,r,hand,handle,side,mode)
    d.qvel[:]=0.
    mujoco.mj_forward(m,d)
    contacts=contacts_for(a,supports,eligible)
    support_geoms={m.geom(c.name).id for c in contacts if c.load is None}
    contact_sets=[set() for _ in hands]
    extraneous=[]
    for c in d.contact:
        ga,gb=map(int,c.geom)
        for i,(hand,handle) in enumerate(zip(hands,handles)):
            if handle in (ga,gb):
                other=gb if ga==handle else ga
                if other in hand.all:
                    contact_sets[i].add(other)
        roots=[int(m.body_rootid[m.geom_bodyid[g]]) for g in (ga,gb)]
        if (r.pelvis in roots and roots[0]!=roots[1] and c.dist<-.002
                and (ga,gb) not in supports|eligible.keys() and (gb,ga) not in supports|eligible.keys()):
            extraneous.append([m.geom(ga).name,m.geom(gb).name,float(c.dist)])
    pad_ok=event!="bench" or bool(observer.seat in support_geoms and observer.upper_back&support_geoms)
    seated=all(bool(group&support_geoms) for group in feet) and pad_ok
    max_overlap=max((-c.distance for c in contacts),default=0.)
    bearing=all(bool(s) for s in contact_sets)
    admissible=bool(seated and bearing and not extraneous and max_overlap<=.002)
    local_normal=np.array([0.,-1.,0.])
    row={"mode":mode,"phase":label,"target_payload_offset_m":[0,dy,dz],"angle_deg":angle,
         "palm_normals_world":[(d.site_xmat[s].reshape(3,3)@((1 if i==0 else -1)*local_normal)).tolist()
                               for i,s in enumerate(observer.grip_sites)],
         "contact_surfaces":[sorted(m.geom(g).name for g in gs) for gs in contact_sets],
         "both_feet_and_bench_if_needed":bool(seated),"geometrically_admissible":admissible,
         "maximum_allowed_contact_overlap_m":max_overlap,"interfering_surfaces":extraneous,
         "root":d.joint("c1/floating_base_joint").qpos.tolist(),"joint_positions_rad":d.qpos[r.qpos].tolist()}
    if bearing and seated:
        row["inner"]=equilibrate(a,loads,contacts)
        row["outer"]=equilibrate(a,loads,contacts,profile="native",outer=True)
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("event",choices=("bench","mdl","sdc"));p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    with (NFLCombine if args.event=="bench" else ArmyAFT)(channels=()) as a:
        _,loads,_,_=station(a,args.event)
        rows=[]
        for mode in MODES:
            for point in checkpoints(args.event):
                rows.append(sample(a,args.event,mode,point))
        result={"event":args.event,"scene_sha256":a.scene_sha256,"script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "solver_sha256":hashlib.sha256(Path(__file__).with_name("whole_body_equilibrium.py").read_bytes()).hexdigest(),
                "joint_names":a.robot.joint_names,"mass_kg":a.model.body_mass[loads].tolist(),"gravity":a.model.opt.gravity.tolist(),
                "configurations":rows}
        args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        print(args.event,len(rows),sum(r["geometrically_admissible"] for r in rows),flush=True)


if __name__=="__main__":
    main()
