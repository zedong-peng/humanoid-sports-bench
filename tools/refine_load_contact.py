"""Repair grasp and support geometry with independent arm joints, then recheck whole-body equilibrium."""
import argparse
import gzip
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

from sports_bench.gym.aft import ArmyAFT
from sports_bench.gym.nfl import NFLCombine
from tools.load_path_feasibility import station
from tools.whole_body_equilibrium import effort_limits


def refine(arena,event,seed,limit):
    m,d,r=arena.model,arena.data,arena.robot
    arena.reset()
    feet,loads,supports,grips=station(arena,event)
    root=d.joint('c1/floating_base_joint').qpos
    root[:]=seed['root']
    for g,q in zip(loads,seed['load_q']):
        d.joint(m.body(g).name+'_free').qpos[:]=q
    q0=np.array(seed['joint_q'])
    arm=np.array([i for i,s in enumerate(r.joint_names) if any(j in s for j in ('shoulder','elbow','wrist'))])
    pads=[[m.geom('c1/'+s+'_jaw_'+j).id for j in ('left','right')] for s in ('left','right')]
    palms=[m.geom('c1/'+s+'_gripper_mount').id for s in ('left','right')]
    rigid=[m.geom('c1/'+s+'_hand_collision').id for s in ('left','right')]
    if event=='bench':
        handles=[arena.instruments.shaft]*2
    else:
        sets=arena.observer.handles[150] if event=='mdl' else arena.observer.bell_grips
        handles=[next(iter(gs)) for gs in sets]
    all_legal=set(supports)|set(grips)|{(g,h) for g,h in zip(palms,handles)}|{(g,h) for g,h in zip(rigid,handles)}
    if event=='bench':
        all_legal.update((m.geom('c1/'+g).id,arena.instruments.pad) for g in ('head_collision','torso_collision3'))
    allowed=effort_limits(arena,'common')
    weight=-sum(m.body_mass[loads])*m.opt.gravity[2]
    orig=root.copy()
    # The seed is whole-body IK. The correction leaves both arms independent, permits
    # jaw travel and adjusts three waist axes with base translation.
    free=np.r_[arm,r.jaw_indices,[r.joint_names.index(n) for n in ('waist_pitch_joint','waist_roll_joint','waist_yaw_joint')]].astype(int)
    low=np.r_[[-.035,-.035,-.018],arena.action_space.low[free]]
    high=np.r_[[.035,.035,.018],arena.action_space.high[free]]
    start=np.r_[np.zeros(3),q0[free]]
    def residual(x):
        root[:3]=orig[:3]+x[:3];d.qpos[r.qpos]=q0;d.qpos[r.qpos[free]]=x[3:]
        mujoco.mj_fwdPosition(m,d)
        out=[];torque=np.zeros(len(r.motors))
        jac=np.zeros((3,m.nv))
        for side,h in enumerate(handles):
            for g in pads[side]:
                out.append(300*(mujoco.mj_geomDistance(m,d,g,h,.3,None)+.00045))
            pts=np.zeros(6)
            dist=mujoco.mj_geomDistance(m,d,palms[side],h,.3,pts)
            out.append(160*(dist+.0004))
            # A seated palm can transmit a compressive vertical force directly into the wrist.
            radial=d.geom_xpos[h]-d.geom_xpos[palms[side]]
            length_axis=d.geom_xmat[h].reshape(3,3)[:,2]
            radial-=length_axis*(radial@length_axis)
            out.append(40*max(0.,.008-radial[2]))
            mujoco.mj_jac(m,d,jac,None,pts[:3],int(m.geom_bodyid[palms[side]]))
            torque+=jac[2,r.dofs]*(weight/2)
        out.extend(.8*np.maximum(np.abs(torque[arm])/allowed[arm]-.92,0.))
        floor=m.geom('floor').id
        for gset in feet:
            out.append(180*(min(mujoco.mj_geomDistance(m,d,int(g),floor,.2,None) for g in gset)+.00035))
        if event=='bench':
            b=arena.instruments
            out.extend(180*(min(mujoco.mj_geomDistance(m,d,g,b.pad,.2,None) for g in part)+.00035)
                       for part in ([b.seat],b.upper_back))
        excluded=0.;overlap=0.
        for c in d.contact:
            g,h=map(int,c.geom)
            if m.body_rootid[m.geom_bodyid[g]]!=r.pelvis and m.body_rootid[m.geom_bodyid[h]]!=r.pelvis:continue
            if (g,h) in all_legal or (h,g) in all_legal:overlap+=min(0.,c.dist+.001)**2
            else:excluded+=min(0.,c.dist+.001)**2
        return np.r_[out,300*np.sqrt(overlap),300*np.sqrt(excluded),.055*(x-start)]
    sol=least_squares(residual,np.clip(start,low+1e-7,high-1e-7),bounds=(low,high),max_nfev=limit,
                      ftol=5e-6,xtol=5e-6)
    residual(sol.x)
    return dict(checkpoint=seed['phase'],grip_rotation_deg=seed['angle'],twist_deg=seed['twist'],
                objective=float(sol.cost),source_run=seed['source'],source_index=seed['index'],root_shift_m=sol.x[:3].tolist(),
                robot_root=root.tolist(),joint_q=d.qpos[r.qpos].tolist(),load_q=seed['load_q'])


if __name__=='__main__':
    import hashlib
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--count',type=int,default=6)
    parser.add_argument('--iterations',type=int,default=55)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    data=json.loads(gzip.decompress(args.archive.read_bytes()));event=data['event']
    with (NFLCombine(channels=()) if event=='bench' else ArmyAFT(channels=())) as arena:
        if arena.scene_sha256!=data['scene_sha256']:raise ValueError('Wrong venue revision')
        scored=sorted(data['postures'],key=lambda x:x.get('outer',{}).get('fraction',-1.),reverse=True)
        selected=[];seen=set()
        for row in scored:
            group=(row['phase'],row['twist'])
            if group not in seen:
                seen.add(group);selected.append(row)
            if len(selected)>=args.count:break
        out=dict(event=event,scene_sha256=arena.scene_sha256,solver_sha256=data['solver_sha256'],
                 refinement_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),postures=[])
        for row in selected:
            fixed=refine(arena,event,row,args.iterations)
            out['postures'].append(fixed)
            args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
            print(event,row['phase'],fixed['objective'],flush=True)
