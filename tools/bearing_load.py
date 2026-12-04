"""Audit the unscored static load search with legal hand surfaces and a compliant contact envelope."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from sports_bench.gym.nfl import NFLCombine
from sports_bench.gym.aft import ArmyAFT
from tools.load_path_feasibility import station
from tools.whole_body_equilibrium import contacts_for,equilibrate


def audit(files,out):
    source_paths=list(map(Path,files))
    event=json.loads(source_paths[0].read_text())['event']
    with (NFLCombine(channels=()) if event=='bench' else ArmyAFT(channels=())) as arena:
        arena.reset()
        m,d,r=arena.model,arena.data,arena.robot
        feet,loads,supports,grips=station(arena,event)
        pads={g for g,h in grips}
        hand_contacts=dict(grips)
        for g,h in grips:
            side=m.geom(g).name.split('/')[1].split('_')[0]
            for suffix in ('hand_collision','gripper_mount'):
                hand_contacts[(m.geom('c1/'+side+'_'+suffix).id,h)]=grips[g,h]
        if event=='bench':
            for other in ('head_collision','torso_collision3'):
                supports.add((m.geom('c1/'+other).id,arena.instruments.pad))
        groups=[]
        records=[]
        for filename in source_paths:
            source=json.loads(filename.read_text())
            if event!=source['event'] or source['scene_sha256']!=arena.scene_sha256:
                raise ValueError(filename)
            if 'postures' in source and source['solver_sha256']!=hashlib.sha256(Path(__file__).with_name('whole_body_equilibrium.py').read_bytes()).hexdigest():
                raise ValueError('Posture file uses a different equilibrium solver')
            group=filename.stem
            groups.append(dict(id=group,source_sha256=hashlib.sha256(filename.read_bytes()).hexdigest()))
            for idx,pose in enumerate(source.get('postures',source.get('snapshots',[]))):
                d.joint('c1/floating_base_joint').qpos[:]=pose.get('robot_root',pose.get('root'))
                d.qpos[r.qpos]=pose['joint_q']
                for body,q in zip(loads,pose['load_q']):
                    d.joint(m.body(body).name+'_free').qpos[:]=q
                d.qvel[:]=0.;mujoco.mj_forward(m,d)
                contacts=contacts_for(arena,supports,hand_contacts)
                present={c.name for c in contacts}
                has_grips=all(m.geom(g).name in present for g in pads)
                has_support=all(any(m.geom(g).name in present for g in side) for side in feet)
                if event=='bench':
                    has_support &= 'c1/pelvis_collision' in present and bool(present&{'c1/torso_collision1','c1/torso_collision2'})
                excluded=[]
                moves=set(loads)|{r.pelvis}
                handles=set(hand_contacts)|supports
                for c in d.contact:
                    x,y=map(int,c.geom); rx,ry=m.body_rootid[m.geom_bodyid[[x,y]]]
                    if rx==ry or rx not in moves and ry not in moves or (x,y) in handles or (y,x) in handles:continue
                    if c.dist<-.002:
                        excluded.append([m.geom(x).name,m.geom(y).name,float(c.dist)])
                penetration=max([-c.distance for c in contacts]+[0.])
                record=dict(source=group,index=idx,phase=pose.get('checkpoint','measured_grasp'),t=pose.get('t'),
                            angle=pose.get('grip_rotation_deg'),twist=pose.get('twist_deg'),
                            grips=has_grips,support=has_support,max_contact_penetration_m=penetration,
                            other_penetrations=excluded,valid_contact_geometry=bool(has_grips and has_support and not excluded and penetration<=.002),
                            extra_palm_contacts=sum(c.load is not None and c.name not in {m.geom(g).name for g in pads} for c in contacts),
                            root=d.joint('c1/floating_base_joint').qpos.tolist(),joint_q=d.qpos[r.qpos].tolist(),load_q=pose['load_q'],
                            rule_geometry=pose.get('ruling_geometry'))
                if has_grips and has_support:
                    record['outer']=equilibrate(arena,loads,contacts,profile='native',outer=True)
                    record['inner']=equilibrate(arena,loads,contacts)
                    if record['inner'].get('fraction',0.)>=1.-1e-6:
                        record['contacts']=[dict(geom=c.name,load=c.load,p=c.point.tolist(),support_normal=c.axes[:,0].tolist()) for c in contacts]
                records.append(record)
        result=dict(event=event,evaluation='unranked_static_posture_search',scene_sha256=arena.scene_sha256,
                    solver_sha256=hashlib.sha256(Path(__file__).with_name('whole_body_equilibrium.py').read_bytes()).hexdigest(),
                    audit_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    weight_N=(-m.opt.gravity[2]*m.body_mass[loads]).tolist(),groups=groups,postures=records)
        out.write_bytes(gzip.compress((json.dumps(result,separators=(',',':'),allow_nan=False)+'\n').encode(),mtime=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources',nargs='+')
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    audit(args.sources,args.output)
