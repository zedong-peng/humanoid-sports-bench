"""Refine the inner friction approximation at a recorded full-load candidate."""
import argparse
from dataclasses import replace
import gzip
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from sports_bench.gym.aft import ArmyAFT
from sports_bench.gym.nfl import NFLCombine
from tools.load_path_feasibility import station
from tools.whole_body_equilibrium import contacts_for,equilibrate


def solve(a,event,row,directions):
    m,d,r=a.model,a.data,a.robot
    a.reset()
    d.joint('c1/floating_base_joint').qpos[:]=row['root']
    d.qpos[r.qpos]=row['joint_q']
    _,loads,supports,grips=station(a,event)
    for b,q in zip(loads,row['load_q']):
        d.joint(m.body(b).name+'_free').qpos[:]=q
    mujoco.mj_forward(m,d)
    for g,h in list(grips):
        side=m.geom(g).name.split('/')[1].split('_')[0]
        for part in ('hand_collision','gripper_mount'):
            grips[m.geom(f'c1/{side}_{part}').id,h]=grips[g,h]
    if event=='bench':
        supports.update((m.geom('c1/'+g).id,a.instruments.pad) for g in ('head_collision','torso_collision3'))
    contacts=contacts_for(a,supports,grips)
    refined=[]
    for c in contacts:
        if not np.isclose(c.friction[0],c.friction[1]) or c.dimension==6 and not np.isclose(c.friction[3],c.friction[4]):
            raise ValueError('Anisotropic contact cannot be rotated about its normal')
        for k in range(directions):
            th=k*math.pi/(2*directions)
            rotation=np.array([[1.,0.,0.],[0.,math.cos(th),-math.sin(th)],[0.,math.sin(th),math.cos(th)]])
            refined.append(replace(c,axes=c.axes@rotation))
    # Summing the ray coefficients at an existing point preserves the original convex elliptic cone.
    solution=equilibrate(a,loads,refined)
    if 'contact_normal_N' in solution:
        normal=np.asarray(solution.pop('contact_normal_N')).reshape(len(contacts),directions).sum(axis=1)
        solution['normal_by_contact']=[dict(geom=c.name,load=c.load,N=float(force)) for c,force in zip(contacts,normal)]
    return solution


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    original=json.loads(gzip.decompress(args.source.read_bytes()));event=original['event']
    candidates=[x for x in original['postures'] if x['valid_contact_geometry'] and x.get('outer',{}).get('fraction',0)>.99]
    results=[]
    with (NFLCombine(channels=()) if event=='bench' else ArmyAFT(channels=())) as a:
        for row in candidates:
            solution=solve(a,event,row,6)
            results.append(dict(source=row['source'],index=row['index'],phase=row['phase'],inner=solution,
                                previous_inner=row['inner'].get('fraction')))
    args.output.write_text(json.dumps(dict(event=event,source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
        orientations_per_contact=6,candidates=results),indent=2,allow_nan=False)+'\n')
