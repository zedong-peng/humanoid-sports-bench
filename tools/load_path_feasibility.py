"""Search bench, hex-bar and bilateral carry postures at regulation load on the original field."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy import __version__ as scipy_version

from sports_bench.gym.aft import ArmyAFT
from sports_bench.gym.nfl import NFLCombine
from tools.aft_hex_probe import fitted_grasp
from tools.nfl_bench_probe import fitted_setup
from tools.whole_body_equilibrium import contacts_for, equilibrate


def station(a,event):
    if event=='bench':
        b=a.instruments
        feet=[set(group) for group in b.feet]
        pad=b.upper_back|{b.seat}
        supports={(g,b.floor) for g in set.union(*feet)}|{(g,b.pad) for g in pad}
        grips={(g,b.shaft):0 for g in b.jaw_geoms}
        return feet,[b.bar],supports,grips
    o=a.observer
    feet=list(map(set,o.soles))
    loads=[o.bar_bodies[150]] if event=='mdl' else o.bell_bodies
    handles=o.handles[150] if event=='mdl' else o.bell_grips
    grips={(g,h):(0 if event=='mdl' else side) for side,group in enumerate(handles)
           for g in set.union(*o.jaws) for h in group}
    return feet,loads,{(g,o.floor) for g in set.union(*feet)},grips


def checkpoints(event):
    if event=='bench':
        # Native rack, clearance of its lip, unracked lock, descent to chest and ascent.
        return [('rack',0.,0.),('lip',.045,-.01),('over_chest',.045,-.19),
                *[(f'descent_{i}',dz,-.19) for i,dz in enumerate((-.04,-.12,-.20,-.28,-.36,-.42))]]
    if event=='mdl':
        return [('floor',0.,0.),*[(f'lift_{i}',dz,0.) for i,dz in enumerate((.04,.10,.17,.24,.31,.38))]]
    return [('pickup',0.,0.),*[(f'raise_{i}',dz,0.) for i,dz in enumerate((.04,.11,.18,.25,.32,.39))]]


def examine(a,event,angle,point,twist,offset):
    a.reset(seed=0)
    feet,loads,supports,grips=station(a,event)
    m,d,r=a.model,a.data,a.robot
    name,dz,dy=point
    for body in loads:
        joint=m.body(body).jntadr[0]
        start=m.jnt_qposadr[joint]
        d.qpos[start+1:start+3]+=[dy,dz]
    mujoco.mj_forward(m,d)
    if event=='bench':
        fitted_setup(a,socket_angle=angle,clear_pad=True,grip_twist=twist,hand_offset_z=offset,
                     phase={"over_chest":"lock","descent_5":"chest"}.get(name))
    else:
        handles=a.observer.handles[150] if event=='mdl' else a.observer.bell_grips
        fitted_grasp(a,d.xpos[loads].mean(axis=0),d.geom_xpos[next(iter(handles[0]))]+[0.,0.,offset],
                     knee_target=.071,grip_angle=angle,grip_twist=twist,
                     upright=name=="lift_5" or event=="sdc" and name in ("raise_4","raise_5"))
    # Seat the static shoe contacts within the native solref compliance and solve each
    # jaw opening independently against the real shaft. No reaction is synthesized in a gap.
    d.qpos[m.jnt_qposadr[m.joint('c1/floating_base_joint').id]+2]-=.00045
    jacq=r.qpos[list(r.jaw_indices)]
    d.qpos[jacq]=.024
    pairs={g:[h for g2,h in grips if g2==g] for g,h in grips}
    for index,qadr in zip(r.jaw_indices,jacq):
        robot_geom=m.geom('c1/'+r.joint_names[index]).id
        def distance(opening):
            d.qpos[qadr]=opening
            mujoco.mj_kinematics(m,d)
            return min(mujoco.mj_geomDistance(m,d,robot_geom,h,.30,None) for h in pairs[robot_geom])
        openings=np.linspace(.024,0.,49)
        # The first physical contact during closure, then a small compliant preload.
        for opening in openings:
            if distance(opening)<=-.00035:
                break
    d.qvel[:]=0
    mujoco.mj_forward(m,d)
    contacts=contacts_for(a,supports,grips)
    present={c.name for c in contacts}
    feet_names=[{m.geom(g).name for g in side} for side in feet]
    required={m.geom(g).name for g,h in grips}
    bilateral=required<=present
    has_feet=all(names&present for names in feet_names)
    has_bench=event!='bench' or ('c1/pelvis_collision' in present and
                                   bool(present&{'c1/torso_collision1','c1/torso_collision2'}))
    external=[]
    moving=set(loads)|{r.pelvis}
    for c in d.contact:
        x,y=map(int,c.geom)
        rx,ry=(int(m.body_rootid[m.geom_bodyid[g]]) for g in (x,y))
        if rx==ry or rx not in moving and ry not in moving or (x,y) in supports|grips.keys() or (y,x) in supports|grips.keys():
            continue
        if c.dist<-.001:
            external.append([m.geom(x).name,m.geom(y).name,round(float(c.dist),5)])
    result=dict(checkpoint=name,load_translation_m=[0.,dy,dz],grip_rotation_deg=angle,
                twist_deg=twist,hand_center_height_offset_m=offset,support_both_feet=has_feet,support_bench=has_bench,bilateral_jaws=bilateral,
                other_penetrations_m=external,robot_root=d.joint('c1/floating_base_joint').qpos.tolist(),
                joint_q=d.qpos[r.qpos].tolist(),n_contacts=len(contacts),
                load_q=[d.qpos[m.jnt_qposadr[m.body(b).jntadr[0]]:m.jnt_qposadr[m.body(b).jntadr[0]]+7].tolist()
                        for b in loads])
    main=a.instruments.sample(d,"bench") if event=="bench" else None
    if main is not None:
        result['ruling_geometry']={'supine':bool(d.xmat[r.torso,6]>=.65),'lockout':main.locked,
                                   'chest_touch':main.bar_on_chest}
    elif event=='mdl':
        frame=a.observer.lift_frame(d,a.observer.contacts(d),150)
        result['ruling_geometry']={'legal_start_shape':frame.ready,'locked':frame.locked,'safety':frame.safety}
    else:
        frame=a.observer.shuttle_frame(d,a.observer.contacts(d),False)
        result['ruling_geometry']={'upright_bells_at_sides':frame.bells_upright_at_sides}
    # A point with missing grips or supports is already an invalid path candidate.
    if bilateral and has_feet and has_bench:
        if event=='sdc' and name in ('raise_3','raise_5'):
            result['single_shoe_outer_native']={}
            for side in ('left','right'):
                one=[c for c in contacts if c.load is not None or c.name.startswith('c1/'+side+'_foot')]
                result['single_shoe_outer_native'][side]=equilibrate(a,loads,one,profile='native',outer=True)
        result['inner']=equilibrate(a,loads,contacts)
        result['outer_native']=equilibrate(a,loads,contacts,profile='native',outer=True)
        if result['inner'].get('fraction',0.)>=1.-1e-8 and not external:
            result['contact_witness']=[dict(name=c.name,point=c.point.tolist(),load=c.load,
                                             normal=c.axes[:,0].tolist(),clearance_m=c.distance) for c in contacts]
    return result


def run(event,angles,output,twist,offset):
    cls=NFLCombine if event=='bench' else ArmyAFT
    with cls(channels=()) as a:
        _,loads,_,_=station(a,event)
        result=dict(event=event,evaluation='unranked_static_posture_search',mass_kg=a.model.body_mass[loads].tolist(),
                    gravity=a.model.opt.gravity.tolist(),scene_sha256=a.scene_sha256,scipy=scipy_version,
                    mujoco=mujoco.__version__,motor_names=a.robot.joint_names,
                    solver_sha256=hashlib.sha256(Path(__file__).with_name('whole_body_equilibrium.py').read_bytes()).hexdigest(),
                    path_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),postures=[])
        for angle in angles:
            for pt in checkpoints(event):
                pose=examine(a,event,angle,pt,twist,offset)
                result['postures'].append(pose)
                print(event,angle,pt[0],pose['bilateral_jaws'],pose['support_both_feet'],pose['support_bench'],
                      pose.get('inner',{}).get('fraction'),pose.get('outer_native',{}).get('fraction'),flush=True)
                output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('event',choices=('bench','mdl','sdc'))
    parser.add_argument('--angles',type=float,nargs='+',default=[0.,-65.,65.,90.,-90.])
    parser.add_argument('--twist',type=float,default=0.)
    parser.add_argument('--hand-offset',type=float,default=0.)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run(args.event,args.angles,args.output,args.twist,args.hand_offset)
