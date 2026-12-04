"""Attempt the original bar with the best equilibrated hand pose and bounded whole-body feedforward."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from sports_bench.gym.nfl import NFLCombine,RULES_REVISION
from sports_bench.referees.nfl import BenchDrill
from tools.whole_body_equilibrium import effort_limits


def run(source):
    poses=json.loads(gzip.decompress(source.read_bytes()))
    seed=max((r for r in poses['postures'] if r['valid_contact_geometry'] and r['phase']=='rack'
              and r.get('inner',{}).get('status')=='feasible_inner'),key=lambda r:r['inner']['fraction'])
    with NFLCombine(channels=()) as a:
        if a.scene_sha256!=poses['scene_sha256']:raise ValueError('Different venue')
        a.reset()
        m,d,r,b=a.model,a.data,a.robot,a.instruments
        d.joint('c1/floating_base_joint').qpos[:]=seed['root']
        q=np.array(seed['joint_q']);d.qpos[r.qpos]=q
        d.joint('nfl_bar_free').qpos[:]=seed['load_q'][0]
        d.ctrl[r.motors]=q;mujoco.mj_forward(m,d)
        tau=np.array(seed['inner']['efforts']);gain=m.actuator_gainprm[r.motors,0]
        kv=-m.actuator_biasprm[r.motors,2];limit=effort_limits(a,'common')
        first_z=d.xpos[b.bar,2];max_z=0.;first_free=None;seen_rack=False;maximum_external=maximum_fraction=0.
        jac=np.zeros((3,m.nv));j=BenchDrill();samples=[];grip_seconds=0.;seen_support=False
        hash_motor=hashlib.sha256()
        for k in range(2001):
            f=b.sample(d,'bench');j.observe(f);seen_rack|=f.bar_racked;seen_support|=f.bench_support
            if f.grips:grip_seconds+=.002*int(k>0)
            if seen_rack and not (f.bar_racked or f.bar_on_one_hook) and first_free is None:first_free=f.t
            max_z=max(max_z,float(d.xpos[b.bar,2]-first_z))
            if k%100==0 or k==2000:
                samples.append(dict(t=f.t,both_grips=f.grips,support=f.bench_support,locked=f.locked,
                                    any_hook=f.bar_racked or f.bar_on_one_hook,rise_m=float(d.xpos[b.bar,2]-first_z)))
            if k==2000 or j.state in ('complete','dnf'):break
            ramp=np.clip(f.t/.28,0.,1.)
            effort=ramp*tau+gain*(q-d.qpos[r.qpos])-kv*d.qvel[r.dofs]
            push=np.clip((f.t-.4)/.35,0.,1.)
            for pads in b.jaws:
                mujoco.mj_jac(m,d,jac,None,d.geom_xpos[pads].mean(0),int(m.geom_bodyid[pads[0]]))
                effort+=(jac[2,r.dofs]-.3*jac[1,r.dofs])*65.*push
            command=d.qpos[r.qpos]+(np.clip(effort,-limit,limit)+kv*d.qvel[r.dofs])/gain
            d.ctrl[r.motors]=np.clip(command,a.action_space.low,a.action_space.high)
            hash_motor.update(d.ctrl[r.motors].astype('<f8').tobytes())
            mujoco.mj_step(m,d,nstep=2)
            maximum_external=max(maximum_external,float(abs(d.xfrc_applied).max()),float(abs(d.qfrc_applied).max()))
            maximum_fraction=max(maximum_fraction,float((abs(d.actuator_force[r.motors])/limit).max()))
        return dict(event='bench',evaluation='unranked_station_probe',scene_sha256=a.scene_sha256,
                    solver_fraction=seed['inner']['fraction'],source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    motor_sha256=hash_motor.hexdigest(),rules_revision=RULES_REVISION,credited_reps=j.raw,
                    bar_mass_kg=float(m.body_mass[b.bar]),first_clear_both_hooks_s=first_free,seen_legal_support=seen_support,
                    peak_measured_effort_fraction_of_common=maximum_fraction,max_external=maximum_external,
                    measured_grip_s=grip_seconds,max_rise_m=max_z,trace=samples)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('--output',required=True,type=Path);args=p.parse_args()
    args.output.write_text(json.dumps(run(args.source),indent=2,allow_nan=False)+'\n')
