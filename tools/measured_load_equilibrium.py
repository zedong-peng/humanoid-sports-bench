"""Counterfactual unsupported-load equilibrium at poses reached by native motor rollouts."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import mujoco
from tools import aft_hex_probe, aft_sdc_probe,nfl_bench_probe
from tools.load_path_feasibility import station
from tools.whole_body_equilibrium import contacts_for,equilibrate


def capture(event):
    snapshots=[]
    def observed(live,tick):
        a=copy.copy(live)
        m=live.model
        a.data=mujoco.MjData(m)
        a.data.qpos[:]=live.data.qpos
        mujoco.mj_forward(m,a.data)
        feet,loads,supports,grips=station(a,event)
        records=contacts_for(a,supports,grips)
        inner=equilibrate(a,loads,records)
        upper=equilibrate(a,loads,records,profile='native',outer=True)
        snapshots.append(dict(tick=tick,t=float(live.data.time),root=a.data.joint('c1/floating_base_joint').qpos.tolist(),
            joint_q=a.data.qpos[a.robot.qpos].tolist(),load_q=[a.data.joint(m.body(b).name+'_free').qpos.tolist() for b in loads],
            inner=inner,outer_native=upper,contacts=[dict(geom=c.name,load=c.load,normal=c.axes[:,0].tolist(),point=c.point.tolist()) for c in records]))
    if event=='bench':
        run=nfl_bench_probe.evaluate(clear_pad=True,on_grasp=observed)
    elif event=='mdl':
        run=aft_hex_probe.evaluate(150,knee_target=.071,on_grasp=observed)
    else:
        run=aft_sdc_probe.carry_probe(0.,on_grasp=observed)
    return dict(event=event,evaluation='unranked_measured_equilibria',scene_sha256=run['scene_sha256'],
                native_run_script_sha256=run['script_sha256'],solver_sha256=hashlib.sha256(
                    Path(__file__).with_name('whole_body_equilibrium.py').read_bytes()).hexdigest(),
                snapshots=snapshots)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('event',choices=('bench','mdl','sdc'))
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.write_text(json.dumps(capture(args.event),indent=2,allow_nan=False)+'\n')
