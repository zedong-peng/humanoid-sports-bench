"""Rejudge a station-start Army HRP from native motor commands, with no reset inside the event."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from sports_bench.gym.aft import ArmyAFT, RULES_REVISION
from sports_bench.gym.pft import angles, load_starts
from sports_bench.gym.dex3 import posture
from sports_bench.referees.aft import event_score
from sports_bench.referees.aft_events import HandRelease


def evaluate(path):
    with np.load(path,allow_pickle=False) as tape, ArmyAFT(channels=()) as arena:
        arena.reset(seed=0)
        m,d,r,o=arena.model,arena.data,arena.robot,arena.observer
        d.joint("c1/floating_base_joint").qpos[:]=tape['root']
        source_names = (tuple(tape['joint_names'].tolist()) if 'joint_names' in tape
                        else tuple(load_starts()["joint_names"]))
        initial = posture(r.joint_names,tape['initial'],source_names)
        d.qpos[r.qpos] = initial
        d.ctrl[r.motors] = initial
        mujoco.mj_forward(m,d)
        robot_contacts = [c for c in d.contact if c.efc_address >= 0 and any(o.robot_mask[c.geom])]
        deepest = min(robot_contacts, key=lambda c: c.dist, default=None)
        initial_geometry = {
            "max_overlap_m": max(0., -float(deepest.dist)) if deepest is not None else 0.,
            "deepest_pair": [m.geom(int(g)).name for g in deepest.geom] if deepest is not None else [],
            "tolerance_m": .002,
        }
        initial_geometry["admitted"] = initial_geometry["max_overlap_m"] <= initial_geometry["tolerance_m"]
        targets=np.asarray([posture(r.joint_names,row,source_names) for row in tape['targets']])
        if (targets.ndim!=2 or targets.shape[1]!=len(r.motors) or not np.isfinite(targets).all()
                or np.any(targets<arena.action_space.low) or np.any(targets>arena.action_space.high)):
            raise ValueError("Invalid native motor tape")
        judge=HandRelease()
        trace=[]
        peak=external=0.
        for tick in range(len(targets)+1):
            ground=o.contacts(d)
            f=o.floor_frame(d,ground)
            prior=judge.phase,judge.bad,judge.raw
            judge.observe(f)
            if tick%50==0 or (judge.phase,judge.bad,judge.raw)!=prior or tick==len(targets):
                shoulders,elbows,wrists=(d.xpos[o.bodies[j]] for j in ("shoulder_pitch","elbow","wrist_yaw"))
                hand_side=(d.site_xpos[o.palm_sites]-shoulders.mean(0))@d.xmat[r.torso].reshape(3,3)[:,1]
                trace.append(dict(t=f.t,tick=tick,phase=judge.phase,raw=judge.raw,movement_error=bool(judge.bad),
                               elbow_degrees=angles(shoulders-elbows,wrists-elbows).tolist(),aligned=f.aligned,
                               prone_contact_clearance_m=f.prone_clearance,feet_clearance_m=f.shoe_clearance,
                               feet_width_ok=bool(f.feet_width_ok),toe_start=f.toes,extended_T=f.arms_t,
                               both_hands_contact=bool(f.hands),flat_hands_inside_shoulders=f.flat_hands_inside_shoulders,
                               hand_offset_from_midline_m=hand_side.tolist(),
                               ground=sorted(ground[0]),body_parts_on_ground=sorted(f.bottom_contacts)))
            if judge.ended is not None or tick==len(targets):
                break
            d.ctrl[r.motors]=targets[tick]
            mujoco.mj_step(m,d,nstep=2)
            peak=max(peak,float((abs(d.actuator_force[r.motors])/abs(m.actuator_forcerange[r.motors,0])).max()))
            external=max(external,float(abs(d.qfrc_applied).max()),float(abs(d.xfrc_applied).max()))
        return dict(event='hrp',evaluation='unranked_station_dynamics',rules_revision=RULES_REVISION,
                    scene_sha256=arena.scene_sha256,tape_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    motor_sha256=hashlib.sha256(targets[:tick].astype('<f8').tobytes()).hexdigest(),
                    initial_geometry=initial_geometry,judge_period_s=2*m.opt.timestep,steps=tick,official_start_s=judge.started,end_s=float(d.time),
                    reason=judge.reason,state=judge.phase,raw=judge.raw,peak_actuator_fraction=peak,
                    max_external_input=external,score=event_score('hrp',judge.raw,age=30,sex='M'),trace=trace)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tape',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.tape),indent=2,allow_nan=False)+'\n')
