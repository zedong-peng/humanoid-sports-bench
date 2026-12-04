"""Motor-driven attempts at the NFL shuttle and three-cone drill with full-state station steering."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from sports_bench.gym.nfl import NFLCombine, RULES_REVISION
from sports_bench.gym.nfl_venue import ORIGINS
from sports_bench.referees.nfl import FIVE, RunningDrill
from sports_bench.referees.fitness import nfl_percentile
from tools.nfl_dash_witness import starting_postures
from tools.unitree_station_gait import DIGESTS, UnitreeStationGait


def angle_error(target,current):
    return math.atan2(math.sin(target-current),math.cos(target-current))


def evaluate(event):
    with NFLCombine(channels=()) as a:
        a.reset(seed=0)
        m,d,r = a.model,a.data,a.robot
        origin=np.asarray(ORIGINS[event])
        _,home,placed,poses=starting_postures(a)
        yaw=.42 if event=="shuttle" else 0.
        root=d.joint("c1/floating_base_joint").qpos
        offset=root[:2]-ORIGINS["forty"]
        rotation2=np.array([[math.cos(yaw),-math.sin(yaw)],[math.sin(yaw),math.cos(yaw)]])
        root[:2]=origin+rotation2@offset
        if event=="cone":
            root[1]-=.40
        base_quat=root[3:].copy()
        quat=np.empty(4)
        mujoco.mju_mulQuat(quat,np.array([math.cos(yaw/2),0.,0.,math.sin(yaw/2)]),base_quat)
        root[3:]=quat
        mujoco.mj_forward(m,d)
        if event=="shuttle":
            frame=a.instruments.sample(d,event)
            root[0]-=np.mean(frame.feet,axis=0)[0]
            root[1]-=frame.hands[0][1]
            mujoco.mj_forward(m,d)
        f=a.instruments.sample(d,event)
        initial_root=root.tolist()
        hand_offsets=[rotation2.T@(np.asarray(h[:2])-np.mean(f.feet,axis=0)) for h in f.hands]
        # Mirror the placed left-hand posture when the other hand must touch.
        opposite=hand_offsets[0]*[1.,-1.]
        joints=list(r.joint_names)
        right_pose=[]
        for pose in poses:
            result=pose.copy()
            for i,n in enumerate(joints):
                if n.startswith(("left_","right_")):
                    other=("right_" if n.startswith("left_") else "left_")+n.split("_",1)[1]
                    result[i]=pose[joints.index(other)]*(-1. if n.endswith(("roll_joint","yaw_joint")) else 1.)
            right_pose.append(result)
        judge=RunningDrill(event)
        walker=UnitreeStationGait(a,Path("runs/station-feasibility/unitree"))
        feet=a.instruments.feet
        jac=np.zeros((3,m.nv));gains=m.actuator_gainprm[r.motors,0]
        limits=np.abs(m.actuator_forcerange[r.motors]).max(axis=1)
        maximum_effort=maximum_external=0.
        trace=[];changes=[];action_hash=hashlib.sha256()
        first_fixture_contact=None
        phase="start";phase_at=0.;hand=0;waypoint=0
        down=poses
        # Waypoints straddle each directed cone gate with clearance for the body.
        gates={2:(FIVE+.48,-.45),3:(FIVE+.45,1.10),4:(FIVE-.50,FIVE+.50),
               5:(FIVE+.48,FIVE+.52),6:(FIVE+.48,FIVE-.70),7:(FIVE+.45,-.43),8:(-.45,-.43)}
        stable_since=None;stop=None;last_leg=0
        last_cone_cleared=False
        torque_offset=np.zeros(len(r.motors))
        initial_sample={"feet":f.feet,"hands_xyz":f.hands,"soles":f.soles,"torso":f.torso}
        for k in range(500*180):
            t=float(d.time)
            f=a.instruments.sample(d,event)
            if f.other_fixture_contact and first_fixture_contact is None:
                first_fixture_contact=t
            old=judge.state
            judge.observe(f)
            if old!=judge.state or last_leg!=judge.leg:
                changes.append({"t":t,"state":judge.state,"leg":judge.leg,"torso":f.torso,
                                "hands":f.hand_floor,"hands_xyz":f.hands,"feet":f.soles,
                                "other_fixture_contact":f.other_fixture_contact})
            last_leg=judge.leg
            if k%500==0 or judge.state in ("dnf","complete"):
                trace.append({"t":t,"phase":phase,"leg":judge.leg,"xyz":f.torso,"feet":f.feet,"hand_floor":f.hand_floor})
            if judge.state in ("dnf","complete"):
                stop=judge.reason or judge.state
                break
            if phase=="start" and judge.state=="set":
                phase,phase_at="up",max(0.,t-.002)
            if phase=="start" and t>2.:
                stop="three_point_start_not_established";break
            if phase=="down" and judge.leg!=waypoint:
                phase,phase_at="up",t
            if phase=="down" and t-phase_at>4.0:
                stop="hand_line_touch_not_established";break
            if phase=="up" and t-phase_at>=3.0:
                phase,phase_at="walk",t
                walker.history=None
            if phase=="walk":
                heading=math.atan2(d.xmat[r.pelvis,3],d.xmat[r.pelvis,0])
                foot_center=np.mean(f.feet,axis=0)
                touch=judge.leg<2
                hand=(judge.start_hand if judge.leg==0 else 1-judge.start_hand) if event=="shuttle" and touch else 0
                if touch:
                    line=(FIVE if judge.leg==0 else 0.) if event=="cone" else judge.side*FIVE*(1 if judge.leg==0 else -1)
                    # Approach the cone from the clear side of the line.
                    goal=np.array([line,-.36 if event=="cone" else 0.])-rotation2@(opposite if hand else hand_offsets[0])
                    pos=foot_center
                else:
                    goal=np.array(gates[judge.leg] if event=="cone" else (judge.side*.5,0.))
                    pos=np.array(f.torso[:2])
                err=goal-pos
                if event=="cone" and not touch:
                    # Cross the far line on the inside before rounding its outer side.
                    if judge.leg==4 and pos[1]<1.55:goal=np.array([FIVE-.48,1.6]);err=goal-pos
                    if judge.leg==8 and not last_cone_cleared:
                        last_cone_cleared=pos[1]<-.49
                        goal=np.array([FIVE+.53,-.70])
                        err=goal-pos
                rot=d.xmat[r.pelvis].reshape(3,3)
                local=rot[:2,:2].T@(1.5*err)
                vel=np.array([np.clip(local[0],-.40,.72),np.clip(local[1],-.29,.29),
                              np.clip(2*angle_error(yaw,heading),-.38,.38)])
                if touch and np.linalg.norm(err)<(.10 if event=="cone" else .075) and abs(angle_error(yaw,heading))<.2:
                    stable_since=t if stable_since is None else stable_since
                    vel[:2]=[0.,0.]
                    if t-stable_since>.4:
                        phase,phase_at,waypoint="down",t,judge.leg
                        down=right_pose if hand else poses
                        stable_since=None
                else:stable_since=None
                if phase=="walk":
                    vel *= min(1., (t-phase_at)/.75)
                    if k%10==0 or walker.history is None:walker.command(a,vel)
                    walker.apply(d)
            if phase!="walk":
                fraction=0. if phase=="start" else min(1.,(t-phase_at)/2.5)
                if phase=="down":fraction=1.-fraction
                smooth=fraction*fraction*(3.-2.*fraction)
                posture=placed if phase=="start" else down[round(smooth*80)]
                if k%2==0:
                    support=[*feet,a.instruments.jaws[hand]]
                    points=np.array([d.geom_xpos[group].mean(axis=0) for group in support])
                    com=d.subtree_com[r.pelvis]
                    forward=rotation2[:,0]
                    points[:2,:2]-=.015*forward
                    if phase=="start" or phase=="down" and smooth<.035 and f.hand_floor[hand]:
                        loads=np.linalg.solve(np.vstack((np.ones(3),points[:,0],points[:,1])),[1.,*com[:2]])
                    else:
                        loads=[.5,.5,0.]
                        for point in points[:2]:point[:2]+=forward*((com[:2]-point[:2])@forward)
                    tor=d.qfrc_bias[r.dofs].copy()
                    for group,point,load in zip(support,points,loads):
                        mujoco.mj_jac(m,d,jac,None,point,int(m.geom_bodyid[group[0]]))
                        tor-=jac[2,r.dofs]*load*m.body_subtreemass[r.pelvis]*9.81
                    torque_offset=tor/gains
                d.ctrl[r.motors]=np.clip(posture+torque_offset,a.action_space.low,a.action_space.high)
            action_hash.update(d.ctrl[r.motors].astype(np.float32).tobytes())
            mujoco.mj_step(m,d,nstep=2)
            maximum_effort=max(maximum_effort,float(np.max(abs(d.actuator_force[r.motors])/limits)))
            maximum_external=max(maximum_external,float(np.max(abs(d.qfrc_applied))),float(np.max(abs(d.xfrc_applied))))
        return dict(event=event,evaluation="unranked_station_witness",state=judge.state,reason=stop or "observation_limit",
                    raw_s=judge.raw,elapsed_s=float(d.time),leg=judge.leg,transitions=changes,samples=trace,
                    reference_percentile=nfl_percentile(event,judge.raw) if judge.raw is not None else None,
                    first_nonfloor_fixture_contact_s=first_fixture_contact,mujoco=mujoco.__version__,
                    initial_root=initial_root,initial_sample=initial_sample,unitree_weights=DIGESTS,motor_sha256=action_hash.hexdigest(),
                    max_actuator_fraction=maximum_effort,max_external_force=maximum_external,scene_sha256=a.scene_sha256,
                    rules_revision=RULES_REVISION,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event",required=True,choices=("shuttle","cone"))
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.event),indent=2,allow_nan=False)+"\n")
