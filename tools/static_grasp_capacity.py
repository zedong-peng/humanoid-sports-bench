"""Optimistic quasi-static vertical load at the measured contact geometry of one G1 grip."""
import mujoco
import numpy as np
from scipy.optimize import linprog


def supported_load(arena, equipment, equipment_body, pad_geoms, *, source_time):
    """Model arms and jaw motors only. The torso may have arbitrarily strong support."""
    model, live, robot = arena.model, arena.data, arena.robot
    still = mujoco.MjData(model)
    still.qpos[:] = live.qpos
    mujoco.mj_forward(model,still)
    load_center = still.xipos[equipment_body].copy()
    original_force = np.zeros(6)
    contacts = []
    for k,c in enumerate(live.contact):
        a,b = map(int,c.geom)
        if c.efc_address < 0 or not ({a,b} & equipment and {a,b} & pad_geoms):
            continue
        mujoco.mj_contactForce(model,live,k,original_force)
        if original_force[0] <= .02:
            continue
        pad = a if a in pad_geoms else b
        # The normal force on geom2 points along the first contact axis.
        axes = c.frame.reshape(3,3).T.copy() * (1. if b in equipment else -1.)
        contacts.append((pad,c.pos.copy(),axes,c.friction.copy(),int(c.dim)))
    if {c[0] for c in contacts} != pad_geoms:
        return None

    arm = [i for i,name in enumerate(robot.joint_names) if any(k in name for k in
           ("shoulder_","elbow_","wrist_","jaw_"))]
    joints = np.asarray(robot.dofs)[arm]
    motors = robot.motors[arm]
    neutral_effort = (still.qfrc_bias-still.qfrc_passive)[joints]
    ndof = len(arm)
    width = 6*len(contacts)+1
    bar_balance = np.zeros((6,width))
    arm_torque = np.zeros((ndof,width))
    inequalities, upper = [], []
    bounds = [(None,None)]*width
    for i,(pad,point,axes,friction,dimension) in enumerate(contacts):
        base = 6*i
        linear = slice(base,base+3)
        moment = slice(base+3,base+6)
        jacp,jacr = np.zeros((3,model.nv)),np.zeros((3,model.nv))
        mujoco.mj_jac(model,still,jacp,jacr,point,int(model.geom_bodyid[pad]))
        arm_torque[:,linear] = jacp[:,joints].T@axes
        arm_torque[:,moment] = jacr[:,joints].T@axes
        bar_balance[:3,linear] = axes
        bar_balance[3:,linear] = np.cross(point-load_center,axes.T).T
        bar_balance[3:,moment] = axes
        bounds[base] = (0.,None)
        # An independent interval per tangential force/moment contains the elliptic cone.
        for k in range(1,6):
            if k >= dimension:
                bounds[base+k] = (0.,0.)
                continue
            for sign in (1.,-1.):
                row = np.zeros(width)
                row[base],row[base+k] = -friction[k-1],sign
                inequalities.append(row)
                upper.append(0.)

    for pos,idx in enumerate(arm):
        # A joint stop could provide an unmodelled passive reaction. Drop its inequality.
        q = still.qpos[robot.qpos[idx]]
        if min(q-arena.action_space.low[idx],arena.action_space.high[idx]-q)<.015:
            continue
        lo,hi = model.actuator_forcerange[motors[pos]]
        frictionloss = model.dof_frictionloss[joints[pos]]
        inequalities.extend((arm_torque[pos],-arm_torque[pos]))
        upper.extend((hi+frictionloss-neutral_effort[pos],neutral_effort[pos]-lo+frictionloss))
    bar_balance[2,-1] = -1.
    bounds[-1] = (0.,None)
    objective = np.zeros(width)
    objective[-1] = -1.
    result = linprog(objective,A_ub=inequalities,b_ub=upper,A_eq=bar_balance,b_eq=np.zeros(6),
                     bounds=bounds,method="highs")
    return dict(time_s=float(source_time),load_mass_kg=float(model.body_mass[equipment_body]),
                load_weight_N=float(-model.opt.gravity[2]*model.body_mass[equipment_body]),
                status=int(result.status),vertical_capacity_N=float(-result.fun) if result.success else None,
                contact_points=len(contacts),joint_inequalities=(len(upper)-sum(2*(c[4]-1) for c in contacts))//2,
                force_balance_residual_N=float(np.max(abs(result.eqlin.residual[:3]))) if result.success else None,
                moment_balance_residual_Nm=float(np.max(abs(result.eqlin.residual[3:]))) if result.success else None)
