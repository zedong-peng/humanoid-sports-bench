"""Static equilibrium of a free-root G1 and independent loads at one contact configuration."""
from dataclasses import dataclass
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, QhullError


@dataclass
class Contact:
    name: str
    point: np.ndarray
    axes: np.ndarray
    friction: np.ndarray
    dimension: int
    robot_body: int
    load: int | None       # Index of free equipment supported by the robot.
    distance: float


def effort_limits(arena, profile):
    r,m = arena.robot,arena.model
    native = abs(m.actuator_forcerange[r.motors]).max(axis=1)
    tables = json.loads((Path(__file__).resolve().parents[1]/'standards/g1-joint-effort.json').read_text())
    allowed = native.copy()
    for i,name in enumerate(r.joint_names):
        if i in r.jaw_indices or "_hand_" in name:
            continue
        vendor = [tables[source]['effort_Nm'][name] for source in ('urdf','mjcf')]
        if profile=='common':
            allowed[i] = min(native[i], *vendor)
        elif profile!='native':
            raise ValueError(profile)
    return allowed


def contacts_for(arena, supports, grips):
    """Each pair maps robot geom and surface geom to a support or a particular payload."""
    records = []
    for c in arena.data.contact:
        a,b = map(int,c.geom)
        for robot,other,sign in ((a,b,-1.),(b,a,1.)):
            pair = (robot,other)
            if pair not in grips and pair not in supports:
                continue
            # Wrench on the robot. MuJoCo's normal points from geom 1 to geom 2.
            records.append(Contact(arena.model.geom(robot).name,c.pos.copy(),sign*c.frame.reshape(3,3).T.copy(),
                                   c.friction.copy(),int(c.dim),int(arena.model.geom_bodyid[robot]),
                                   grips.get(pair),float(c.dist)))
            break
    return records


def equilibrate(arena,loads,contacts,*,profile='common',cap=1.,outer=False):
    """Maximize a common fraction of each free load. Robot weight is always at full gravity.

    Inner certificates use rays inside MuJoCo's elliptic contact cone. The outer LP starts
    with a box containing the cone and adds supporting hyperplanes at violated wrenches.
    """
    m,d,r = arena.model,arena.data,arena.robot
    if m.opt.cone!=mujoco.mjtCone.mjCONE_ELLIPTIC or np.any(d.qvel):
        raise ValueError('Requires a static configuration with elliptic contacts')
    if not contacts:
        return dict(status='no_contacts')
    dofs = np.r_[r.root_dof+np.arange(6),r.dofs]
    n = len(dofs)
    equations = n+6*len(loads)
    motor_count = len(r.motors)
    widths = np.array([c.dimension for c in contacts])
    starts = np.cumsum(np.r_[motor_count,widths[:-1]])
    scale = motor_count+sum(widths)
    A = np.zeros((equations,scale+1))
    A[6:n,:motor_count] = np.eye(motor_count)
    rhs = np.r_[(d.qfrc_bias-d.qfrc_passive)[dofs],np.zeros(6*len(loads))]
    bounds = [(0.,0.)]*(scale+1)
    bounds[scale] = (0.,cap)
    q=d.qpos[r.qpos]
    gains=m.actuator_gainprm[r.motors,0]
    allowed=effort_limits(arena,profile)
    lo=np.maximum(-allowed,gains*(arena.action_space.low-q))
    hi=np.minimum(allowed,gains*(arena.action_space.high-q))
    # A saturated position servo can still exert its full limit outside the commanded range.
    lo,hi=np.clip(lo,-allowed,allowed),np.clip(hi,-allowed,allowed)
    bounds[:motor_count]=list(zip(lo,hi))
    # Static dry joint friction and unilateral joint stops can carry passive effort at zero speed.
    # Inner solutions need only native motor effort. Relax these reactions for the outer bound.
    if outer:
        for j,idx in enumerate(r.dofs):
            low=-allowed[j]-m.dof_frictionloss[idx]
            high=allowed[j]+m.dof_frictionloss[idx]
            if q[j]<=arena.action_space.low[j]+.0005:
                high=None
            if q[j]>=arena.action_space.high[j]-.0005:
                low=None
            bounds[j]=(low,high)
    for k,body in enumerate(loads):
        A[n+6*k:n+6*k+3,scale] = m.body_mass[body]*m.opt.gravity
    limits=[]
    jp,jr=np.zeros((3,m.nv)),np.zeros((3,m.nv))
    for offset,c in zip(starts,contacts):
        mujoco.mj_jac(m,d,jp,jr,c.point,c.robot_body)
        basis=np.r_[1.,c.friction[:c.dimension-1]]
        J=np.column_stack((jp[:,dofs].T@c.axes,jr[:,dofs].T@c.axes))[:,:c.dimension]
        seg=slice(offset,offset+c.dimension)
        A[:n,seg] = J*basis
        if c.load is not None:
            block=n+6*c.load
            arm=c.point-d.xipos[loads[c.load]]
            wrench=np.zeros((6,6))
            wrench[:3,:3]=c.axes
            wrench[3:,:3]=np.cross(arm,c.axes.T).T
            wrench[3:,3:]=c.axes
            A[block:block+6,seg]=-wrench[:,:c.dimension]*basis
        bounds[offset]=(0.,None)
        bounds[offset+1:offset+c.dimension]=[(None,None)]*(c.dimension-1)
        # The unit l1 ball is contained in the elliptic cone; the unit box contains it.
        directions=(np.r_[np.eye(c.dimension-1),-np.eye(c.dimension-1)] if outer else
                    np.array(np.meshgrid(*[[-1.,1.]]*(c.dimension-1))).reshape(c.dimension-1,-1).T)
        for direction in directions:
            row=np.zeros(scale+1)
            row[offset],row[offset+1:offset+c.dimension]=-1.,direction
            limits.append(row)
    upper=[0.]*len(limits)
    support_xy=np.array([c.point[:2] for c in contacts if c.load is None])
    try:
        hull=ConvexHull(support_xy).equations if len(support_xy)>=3 else None
    except QhullError:
        hull=None
    robot_mass=m.body_subtreemass[r.pelvis]
    payload_mass=m.body_mass[loads]
    if not outer:
        if hull is None:
            return dict(status='degenerate_support_polygon')
        for edge in hull:
            row=np.zeros(scale+1)
            row[-1]=payload_mass@(d.xipos[loads,:2]@edge[:2]+edge[2])
            limits.append(row)
            upper.append(float(-robot_mass*(d.subtree_com[r.pelvis,:2]@edge[:2]+edge[2])))
    obj=np.zeros(scale+1);obj[-1]=-1.
    result=None
    for iteration in range(26 if outer else 1):
        result=linprog(obj,A_ub=np.array(limits),b_ub=upper,A_eq=A,b_eq=rhs,
                       bounds=bounds,method='highs')
        if not result.success:
            break
        x=result.x
        violations=[]
        for offset,c in zip(starts,contacts):
            tangents=x[offset+1:offset+c.dimension]
            norm=np.linalg.norm(tangents)
            if norm>x[offset]+2.e-7 and outer:
                row=np.zeros(scale+1)
                row[offset],row[offset+1:offset+c.dimension]=-1.,tangents/norm
                violations.append(row)
        if not violations or iteration==25:
            break
        limits.extend(violations)
        upper.extend([0.]*len(violations))
    if not result.success:
        return dict(status={2:'infeasible',3:'unbounded'}.get(result.status,'numerical_unknown'),
                    solver_code=int(result.status))
    x=result.x
    excess=max(np.linalg.norm(x[o+1:o+c.dimension])-x[o] for o,c in zip(starts,contacts))
    station=sum((x[o]*c.axes[:,0]+c.axes[:,1:3]@(x[o+1:o+3]*c.friction[:2])
                 for o,c in zip(starts,contacts) if c.load is None),np.zeros(3))
    record=dict(status='upper_bound' if outer else 'feasible_inner',fraction=float(x[-1]),
                equilibrium_residual=float(abs(A@x-rhs).max()),cone_excess_N=float(max(0.,excess)),
                ground_and_bench_reaction_N=station.tolist(),iterations=iteration+1)
    combined=(robot_mass*d.subtree_com[r.pelvis,:2]+x[-1]*(payload_mass@d.xipos[loads,:2]))/(robot_mass+x[-1]*payload_mass.sum())
    record['combined_com_xy_m']=combined.tolist()
    record['support_polygon_margin_m']=float(-max(hull[:,:2]@combined+hull[:,2])) if hull is not None else None
    if not outer:
        record['efforts']=x[:motor_count].tolist()
        record['contact_normal_N']=[float(x[o]) for o in starts]
    return record
