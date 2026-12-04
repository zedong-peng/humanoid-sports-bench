"""Private contact and landmark observers for the native Army test site."""
import mujoco
import numpy as np

from ..referees.aft_events import FloorFrame, LiftFrame, ShuttleFrame
from .aft_venue import ORIGINS, PLATES, SHUTTLE_WIDTH, LB
from .pft import angles
from .dex3 import HandContacts

SIDES = ("left","right")


class ArmyObserver:
    def __init__(self, model, robot):
        self.m,self.robot = model,robot
        self.floor = model.geom("floor").id
        self.robot_mask = model.body_rootid[model.geom_bodyid] == robot.pelvis
        self.names = [model.geom(i).name or "" for i in range(model.ngeom)]
        self.groups = {}
        self.hands = [HandContacts(model,s) for s in SIDES]
        self.jaws = [h.all for h in self.hands]
        self.soles = np.array([[model.geom(f"c1/{s}_foot{i}_collision").id for i in range(1,8)] for s in SIDES])
        for g in np.flatnonzero(self.robot_mask):
            name = self.names[g].removeprefix("c1/")
            if "_foot" in name:
                group = name.split("_foot")[0]+"_foot"
            elif any(g in hand.all for hand in self.hands):
                group = name.split("_")[0]+"_hand"
            elif name.endswith("_elbow_yaw_collision"):
                group = name.split("_")[0]+"_forearm"
            elif name.startswith("torso_collision"):
                group = "chest"
            elif name=="pelvis_collision":
                group = "hips"
            else:
                group = name
            self.groups[g] = group
        self.bodies = {j:[model.body("c1/"+s+"_"+j+"_link").id for s in SIDES] for j in
                       ("ankle_roll","hip_pitch","knee","shoulder_pitch","elbow","wrist_yaw")}
        self.head = model.geom("c1/head_collision").id
        self.grip_sites = [model.site("c1/"+s+"_grip").id for s in SIDES]
        self.palm_sites = [model.site(f"c1/{side}_palm").id for side in SIDES]
        self.index_tips = [model.geom(f"c1/{side}_hand_index_1_link_collision").id for side in SIDES]
        self.index_vertices = [hand.vertices[hand.tips.index(tip)] for hand,tip in zip(self.hands,self.index_tips)]
        self.long_fingers = [[model.joint(f"c1/{side}_hand_{digit}_{j}_joint").qposadr[0]
                              for digit in ("index","middle") for j in (0,1)] for side in SIDES]
        self.shoulder_radii = [model.geom(f"c1/{side}_shoulder_yaw_collision").size[0] for side in SIDES]
        self.bar_bodies = {w:model.body("aft_hex_"+str(w)).id for w in PLATES}
        self.handles = {w:[{model.geom(f"aft_hex_{w}_{s}_handle").id} for s in SIDES] for w in PLATES}
        self.plates = {w:[[i for i,n in enumerate(self.names) if n.startswith(f"aft_hex_{w}_{s}_")
                          and ("_plate_" in n or (w==60 and "_collar" in n))] for s in SIDES] for w in PLATES}
        self.bar_weights = {w:round(float(model.body_mass[b])/LB-.5) for w,b in self.bar_bodies.items()}
        self.bell_bodies = [model.body("aft_bell_"+s).id for s in SIDES]
        self.bell_grips = [{model.geom("aft_bell_"+s+"_grip").id} for s in SIDES]
        self.bell_bases = [model.geom("aft_bell_"+s+"_base").id for s in SIDES]
        self.strap_grips = [{model.geom(f"aft_strap_{s}_loop_{i}").id for i in range(4)} for s in SIDES]
        self.sled = model.geom("aft_sled_mat").id
        self.prone_surfaces = [[g for g,part in self.groups.items() if part==label and model.geom_contype[g]]
                               for label in ("chest","hips","left_thigh","right_thigh")]
        self.force = np.zeros(6)

    def contacts(self,data):
        floor = {}
        equipment = {}
        supporting = set()
        outside = False
        for i,c in enumerate(data.contact):
            a,b = map(int,c.geom)
            robot_contact = self.robot_mask[a] != self.robot_mask[b]
            if c.efc_address < 0 or not (robot_contact or self.floor in (a,b)):
                continue
            mujoco.mj_contactForce(self.m,data,i,self.force)
            if self.force[0]<=.02:
                continue
            if robot_contact:
                g,surf = (a,b) if self.robot_mask[a] else (b,a)
                if surf==self.floor:
                    floor.setdefault(self.groups[g],[]).append(c.pos.copy())
                else:
                    outside = True
                    equipment.setdefault(surf,set()).add(g)
            elif self.floor in (a,b):
                supporting.add(a if b==self.floor else b)
        return floor,equipment,supporting,outside

    def grip_pair(self,equipment,handles):
        # Require loaded hand contact on distinct handles.
        pads = [set().union(*(equipment.get(g,set()) for g in group)) for group in handles]
        return any(self.hands[0].holds(pads[i]) and self.hands[1].holds(pads[1-i]) for i in (0,1))

    def flat_hrp_hands(self,d,lateral,shoulders):
        # ATP 7-22.01 §§2-57–58. Check each physical palm and distal index mesh.
        for i,sign in enumerate((1,-1)):
            wrist = d.xmat[self.bodies["wrist_yaw"][i]].reshape(3,3)
            if sign*wrist[2,1] < np.cos(np.deg2rad(25)):
                return False
            if max(abs(d.qpos[self.long_fingers[i]])) > np.deg2rad(25):
                return False
            if mujoco.mj_geomDistance(self.m,d,self.hands[i].palm,self.floor,.02,None) > .005:
                return False
            tip = self.index_tips[i]
            out = sign*lateral
            edge = ((d.geom_xpos[tip]-shoulders[i])@out
                    + np.max(self.index_vertices[i] @ (d.geom_xmat[tip].reshape(3,3).T @ out)))
            if edge > self.shoulder_radii[i]:
                return False
        return True

    def floor_frame(self,d,contacts):
        ground,_,_,outside = contacts
        ankles,hips,knees,shoulders,elbows,wrists = (d.xpos[self.bodies[j]] for j in self.bodies)
        hands = d.site_xpos[self.grip_sites]
        torso = d.xmat[self.robot.torso].reshape(3,3)
        axis = shoulders.mean(axis=0)-ankles.mean(axis=0)
        axis /= max(np.linalg.norm(axis),1e-9)
        parts = np.array([hips.mean(axis=0),knees.mean(axis=0),d.geom_xpos[self.head]])-ankles.mean(axis=0)
        aligned = max(np.linalg.norm(parts-(parts@axis)[:,None]*axis,axis=1))<=.075
        face_down = torso[2,0]<-.65
        elbows_angle = angles(shoulders-elbows,wrists-elbows)
        hand_floor = all(s+"_hand" in ground for s in SIDES)
        toe_ground = []
        for i,s in enumerate(SIDES):
            forward = d.xmat[self.bodies["ankle_roll"][i]].reshape(3,3)[:,0]
            toe_ground.append(any((p-ankles[i])@forward>=.04 for p in ground.get(s+"_foot",[])))
        lateral = torso[:,1]
        shoulder_span = np.linalg.norm(shoulders[0]-shoulders[1])
        palms = d.site_xpos[self.palm_sites]
        hand_offsets = (palms-shoulders.mean(axis=0))@lateral
        tucked = (hand_offsets[0]>=0. and hand_offsets[1]<=0.
                  and max(abs(hand_offsets))<=shoulder_span/2+.02
                  and max(abs((palms-shoulders)@axis))<.14)
        # Arm extension can slide on turf. A T also needs both arms in opposite lateral directions.
        lateral_reach = np.array([1,-1])*((hands-shoulders)@lateral)
        arm_lengths = np.linalg.norm(elbows-shoulders,axis=1)+np.linalg.norm(hands-elbows,axis=1)
        full_t = min(elbows_angle)>=160 and np.all(lateral_reach>=.86*arm_lengths)
        feet_gap = max(0.,np.linalg.norm(ankles[0,:2]-ankles[1,:2])-.068)
        floor_parts = frozenset(ground).intersection({"chest","hips","left_thigh","right_thigh"})
        bottom = face_down and len(floor_parts)==4
        hand_gap = np.linalg.norm(hands[0,:2]-hands[1,:2])-.048
        forearms = all(s+"_forearm" in ground for s in SIDES)
        triangle = (0. < hand_gap <= .10 and np.linalg.norm(hands[0,:2]-hands[1,:2])
                    < np.linalg.norm(elbows[0,:2]-elbows[1,:2])
                    and max(np.linalg.norm((shoulders-elbows)[:,:2],axis=1))<=.09
                    and max(abs((elbows-wrists)[:,2]))<=.045)
        permitted = {s+"_"+part for s in SIDES for part in ("hand","forearm","foot")}
        sole_bottom = (d.geom_xpos[self.soles,2]-self.m.geom_size[self.soles,0]
                       -self.m.geom_size[self.soles,1]*np.abs(d.geom_xmat[self.soles,8]))
        # These prone landmarks are sphere/capsule collision surfaces.
        body_gaps = tuple(float(min(d.geom_xpos[gs,2]-self.m.geom_size[gs,0]
                                -self.m.geom_size[gs,1]*abs(d.geom_xmat[gs,8]))) for gs in self.prone_surfaces)
        return FloorFrame(float(d.time),all(toe_ground),feet_gap<=.10,hand_floor,bool(tucked),bottom,
                          bool(face_down and aligned),bool(min(elbows_angle)>=165),bool(full_t),bool(face_down),
                          any(s+"_shin" in ground for s in SIDES),forearms,bool(triangle),bool(set(ground)-permitted),
                          tuple(map(tuple,np.vstack((hands[:,:2],ankles[:,:2])))),
                          tuple(d.xpos[self.robot.pelvis]),floor_parts,bool(outside),
                          tuple(s+"_foot" in ground for s in SIDES),tuple(sole_bottom.min(axis=1)),body_gaps,
                          bool(bottom and hand_floor and self.flat_hrp_hands(d,lateral,shoulders)))

    def lift_frame(self,d,contacts,active):
        floor,eq,ground,_ = contacts
        xy = d.xpos[self.robot.pelvis,:2]
        w = active if active is not None else min(self.bar_bodies,key=lambda k:np.linalg.norm(xy-d.xpos[self.bar_bodies[k],:2]))
        b = self.bar_bodies[w]
        feet,hips,knees,shoulders,elbows,wrists = (d.xpos[self.bodies[j]] for j in self.bodies)
        bar = d.xpos[b]
        axes = d.xmat[b].reshape(3,3)
        feet_local = (feet-bar)@axes
        foot_spacing = np.linalg.norm(feet[0,:2]-feet[1,:2])
        foot_inside = np.all(abs(feet_local[:,0])<.26) and np.all(abs(feet_local[:,1])<.29)
        foot_axis = (feet[0,:2]-feet[1,:2])/max(foot_spacing,1e-9)
        knee_spacing = (knees[0,:2]-knees[1,:2])@foot_axis
        sole_supported = all(s+"_foot" in floor for s in SIDES)
        both_heels = all(any((p-feet[i]) @ d.xmat[self.bodies["ankle_roll"][i]].reshape(3,3)[:,0]<.015
                             for p in floor.get(s+"_foot",[])) for i,s in enumerate(SIDES))
        bent = max(angles(hips-knees,feet-knees))<152
        extended_arms = min(angles(shoulders-elbows,wrists-elbows))>=155
        grasp = self.grip_pair(eq,self.handles[w])
        mid_grip = max(abs((d.site_xpos[self.grip_sites]-bar)@axes[:,0]))<=.10
        safety = None
        if not sole_supported or set(floor)-{"left_foot","right_foot"}:
            safety = "lost_balance"
        elif knee_spacing<.55*foot_spacing:
            safety = "knees_collapsed"
        elif hips[:,2].mean()>shoulders[:,2].mean() or d.xmat[self.robot.torso,8]<.30:
            safety = "hips_above_shoulders_or_excessive_trunk_flexion"
        locked = (min(angles(hips-knees,feet-knees))>=165 and d.xmat[self.robot.pelvis,8]>.92
                  and d.xmat[self.robot.torso,8]>.92 and extended_arms)
        def plate_down(group):
            if any(g in ground for g in group):
                return True
            # Sleeping rigid bodies retain their pose without producing active solver contacts.
            z = np.abs(d.geom_xmat[group,8])
            r,h = self.m.geom_size[group,:2].T
            return min(d.geom_xpos[group,2]-r*np.sqrt(np.maximum(0.,1.-z*z))-h*z)<=.0005
        return LiftFrame(float(d.time),self.bar_weights[w],
                         bool(foot_inside and .085<foot_spacing<.34 and both_heels and bent and extended_arms and mid_grip),
                         grasp,all(plate_down(group) for group in self.plates[w]),bool(locked),float(bar[2]),
                         max(0.,-float(d.joint(f"aft_hex_{w}_free").qvel[2])),tuple(map(tuple,feet[:,:2])),safety)

    def shuttle_frame(self,d,contacts,placed_bells):
        floor,eq,ground,_ = contacts
        x0,y0 = ORIGINS["sdc"]
        torso = d.xpos[self.robot.torso]
        axes = d.xmat[self.robot.torso].reshape(3,3)
        grips = self.grip_pair(eq,self.bell_grips)
        bells = d.xpos[self.bell_bodies]
        relative = (bells-torso)@axes
        bells_at_sides = (relative[0,1]*relative[1,1]<0 and max(abs(relative[:,0]))<.33
                          and max(relative[:,2])<.05 and all(d.xmat[self.bell_bodies,8]>.9))
        extent = abs(d.geom_xmat[self.sled].reshape(3,3)[0])@self.m.geom_size[self.sled]
        sled_x = d.geom_xpos[self.sled,0]-x0
        feet = d.xpos[self.bodies["ankle_roll"]]
        foot_dirs = d.xmat[self.bodies["ankle_roll"]].reshape(2,3,3)[:,:,0]
        lateral = (min(abs(foot_dirs[:,1]))>.70 and np.dot(foot_dirs[0],foot_dirs[1])>.7
                   and (feet[0]-feet[1])@axes[:,1]>.025)
        hand_points = sum((floor.get(s+"_hand",[]) for s in SIDES),[])
        foot_points = sum((floor.get(s+"_foot",[]) for s in SIDES),[])
        def touches(points):
            return any(abs(p[0]-x0-25.)<=.025 and abs(p[1]-y0)<=SHUTTLE_WIDTH/2 for p in points)
        head = d.geom_xpos[self.head]
        prone = axes[2,0]<-.65 and "chest" in floor and all(s+"_hand" in floor for s in SIDES) and head[0]+.075<=x0+.025
        home = bool(max(bells[:,0])<x0 and min(bells[:,0])>=x0-8.
                    and max(abs(bells[:,1]-y0))<=SHUTTLE_WIDTH/2 and all(g in ground for g in self.bell_bases))
        return ShuttleFrame(float(d.time),float(torso[0]-x0),abs(torso[1]-y0)<=SHUTTLE_WIDTH/2,
                            bool(prone),touches(foot_points),touches(hand_points),float(sled_x-extent),float(sled_x+extent),
                            self.grip_pair(eq,self.strap_grips),float(axes[0,0]),bool(lateral),float(axes[1,0]),
                            grips,bool(bells_at_sides),home,placed_bells)

    def equipment_home(self,d):
        for w,body in self.bar_bodies.items():
            if (np.linalg.norm(d.xpos[body]-self.m.body_pos[body])>.35 or d.xmat[body,8]<.90
                    or np.linalg.norm(d.joint(f"aft_hex_{w}_free").qvel)>.12):
                return False
        bell_pos = d.xpos[self.bell_bodies]
        sled = d.geom_xpos[self.sled]
        y0 = ORIGINS["sdc"][1]
        return bool(-8.<=min(bell_pos[:,0]) and max(bell_pos[:,0])<0 and min(d.xmat[self.bell_bodies,8])>.90
                    and max(abs(bell_pos[:,1]-y0))<=SHUTTLE_WIDTH/2 and max(bell_pos[:,2])<.05
                    and -8.<=sled[0] and sled[0]+.28<=0 and abs(sled[1]-y0)<=SHUTTLE_WIDTH/2 and sled[2]<.06
                    and all(np.linalg.norm(d.joint(n+"_free").qvel)<.12
                            for n in ("aft_sled","aft_bell_left","aft_bell_right","aft_strap_left","aft_strap_right")))

    def preparation_poses(self,d,exercise):
        feet,hips,knees,shoulders,elbows,wrists = (d.xpos[self.bodies[j]] for j in self.bodies)
        hands = d.site_xpos[self.grip_sites]
        axis = d.xmat[self.robot.torso].reshape(3,3)
        hip = hips.mean(axis=0)
        head = d.geom_xpos[self.head]
        lateral = shoulders[0,:2]-shoulders[1,:2]
        lateral /= max(np.linalg.norm(lateral),1e-8)
        forward = np.array((lateral[1],-lateral[0]))
        is_upright = axis[2,2]>.84
        supine,prone = axis[2,0]>.65,axis[2,0]<-.65
        knee = angles(hips-knees,feet-knees)
        elbow = angles(shoulders-elbows,wrists-elbows)
        overhead = min(hands[:,2]-shoulders[:,2])>.14 and min(elbow)>150
        gap = (feet[0,:2]-feet[1,:2])@forward
        straddle = is_upright and min(knee)>148 and abs(gap)<.13
        hands_low = max(hands[:,2])<hip[2]+.04
        t_arms = min(np.array((1,-1))*((hands[:,:2]-shoulders[:,:2])@lateral))>.18
        if exercise=="bend_reach":
            bent = max(knee)<148 and hands_low and max(abs((hands[:,:2]-hip[:2])@lateral))<.18
            return straddle and overhead,bent,bent
        if exercise in ("rear_lunge","forward_lunge"):
            hands_hips = max(np.linalg.norm(hands-hips,axis=1))<.25
            left = gap if exercise=="forward_lunge" else -gap
            height = min(knee)<133 and hands_hips
            return straddle and hands_hips,height and left>.18,height and left<-.18
        if exercise=="high_jumper":
            jumping = min(feet[:,2])>.15 and hip[2]>.58
            return min(feet[:,2])<.10 and not overhead,jumping and not overhead,jumping and overhead
        if exercise=="rower":
            lying = supine and head[2]<.32 and max(feet[:,2])<.16
            sitting = axis[2,2]>.55 and hip[2]<.40 and max(knee)<128 and min(hands[:,2])>.14
            return lying,sitting,sitting
        if exercise=="squat_bender":
            squat = max(knee)<133 and min(hands[:,2])>hip[2]+.12
            bend = min(knee)>128 and hands_low and axis[2,2]<.85
            return straddle and hands_low,squat,bend
        if exercise=="windmill":
            return straddle and t_arms,np.linalg.norm(hands[1]-feet[0])<.18,np.linalg.norm(hands[0]-feet[1])<.18
        if exercise=="prone_row":
            straight = prone and min(elbow)>150 and min((hands[:,:2]-shoulders[:,:2])@forward)>.15
            pulled = prone and max(elbow)<120 and max(np.linalg.norm(hands-shoulders,axis=1))<.28 and head[2]>.09
            return straight,pulled,pulled
        if exercise=="bent_leg_twist":
            offset = (knees.mean(axis=0)[:2]-hip[:2])@lateral
            set_pose = supine and t_arms and max(knee)<125
            return set_pose and abs(offset)<.09,set_pose and offset>.12,set_pose and offset<-.12
        plank = prone and min(knee)>148 and min(hands[:,2])<.10 and min(feet[:,2])<.11
        down = plank and max((shoulders-elbows)[:,2])<.025 and min(elbow)<130
        return plank and min(elbow)>160,down,down
