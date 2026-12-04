"""Mounts and physical contacts of the G1 EDU Dex3-1 hand."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "data/dex3/g1_29dof_with_hand_rev_1_0.xml"
SIDES = ("left", "right")
DIGITS = ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")
CLOSE = np.array([0., .95, 1.55, -1.35, -1.6, -1.35, -1.6])
PROFILE = "unitree-g1-edu-29-dex3-1-v1"


def attach(root, assets, robot):
    vendor = ET.parse(SOURCE)
    for mesh in vendor.findall("asset/mesh"):
        if "_hand_" in mesh.get("name"):
            ET.SubElement(assets, "mesh", name="g1/"+mesh.get("name"), file="dex3/meshes/"+mesh.get("file"))
    for side, multiplier in zip(SIDES, (1, -1)):
        name = side+"_wrist_yaw_link"
        wrist = robot.find(f".//body[@name='c1/{name}']")
        official = vendor.find(f".//body[@name='{name}']")
        old_joint = wrist.find("joint")
        for element in list(wrist):
            wrist.remove(element)
        for e in official:
            if e.tag == "joint":
                wrist.append(old_joint)
            else:
                wrist.append(e)
        for link in wrist.iter("body"):
            link_name = link.get("name").removeprefix("c1/")
            link.set("name", "c1/"+link_name)
            for joint in link.findall("joint"):
                if joint is old_joint:
                    continue
                n=joint.get("name")
                joint.set("name","c1/"+n)
                if n.endswith("thumb_1_joint"):
                    joint.set("range", "-0.610865238 1.047197551" if multiplier==1 else "-1.047197551 0.610865238")
                ET.SubElement(root.find("actuator"), "position", name="c1/"+n,joint="c1/"+n,kp="1.5",kv=".2",
                              forcerange=joint.get("actuatorfrcrange"),ctrlrange=joint.get("range"))
            for geom in link.findall("geom"):
                mesh=geom.get("mesh")
                if mesh:
                    geom.set("mesh","g1/"+mesh)
                if geom.get("contype") == "0":
                    geom.set("group","2")
                    continue
                local = mesh or link_name
                if local == side+"_hand_palm_link":
                    label=side+"_hand_collision"
                else:
                    label=local+"_collision"
                # One audited proximal thumb collision uses a box in Unitree's assembly.
                geom.attrib.update(name="c1/"+label,contype="4",conaffinity="1073741823",
                                   friction=".8 .005 .0001",condim="3",group="3",rgba="0 0 0 0",
                                   solref=".02 1", solimp=".9 .95 .001")
        ET.SubElement(wrist,"site",name="c1/"+side+"_palm",pos=f".083 {-multiplier*.014} 0",size=".004",group="5")
        ET.SubElement(wrist,"site",name="c1/"+side+"_grip",pos=f".099 {-multiplier*.044} 0",size=".004",group="5")


class HandContacts:
    def __init__(self, model, side):
        prefix = "c1/"+side
        self.digits = {}
        self.tips = []
        self.vertices = []
        for digit in DIGITS:
            gid = model.geom(f"{prefix}_hand_{digit}_link_collision").id
            self.digits[gid] = digit.split("_")[0]
            if digit in ("thumb_2","index_1","middle_1"):
                self.tips.append(gid)
                mesh = model.geom_dataid[gid]
                start = model.mesh_vertadr[mesh]
                graph = model.mesh_graphadr[mesh]
                if graph >= 0:
                    nv = model.mesh_graph[graph]
                    ids = model.mesh_graph[graph+2+nv:graph+2+2*nv]
                    self.vertices.append(model.mesh_vert[start + ids].astype(float))
                else:
                    self.vertices.append(model.mesh_vert[start:start+model.mesh_vertnum[mesh]].astype(float))
        self.palm = model.geom(prefix+"_hand_collision").id
        self.all = {self.palm, *self.digits}

    def holds(self, touching):
        digits = {self.digits[g] for g in touching if g in self.digits}
        return len(digits)>=2 or (self.palm in touching and bool(digits))

    def top(self, data):
        return max(data.geom_xpos[g,2] + np.max(vertices @ data.geom_xmat[g].reshape(3,3)[2])
                   for g,vertices in zip(self.tips,self.vertices))


def posture(names, values, old_names, *, closed=False):
    """Map a named legacy pose to the new motors, with an explicit open/closed hand."""
    source=dict(zip(old_names,values,strict=True))
    aligned=np.array([source.get(n,0.) for n in names])
    if closed:
        for side,sgn in zip(SIDES,(1,-1)):
            for digit,angle in zip(DIGITS,CLOSE):
                aligned[names.index(f"{side}_hand_{digit}_joint")]=sgn*angle
    return aligned


def close_targets(robot):
    target=np.zeros(len(robot.joint_names))
    for side,sgn in zip(SIDES,(1,-1)):
        for digit,angle in zip(DIGITS,CLOSE):
            target[robot.joint_names.index(f"{side}_hand_{digit}_joint")]=sgn*angle
    return target
