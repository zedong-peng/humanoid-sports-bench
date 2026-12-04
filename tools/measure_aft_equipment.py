"""Measure the Army fixtures and sweep the assumed sled/turf friction on CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from sports_bench.gym.aft_venue import LB, PLATES, SLED_FRICTION, STRAP_M, venue_xml
from sports_bench.gym.build import DATA


def drag_measurement(model, coefficient):
    mat = model.geom("aft_sled_mat").id
    floor = model.geom("floor").id
    sled = model.body("aft_sled").id
    model.geom_friction[mat,0] = coefficient
    data = mujoco.MjData(model)
    mujoco.mj_step(model,data,nstep=250)
    start = float(data.xpos[sled,0])
    data.xfrc_applied[sled,0] = -250.
    force = np.zeros(6)
    sliding = []
    for _ in range(175):
        mujoco.mj_step(model,data,nstep=2)
        if abs(data.joint("aft_sled_free").qvel[0]) < .03:
            continue
        fx = fz = 0.
        for i,contact in enumerate(data.contact):
            a,b = contact.geom
            if {a,b} != {floor,mat} or contact.efc_address < 0:
                continue
            mujoco.mj_contactForce(model,data,i,force)
            world_force = force[:3] @ contact.frame.reshape(3,3)
            sign = 1 if b==mat else -1
            fx += sign*world_force[0]
            fz += sign*world_force[2]
        sliding.append((fx,fz))
    if not sliding:
        raise RuntimeError("Loaded sled did not slide on the test surface")
    reactions = np.asarray(sliding)
    loaded = reactions[reactions[:,1] > 0]
    if len(loaded) == 0:
        raise RuntimeError("No loaded mat-to-turf contact during sliding")
    return {"assumed_mu":coefficient,"applied_horizontal_force_N":-250.,
            "sliding_samples":len(sliding),"loaded_sliding_samples":len(loaded),
            "signed_travel_m":float(data.xpos[sled,0])-start,
            "mean_opposing_force_while_sliding_N":float(reactions[:,0].mean()),
            "mean_normal_force_while_sliding_N":float(reactions[:,1].mean()),
            "tangential_to_normal_impulse_ratio":float(reactions[:,0].sum()/reactions[:,1].sum())}


def measure():
    xml = venue_xml()
    spec = mujoco.MjSpec.from_string(xml)
    spec.modelfiledir = str(DATA)+"/"
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    loads = {}
    for weight in PLATES:
        mass = float(model.body(f"aft_hex_{weight}").mass[0])
        loads[weight] = {"moving_kg":mass,"credited_lb":mass/LB-.5}
        if abs(loads[weight]["credited_lb"] - weight)>1e-5:
            raise ValueError(f"Incorrect measured hex bar load at {weight} lb")
    ends = [data.site("aft_strap_"+side+"_end").xpos for side in ("left","right")]
    ring = data.site("aft_sled_ring").xpos
    legs = [float(np.linalg.norm(end-ring)) for end in ends]
    tendon = model.tendon("aft_sliding_strap").id
    if not np.isclose(data.ten_length[tendon],sum(legs)) or not np.isclose(model.tendon_range[tendon,1],STRAP_M):
        raise ValueError("Both strap ends must share the entire line limit through the ring")
    bells = {}
    for side in ("left","right"):
        name = "aft_bell_"+side
        base,grip = (model.geom(name+"_"+part).id for part in ("base","grip"))
        bottom = data.geom_xpos[base,2]-model.geom_size[base,1]
        top = data.geom_xpos[grip,2]+model.geom_size[grip,0]
        bells[side] = {"kg":float(model.body(name).mass[0]),"height_m":float(top-bottom)}
    handles = [data.geom("aft_hex_150_"+side+"_handle").xpos for side in ("left","right")]
    return {"type":"unranked_equipment_fixture","mujoco":mujoco.__version__,
            "scene_sha256":hashlib.sha256(xml.encode()).hexdigest(),
            "hex_lanes":loads,"hex_handle_spacing_m":float(np.linalg.norm(handles[0]-handles[1])),
            "hex_handle_diameter_m":2*float(model.geom("aft_hex_150_left_handle").size[0]),
            "kettlebells":bells,"sled_assembly_kg":float(model.body("aft_sled").mass[0]),
            "sled_mat_dimensions_m":(2*model.geom("aft_sled_mat").size[:2]).tolist(),
            "sled_strap_limit_m":float(model.tendon_range[tendon,1]),"reset_strap_legs_m":legs,
            "shuttle_m":float(data.geom("aft_sdc_turn").xpos[0]-data.geom("aft_sdc_start").xpos[0]),
            "run_outbound_m":float(data.geom("aft_run_turn").xpos[0]-data.geom("aft_run_start_finish").xpos[0]),
            "drag_sweep":[drag_measurement(model,c) for c in (.25,SLED_FRICTION,.45)]}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    result = measure()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
