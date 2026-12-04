"""Conservative standing-reach bound for the stock-height jump vanes in the G1 venue."""
import json
import math
from pathlib import Path
import argparse

import numpy as np

from sports_bench.gym.nfl import NFLCombine
from sports_bench.gym.nfl_venue import VANE_BASE


def distance_to_pelvis(model, body, pelvis):
    length = 0.
    while body != pelvis:
        if body == 0:
            raise ValueError("The reporter needs a G1 descendant")
        length += np.linalg.norm(model.body_pos[body])
        for j in range(model.body_jntadr[body],model.body_jntadr[body]+model.body_jntnum[body]):
            # Refuse an unmodelled translating/pivoting link in a future robot.
            if np.linalg.norm(model.jnt_pos[j]) > 1e-8:
                raise ValueError("A joint has an off-origin pivot")
            if model.jnt_type[j] == 2:
                length += max(abs(model.jnt_range[j]))
        body = model.body_parentid[body]
    return float(length)


def bound(arena):
    m, r = arena.model, arena.robot
    # A flat shoe can pitch/roll slightly on a compliant surface. Take the largest
    # downward projection over an 8-degree cone for its capsule and centre.
    tilt = math.radians(8.)
    feet, jaws = [], []
    for side in ("left","right"):
        for i in range(1,8):
            gid=m.geom(f"c1/{side}_foot{i}_collision").id
            offset=m.geom_pos[gid]
            q=m.geom_quat[gid]
            z=abs(1-2*(q[1]**2+q[2]**2))
            axis_vertical=min(1.,z+math.sin(tilt))
            extent = abs(offset[2])+np.linalg.norm(offset[:2])*math.sin(tilt)+m.geom_size[gid,0]+m.geom_size[gid,1]*axis_vertical
            feet.append(distance_to_pelvis(m,m.geom_bodyid[gid],r.pelvis)+extent+float(m.geom_margin[gid]))
        for pad in ("left","right"):
            gid=m.geom(f"c1/{side}_jaw_{pad}").id
            jaws.append(distance_to_pelvis(m,m.geom_bodyid[gid],r.pelvis)
                        +np.linalg.norm(m.geom_pos[gid])+np.linalg.norm(m.geom_size[gid])+m.geom_margin[gid])
    full=max(feet)+max(jaws)
    return {"evaluation":"unranked_geometric_check","scene_sha256":arena.scene_sha256,
            "assumptions":"At least one native foot capsule touches a horizontal floor with sole tilt <= 8 degrees. All hinge directions, joint limits and torso posture are otherwise relaxed.",
            "limit_sole_tilt_deg":8,"max_pelvis_z_m":max(feet),"max_jaw_distance_from_pelvis_m":max(jaws),
            "upper_bound_on_any_jaw_surface_z_m":float(full),
            "lowest_vane_center_m":VANE_BASE,"lowest_vane_bottom_m":VANE_BASE-.002,
            "margin_to_vane_bottom_m":float(VANE_BASE-.002-full),
            "certifies_vane_unreachable_under_assumptions":bool(full < VANE_BASE-.002)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    with NFLCombine(channels=()) as e:
        result=bound(e)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
