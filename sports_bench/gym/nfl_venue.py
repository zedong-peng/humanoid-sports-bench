"""Build the surveyed Combine venue around the gym's original free-root Unitree G1."""
import xml.etree.ElementTree as ET

from .field import finish_field, geom, line, new_field, numbers
from ..referees.nfl import FIVE, INCH, LB, YARD

ORIGINS = {"vertical": (0., 1.4), "broad_jump": (3., 1.4), "forty": (0., 6.),
           "cone": (1., 12.5), "shuttle": (17., 13.), "bench": (4., -1.5)}
ENTRANCE = (0., -1.8)
VANE_BASE = 72 * INCH
VANES = 32
COLORS = {"vertical": ".95 .67 .10 1", "broad_jump": ".96 .61 .15 1",
          "forty": ".96 .96 .96 1", "cone": ".96 .4 .10 1", "shuttle": ".20 .61 .85 1"}


def bench(world):
    x,y = ORIGINS["bench"]
    geom(world, "nfl_bench_pad", "box", (x, y-.34, .406), (.1575,.70,.034), ".22 .23 .25 1")
    for side in (-1,1):
        geom(world, f"bench_upright_{side}", "box", (x+side*.55,y+.06,.54), (.035,.035,.54), ".38 .41 .43 1")
        geom(world, f"nfl_hook_{side}", "box", (x+side*.55,y-.005,1.), (.04,.065,.012), ".26 .28 .30 1")
        geom(world, f"nfl_hook_lip_{side}", "box", (x+side*.55,y-.07,1.027), (.04,.009,.03), ".26 .28 .30 1")
    bar = ET.SubElement(world, "body", name="nfl_bar", pos=numbers((x,y-.01,1.027)))
    ET.SubElement(bar, "freejoint", name="nfl_bar_free")
    rotation = {"quat": ".70710678 0 .70710678 0", "contype": 2, "conaffinity": 7,
                "friction": ".9 .009 .0002"}
    # A fixed 45 lb bar and four 45 lb plates. The whole assembly travels with the shaft.
    geom(bar, "nfl_shaft", "cylinder", (0,0,0), (.0145,.655), ".60 .62 .65 1", mass=13., **rotation)
    for side in (-1,1):
        geom(bar, f"nfl_sleeve_{side}", "cylinder", (side*.875,0,0), (.025,.22), ".55 .58 .6 1",
             mass=(45*LB-13)/2, **rotation)
        for i in range(2):
            geom(bar, f"nfl_plate_{side}_{i}", "cylinder", (side*(.68+i*.035),0,0), (.225,.016),
                 ".18 .27 .37 1", mass=45*LB, **rotation)


def vane_rack(world, x, y, base, count, color):
    geom(world, "vane_post", "cylinder", (x+.4,y+.3,1.3), (.025,1.3), ".64 .65 .62 1")
    for i in range(count):
        # Contacts rotate each independent vane from its starting azimuth.
        blade = ET.SubElement(world, "body", name=f"vane_{i}", pos=numbers((x+.4,y+.3,base+i*.5*INCH)))
        ET.SubElement(blade,"joint",name=f"vane_hinge_{i}",type="hinge",axis="0 0 1",
                      limited="true",range="-1.65 1.65",damping=".002",frictionloss=".0001")
        geom(blade, f"vane_mark_{i}", "box", (-.135,0,0), (.135,.011,.002),
             color if i%2 else ".96 .95 .92 1", mass=.007, contype=2, conaffinity=4)


def venue_xml():
    root, world, original = new_field("g1_nfl_combine")
    # Visible front and side edges of the measuring station and the approach mat.
    # These are ordinary painted venue boundaries, available equally to all sensors.
    for s in (-1,1):
        line(world, f"entry_side_{s}", ENTRANCE[0]+s*.72, ENTRANCE[1]+.70, .7)
    line(world, "entry_mat_edge", ENTRANCE[0], ENTRANCE[1]+1.4, .72, along_x=True)
    vx, vy = ORIGINS["vertical"]
    line(world, "vane_station_boundary", vx, vy-1.22, .72, color=COLORS["vertical"], along_x=True)
    for offset in (-1,1):
        geom(world, f"entry_post_{offset}", "cylinder", (offset*.8, ENTRANCE[1]-.2, .5),
             (.045,.5), ".92 .92 .9 1")
    line(world, "entry_line", *ENTRANCE, halfwidth=.78, along_x=True)
    for name in ("forty","shuttle","broad_jump","cone"):
        x,y = ORIGINS[name]
        line(world, name+"_line", x, y, color=COLORS[name])
    x,y = ORIGINS["forty"]
    for marker in (10,20,40):
        line(world, f"forty_{marker}yd", x+marker*YARD,y)
    for side in (-1,1):
        line(world, f"forty_side_{side}",x+20*YARD,y+side*1.22,20*YARD,along_x=True)
    x,y = ORIGINS["shuttle"]
    for side in (-1,1):
        line(world, f"shuttle_turn_{side}",x+side*FIVE,y,color=COLORS["shuttle"])
    x,y = ORIGINS["cone"]
    for i,(dx,dy) in enumerate(((0.,0.),(FIVE,0.),(FIVE,FIVE))):
        geom(world, f"nfl_cone_{i}", "cylinder", (x+dx,y+dy,.105), (.085,.105), COLORS["cone"])
    line(world, "cone_second_line", x+FIVE,y)
    vane_rack(world, *ORIGINS["vertical"], VANE_BASE, VANES, COLORS["vertical"])
    bench(world)
    return finish_field(root, world, original)
