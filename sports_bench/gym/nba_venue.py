"""NBA court with a mechanical vane rack and a reactive shuttle light on each side."""
import math

from .field import finish_field, geom, line, new_field
from .nfl_venue import vane_rack
from ..referees.nba import APPROACH, FT, KEY, LANE, ORDER, SPRINT
from ..referees.nfl import INCH

LENGTH, WIDTH = 94*FT,50*FT
ENTRANCE = (1.4,-WIDTH/2-.8)
WARMUP = (1.4,ENTRANCE[1]+3.)
JUMP_KEY_Y = WIDTH/2+APPROACH+1.
ORIGINS = dict(zip(ORDER,((KEY,JUMP_KEY_Y),(KEY,JUMP_KEY_Y),(KEY,-LANE/2),(0.,0.),(LENGTH-11*FT,0.))))
VANE_BASE, VANES = 66*INCH, 94
DARK = (.13,.045,.035,1.)
YELLOW = ".99 .72 .15 1"


def venue_xml():
    root,world,original = new_field("g1_nba_draft_combine")
    grain = root.find("asset/texture[@name='field_grain']")
    for k,v in (("rgb1",".70 .46 .27"),("rgb2",".73 .50 .31"),("markrgb",".65 .42 .25")):
        grain.set(k,v)
    world.find("geom[@name='floor']").set("rgba","1 1 1 1")
    for label,x in (("near",0.),("far",LENGTH)):
        line(world,"nba_baseline_"+label,x,0.,WIDTH/2)
        direction = 1 if x==0 else -1
        at = x+direction*KEY
        line(world,"nba_freethrow_"+label,at,0.,LANE/2)
        for side in (-1,1):
            line(world,f"nba_key_{label}_{side}",(x+at)/2,side*LANE/2,KEY/2,along_x=True)
    line(world,"nba_halfcourt",LENGTH/2,0.,WIDTH/2)
    for side in (-1,1):
        line(world,f"nba_sideline_{side}",LENGTH/2,side*WIDTH/2,LENGTH/2,along_x=True)
    for label,xy,colour in (("entry",ENTRANCE,".95 .96 .90 1"),("warmup",WARMUP,YELLOW)):
        line(world,"nba_"+label+"_end",xy[0],xy[1]-.75,.75,colour,True)
        for s in (-1,1):
            line(world,f"nba_{label}_edge_{s}",xy[0]+s*.75,xy[1],.75,colour)
    # Use an adjacent regulation-size practice key to keep the sprint lane clear of the rack.
    line(world,"nba_jump_freethrow",KEY,JUMP_KEY_Y,LANE/2)
    line(world,"nba_jump_baseline",0.,JUMP_KEY_Y,LANE/2)
    for side in (-1,1):
        line(world,f"nba_jump_key_{side}",KEY/2,JUMP_KEY_Y+side*LANE/2,KEY/2,along_x=True)
    for i in range(48):
        angle = -math.pi/2+math.pi*(i+.5)/48
        geom(world,f"nba_15ft_arc_{i}","box",(KEY+APPROACH*math.cos(angle),JUMP_KEY_Y+APPROACH*math.sin(angle),.001),
             (.014,APPROACH*math.sin(math.pi/96),.0003),YELLOW,
             euler=f"0 0 {angle}",contype=0,conaffinity=0)
    vane_rack(world,KEY,JUMP_KEY_Y,VANE_BASE,VANES,YELLOW)
    for i,x in enumerate((0.,KEY,SPRINT)):
        for s in (-1,1):
            # Place the cones just clear of the running lines.
            geom(world,f"nba_cone_{i}_{s}","cylinder",(x,s*(LANE/2+.22),.095),(.075,.095),".95 .36 .10 1")
    sx,sy = ORIGINS["modified_lane_agility_time"]
    for side in (-1,0,1):
        y = sy+side*LANE/2
        line(world,f"nba_shuttle_gate_{side}",sx,y,1.15,along_x=True)
        if side:
            geom(world,f"nba_lamp_pole_{side}","cylinder",(sx+1.6,y,.46),(.03,.46),".21 .22 .23 1")
            geom(world,f"nba_cue_{side}","sphere",(sx+1.6,y,.98),(.105,)," ".join(map(str,DARK)))
    return finish_field(root,world,original)
