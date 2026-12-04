"""Level Army fitness field, load lanes and measured two-mile out-and-back road."""
from .field import finish_field, geom, line, new_field
from .mjcf import node, site, tube
from ..referees.aft import RUN_HALF_WIDTH_M, RUN_M

LB, INCH = .45359237, .0254
ENTRANCE = (0., -4.)
PREPARATION = (0., -1.)
ORIGINS = {"mdl": (0., 2.), "hrp": (-3., 2.), "sdc": (0., 8.),
           "plk": (-3., 6.), "run": (0., 15.)}
SHUTTLE_WIDTH = 2.75
STRAP_M = 92 * INCH
SLED_TARE_KG = 1.
SLED_FRICTION = .35
# Per side, as in ATP Table 2-1. The 350 lb lane adds a matched pair of 5 lb plates to 340.
PLATES = {
    60: (), 80: (10,), 90: (15,), 100: (10,10), 110: (25,),
    120: (15,15), 130: (35,), 140: (25,15), 150: (45,), 160: (25,25),
    170: (45,10), 180: (25,25,10), 190: (35,15,15), 200: (45,25),
    210: (35,25,15), 220: (45,35), 230: (45,25,15), 240: (45,45),
    250: (45,35,15), 260: (45,35,10,10), 270: (45,45,15), 280: (35,35,25,15),
    290: (45,45,25), 300: (35,35,25,25), 310: (45,45,35), 320: (45,45,25,15),
    330: (45,45,35,10), 340: (45,45,35,15), 350: (45,45,35,15,5)}
WIDTH_IN = {5: .75, 10: 1.375, 15: 1.875, 25: 2.25, 35: 3.125, 45: 3.75}
METAL, RUBBER, NYLON = ".49 .53 .56 1", ".12 .14 .16 1", ".33 .34 .20 1"
MOVES = {"contype": 2, "conaffinity": 7, "condim": 4}


def load_lanes():
    # The initial row faces the preparation area. Heavier lanes continue to the right.
    order = [150, 60, *[weight for weight in PLATES if weight not in (150,60)]]
    return {weight: (ORIGINS["mdl"][0]+(i % 8 + int(i >= 8))*2.2, ORIGINS["mdl"][1]-(i // 8)*2.25)
            for i,weight in enumerate(order)}


def free_body(world, name, xy, z):
    body = node(world, "body", name=name, pos=(*xy,z))
    node(body, "freejoint", name=name+"_free")
    return body


def rod(body, name, a, b, radius, color, mass):
    return tube(body,name,a,b,radius,None,rgba=color,mass=mass,**MOVES)


def hex_bar(world, weight, xy):
    prefix = f"aft_hex_{weight}"
    plates = PLATES[weight]
    bar = free_body(world,prefix,xy,.226 if plates else .039)
    y = 12.5*INCH
    # Figure E-1 puts both low grips inside the perimeter with clear space around their centres.
    # The 126 mm radial stand-off and eight-member mass split are local model dimensions.
    outer = y+.126
    points = ((0.,outer),(-.19,y),(-.19,-y),(0.,-outer),(.19,-y),(.19,y))
    for i,a in enumerate(points):
        b = points[(i+1) % len(points)]
        rod(bar,f"{prefix}_frame_{i}",(*a,0.),(*b,0.),.017,METAL,5*LB)
    for sign,side in ((1,"left"),(-1,"right")):
        rod(bar,prefix+"_"+side+"_handle",(-.19,sign*y,0.),(.19,sign*y,0.),1.34*INCH/2,METAL,6*LB)
        rod(bar,prefix+"_"+side+"_sleeve",(0.,sign*outer,0.),(0.,sign*(outer+.45),0.),.025,METAL,9*LB)
        edge = outer+.015
        for i,plate in enumerate(plates):
            width = WIDTH_IN[plate]*INCH
            rod(bar,f"{prefix}_{side}_plate_{i}",(0.,sign*edge,0.),(0.,sign*(edge+width),0.),
                .225 if plate!=5 else .15,RUBBER,plate*LB)
            edge += width
        rod(bar,prefix+"_"+side+"_collar",(0.,sign*edge,0.),(0.,sign*(edge+.028),0.),
            .038,METAL,.25*LB)


def mark_load(world, weight, xy):
    # Painted numerals are visible to onboard cameras at each preloaded lane.
    digits = ("abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg", "abc", "abcdefg", "abcdfg")
    strokes = {"a":(0.,.12),"g":(0.,0.),"d":(0.,-.12),
               "b":(.05,.06),"c":(.05,-.06),"e":(-.05,-.06),"f":(-.05,.06)}
    label = str(weight)
    for i,digit in enumerate(label):
        for segment in digits[int(digit)]:
            dx,dy = strokes[segment]
            x = xy[0]+(i-(len(label)-1)/2)*.15+dx
            size = (.055,.008,.0005) if segment in "agd" else (.008,.055,.0005)
            geom(world,f"aft_{weight}_mark_{i}_{segment}","box",(x,xy[1]-.97+dy,.0006),
                 size,".98 .94 .74 1",contype=0,conaffinity=0)


def kettlebell(world, name, xy):
    body = free_body(world,name,xy,.002)
    mass = 40*LB
    geom(body,name+"_base","cylinder",(0.,0.,.009),(.066,.009),RUBBER,mass=.3,**MOVES)
    geom(body,name+"_ball","sphere",(0.,0.,.096),(.088,),RUBBER,mass=mass-1.8,**MOVES)
    top = 11*INCH-.016
    for sign in (-1,1):
        rod(body,name+f"_side_{sign}",(sign*.050,0.,.15),(sign*.078,0.,top),.016,RUBBER,.45)
    geom(body,name+"_grip","capsule",(0.,0.,top),(.016,.078),RUBBER,
         quat=".707106781 0 .707106781 0",mass=.6,**MOVES)


def sled(world, root, x, y):
    body = free_body(world,"aft_sled",(x,y),.012)
    geom(body,"aft_sled_mat","box",(0.,0.,0.),(11*INCH,9.75*INCH,.01),NYLON,
         mass=SLED_TARE_KG,friction=f"{SLED_FRICTION} .006 .0002",priority=1,**MOVES)
    for i in range(2):
        half = WIDTH_IN[45]*INCH/2
        geom(body,f"aft_sled_payload_{i}","cylinder",(0.,0.,.01+(2*i+1)*half),
             (.225,half),RUBBER,mass=45*LB,**MOVES)
    ring_x = 11*INCH
    site(body,"aft_sled_ring",(ring_x,0.,.018))
    for sign,side in ((1,"left"),(-1,"right")):
        handle = free_body(world,"aft_strap_"+side,(x+ring_x+1.00,y+sign*.30),.018)
        ends = ((-.064,-.039),(-.064,.039),(.064,.039),(.064,-.039))
        for i,a in enumerate(ends):
            b = ends[(i+1) % len(ends)]
            rod(handle,f"aft_strap_{side}_loop_{i}",(*a,0.),(*b,0.),.009,NYLON,.015)
        site(handle,"aft_strap_"+side+"_end",(-.064,0.,0.))
    tendons = node(root,"tendon")
    strap = node(tendons,"spatial",name="aft_sliding_strap",limited="true",range=(0.,STRAP_M),
                 width=.009,rgba=NYLON)
    for mark in ("aft_strap_left_end","aft_sled_ring","aft_strap_right_end"):
        node(strap,"site",site=mark)


def venue_xml():
    root,world,original = new_field("g1_army_aft")
    for name,xy,paint in (("entrance",ENTRANCE,".95 .90 .75 1"),("preparation",PREPARATION,".93 .69 .16 1"),
                          ("hrp",ORIGINS["hrp"],".30 .56 .96 1"),("plk",ORIGINS["plk"],".85 .54 .16 1")):
        for sign in (-1,1):
            line(world,f"aft_{name}_edge_{sign}",xy[0]+sign*.7,xy[1],.85,color=paint)
        line(world,"aft_"+name+"_front",xy[0],xy[1]-.85,.72,color=paint,along_x=True)
    for weight,xy in load_lanes().items():
        hex_bar(world,weight,xy)
        mark_load(world,weight,xy)
    x,y = ORIGINS["sdc"]
    for label,dx in (("start",0.),("turn",25.)):
        line(world,"aft_sdc_"+label,x+dx,y,SHUTTLE_WIDTH/2)
    for sign in (-1,1):
        line(world,f"aft_sdc_side_{sign}",x+10.5,y+sign*SHUTTLE_WIDTH/2,18.5,along_x=True)
    sled(world,root,x-1.5,y+.4)
    for sign,side in ((1,"left"),(-1,"right")):
        kettlebell(world,"aft_bell_"+side,(x-.5,y+sign*.32-.52))
    x,y = ORIGINS["run"]
    turn = RUN_M/2
    # A flat, improved road on the plane. The independent observer uses local course coordinates.
    geom(world,"aft_road","box",(x+turn/2,y,.0003),(turn/2+3.,RUN_HALF_WIDTH_M,.0003),
         ".30 .31 .32 1",contype=0,conaffinity=0)
    for label,dx in (("start_finish",0.),("turn",turn)):
        line(world,"aft_run_"+label,x+dx,y,RUN_HALF_WIDTH_M)
    for sign in (-1,1):
        line(world,f"aft_run_side_{sign}",x+turn/2,y+sign*RUN_HALF_WIDTH_M,turn/2+3.,along_x=True)
    return finish_field(root,world,original)
