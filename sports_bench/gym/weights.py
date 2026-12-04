"""Free weights, racks, platforms and Olympic sleeves."""

import math

from .contact import CONTACT_MU
from .mjcf import DECOR, MOVING, beam, bench_pad, box, node, plaque, site, station, tube

DUMBBELL_KG = tuple(2.5 * i for i in range(1, 11))
# Overall length and resting height in mm, in ascending mass order (Wolverson Rubber HEX).
DUMBBELL_MM = dict(
    zip(
        DUMBBELL_KG,
        (
            (214, 80),
            (235, 100),
            (257, 110),
            (268, 120),
            (300, 120),
            (303, 130),
            (304, 140),
            (327, 140),
            (350, 140),
            (342, 150),
        ),
        strict=True,
    )
)
GRIP_LENGTH = 0.115
PLATE_KG = (2.5, 5.0, 10.0, 15.0, 20.0, 25.0)
PLATE_SIZES = {  # radius and thickness, metres
    2.5: (0.104, 0.023),
    5.0: (0.149, 0.027),
    10.0: (0.225, 1.25 * 0.0254),
    15.0: (0.225, 1.75 * 0.0254),
    20.0: (0.225, 2.12 * 0.0254),
    25.0: (0.225, 2.50 * 0.0254),
}
BORE_RADIUS = 0.02520
BENCH_REST = 1.0
BENCH_HOOKS = ("bench_hook_left_bed", "bench_hook_right_bed")
COLLAR_WIDTH = 1.875 * 0.0254
COLLAR_MASS = 0.85 * 0.45359237 / 2
COLLAR_CLOSED = 2.40
COLLAR_STIFFNESS = 40000


def kg_id(mass):
    return format(mass, "g").replace(".", "p")


def dumbbell_name(mass, side):
    return f"dumbbell_{kg_id(mass)}kg_{side}"


def hex_head(asset, key, radius, length):
    vertices = []
    for y, r in (
        (-length / 2, radius * 0.89),
        (-length / 2 + 0.006, radius),
        (length / 2 - 0.006, radius),
        (length / 2, radius * 0.89),
    ):
        for i in range(6):
            a = i * math.pi / 3
            vertices.extend((r * math.cos(a), y, r * math.sin(a)))
    node(asset, "mesh", name=key, vertex=vertices)


def dumbbells(asset, world):
    rack = station(world, "dumbbell_rack", -6.13, -0.38, math.pi / 2)
    for x in (-1.53, 0, 1.53):
        box(rack, None, (x, -0.08, 0.043), (0.12, 1.03, 0.075), "steel")
        beam(rack, (x, -0.12, 0.065), (x, 0.26, 0.97), 0.065, 0.075)
    for row, (shelf_y, top) in enumerate(((0.19, 0.855), (-0.32, 0.455))):
        for offset in (-0.125, 0.125):
            rail_y = shelf_y + offset
            box(
                rack,
                f"rack_rail_{row}_{'front' if offset < 0 else 'rear'}",
                (0, rail_y, top - 0.024),
                (3.22, 0.12, 0.048),
                "steel",
            )
            for j in range(11):
                box(
                    rack,
                    None,
                    ((j - 5) * 0.308, rail_y, top + 0.009),
                    (0.019, 0.10, 0.018),
                    "rubber",
                )
        for slot in range(10):
            kg = DUMBBELL_KG[5 * row + slot // 2]
            length_mm, height_mm = DUMBBELL_MM[kg]
            radius = (height_mm / 1000) / math.sqrt(3)
            length = (length_mm / 1000 - GRIP_LENGTH) / 2
            z = top + height_mm / 2000 + 0.0003
            x = (slot - 4.5) * 0.308
            name = dumbbell_name(kg, ("left", "right")[slot % 2])
            body = node(rack, "body", name=name, pos=(x, shelf_y, z))
            node(body, "freejoint", name=name)
            head = "hex_" + kg_id(kg)
            if slot % 2 == 0:
                hex_head(asset, head, radius, length)
                plaque(
                    asset,
                    rack,
                    "kg_" + kg_id(kg),
                    (x + 0.154, shelf_y - 0.188, top - 0.030),
                    0.087,
                    0.032,
                )
            half = (GRIP_LENGTH + length) / 2
            for sign in (-1, 1):
                node(
                    body,
                    "geom",
                    name=f"{name}_head_{sign}",
                    type="mesh",
                    mesh=head,
                    pos=(0, sign * half, 0),
                    material="rubber",
                    mass=(kg - 0.32) / 2,
                    **MOVING,
                )
            tube(
                body,
                name + "_grip",
                (0, -GRIP_LENGTH / 2, 0),
                (0, GRIP_LENGTH / 2, 0),
                0.014,
                "knurl",
                mass=0.32,
                **MOVING,
            )
            site(body, name + "_grasp", (0, 0, 0))
            plaque(
                asset,
                body,
                "kg_" + kg_id(kg),
                (0, -GRIP_LENGTH / 2 - length - 0.0006, 0),
                radius * 1.05,
                radius * 0.48,
            )
    plaque(asset, rack, "dumbbells", (0, 0.57, 1.51), 1.38, 0.22)
    return rack


def bar(parent, name, pos, *, moving=MOVING):
    b = node(parent, "body", name=name, pos=pos)
    node(b, "freejoint", name=name)
    bar_geoms(b, name, 20.0, moving)
    return b


def bar_geoms(parent, name, kg, collision, half_length=1.10):
    tube(
        parent,
        name + "_shaft",
        (-0.655, 0, 0),
        (0.655, 0, 0),
        0.014,
        "knurl",
        mass=0.58 * kg,
        **collision,
    )
    for side, sign in (("left", -1), ("right", 1)):
        tube(
            parent,
            name + "_sleeve_" + side,
            (sign * 0.655, 0, 0),
            (sign * half_length, 0, 0),
            0.025,
            "chrome",
            mass=0.21 * kg,
            priority=1,
            friction=(CONTACT_MU["bar_sleeve"], 0.005, 0.0002),
            **collision,
        )
        tube(
            parent,
            name + "_flange_" + side,
            (sign * 0.643, 0, 0),
            (sign * 0.655, 0, 0),
            0.047,
            "steel",
            mass=0,
            **collision,
        )
        for d in (0.40, 0.405):
            tube(
                parent,
                None,
                (sign * d, 0, 0),
                (sign * (d + 0.004), 0, 0),
                0.01425,
                "chrome",
                **DECOR,
            )
    site(parent, name + "_center", (0, 0, 0))


def hooks(parent, x, y, top, name):
    box(parent, name + "_bed", (x, y, top - 0.018), (0.077, 0.15, 0.036), "cup")
    box(parent, None, (x, y - 0.076, top + 0.018), (0.077, 0.018, 0.070), "steel")
    box(parent, None, (x, y + 0.068, top + 0.052), (0.077, 0.022, 0.12), "cup")


def bench_press(asset, world, equalities):
    s = station(world, "bench_station", -3.90, 3.12)
    for sign in (-1, 1):
        x = sign * 0.595
        box(s, None, (x, 0.20, 0.056), (0.14, 0.92, 0.10), "steel")
        box(s, None, (x, 0.22, 0.39), (0.085, 0.10, 0.73), "steel")
        side = "left" if sign < 0 else "right"
        mast = node(s, "body", name="bench_mast_" + side, pos=(x, 0, BENCH_REST))
        joint = "bench_height_" + side
        node(
            mast, "joint", name=joint, type="slide", axis=(0, 0, 1), range=(-0.25, 0.10)
        )
        node(
            equalities,
            "joint",
            name=joint + "_lock",
            joint1=joint,
            polycoef=(0, 0, 0, 0, 0),
            solref=(0.002, 1),
        )
        # The inner tube telescopes inside the fixed lower post. The cup carries the bar load.
        box(
            mast,
            None,
            (0, 0.22, -0.14),
            (0.062, 0.073, 0.55),
            "chrome",
            mass=2.2,
            contype=0,
            conaffinity=0,
        )
        hooks(mast, 0, 0.108, 0, "bench_hook_" + side)
        # Spotter bars flank the pad; the racked bar sits on the upper J-cups.
        box(
            s,
            "bench_safety_" + str(sign),
            (x, -0.24, 0.737),
            (0.056, 0.61, 0.055),
            "steel",
        )
        beam(s, (x, -0.48, 0.711), (x, 0.18, 0.35), 0.047, 0.047)
    box(s, None, (0, 0.26, 0.12), (1.20, 0.09, 0.09), "steel")
    bench_pad(s, 0, -0.47, 1.40)
    bar(s, "bench_bar", (0, 0.103, BENCH_REST + 0.015))
    plaque(asset, s, "bench_press", (0, 1.80, 2.22), 1.38, 0.21)


def power_rack(asset, world):
    s = station(world, "squat_station", 4.90, -2.30, -math.pi / 2)
    for side in (-1, 1):
        x = side * 0.585
        box(s, None, (x, 0, 0.055), (0.14, 1.47, 0.10), "steel")
        for y in (-0.52, 0.52):
            box(s, None, (x, y, 1.15), (0.072, 0.075, 2.22), "steel")
            for j in range(12):
                box(
                    s,
                    None,
                    (x, y - 0.038, 0.57 + 0.105 * j),
                    (0.015, 0.003, 0.015),
                    "bolt",
                    **DECOR,
                )
        box(s, None, (x, 0, 2.20), (0.065, 1.12, 0.075), "steel")
        box(s, None, (x, 0, 0.74), (0.050, 1.08, 0.055), "cup")
        hooks(s, x, 0.405, 1.41, f"squat_hook_{side}")
    tube(s, "pullup_bar", (-0.625, -0.52, 2.18), (0.625, -0.52, 2.18), 0.016, "knurl")
    box(s, None, (0, 0.52, 2.20), (1.23, 0.075, 0.075), "steel")
    box(s, None, (0, 0.52, 0.122), (1.23, 0.065, 0.075), "steel")
    bar(s, "squat_bar", (0, 0.397, 1.425))
    plaque(asset, s, "power_rack", (0, 0.477, 2.20), 0.85, 0.115)


def plate_wedge(asset, key, radius, thickness, count=16, bore=BORE_RADIUS):
    half_angle = math.pi / count
    inner = bore / math.cos(half_angle)
    profile = (
        (inner, -half_angle),
        (radius, -half_angle),
        (radius, half_angle),
        (inner, half_angle),
    )
    verts = [
        v
        for x in (-thickness / 2, thickness / 2)
        for r, a in profile
        for v in (x, r * math.cos(a), r * math.sin(a))
    ]
    node(asset, "mesh", name=key, vertex=verts)


def collars(tree, asset):
    """Loose cam collars on the upper horns of the west tree."""
    z = 1.54
    box(tree, None, (0, 0, 1.46), (0.074, 0.085, 0.172), "steel")
    plate_wedge(asset, "collar_sector", 0.041, COLLAR_WIDTH, bore=0.026)
    for sign, side in ((-1, "left"), (1, "right")):
        name = "collar_" + side
        tube(
            tree,
            name + "_peg",
            (sign * 0.036, 0, z),
            (sign * 0.21, 0, z),
            0.017,
            "chrome",
        )
        body = node(tree, "body", name=name, pos=(sign * 0.12, 0, z))
        node(body, "freejoint", name=name)
        for i in range(16):
            if i == 4:  # Slot for the eccentric at the top of the bore.
                continue
            angle = i * math.pi / 8
            node(
                body,
                "geom",
                type="mesh",
                mesh="collar_sector",
                quat=(math.cos(angle / 2), math.sin(angle / 2), 0, 0),
                material="cup",
                mass=(COLLAR_MASS - 0.044) / 15,
                **MOVING,
            )
        # The radial spring represents compliance of the clamping pad. The cam
        # goes past maximum compression before its lever reaches the closed stop.
        mount = node(body, "body", name=name + "_mount", pos=(0, 0, 0.031))
        node(
            mount,
            "joint",
            name=name + "_compression",
            type="slide",
            axis=(0, 0, 1),
            range=(0, 0.010),
            stiffness=COLLAR_STIFFNESS,
            damping=18,
        )
        tube(
            mount,
            None,
            (-0.022, 0, 0),
            (0.022, 0, 0),
            0.0028,
            "chrome",
            mass=0.012,
            contype=0,
            conaffinity=0,
        )
        lever = node(mount, "body", name=name + "_lever")
        node(
            lever,
            "joint",
            name=name + "_angle",
            type="hinge",
            axis=(1, 0, 0),
            range=(0, COLLAR_CLOSED),
            damping=0.018,
            frictionloss=0.025,
            solreflimit=(0.002, 1),
        )
        tube(
            lever,
            name + "_cam",
            (-0.017, -0.0055, 0.003),
            (0.017, -0.0055, 0.003),
            0.005,
            "rubber",
            mass=0.016,
            priority=2,
            friction=(CONTACT_MU["collar_cam"], 0.003, 0.0001),
            solref=(0.002, 1),
            solimp=(0.98, 0.999, 0.0002),
            **MOVING,
        )
        box(
            lever,
            name + "_tab",
            (0, 0.015, 0.014),
            (0.026, 0.006, math.hypot(0.030, 0.028)),
            "plate_red",
            euler=(-math.atan2(0.030, 0.028), 0, 0),
            mass=0.016,
            **MOVING,
        )


def plate_trees(world, asset):
    # The bore is empty between 16 convex segments, so every plate can slide on a 50 mm sleeve.
    colors = {
        2.5: "plate_dark",
        5.0: "plate_dark",
        10.0: "plate_green",
        15.0: "plate_ochre",
        20.0: "plate_blue",
        25.0: "plate_red",
    }
    for n, (cx, cy, group) in enumerate(
        ((-6.08, 3.29, (20.0, 10.0, 5.0)), (5.98, 0.46, (25.0, 15.0, 2.5)))
    ):
        s = station(world, f"plate_tree_{n}", cx, cy)
        box(s, None, (0, 0, 0.054), (0.91, 0.42, 0.082), "steel")
        box(s, None, (0, 0, 0.716), (0.074, 0.085, 1.36), "steel")
        if n == 0:
            collars(s, asset)
        for row, kg in enumerate(group):
            z = 0.32 + row * 0.49
            radius, thick = PLATE_SIZES[kg]
            mesh = "ring_" + kg_id(kg)
            plate_wedge(asset, mesh, radius, thick)
            for side, sign in (("left", -1), ("right", 1)):
                name = "plate_" + kg_id(kg) + "kg_" + side
                tube(
                    s,
                    name + "_peg",
                    (sign * 0.032, 0, z),
                    (sign * 0.43, 0, z + 0.009),
                    0.022,
                    "chrome",
                )
                # Horizontal pegs have a small upward rake. A plate may settle against the post.
                p = node(
                    s,
                    "body",
                    name=name,
                    pos=(sign * 0.13, 0, z + 0.001),
                    quat=(1, 0, 0, 0),
                )
                node(p, "freejoint", name=name)
                for i in range(16):
                    theta = i * math.pi / 8
                    node(
                        p,
                        "geom",
                        type="mesh",
                        mesh=mesh,
                        quat=(math.cos(theta / 2), math.sin(theta / 2), 0, 0),
                        material=colors[kg],
                        mass=kg / 16,
                        **MOVING,
                    )
                plaque(
                    asset,
                    p,
                    "kg_" + kg_id(kg),
                    (sign * (thick / 2 + 0.0006), 0, radius * 0.55),
                    radius * 0.62,
                    radius * 0.25,
                    euler=(0, 0, sign * math.pi / 2),
                )
                site(p, name + "_bore", (0, 0, 0))


def platform(world):
    s = station(world, "deadlift_station", -3.95, -3.14)
    for x in (-1.12, 1.12):
        box(s, None, (x, 0, 0.033), (0.64, 1.76, 0.066), "rubber")
    box(s, "deadlift_deck", (0, 0, 0.033), (1.60, 1.76, 0.066), "wood")
    for x in (-0.91, 0.91):
        box(s, None, (x, 0, 0.102), (0.24, 0.27, 0.072), "cup")
        for sign in (-1, 1):
            box(s, None, (x, sign * 0.099, 0.145), (0.24, 0.034, 0.034), "rubber")
    bar(s, "deadlift_bar", (0, 0, 0.164))
