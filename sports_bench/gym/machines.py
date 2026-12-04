"""Passive machines. Cable tension, guide limits and Smith hooks are solved by MuJoCo."""

import math

from .mjcf import DECOR, MOVING, beam, box, node, plaque, site, station, tube
from .weights import bar_geoms

PULLEY_HEIGHT = 1.30
STACK_KG = 20
PLATES = 15
PLATE_KG = 5
PLATE_PITCH = 0.043
PIN_RADIUS = 0.005
PIN_LENGTH = 0.110
PIN_SLOT = 0.0112
PIN_X = 0.094
PLATE_FRONT = -0.137
STEM_DEPTH = 0.107
PIN_OUT = 0.130
PIN_MASS = 0.080
SMITH_TILT = math.radians(7)
SMITH_MASS = 13.6
SMITH_PEG_STEP = 0.15


def plate_height(number):
    return 0.20 + (PLATES - number) * PLATE_PITCH


def cable_stack(asset, station_frame, prefix, x, tendons, selector_guidance):
    # The pin travels through the front bridge of a slab and into a hole in
    # the lifting stem. The stem and its lugs belong to the head plate.
    hole_x = PIN_X
    bay_width = 0.032
    # Collision bits 8, 64 and 128 distinguish slabs, selector pins and spacers.
    contact = {"solref": (0.002, 1), "solimp": (0.98, 0.999, 0.0002)}
    slab = {"contype": 8, "conaffinity": 4 | 64 | 128, **contact}
    for number in range(1, PLATES + 1):
        name = f"{prefix}_plate_{number}"
        plate = node(
            station_frame, "body", name=name, pos=(x, 0.16, plate_height(number))
        )
        node(
            plate,
            "joint",
            name=name,
            type="slide",
            axis=(0, 0, 1),
            range=(0, 1.143),
            damping=0.08,
            solreflimit=(0.003, 1),
        )
        # The guides constrain rotation. Give each complete slab (including
        # the stem on the head) its nominal mass and the inertia of its envelope.
        w, depth, h = 0.425, 0.274, 0.038
        inertia = tuple(
            PLATE_KG * v / 12 for v in (depth**2 + h**2, w**2 + h**2, w**2 + depth**2)
        )
        node(plate, "inertial", pos=(0, 0, 0), mass=PLATE_KG, diaginertia=inertia)
        for a, b in ((-w / 2, hole_x - bay_width / 2), (hole_x + bay_width / 2, w / 2)):
            box(
                plate,
                name if a < 0 else None,
                ((a + b) / 2, 0, 0),
                (b - a, depth, h),
                "stack",
                **slab,
            )
        box(plate, None, (hole_x, 0.065, 0), (bay_width, 0.144, h), "stack", **slab)
        for sign in (-1, 1):
            # Cheeks beside the row mouth constrain lateral misalignment.
            box(
                plate,
                None,
                (hole_x + sign * (bay_width + PIN_SLOT) / 4, -0.109, 0),
                ((bay_width - PIN_SLOT) / 2, 0.056, PIN_SLOT),
                "stack",
                **slab,
            )
            box(
                plate,
                None,
                (hole_x, -0.109, sign * (h + PIN_SLOT) / 4),
                (bay_width, 0.056, (h - PIN_SLOT) / 2),
                "stack",
                **slab,
            )
        # One spacer contact suffices for parallel slabs on vertical guides.
        node(
            plate,
            "geom",
            name=name + "_spacer",
            type="sphere",
            size=0.008,
            pos=(-0.08, -0.06, PLATE_PITCH - h / 2 - 0.008),
            material="rubber",
            contype=128,
            conaffinity=0,
            **contact,
        )
        plaque(
            asset,
            plate,
            "kg_" + str(number * PLATE_KG),
            (-0.124, -0.138, 0),
            0.061,
            0.023,
        )
        if number == 1:
            site(plate, prefix + "_travel", (0, 0, 0.044))
            tube(
                plate,
                None,
                (-0.046, 0, 0.04),
                (0.046, 0, 0.04),
                0.046,
                "pulley",
                **DECOR,
            )
            for sign in (-1, 1):
                box(
                    plate,
                    None,
                    (
                        hole_x + sign * (0.024 + PIN_SLOT) / 4,
                        -0.049,
                        -(PLATES - 1) * PLATE_PITCH / 2,
                    ),
                    ((0.024 - PIN_SLOT) / 2, 0.038, PLATES * PLATE_PITCH),
                    "chrome",
                    **slab,
                )
            site(plate, prefix + "_cord_anchor", (hole_x + 0.065, PLATE_FRONT, 0.025))
            for i in range(PLATES + 1):
                box(
                    plate,
                    None,
                    (hole_x, -0.049, (0.5 - i) * PLATE_PITCH),
                    (0.024, 0.038, PLATE_PITCH - PIN_SLOT),
                    "chrome",
                    **slab,
                )

    pin = node(
        station_frame,
        "body",
        name=prefix + "_pin",
        pos=(x + hole_x, 0.16 + PLATE_FRONT, plate_height(STACK_KG // PLATE_KG)),
    )
    if selector_guidance == "two_axis":
        node(
            pin,
            "joint",
            name=prefix + "_pin_out",
            type="slide",
            axis=(0, -1, 0),
            range=(0, PIN_OUT + 0.01),
            damping=0.5,
            frictionloss=1.0,
        )
        node(
            pin,
            "joint",
            name=prefix + "_pin_z",
            type="slide",
            axis=(0, 0, 1),
            range=(-0.50, 1.30),
            damping=0.08,
        )
    else:
        node(pin, "freejoint", name=prefix + "_pin", align="false")
    pin_contact = {"contype": 64, "conaffinity": 1 | 2 | 4 | 8, **contact}
    tube(
        pin,
        prefix + "_pin_shank",
        (0, -0.012, 0),
        (0, PIN_LENGTH, 0),
        PIN_RADIUS,
        "chrome",
        mass=0.030,
        **pin_contact,
    )
    site(pin, prefix + "_cord_end", (0, -0.030, 0))
    cord = node(
        tendons,
        "spatial",
        name=prefix + "_pin_cord",
        limited="true",
        range=(0, 0.73),
        width=0.0016,
        rgba=(0.22, 0.22, 0.22, 1),
    )
    node(cord, "site", site=prefix + "_cord_anchor")
    node(cord, "site", site=prefix + "_cord_end")
    node(
        pin,
        "geom",
        name=prefix + "_pin_grip",
        type="sphere",
        size=0.017,
        pos=(0, -0.017, 0),
        rgba=(0.98, 0.56, 0.085, 1),
        mass=PIN_MASS - 0.030,
        **pin_contact,
    )


def cable_station(asset, world, tendons, equalities, selector_guidance):
    s = station(world, "cable_station", 0.0, 3.86)
    for sign, side in ((-1, "left"), (1, "right")):
        prefix = "cable_" + side
        x = sign * 0.44
        box(s, "cable_base_" + side, (x, 0.04, 0.07), (0.54, 1.40, 0.14), "steel")
        for y in (-0.40, 0.41):
            box(s, None, (x, y, 1.10), (0.085, 0.088, 2.10), "steel")
        # Side guards leave a window over the plates and the selector.
        box(s, None, (x + sign * 0.25, 0.12, 1.10), (0.036, 0.56, 1.94), "steel")
        box(s, None, (x, 0.436, 1.06), (0.49, 0.034, 1.81), "slate")
        box(s, "cable_cap_" + side, (x, 0.04, 2.13), (0.54, 0.93, 0.14), "steel")
        for offset in (-0.124, 0.124):
            tube(
                s,
                None,
                (x + offset, 0.12, 0.15),
                (x + offset, 0.12, 2.11),
                0.014,
                "chrome",
                **DECOR,
            )
        tube(s, None, (x, -0.402, 0.23), (x, -0.402, 2.04), 0.025, "chrome")
        for j in range(12):
            box(
                s,
                None,
                (x + sign * 0.049, -0.44, 0.39 + 0.132 * j),
                (0.023, 0.008, 0.005),
                "bolt",
                **DECOR,
            )
        outlet = node(s, "body", name=prefix + "_outlet", pos=(x, -0.50, PULLEY_HEIGHT))
        outlet_joint = prefix + "_height"
        node(
            outlet,
            "joint",
            type="slide",
            name=outlet_joint,
            axis=(0, 0, 1),
            range=(-0.90, 0.65),
            damping=2,
        )
        node(
            equalities,
            "joint",
            name=outlet_joint + "_lock",
            joint1=outlet_joint,
            polycoef=(0, 0, 0, 0, 0),
            solref=(0.003, 1),
        )
        box(outlet, None, (0, 0.074, 0), (0.16, 0.13, 0.16), "steel", mass=0.55)
        tube(
            outlet,
            None,
            (-0.047, 0, 0),
            (0.047, 0, 0),
            0.052,
            "pulley",
            mass=0.12,
            contype=0,
            conaffinity=0,
        )
        site(outlet, prefix + "_exit", (0, -0.063, 0))
        tube(
            s,
            None,
            (x - 0.052, 0.115, 2.066),
            (x + 0.052, 0.115, 2.066),
            0.071,
            "pulley",
            **DECOR,
        )
        site(s, prefix + "_top", (x, 0.115, 2.066))
        site(s, prefix + "_anchor", (x, 0.205, 2.066))
        cable_stack(asset, s, prefix, x, tendons, selector_guidance)
        # D handle, open in its middle, freely rotating at the end of a unilateral cable.
        handle = node(
            s, "body", name=prefix + "_handle", pos=(x, -0.563, PULLEY_HEIGHT - 0.28)
        )
        node(handle, "freejoint", name=prefix + "_handle")
        for offset in (-0.078, 0.078):
            tube(
                handle,
                None,
                (offset, 0, 0),
                (offset * 0.10, 0, 0.097),
                0.006,
                "chrome",
                mass=0.065,
                **MOVING,
            )
        tube(
            handle,
            prefix + "_grip",
            (-0.084, 0, 0),
            (0.084, 0, 0),
            0.014,
            "knurl",
            mass=0.22,
            **MOVING,
        )
        site(handle, prefix + "_end", (0, 0, 0.10))
        length = 0.18 + math.dist((-0.563, PULLEY_HEIGHT), (0.115, 2.066))
        lift_height = plate_height(1) + 0.044
        length += 2 * math.hypot(0.045, 2.066 - lift_height)
        cable = node(
            tendons,
            "spatial",
            name=prefix,
            limited="true",
            range=(0, length),
            width=0.0034,
            rgba=(0.65, 0.66, 0.62, 1),
            solreflimit=(0.003, 1),
            solimplimit=(0.96, 0.995, 0.0004),
        )
        for point in ("end", "exit", "top", "travel", "anchor"):
            node(cable, "site", site=prefix + "_" + point)
    beam(s, (-0.60, 0.04, 2.13), (0.60, 0.04, 2.13), 0.115, 0.115)
    for sign in (-1, 1):
        tube(
            s,
            None,
            (sign * 0.40, -0.01, 2.09),
            (sign * 0.19, -0.24, 2.10),
            0.017,
            "knurl",
        )
    plaque(asset, s, "cables", (0, -0.024, 2.13), 0.68, 0.085)


def smith_machine(asset, world):
    s = station(world, "smith_station", 4.22, 3.03)
    base_z = 1.26
    rail_axis = (0, math.sin(SMITH_TILT), math.cos(SMITH_TILT))

    def rail_y(z):
        return -0.05 + (z - base_z) * math.tan(SMITH_TILT)

    for side in (-1, 1):
        x = side * 0.78
        box(s, f"smith_base_{side}", (x, 0.03, 0.065), (0.20, 1.26, 0.13), "steel")
        beam(s, (x, -0.42, 0.1), (x, 0.02, 2.30), 0.085, 0.09)
        beam(s, (x, 0.57, 0.1), (x, 0.47, 2.30), 0.077, 0.08)
        for i in range(4):
            z = 0.38 + 0.48 * i
            tube(
                s,
                f"smith_storage_{side}_{i}",
                (x, 0.53, z),
                (side * 1.09, 0.53, z + 0.008),
                0.022,
                "chrome",
            )
        tube(
            s,
            None,
            (x, rail_y(0.23), 0.23),
            (x, rail_y(2.24), 2.24),
            0.022,
            "chrome",
            **DECOR,
        )
        beam(s, (x, 0.45, 2.21), (x, -0.15, 2.21), 0.10, 0.12)
        for j in range(13):
            z = base_z + SMITH_PEG_STEP * (j - 6)
            y = rail_y(z) + 0.112
            tube(
                s,
                f"smith_peg_{side}_{j}",
                (side * 0.82, y, z - 0.019),
                (side * 0.698, y, z - 0.019),
                0.010,
                "chrome",
            )
        box(
            s,
            "smith_stop_" + str(side),
            (x, rail_y(0.26), 0.26),
            (0.127, 0.113, 0.073),
            "cup",
            conaffinity=22,
        )
    box(s, "smith_crosshead", (0, 0.43, 2.297), (1.67, 0.104, 0.12), "steel")
    box(s, None, (0, 0.51, 0.075), (1.65, 0.081, 0.10), "steel")
    carriage = node(s, "body", name="smith_carriage", pos=(0, rail_y(base_z), base_z))
    node(
        carriage,
        "joint",
        name="smith_slide",
        type="slide",
        axis=rail_axis,
        range=(-1.0, 1.00),
        damping=1.0,
        frictionloss=1.0,
        solreflimit=(0.003, 1),
    )
    for sign in (-1, 1):
        # Pads on the moving block meet a dedicated physical stop; the slide limit backs it up.
        box(
            carriage,
            None,
            (sign * 0.78, 0, 0),
            (0.09, 0.08, 0.104),
            "sleeve",
            mass=0.40,
            contype=16,
            conaffinity=0,
        )
    rotating = node(carriage, "body", name="smith_bar")
    node(
        rotating,
        "joint",
        name="smith_twist",
        type="hinge",
        axis=(1, 0, 0),
        range=(-0.04, 1.24),
        damping=0.12,
        frictionloss=0.10,
        solreflimit=(0.003, 1),
    )
    bar_geoms(rotating, "smith_bar", SMITH_MASS - 1.0, MOVING, half_length=1.0985)
    for sign in (-1, 1):
        x = sign * 0.713
        tube(
            rotating,
            f"smith_hook_{sign}",
            (x, 0.012, 0.004),
            (x, 0.13, 0.004),
            0.011,
            "chrome",
            mass=0.08,
            **MOVING,
        )
        tube(
            rotating,
            None,
            (x, 0.13, 0.009),
            (x, 0.13, -0.014),
            0.009,
            "chrome",
            mass=0.02,
            **MOVING,
        )
    plaque(asset, s, "smith", (0, 0.365, 2.297), 0.83, 0.09)
