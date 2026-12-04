"""Build the portable, self-contained-in-package MJCF used by EmbodiedGym."""

import copy
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from .contact import dumbbell_floor_contacts
from . import dex3
from .machines import cable_station, smith_machine
from .mjcf import DECOR, MOVING, box, fmt, node, plaque, site
from .weights import bench_press, dumbbells, plate_trees, platform, power_rack

DATA = Path(__file__).resolve().parents[1] / "data"
SCENE = DATA / "gym.xml"
ENTRANCE = (0.0, -5.34)
STATIONS = {
    "entrance": ENTRANCE,
    "dumbbells": (-5.12, -0.38),
    "incline_bench": (-3.48, -0.04),
    "bench_press": (-3.9, 1.48),
    "dual_pulley": (0.0, 2.66),
    "smith": (4.22, 1.88),
    "power_rack": (3.64, -2.3),
    "deadlift": (-3.95, -1.85),
    "plate_tree_west": (-5.92, 2.48),
    "plate_tree_east": (5.04, 0.46),
}


def materials(assets):
    palette = {
        "wall": (0.85, 0.85, 0.83),
        "paint": (0.37, 0.47, 0.47),
        "steel": (0.31, 0.37, 0.39),
        "chrome": (0.82, 0.84, 0.84),
        "knurl": (0.68, 0.70, 0.71),
        "bolt": (0.57, 0.60, 0.59),
        "rubber": (0.25, 0.26, 0.275),
        "sleeve": (0.41, 0.47, 0.47),
        "cup": (0.22, 0.24, 0.24),
        "stack": (0.30, 0.32, 0.31),
        "pulley": (0.46, 0.49, 0.46),
        "slate": (0.34, 0.40, 0.395),
        "seat": (0.31, 0.41, 0.40),
        "trim": (0.55, 0.52, 0.42),
        "glass": (0.77, 0.86, 0.89),
        "plate_dark": (0.26, 0.27, 0.26),
        "plate_green": (0.22, 0.43, 0.31),
        "plate_ochre": (0.63, 0.46, 0.18),
        "plate_blue": (0.205, 0.36, 0.50),
        "plate_red": (0.52, 0.23, 0.19),
        "mat": (0.22, 0.24, 0.23),
    }
    for name, color in palette.items():
        metal = name in ("chrome", "knurl", "bolt", "pulley")
        node(
            assets,
            "material",
            name=name,
            rgba=(*color, 1),
            specular=0.65 if metal else 0.14,
            shininess=0.80 if metal else 0.20,
        )
    for material, file, repeat in (
        ("tile", "floor", (1, 1)),
        ("wood", "oak", (1.1, 1.0)),
    ):
        node(assets, "texture", name=material, type="2d", file=f"gym_art/{file}.png")
        node(
            assets,
            "material",
            name=material,
            texture=material,
            texrepeat=repeat,
            texuniform="true",
            specular=0.10,
        )
    node(assets, "material", name="lamp", rgba=(1, 0.94, 0.79, 1), emission=0.65)
    node(
        assets,
        "texture",
        name="sky",
        type="skybox",
        builtin="gradient",
        rgb1=(0.54, 0.64, 0.70),
        rgb2=(0.86, 0.86, 0.80),
        width=256,
        height=1024,
    )


def camera(parent, name, pos, target, fovy):
    direction = np.asarray(target) - np.asarray(pos)
    direction = direction / np.linalg.norm(direction)
    right = np.cross(direction, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, direction)
    node(parent, "camera", name=name, pos=pos, xyaxes=[*right, *up], fovy=fovy)


def room(asset, world):
    node(
        world,
        "geom",
        name="floor",
        type="plane",
        size=(8.4, 6.4, 0.1),
        material="tile",
        contype=1,
        conaffinity=6,
        friction=(0.9, 0.006, 0.0002),
    )
    for name, pos, dims in (
        ("north", (0, 5.08, 1.61), (14.32, 0.16, 3.22)),
        ("west", (-7.08, 0, 1.61), (0.16, 10, 3.22)),
        ("east", (7.08, 0, 1.61), (0.16, 10, 3.22)),
        ("south_w", (-4.0, -5.08, 1.61), (6.0, 0.16, 3.22)),
        ("south_e", (4.0, -5.08, 1.61), (6.0, 0.16, 3.22)),
    ):
        group = 3 if name.startswith("south") else 0
        box(world, "wall_" + name, pos, dims, "wall", group=group)
        box(
            world,
            None,
            (pos[0], pos[1], 0.49),
            (dims[0] + 0.018, dims[1] + 0.018, 0.98),
            "paint",
            group=group,
            **DECOR,
        )
        box(
            world,
            None,
            (pos[0], pos[1], 0.085),
            (dims[0] + 0.032, dims[1] + 0.032, 0.17),
            "steel",
            group=group,
            **DECOR,
        )
    for x in (-1.015, 1.015):
        box(world, None, (x, -5.075, 1.27), (0.07, 0.22, 2.54), "steel")
    box(world, "entry_lintel", (0, -5.08, 2.86), (2.07, 0.20, 0.72), "paint", group=3)
    box(world, None, (0, -5.08, 2.50), (2.08, 0.23, 0.065), "steel", group=3)
    box(world, "ceiling", (0, 0, 3.29), (14.16, 10.16, 0.14), "wall", group=3)
    # A full-height window band above the machines, divided by mullions.
    for side in (-1, 1):
        px = side * 6.986
        for i in range(5):
            py = -3.8 + 1.90 * i
            box(world, None, (px, py, 2.18), (0.026, 1.77, 1.18), "glass", **DECOR)
            box(
                world,
                None,
                (px - side * 0.021, py, 2.33),
                (0.033, 1.78, 0.034),
                "steel",
                **DECOR,
            )
        for z in (1.57, 2.81):
            box(
                world,
                None,
                (px - side * 0.021, 0, z),
                (0.07, 9.55, 0.047),
                "steel",
                **DECOR,
            )
    for x in (-5.35, -2.65, 0, 2.65, 5.35):
        for y in (-2.47, 2.47):
            box(
                world,
                None,
                (x, y, 3.15),
                (0.19, 3.58, 0.074),
                "steel",
                group=3,
                **DECOR,
            )
            box(
                world,
                None,
                (x, y, 3.105),
                (0.16, 3.53, 0.017),
                "lamp",
                group=3,
                **DECOR,
            )
    for y in (-4.6, 0, 4.6):
        box(world, None, (0, y, 3.17), (14.0, 0.095, 0.092), "trim", group=3, **DECOR)
    box(world, None, (0, 4.973, 2.66), (4.8, 0.055, 0.61), "steel", **DECOR)
    plaque(asset, world, "gym", (0, 4.937, 2.66), 4.46, 0.47)
    # Entrance is also a visible material transition.
    box(world, None, (0, -5.32, 0.002), (1.82, 0.57, 0.003), "mat", **DECOR)
    for name, (x, y) in STATIONS.items():
        site(world, "approach_" + name, (x, y, 0.015))
    for x, y in ((-3.9, -2.8), (3.9, -2.8), (-3.7, 2.7), (3.7, 2.7)):
        node(
            world,
            "light",
            pos=(x, y, 3.08),
            dir=(-x * 0.06, -y * 0.04, -1),
            diffuse=(0.39, 0.39, 0.37),
            specular=(0.23, 0.23, 0.23),
            cutoff=80,
            attenuation=(1, 0.07, 0.018),
            castshadow="true" if y > 0 else "false",
        )
    camera(world, "overview", (2.55, -10.8, 11.6), (0, -0.12, 0.50), 57)
    camera(world, "aisle", (0, -4.85, 1.78), (0, 2.1, 1.10), 80)
    camera(world, "free_weights", (-2.48, -2.92, 1.76), (-6.1, -0.18, 0.75), 50)
    camera(world, "machines", (2.60, -0.14, 1.75), (1.50, 3.53, 1.27), 74)
    camera(world, "smith_view", (1.74, 1.38, 1.67), (4.2, 3.12, 1.19), 51)
    camera(world, "bench_view", (-2.08, 1.15, 1.65), (-3.98, 3.12, 0.93), 58)


def incline_bench(world, equalities):
    body = node(
        world, "body", name="incline_bench", pos=(-4.17, -0.03, 0), euler=(0, 0, 0.42)
    )
    node(body, "freejoint", name="incline_bench")
    for off in (-0.46, 0.43):
        box(body, None, (0, off, 0.052), (0.56, 0.09, 0.095), "steel", mass=3, **MOVING)
        for x in (-0.23, 0.23):
            box(
                body,
                None,
                (x, off, 0.017),
                (0.085, 0.106, 0.031),
                "rubber",
                mass=0.20,
                **MOVING,
            )
        box(
            body,
            None,
            (0, off, 0.207),
            (0.068, 0.067, 0.29),
            "steel",
            mass=1.3,
            **MOVING,
        )
    box(body, None, (0, 0, 0.31), (0.084, 1.08, 0.08), "steel", mass=4, **MOVING)
    box(body, None, (0, -0.43, 0.419), (0.29, 0.32, 0.070), "seat", mass=2.4, **MOVING)
    back = node(body, "body", name="incline_pad", pos=(0, -0.25, 0.41))
    node(
        back,
        "joint",
        name="incline_angle",
        type="hinge",
        axis=(1, 0, 0),
        range=(0, 1.32),
        damping=0.6,
    )
    box(back, None, (0, 0.45, 0), (0.30, 0.89, 0.073), "seat", mass=7, **MOVING)
    box(back, None, (0, 0.45, -0.051), (0.12, 0.87, 0.03), "steel", mass=4, **MOVING)
    node(
        equalities,
        "joint",
        name="incline_lock",
        joint1="incline_angle",
        polycoef=(math.pi / 6, 0, 0, 0, 0),
        solref=(0.003, 1),
    )


def attach_g1(root, asset, world, tendons):
    park = ET.parse(DATA / "park.xml").getroot()
    root.find("default").append(
        copy.deepcopy(park.find("default/default[@class='c1/main']"))
    )
    for obj in park.find("asset"):
        if obj.get("name", "").startswith(("g1/", "c1/")) and "rubber_hand" not in obj.get("name",""):
            asset.append(copy.deepcopy(obj))
    robot = copy.deepcopy(park.find("worldbody/body[@name='c1/pelvis']"))
    robot.set("pos", fmt((*ENTRANCE, 0.79)))
    world.append(robot)
    con = node(root, "contact")
    for pair in park.find("contact"):
        if "c1/" in (pair.get("geom1", "") + pair.get("geom2", "")):
            con.append(copy.deepcopy(pair))
    for tendon in park.find("tendon"):
        if any(j.get("joint", "").startswith("c1/") for j in tendon):
            tendons.append(copy.deepcopy(tendon))
    motors = node(root, "actuator")
    for motor in park.find("actuator"):
        if motor.get("name", "").startswith("c1/"):
            copy_motor = copy.deepcopy(motor)
            # Standing impedance for the strength gym; the G1 torque limits remain in force.
            if any(j in motor.get("name") for j in ("ankle", "knee", "hip", "waist")):
                gains = list(map(float, copy_motor.get("gainprm").split()))
                bias = list(map(float, copy_motor.get("biasprm").split()))
                gains[0] *= 6.0
                bias[1] *= 6.0
                bias[2] *= math.sqrt(6.0)
                copy_motor.set("gainprm", fmt(gains))
                copy_motor.set("biasprm", fmt(bias))
            if "_jaw_" not in motor.get("name"):
                motors.append(copy_motor)
    dex3.attach(root, asset, robot)



def scene_xml(selector_guidance="two_axis"):
    if selector_guidance not in ("two_axis", "free"):
        raise ValueError("selector_guidance accepts two_axis or free")
    root = ET.Element("mujoco", model="embodied_gym")
    node(
        root, "compiler", angle="radian", autolimits="true", meshdir=".", texturedir="."
    )
    opt = node(
        root,
        "option",
        timestep=0.001,
        gravity=(0, 0, -9.81),
        integrator="implicitfast",
        cone="elliptic",
        impratio=5,
    )
    node(opt, "flag", sleep="enable")
    node(root, "statistic", center=(0, 0, 1), extent=9.2)
    vis = node(root, "visual")
    node(vis, "global", offwidth=1400, offheight=900, azimuth=105, elevation=-32)
    node(vis, "quality", shadowsize=2048)
    node(vis, "map", znear=0.002, zfar=8)
    node(
        vis,
        "headlight",
        ambient=(0.46, 0.45, 0.43),
        diffuse=(0.40, 0.40, 0.39),
        specular=(0.17, 0.17, 0.17),
    )
    default = node(root, "default")
    node(
        default,
        "geom",
        contype=1,
        conaffinity=6,
        friction=(0.88, 0.009, 0.0002),
        solref=(0.009, 1),
    )
    asset = node(root, "asset")
    materials(asset)
    world = node(root, "worldbody")
    tendons = node(root, "tendon")
    equalities = node(root, "equality")
    room(asset, world)
    dumbbells(asset, world)
    bench_press(asset, world, equalities)
    power_rack(asset, world)
    plate_trees(world, asset)
    platform(world)
    incline_bench(world, equalities)
    cable_station(asset, world, tendons, equalities, selector_guidance)
    smith_machine(asset, world)
    attach_g1(root, asset, world, tendons)
    for side in ("left", "right"):
        node(
            root.find("contact"),
            "exclude",
            body1="collar_" + side,
            body2=f"collar_{side}_lever",
        )
    dumbbell_floor_contacts(root)
    # Load the XML in its asset directory so the native model and wheel share the same paths.
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    spec.modelfiledir = str(DATA) + "/"
    model = spec.compile()
    data = mujoco.MjData(model)
    for i in range(model.nu):
        name = model.actuator(i).name
        pose = 0.0
        for joint, target in (
            ("hip_pitch_joint", -0.16),
            ("knee_joint", 0.34),
            ("ankle_pitch_joint", -0.18),
            ("elbow_joint", 0.56),
            ("shoulder_pitch_joint", 0.20),
            ("shoulder_roll_joint", 0.12),
        ):
            if name.endswith(joint):
                pose = -target if "right_shoulder_roll" in name else target
                break
        if "jaw_" in name:
            pose = 0.022
        data.qpos[model.jnt_qposadr[model.actuator_trnid[i, 0]]] = pose
        data.ctrl[i] = pose
    data.qpos[model.joint("incline_angle").qposadr[0]] = math.pi / 6
    mujoco.mj_forward(model, data)
    # Feet consist of oriented capsules. Use the actual lowest support in world Z.
    contacts = []
    for i in range(model.ngeom):
        if (
            model.geom(i).name.startswith("c1/")
            and "_foot" in model.geom(i).name
            and model.geom_contype[i]
        ):
            contacts.append(
                data.geom_xpos[i, 2]
                - abs(data.geom_xmat[i, 8]) * model.geom_size[i, 1]
                - model.geom_size[i, 0]
            )
    data.qpos[model.joint("c1/floating_base_joint").qposadr[0] + 2] += 0.001 - min(
        contacts
    )
    mujoco.mj_forward(model, data)
    # Static inverse dynamics. The feet carry the weight and the joint motors supply the remaining torque.
    pelvis = model.body("c1/pelvis").id
    com_y = data.subtree_com[pelvis, 1]
    torque = data.qfrc_bias.copy()
    for side in ("left", "right"):
        foot = model.site(f"c1/{side}_foot").id
        point = np.array((data.site_xpos[foot, 0], com_y, 0.0))
        jac = np.zeros((3, model.nv))
        mujoco.mj_jac(model, data, jac, None, point, model.site_bodyid[foot])
        torque -= jac[2] * model.body_subtreemass[pelvis] * 9.81 / 2
    actuated = model.actuator_trnid[:, 0]
    data.ctrl[:] += torque[model.jnt_dofadr[actuated]] / model.actuator_gainprm[:, 0]
    key = node(node(root, "keyframe"), "key", name="entrance")
    key.set("qpos", fmt(data.qpos.tolist()))
    key.set("ctrl", fmt(data.ctrl.tolist()))
    ET.indent(root)
    return ET.tostring(root, encoding="unicode") + "\n"


def build(path=SCENE):
    path.write_text(scene_xml())


if __name__ == "__main__":
    build()
