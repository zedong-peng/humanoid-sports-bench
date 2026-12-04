"""Small MJCF building blocks. Distances are metres and masses are kilograms."""

import xml.etree.ElementTree as ET


def fmt(value):
    if isinstance(value, (tuple, list)):
        return " ".join(fmt(v) for v in value)
    return f"{value:.9g}" if isinstance(value, float) else str(value)


def node(parent, tag, **attrs):
    return ET.SubElement(
        parent,
        tag,
        {key: fmt(value) for key, value in attrs.items() if value is not None},
    )


def box(parent, name, pos, dimensions, material, **attrs):
    return node(
        parent,
        "geom",
        name=name,
        type="box",
        pos=pos,
        size=[v / 2 for v in dimensions],
        material=material,
        **attrs,
    )


def tube(parent, name, start, end, radius, material, **attrs):
    return node(
        parent,
        "geom",
        name=name,
        type="cylinder",
        fromto=(*start, *end),
        size=radius,
        material=material,
        **attrs,
    )


def beam(parent, start, end, width, depth, material="steel", **attrs):
    return node(
        parent,
        "geom",
        type="box",
        fromto=(*start, *end),
        size=(width / 2, depth / 2),
        material=material,
        **attrs,
    )


DECOR = {"contype": 0, "conaffinity": 0, "mass": 0}
MOVING = {"contype": 2, "conaffinity": 63, "condim": 4}


def station(world, name, x, y, angle=0.0):
    return node(world, "frame", name=name, pos=(x, y, 0), euler=(0, 0, angle))


def site(parent, name, pos):
    return node(
        parent, "site", name=name, pos=pos, size=0.004, group=5, rgba=(0, 0, 0, 0)
    )


def plaque(asset, parent, text, pos, width, height, **attrs):
    """Place a front-facing (-Y) textured label with explicit UVs."""
    key = "label_" + text
    if asset.find(f"texture[@name='{key}']") is None:
        node(asset, "texture", name=key, type="2d", file=f"gym_art/{text}.png")
        node(asset, "material", name=key, texture=key, specular=0.07)
    mesh = f"sign_{width:g}_{height:g}"
    if asset.find(f"mesh[@name='{mesh}']") is None:
        w, h, d = width / 2, height / 2, 0.0005
        faces = (0, 1, 2, 0, 2, 3, 0, 4, 1, 1, 4, 2, 2, 4, 3, 3, 4, 0)
        node(
            asset,
            "mesh",
            name=mesh,
            vertex=(-w, 0, -h, w, 0, -h, w, 0, h, -w, 0, h, 0, d, 0),
            face=faces,
            texcoord=(0, 1, 1, 1, 1, 0, 0, 0, 0.5, 0.5),
        )
    return node(
        parent, "geom", type="mesh", mesh=mesh, material=key, pos=pos, **DECOR, **attrs
    )


def bench_pad(parent, x, y, length=1.28):
    box(parent, None, (x, y, 0.360), (0.26, length - 0.07, 0.046), "steel")
    box(parent, "bench_pad", (x, y, 0.406), (0.315, length, 0.068), "seat")
    for sign in (-1, 1):
        py = y + sign * (length / 2 - 0.18)
        box(parent, None, (x, py, 0.178), (0.069, 0.075, 0.32), "steel")
        box(parent, None, (x, py, 0.041), (0.47, 0.09, 0.072), "steel")
        for side in (-1, 1):
            box(
                parent,
                None,
                (x + side * 0.20, py, 0.026),
                (0.08, 0.106, 0.046),
                "rubber",
            )
