"""Native G1, factory sensors, turf and markings shared by the field-test venues."""
import xml.etree.ElementTree as ET

from .build import SCENE
from .factory_sensors import add_sensors


def numbers(v):
    return " ".join(f"{float(n):.9g}" for n in v)


def geom(parent, name, shape, loc, size, color, **options):
    return ET.SubElement(parent, "geom", name=name, type=shape, pos=numbers(loc),
                         size=numbers(size), rgba=color, **{k: str(v) for k, v in options.items()})


def line(world, name, x, y, halfwidth=1., color=".95 .95 .87 1", along_x=False):
    dims = (halfwidth, .025, .0005) if along_x else (.025, halfwidth, .0005)
    geom(world, name, "box", (x, y, .0006), dims, color, contype=0, conaffinity=0)


def new_field(model_name):
    original = ET.parse(SCENE).getroot()
    root = ET.Element("mujoco", model=model_name)
    for tag in ("compiler", "option", "statistic", "visual", "default"):
        root.append(original.find(tag))
    root.find("visual/global").set("offwidth", "1280")
    root.find("visual/global").set("offheight", "720")
    root.find("visual/quality").set("shadowsize", "1024")
    asset = ET.SubElement(root, "asset")
    for el in original.find("asset"):
        if el.get("name", "").startswith(("g1/","c1/")) or el.get("name") == "sky":
            asset.append(el)
    ET.SubElement(asset, "texture", name="field_grain", type="2d", builtin="checker", width="128", height="128",
                  rgb1=".19 .385 .25", rgb2=".21 .405 .263", mark="random", markrgb=".23 .44 .28", random=".15")
    ET.SubElement(asset, "material", name="field_surface", texture="field_grain", texrepeat="4 4", texuniform="true")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", directional="true", pos="1 -2 8", dir="-.1 .25 -1")
    geom(world, "floor", "plane", (0.,0.,0.), (50.,24.,.1), ".18 .39 .25 1",
         contype=1, conaffinity=6, friction=".9 .006 .0002", material="field_surface")
    return root, world, original


def finish_field(root, world, original):
    world.append(original.find(".//body[@name='c1/pelvis']"))
    contact = ET.SubElement(root, "contact")
    for pair in original.find("contact"):
        if pair.get("geom1") == "floor" and pair.get("geom2", "").startswith("c1/"):
            contact.append(pair)
    root.append(original.find("actuator"))
    add_sensors(root)
    return ET.tostring(root, encoding="unicode")
