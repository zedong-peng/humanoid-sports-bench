"""Convert the gym or one of its loose dumbbells to USD with NVIDIA's MJCF converter."""

import argparse
import copy
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from sports_bench.gym.build import SCENE
from sports_bench.gym.weights import DUMBBELL_KG, dumbbell_name


def dumbbell_xml(kg):
    source = ET.parse(SCENE).getroot()
    body = copy.deepcopy(source.find(f".//body[@name='{dumbbell_name(kg, 'left')}']"))
    body.set("pos", "0 0 0")
    root = ET.Element("mujoco", model="gym_dumbbell")
    ET.SubElement(root, "compiler", angle="radian")
    root.append(copy.deepcopy(source.find("option")))
    root.append(copy.deepcopy(source.find("default")))
    assets = ET.SubElement(root, "asset")
    for geom in list(body.findall("geom")):
        if geom.get("contype") == "0":
            body.remove(geom)
            continue
        material = source.find(f"asset/material[@name='{geom.get('material')}']")
        if assets.find(f"material[@name='{material.get('name')}']") is None:
            assets.append(copy.deepcopy(material))
        mesh = geom.get("mesh")
        if mesh and assets.find(f"mesh[@name='{mesh}']") is None:
            assets.append(copy.deepcopy(source.find(f"asset/mesh[@name='{mesh}']")))
    ET.SubElement(root, "worldbody").append(body)
    return root


def external_meshes(root, destination):
    """The NVIDIA 0.4 importer requires named mesh files. Preserve MuJoCo's hull, UVs and author frame."""
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    spec.modelfiledir = str(SCENE.parent) + "/"
    model = spec.compile()
    mesh_dir = destination / "generated_meshes"
    mesh_dir.mkdir()
    for asset in root.findall("asset/mesh[@vertex]"):
        name = asset.get("name")
        idx = model.mesh(name).id
        verts_at = int(model.mesh_vertadr[idx])
        vertices = model.mesh_vert[verts_at : verts_at + model.mesh_vertnum[idx]]
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, model.mesh_quat[idx])
        vertices = vertices @ rotation.reshape(3, 3).T + model.mesh_pos[idx]
        faces_at = int(model.mesh_faceadr[idx])
        faces = slice(faces_at, faces_at + model.mesh_facenum[idx])
        uv_at = int(model.mesh_texcoordadr[idx])
        path = mesh_dir / (name + ".obj")
        with path.open("w") as stream:
            for xyz in vertices:
                print("v", *xyz, file=stream)
            if uv_at >= 0:
                for uv in model.mesh_texcoord[
                    uv_at : uv_at + model.mesh_texcoordnum[idx]
                ]:
                    print("vt", *uv, file=stream)
            for i, face in enumerate(model.mesh_face[faces]):
                tokens = [str(int(v) + 1) for v in face]
                if uv_at >= 0:
                    tokens = [
                        f"{v}/{int(t) + 1}"
                        for v, t in zip(
                            tokens, model.mesh_facetexcoord[faces_at + i], strict=True
                        )
                    ]
                print("f", *tokens, file=stream)
        for key in ("vertex", "texcoord", "face", "normal"):
            asset.attrib.pop(key, None)
        asset.set("file", path.relative_to(destination).as_posix())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--dumbbell-kg",
        type=float,
        choices=DUMBBELL_KG,
        help="export a single loose weight",
    )
    p.add_argument(
        "--converter",
        default="mujoco_usd_converter",
        help="path to NVIDIA converter executable",
    )
    args = p.parse_args()
    root = (
        ET.parse(SCENE).getroot()
        if args.dumbbell_kg is None
        else dumbbell_xml(args.dumbbell_kg)
    )
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for folder in ("g1_meshes", "gym_art"):
            shutil.copytree(SCENE.parent / folder, work / folder)
        external_meshes(root, work)
        xml = work / (root.get("model") + ".xml")
        ET.ElementTree(root).write(xml, encoding="utf-8")
        subprocess.run(
            [args.converter, str(xml), str(args.output.resolve())], check=True
        )
    if not list(args.output.glob("*.usd*")):
        raise RuntimeError("Converter did not produce a root USD layer")


if __name__ == "__main__":
    main()
