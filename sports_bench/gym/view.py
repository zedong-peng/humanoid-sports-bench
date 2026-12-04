"""Open a native interactive viewer or save an image from any of the gym cameras."""

import argparse
import struct
import time
import zlib
from pathlib import Path

import mujoco

from .env import CONTROL_HZ, EmbodiedGym


def save_png(pixels, path):
    """Write an RGB PNG without an additional rendering dependency."""

    def chunk(kind, data):
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data))
        )

    h, w, _ = pixels.shape
    lines = b"".join(b"\x00" + row.tobytes() for row in pixels)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(lines, 6))
        + chunk(b"IEND", b"")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--camera",
        default="overview",
        choices=(
            "overview",
            "aisle",
            "free_weights",
            "machines",
            "smith_view",
            "bench_view",
            "c1/head_camera",
        ),
    )
    parser.add_argument(
        "--png", type=Path, help="render a 1280 x 800 scene image and exit"
    )
    args = parser.parse_args()
    env = EmbodiedGym(camera=args.camera)
    try:
        env.reset()
        if args.png:
            save_png(env.image(args.camera, 1280, 800), args.png)
            return
        from mujoco import viewer

        with viewer.launch_passive(env.model, env.data) as window:
            window.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            window.cam.fixedcamid = env.model.camera(args.camera).id
            window.opt.geomgroup[3] = int(args.camera != "overview")
            while window.is_running():
                start = time.monotonic()
                mujoco.mj_step(
                    env.model,
                    env.data,
                    nstep=round(1 / (CONTROL_HZ * env.model.opt.timestep)),
                )
                window.sync()
                time.sleep(max(0.0, 1 / CONTROL_HZ - (time.monotonic() - start)))
    finally:
        env.close()


if __name__ == "__main__":
    main()
