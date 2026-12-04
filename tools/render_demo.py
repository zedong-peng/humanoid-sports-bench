"""Render the README demo clips from archived runs (no staging, no editing out failures).

Each clip comes from a recorded MuJoCo state or a deterministic replay of an archived motor tape:

* ``orbit``   one slow turn around a registered venue at its reset state;
* ``venues``  a short arc around the entrance of each of the three main suites, at reset;
* ``hrp``     the Army hand-release push-up station witness, re-simulated from its native motor tape
              and judged by the production referee while it is drawn;
* ``states``  a recorded ``qpos`` trajectory, e.g. the GR00T N1.7 NFL entrance window written by
              ``tools/record_entrance_state.py``.

Extra dependencies are not part of the benchmark lock:

    uv run --frozen --group demo python -m tools.render_demo orbit --output docs/media/gym-orbit

``--software-gl`` uses Mesa's surfaceless llvmpipe display, so rendering needs no GPU or window system.
Each run writes ``<output>.mp4`` and ``<output>.gif``.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

FPS = 25


def software_gl():
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/50_mesa.json")
    import mujoco.egl as mjegl
    from mujoco.egl import egl_ext
    from OpenGL import EGL

    def surfaceless():
        display = egl_ext.eglGetPlatformDisplayEXT(0x31DD, EGL.EGL_DEFAULT_DISPLAY, None)  # EGL_PLATFORM_SURFACELESS_MESA
        EGL.eglInitialize(display, None, None)
        return display
    mjegl.create_initialized_egl_device_display = surfaceless


def caption(frame, lines):
    from PIL import Image, ImageDraw, ImageFont
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image, "RGBA")
    size = max(12, frame.shape[0] // 30)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
        except OSError:
            font = ImageFont.load_default()
    pad, y = size // 2, size // 2
    width = max(draw.textlength(line, font=font) for line in lines) + 2 * pad
    draw.rectangle((0, 0, width, y + len(lines) * (size + 4) + pad), fill=(0, 0, 0, 150))
    for line in lines:
        draw.text((pad, y), line, fill=(255, 255, 255, 255), font=font)
        y += size + 4
    return np.asarray(image)


def encode(frames, output, *, gif_width, gif_fps):
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    output.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames[0].shape
    mp4 = output.with_suffix(".mp4")
    proc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow",
                             "-crf", "28", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)],
                            stdin=subprocess.PIPE)
    for frame in frames:
        proc.stdin.write(np.ascontiguousarray(frame).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("ffmpeg mp4 encode failed")
    gif = output.with_suffix(".gif")
    vf = (f"fps={gif_fps},scale={gif_width}:-2:flags=lanczos,split[a][b];"
          "[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4")
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(mp4), "-vf", vf, str(gif)], check=True)
    return mp4, gif


def make_env(env_id):
    import gymnasium as gym
    import sports_bench  # noqa: F401
    kwargs = {} if env_id == "EmbodiedGym-v0" else {"channels": ("encoders",)}
    env = gym.make("sports_bench:" + env_id, **kwargs)
    env.reset(seed=0)
    return env


class Camera:
    def __init__(self, model, width, height):
        import mujoco
        self.mujoco = mujoco
        self.renderer = mujoco.Renderer(model, width=width, height=height, max_geom=4096)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[3] = 0  # roofs and entrance walls stay off, as in the gym overview camera

    def __call__(self, data, lookat, distance, azimuth, elevation):
        self.cam.lookat[:] = lookat
        self.cam.distance, self.cam.azimuth, self.cam.elevation = distance, azimuth, elevation
        self.renderer.update_scene(data, camera=self.cam, scene_option=self.opt)
        return self.renderer.render().copy()


def orbit(args):
    env = make_env(args.env)
    arena = env.unwrapped
    model, data = arena.model, arena.data
    camera = Camera(model, args.width, args.height)
    lookat = np.asarray(args.lookat, float)
    frames = []
    n = int(args.seconds * FPS)
    for i in range(n):
        frame = camera(data, lookat, args.distance, args.azimuth + args.arc * i / n, args.elevation)
        frames.append(caption(frame, args.caption) if args.caption else frame)
    env.close()
    return frames


VENUES = (("EmbodiedGym-NFLCombine-v0", "NFL Scouting Combine: 6 drills"),
          ("EmbodiedGym-ArmyAFT-v0", "US Army Fitness Test: 5 events"),
          ("EmbodiedGym-NBADraftCombine-v0", "NBA Draft Combine: 5 drills"))


def venues(args):
    frames = []
    for env_id, title in VENUES:
        env = make_env(env_id)
        arena = env.unwrapped
        camera = Camera(arena.model, args.width, args.height)
        lookat = np.r_[arena.data.xpos[arena.robot.pelvis][:2], 0.5]
        n = int(args.seconds * FPS)
        lines = [title, "G1 EDU + 2x Dex3-1 at the entrance (reset state)"]
        for i in range(n):
            frame = camera(arena.data, lookat, args.distance, args.azimuth + args.arc * i / n, args.elevation)
            frames.append(caption(frame, lines))
        camera.renderer.close()
        env.close()
    return frames


def follow(model, frames_qpos, data, pelvis, camera, *, distance, azimuth, elevation, smooth=0.05, lines=None):
    import mujoco
    out, target = [], None
    for k, q in enumerate(frames_qpos):
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        p = np.r_[data.xpos[pelvis][:2], 0.7]
        target = p if target is None else (1 - smooth) * target + smooth * p
        frame = camera(data, target, distance, azimuth, elevation)
        out.append(caption(frame, lines(k)) if lines else frame)
    return out


def hrp(args):
    import mujoco
    import tools.aft_hrp_replay as replay
    states, times = [], []
    step = mujoco.mj_step

    def recording_step(m, d, nstep=1):
        step(m, d, nstep=nstep)
        states.append(d.qpos.copy())
        times.append(float(d.time))
    replay.mujoco.mj_step = recording_step
    try:
        result = replay.evaluate(Path(args.tape))
    finally:
        replay.mujoco.mj_step = step
    from sports_bench.gym.aft import ArmyAFT
    with ArmyAFT(channels=()) as arena:
        arena.reset(seed=0)
        camera = Camera(arena.model, args.width, args.height)
        every = max(1, round(1 / (FPS * times[0])))  # 50 Hz control -> 25 fps video at 1x
        picked = list(range(0, len(states), every))
        score = result["score"]
        points = score.get("points") if isinstance(score, dict) else score
        trace = result["trace"]

        def lines(k):
            tick = picked[k] + 1
            seen = [row for row in trace if row["tick"] <= tick]
            row = seen[-1] if seen else trace[0]
            live = f"referee: phase {row['phase']}, valid reps {row['raw']}"
            if tick >= result["steps"]:
                live = f"referee final: {result['raw']} valid rep, {points} AFT points ({result['reason']})"
            return [args.title, f"t = {times[picked[k]]:5.2f} s   (1x, re-simulated from the archived motor tape)", live]
        frames = follow(arena.model, [states[i] for i in picked], arena.data, arena.robot.pelvis, camera,
                        distance=args.distance, azimuth=args.azimuth, elevation=args.elevation, smooth=1.0,
                        lines=lines)
    print(json.dumps({k: result[k] for k in ("raw", "score", "reason", "steps", "motor_sha256", "scene_sha256")}))
    return frames


def states(args):
    tape = np.load(args.states)
    qpos, times = tape["qpos"], tape["time"]
    record = json.loads(Path(args.record).read_text()) if args.record else {}
    arrivals = record.get("scorecard", {}).get("arrivals_s", {})
    env = make_env(args.env)
    arena = env.unwrapped
    if "scene_sha256" in tape.files and str(tape["scene_sha256"]) != arena.scene_sha256:
        raise SystemExit("Recorded scene hash differs from this checkout's scene")
    pelvis = arena.robot.pelvis
    every = max(1, round(args.speed / (FPS * float(times[1] - times[0]))))
    picked = list(range(0, len(qpos), every))
    heights = []
    import mujoco
    for q in qpos:
        arena.data.qpos[:] = q
        mujoco.mj_kinematics(arena.model, arena.data)
        heights.append(float(arena.data.xpos[pelvis][2]))
    fall = next((float(times[i]) for i, h in enumerate(heights) if h < args.fall_height), None)
    camera = Camera(arena.model, args.width, args.height)

    def lines(k):
        t = float(times[picked[k]])
        status = []
        for station, at in arrivals.items():
            if t >= at:
                status.append(f"reached {station} station at {at:.2f} s")
        if fall is not None and t >= fall:
            status.append(f"pelvis below {args.fall_height:.2f} m at {fall:.2f} s (fell)")
        return [args.title, f"t = {t:5.2f} s   ({args.speed:g}x, recorded run)"] + (status or ["referee: no station yet"])
    frames = follow(arena.model, [qpos[i] for i in picked], arena.data, pelvis, camera, distance=args.distance,
                    azimuth=args.azimuth, elevation=args.elevation, lines=lines)
    env.close()
    print(json.dumps({"frames": len(frames), "fall_s": fall, "arrivals_s": arrivals,
                      "motor_action_sha256": str(tape["motor_action_sha256"]) if "motor_action_sha256" in tape.files else None}))
    return frames


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    for name in ("orbit", "venues", "hrp", "states"):
        s = sub.add_parser(name)
        s.add_argument("--output", type=Path, required=True)
        s.add_argument("--width", type=int, default=960)
        s.add_argument("--height", type=int, default=540)
        s.add_argument("--gif-width", type=int, default=480)
        s.add_argument("--gif-fps", type=float, default=12.5)
        s.add_argument("--distance", type=float, default=4.0)
        s.add_argument("--azimuth", type=float, default=135.)
        s.add_argument("--elevation", type=float, default=-20.)
        s.add_argument("--software-gl", action="store_true")
        s.add_argument("--title", default="")
        if name == "venues":
            s.add_argument("--seconds", type=float, default=4., help="Seconds per venue")
            s.add_argument("--arc", type=float, default=90.)
        elif name == "orbit":
            s.add_argument("--env", default="EmbodiedGym-v0")
            s.add_argument("--seconds", type=float, default=10.)
            s.add_argument("--caption", nargs="*")
            s.add_argument("--lookat", type=float, nargs=3, default=(0., 0., .6))
            s.add_argument("--arc", type=float, default=360., help="Degrees of azimuth swept over the clip")
        elif name == "hrp":
            s.add_argument("tape", type=Path)
        else:
            s.add_argument("states", type=Path)
            s.add_argument("--env", required=True)
            s.add_argument("--record", type=Path, help="Archived evaluation JSON for station arrival times")
            s.add_argument("--speed", type=float, default=1.)
            s.add_argument("--fall-height", type=float, default=0.45)
    args = p.parse_args()
    if args.software_gl:
        software_gl()
    frames = {"orbit": orbit, "venues": venues, "hrp": hrp, "states": states}[args.mode](args)
    mp4, gif = encode(frames, args.output, gif_width=args.gif_width, gif_fps=args.gif_fps)
    for path in (mp4, gif):
        print(f"{path} {path.stat().st_size / 1e6:.2f} MB", file=sys.stderr)


if __name__ == "__main__":
    main()
