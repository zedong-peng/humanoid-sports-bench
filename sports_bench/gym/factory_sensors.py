"""Unitree G1 factory observations in sensor frames. See plan.md for sources and assumptions."""
import math
import xml.etree.ElementTree as ET

from gymnasium import spaces
import mujoco
import numpy as np

PROFILE = "g1-29dof-d435i-usb3-mid360-v1"
CAMERAS = {"rgb": (1280, 720, 69., 42.), "depth_mm": (848, 480, 87., 58.)}
CHANNELS = ("encoders", "imu", "rgb", "depth_mm", "lidar")
POINTS = 20000
RAY_RATE = 200000
IMU_TICK = .002
CAM_POS = (.0576235, .01753, .41987)
CAM_PITCH = .8307767239493009


def add_sensors(root):
    torso = root.find(".//body[@name='c1/torso_link']")
    pelvis = root.find(".//body[@name='c1/pelvis']")
    for name, (width, height, hfov, vfov) in CAMERAS.items():
        # MuJoCo looks down -Z, right is local +X. Unitree's device looks along +X.
        sx, cx = math.sin(CAM_PITCH), math.cos(CAM_PITCH)
        fx = .5 * width / math.tan(math.radians(hfov / 2))
        fy = .5 * height / math.tan(math.radians(vfov / 2))
        ET.SubElement(torso, "camera", name="factory_" + name, pos=" ".join(map(str, CAM_POS)),
                      xyaxes=f"0 -1 0 {sx} 0 {cx}", resolution=f"{width} {height}",
                      sensorsize=f"{width} {height}", focalpixel=f"{fx} {fy}")
    ET.SubElement(torso, "site", name="factory_lidar", pos=".0002835 .00003 .40618",
                  euler="0 .04014257279586953 0", size=".001", group="5", rgba="0 0 0 0")
    ET.SubElement(pelvis, "site", name="factory_imu", pos=".04525 0 -.08339",
                  size=".001", group="5", rgba="0 0 0 0")
    sensors = root.find("sensor")
    if sensors is None:
        sensors = ET.SubElement(root, "sensor")
    for sensor in ("gyro", "accelerometer"):
        ET.SubElement(sensors, sensor, name="factory_" + sensor, site="factory_imu")


def observation_space(names, n, instruction):
    if len(set(names)) != len(names) or set(names) - set(CHANNELS):
        raise ValueError(f"Select sensor streams from {CHANNELS}")
    obs = {"instruction": spaces.Text(max_length=len(instruction), charset=set(instruction))}
    timestamp = spaces.Box(0., np.inf, (), np.float64)
    if "encoders" in names:
        obs.update(joint_pos=spaces.Box(-np.inf, np.inf, (n,), np.float32),
                   joint_vel=spaces.Box(-np.inf, np.inf, (n,), np.float32), encoder_time=timestamp)
    if "imu" in names:
        vector = spaces.Box(-np.inf, np.inf, (3,), np.float32)
        obs.update(gyro=vector, accelerometer=vector, gravity_estimate=vector, imu_time=timestamp)
    for name, (w, h, _, _) in CAMERAS.items():
        if name in names:
            obs[name] = (spaces.Box(0, 255, (h, w, 3), np.uint8) if name == "rgb"
                         else spaces.Box(0, 65535, (h, w), np.uint16))
            obs[name + "_time"] = timestamp
    if "lidar" in names:
        obs.update(lidar_xyz=spaces.Box(-40., 40., (POINTS, 3), np.float32),
                   lidar_line=spaces.Box(0, 3, (POINTS,), np.uint8),
                   lidar_valid=spaces.MultiBinary(POINTS),
                   lidar_offset_us=spaces.Box(0, 99999, (POINTS,), np.int32),
                   lidar_time=timestamp, lidar_ready=spaces.Discrete(2))
    return spaces.Dict(obs)


class FactorySensors:
    """Capture at device cadence and release only completed frames to the policy."""
    def __init__(self, model, robot, channels):
        self.model, self.robot, self.channels = model, robot, frozenset(channels)
        self.renderers = {}
        self.snapshot = mujoco.MjData(model)
        self.lidar_site = model.site("factory_lidar").id
        self.imu_ids = {k: model.sensor("factory_" + k).adr[0] for k in ("gyro", "accelerometer")}
        self.cloud_lines = (np.arange(POINTS) % 4).astype(np.uint8)
        self.offsets = np.arange(POINTS, dtype=np.int32) * 5

    def reset(self, data):
        self.step_number = 0
        self.image_number = -1
        self.image_cache = {}
        self.xyz = np.zeros((POINTS, 3), np.float32)
        self.valid = np.zeros(POINTS, np.int8)
        self.finished_cloud = self.xyz.copy(), self.valid.copy()
        self.cloud_time = 0.
        self.cloud_ready = 0
        self.fired = 0
        self.gravity = np.array([0., 0., -1.])
        self.tick(data, initial=True)

    def tick(self, data, *, initial=False):
        # Called after forward dynamics at reset and every two simulated milliseconds.
        self.step_number += int(not initial)
        self.time = float(data.time)
        if "encoders" in self.channels:
            self.angles = data.qpos[self.robot.qpos].astype(np.float32)
            self.speeds = data.qvel[self.robot.dofs].astype(np.float32)
        if "imu" in self.channels:
            self.gyro, self.accel = (data.sensordata[i:i+3].copy() for i in self.imu_ids.values())
            if not initial:
                self.gravity -= IMU_TICK * np.cross(self.gyro, self.gravity)
                length = np.linalg.norm(self.accel)
                if 8.8 < length < 10.8:
                    self.gravity = .998 * self.gravity - .002 * self.accel / length
                self.gravity /= max(np.linalg.norm(self.gravity), 1e-12)
        image = int((self.time + 1e-9) * 30)
        if image != self.image_number and self.channels.intersection(CAMERAS):
            self.image_number, self.capture_time = image, self.time
            self.snapshot.qpos[:] = data.qpos
            self.snapshot.time = data.time
            self.image_cache.clear()
        if "lidar" in self.channels and not initial:
            self._sample_lidar(data)

    def _sample_lidar(self, data):
        count = int(RAY_RATE * IMU_TICK)
        index = np.arange(self.fired, self.fired + count)
        start = self.fired % POINTS
        # A non-repeating angular sampling approximation. The driver's IDs cycle 0–3.
        # Four simultaneous directions form a firing group, whose phase advances between scans.
        group, channel = index // 4, index % 4
        azimuth = 2 * np.pi * ((group * .0061803398875 + channel / 4) % 1)
        u = (group * .414213562373095 + channel * .25) % 1
        lo, hi = np.sin(np.deg2rad([-7., 52.]))
        z = lo + (hi - lo) * u
        xy = np.sqrt(1 - z*z)
        direction = np.column_stack((xy*np.cos(azimuth), xy*np.sin(azimuth), z))
        rotation = data.site_xmat[self.lidar_site].reshape(3, 3)
        rays = np.ascontiguousarray(direction @ rotation.T).ravel()
        ids, distance = np.empty(count, np.int32), np.empty(count)
        # The lidar window is within the torso/head visual mesh. Other links can occlude it.
        mujoco.mj_multiRay(self.model, data, data.site_xpos[self.lidar_site], rays,
                           np.array([1,1,1,0,0,0], np.uint8), True, self.robot.torso,
                           ids, distance, None, count, 40.)
        valid = (distance >= .1) & (distance <= 40.)
        self.xyz[start:start+count] = direction * np.where(valid, distance, 0.)[:,None]
        self.valid[start:start+count] = valid
        self.fired += count
        if self.fired % POINTS == 0:
            self.finished_cloud = self.xyz.copy(), self.valid.copy()
            self.cloud_time = max(0., self.time - .1)
            self.cloud_ready = 1

    def _image(self, name):
        if name in self.image_cache:
            return self.image_cache[name]
        w, h, _, _ = CAMERAS[name]
        if name not in self.renderers:
            self.renderers[name] = mujoco.Renderer(self.model, height=h, width=w, max_geom=3072)
        renderer = self.renderers[name]
        if not self.image_cache:
            mujoco.mj_forward(self.model, self.snapshot)
        renderer.update_scene(self.snapshot, camera="factory_" + name)
        if name == "depth_mm":
            renderer.enable_depth_rendering()
            metres = renderer.render()
            # Table 4-12 gives 195 mm Min-Z for D43x at 848 × 480. Z16 uses 1 mm units.
            # Discard the renderer's far-plane background. Texture/reflectivity losses are unmodelled.
            far = self.model.vis.map.zfar * self.model.stat.extent
            valid = (metres >= .195) & (metres < min(65.535, far*.999))
            frame = np.where(valid, np.rint(metres*1000), 0).astype(np.uint16)
        else:
            frame = renderer.render().copy()
        self.image_cache[name] = frame
        return frame

    def read(self, instruction):
        packet = {"instruction": instruction}
        if "encoders" in self.channels:
            packet.update(joint_pos=self.angles.copy(), joint_vel=self.speeds.copy(),
                          encoder_time=np.asarray(self.time))
        if "imu" in self.channels:
            packet.update(gyro=self.gyro.astype(np.float32), accelerometer=self.accel.astype(np.float32),
                          gravity_estimate=self.gravity.astype(np.float32), imu_time=np.asarray(self.time))
        for name in CAMERAS:
            if name in self.channels:
                packet[name] = self._image(name).copy()
                packet[name + "_time"] = np.asarray(self.capture_time)
        if "lidar" in self.channels:
            xyz, valid = self.finished_cloud
            packet.update(lidar_xyz=xyz.copy(), lidar_line=self.cloud_lines.copy(), lidar_valid=valid.copy(),
                          lidar_offset_us=self.offsets.copy(), lidar_time=np.asarray(self.cloud_time),
                          lidar_ready=self.cloud_ready)
        return packet

    def close(self):
        for renderer in self.renderers.values():
            renderer.close()
        self.renderers.clear()
