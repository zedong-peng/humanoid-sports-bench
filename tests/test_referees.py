import unittest
from types import SimpleNamespace

import mujoco
import numpy as np

from sports_bench.env import MODEL
from sports_bench.referees.olympics_serve import ServeJudge
from sports_bench.referees.sprint import Sprint100
from sports_bench.referees.table_rally import TableRally
from sports_bench.referees.table_service import TableService


def palm_sample(service, t, z, *, owner=None, vz=0., floor=False, lateral=0., behind=True):
    service.observe(t, np.array([0., -1.70, z]), np.array([lateral, 0., vz]), floor=floor, at_start=True,
                    hand=owner, supporting=owner is not None, free_palm=owner is not None,
                    behind=behind, obstructed=floor)


def load_and_toss(service, owner=1, height=1.11, lateral=0., from_floor=True):
    palm_sample(service, 0, .02, floor=from_floor)
    palm_sample(service, .01, .023, owner=owner, floor=from_floor)
    palm_sample(service, .12, .15, owner=owner)
    palm_sample(service, .30, .90, owner=owner)
    palm_sample(service, .45, .90, owner=owner)
    palm_sample(service, .48, .92, vz=1.9, lateral=lateral)
    palm_sample(service, .66, height, vz=.02)
    palm_sample(service, .72, height-.01, vz=-.5)


class ServiceTests(unittest.TestCase):
    def test_floor_origin_height_verticality_and_identity(self):
        for kwargs in ({"from_floor": False}, {"height": 1.02}, {"lateral": 1.5}):
            service = TableService()
            load_and_toss(service, **kwargs)
            self.assertFalse(service.can_strike(1), kwargs)
        service = TableService()
        load_and_toss(service)
        self.assertTrue(service.can_strike(1))
        self.assertFalse(service.can_strike(2))
        palm_sample(service, .80, .02, floor=True)
        self.assertFalse(service.can_strike(1))

    def test_physical_fixture_tosses_the_free_ball(self):
        spec = mujoco.MjSpec.from_file(str(MODEL))
        ball_name = TableRally.BALL
        home = spec.body(ball_name).pos[:2].copy()
        fixture = spec.worldbody.add_body(name="service_fixture", mocap=True, pos=[*home, -.025])
        fixture.add_geom(name="test_palm", type=mujoco.mjtGeom.mjGEOM_BOX,
                         size=[.055, .055, .005], contype=4, conaffinity=2)
        model = spec.compile()
        data = mujoco.MjData(model)
        body = model.body("service_fixture")
        robot = SimpleNamespace(handle=1, pelvis=body.id, pads=[model.geom("test_palm").id],
                                pickup=SimpleNamespace(jaw_geoms=[]))
        judge = TableRally(("paddle", "paddle_opponent"))
        judge.bind(model, {1: robot})
        for tick in range(3800):
            t = tick * model.opt.timestep
            f = np.clip((t-.2)/2., 0., 1.)
            height = -.025 + .88*f**2*(3.-2.*f)
            if 2.6 < t < 2.67:
                height += 22.*(t-2.6)**2
            data.mocap_pos[body.mocapid[0], 2] = height
            mujoco.mj_step(model, data)
            judge.observe(model, data)
            if judge.service.can_strike(1):
                break
        self.assertTrue(judge.service.can_strike(1))
        self.assertEqual(judge.status()["ball_picked_up_by"], 1)
        self.assertFalse(judge.legal_serve)

    def test_reference_minimum_depth_and_park_short_serve(self):
        for depth, verdict in ((.2, "fault"), (0., "good")):
            ref = ServeJudge(0, minimum_depth=depth)
            ref.projected = True
            ref.contact("paddle_server", [0., -1.55, .2], [0, 0, -.5], 1)
            ref.contact("table_server", [0., -.45, 0.], [0, 3, -1], 2)
            ref.contact("table_receiver", [0., .05, 0.], [0, 3, -1], 3)
            self.assertEqual(ref.verdict, verdict)


def prepared_rally(server):
    names = ("paddle", "paddle_opponent")
    judge = TableRally(names)
    judge.ball = 2
    judge.center = np.array([0., 0., .745])
    judge.surface, judge.half = .76, np.array([.7625, 1.37])
    judge.blades = dict(enumerate(names))
    judge.bodies = {}
    for i, name in enumerate(names):
        pickup = SimpleNamespace(held=name, grip_contacts=lambda d, n: True)
        judge.bodies[i+1] = SimpleNamespace(handle=i+1, pelvis=i, pickup=pickup)
    side = -1 if server == 1 else 1
    positions = np.array([[0., -1.7, .97], [0., 1.7, .97], [0., side*1.7, .97]])
    data = SimpleNamespace(xpos=positions[:2], geom_xpos=positions, time=1.)
    load_and_toss(judge.service, owner=server)
    judge.previous_velocity[2] = -.5
    return judge, data, side


def bounce(judge, data, side):
    data.time += .15
    judge._bounce(data, SimpleNamespace(pos=[0., side*.8, .76], frame=[0., 0., 1.]))


class RallyTests(unittest.TestCase):
    def test_either_server_and_twentieth_landing(self):
        for server in (1, 2):
            judge, data, side = prepared_rally(server)
            judge._strike(data, server-1)
            bounce(judge, data, side)
            self.assertFalse(judge.legal_serve)
            bounce(judge, data, -side)
            self.assertTrue(judge.legal_serve)
            self.assertEqual(judge.returns, 0)
            for actor in [3-server, server]*10:
                judge._strike(data, actor-1)
                self.assertNotEqual(judge.state, "complete")
                bounce(judge, data, -1 if actor == 2 else 1)
            self.assertEqual(judge.state, "complete")
            self.assertEqual(judge.shots, 21)
            self.assertEqual(judge.returners, [3-server, server]*10)

    def test_wrong_bounce_and_injected_ball_fail(self):
        judge, data, _ = prepared_rally(1)
        judge._strike(data, 0)
        bounce(judge, data, 1)
        self.assertEqual(judge.reason, "not_own_court")
        judge.service.reset_point()
        judge._strike(data, 0)
        self.assertEqual(judge.reason, "invalid_self_serve")
        self.assertFalse(judge.legal_serve)


class SprintTests(unittest.TestCase):
    def setUp(self):
        self.race = Sprint100()
        self.x, self.y = self.race.START - .2, self.race.INNER_Y - .6

    def pose(self, t, x, **flags):
        self.race.observe(t, x, self.y, 0., True, True, **flags)

    def set_start(self):
        self.pose(0., self.x)
        self.pose(.42, self.x)
        self.assertEqual(self.race.phase, "set")

    def test_signal_to_torso_and_partial_distance(self):
        self.set_start()
        self.pose(1.02, self.x)
        self.pose(6., self.x + 50)
        self.assertAlmostEqual(self.race.metres, 49.8)
        self.pose(11., self.race.FINISH-.1)
        self.pose(11.02, self.race.FINISH+.1)
        self.assertEqual(self.race.phase, "finished")
        self.assertAlmostEqual(self.race.finish_s, 11.01-1.02)

    def test_false_start_lane_and_help(self):
        self.set_start()
        self.pose(.56, self.race.START+.01)
        self.assertEqual(self.race.phase, "false_start")
        for flag, result in (("lane_fault", "left_lane"), ("outside_help", "outside_support")):
            self.race = Sprint100()
            self.set_start()
            self.pose(1.1, self.x)
            self.pose(1.2, self.x+.21, **{flag: True})
            self.assertEqual(self.race.phase, result)
