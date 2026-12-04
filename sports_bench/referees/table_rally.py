"""Judge an exchange from contacts of one physical ball and two held paddles."""

import mujoco
import numpy as np
from .olympics_serve import ServeJudge, legal_before_strike
from .table_service import TableService


class TableRally:
    BALL = "pingpong_ball_0"
    TARGET_RETURNS = 20

    def __init__(self, paddles):
        self.paddles = tuple(paddles)
        self.state = "waiting"
        self.last_hitter = None
        self.last_side = 0
        self.returns = self.best = self.shots = 0
        self.past_contacts = set()
        self.last_bounce = -1.
        self.reason = ""
        self.serve_judge = None
        self.server_side = 0
        self.previous_velocity = np.zeros(3)
        self.service = TableService()
        self.server = None
        self.legal_serve = False
        self.returners = []
        self.force = np.zeros(6)

    def bind(self, model, bodies):
        self.ball = model.geom(self.BALL).id
        self.ball_body = model.geom_bodyid[self.ball]
        joint = model.body_jntadr[self.ball_body]
        self.ball_pos = model.jnt_qposadr[joint]
        self.ball_vel = model.jnt_dofadr[joint]
        self.table = model.geom("tabletop").id
        self.net = model.geom("table_net").id
        self.floor = model.geom("floor").id
        self.blades = {model.geom(name).id: name for name in self.paddles}
        self.bodies = bodies
        self.hands = {}
        self.free_palms = set()
        for body in bodies.values():
            if getattr(body, "pickup", None) is not None:
                self.hands.update(dict.fromkeys([*body.pads, *body.pickup.jaw_geoms], body.handle))
                self.free_palms.add(body.pads[0])  # the current G1 holds its racket in the right hand
        self.ball_home = model.body_pos[self.ball_body, :2].copy()
        self.ball_weight = -model.body_mass[self.ball_body] * model.opt.gravity[2]
        self.center = model.geom_pos[self.table].copy()
        self.surface = self.center[2] + model.geom_size[self.table, 2]
        self.half = model.geom_size[self.table, :2].copy()
        self.past_contacts.clear()

    def server_frame(self, position, side):
        return (position[0] - self.center[0], -side * (position[1] - self.center[1]), position[2] - self.surface)

    def _stop(self, reason):
        self.state = "ended"
        self.reason = reason
        self.service.reset_point()

    def _strike(self, data, blade):
        if self.state == "complete":
            return
        paddle = self.blades[blade]
        owners = [(body, body.pickup.held) for body in self.bodies.values() if getattr(body, "pickup", None)]
        hitters = [(body, name) for body, name in owners if name == paddle and body.pickup.grip_contacts(data, name)]
        if len(hitters) != 1:
            if self.state not in ("waiting", "ended") or self.service.release is not None:
                self._stop("unheld_paddle")
            return
        body = hitters[0][0]
        side = 1 if data.xpos[body.pelvis, 1] > self.center[1] else -1
        if side * (data.geom_xpos[blade, 1] - self.center[1]) <= 0.:
            self._stop("over_net")
            return
        if self.state in ("waiting", "ended"):
            if len({name for player, name in owners if name and player.pickup.grip_contacts(data, name)}) < 2:
                if self.service.release is not None:
                    self._stop("unheld_paddle")
                return
            ball = data.geom_xpos[self.ball]
            server_frame = self.server_frame(ball, side)
            if not self.service.can_strike(body.handle) or not legal_before_strike(server_frame):
                self._stop("invalid_self_serve")
                return
            self.returns = 0
            self.shots = 0
            self.returners.clear()
            self.serve_judge = ServeJudge(0, minimum_depth=0.)
            self.serve_judge.projected = True  # the physical free-palm toss was observed
            self.serve_judge.contact("paddle_server", server_frame, self.previous_velocity, 0)
            if self.serve_judge.verdict == "fault":
                self._stop(self.serve_judge.code)
                return
            self.server_side = side
            self.server = body.handle
            self.legal_serve = False
            self.last_bounce = -1.
            self.reason = ""
            self.state = "serve_own"
        elif self.state == "receiver" and side == -self.last_side and body.handle != self.last_hitter:
            self.state = "return_bounce"
        else:
            self._stop("early_or_repeated_hit")
            return
        self.shots += 1
        self.last_side = side
        self.last_hitter = body.handle

    def _bounce(self, data, contact):
        if self.state in ("waiting", "ended", "complete") or data.time - self.last_bounce < .035:
            return
        self.last_bounce = data.time
        if contact.pos[2] < self.surface - .008 or abs(contact.frame[2]) < .65:
            self._stop("table_edge")
            return
        side = 1 if contact.pos[1] > self.center[1] else -1
        if self.state in ("serve_own", "serve_receiver"):
            event = "table_server" if side == self.server_side else "table_receiver"
            self.serve_judge.contact(event, self.server_frame(contact.pos, self.server_side), self.previous_velocity, 0)
            verdict = self.serve_judge.verdict
            if verdict == "good":
                self.legal_serve = True
                self.state = "receiver"
            elif verdict is None:
                self.state = "serve_receiver"
            else:
                self._stop(self.serve_judge.code or verdict)
        elif self.state == "return_bounce" and side == -self.last_side:
            self.returns += 1
            if self.returns <= self.TARGET_RETURNS:
                self.returners.append(self.last_hitter)
            self.best = max(self.best, self.returns)
            self.state = "complete" if self.returns == self.TARGET_RETURNS and self.legal_serve else "receiver"
        else:
            self._stop("wrong_side_or_double_bounce")

    def observe(self, model, data):
        if self.state == "complete":
            return
        contacts = set()
        new_contacts = {}
        hands = set()
        upward = 0.
        position = data.geom_xpos[self.ball]
        velocity = data.qvel[self.ball_vel:self.ball_vel + 3]
        tracking_serve = self.state in ("waiting", "ended")
        for index in np.flatnonzero((data.contact.geom == self.ball).any(axis=1)):
            contact = data.contact[index]
            if contact.efc_address < 0:
                continue
            a, b = contact.geom
            other = b if a == self.ball else a
            mujoco.mj_contactForce(model, data, index, self.force)
            if self.force[0] < (.001 if tracking_serve else .015):
                continue
            if tracking_serve and other in self.hands:
                hands.add(self.hands[other])
                sign = -1 if a == self.ball else 1
                upward += sign * (contact.frame[2::3] @ self.force[:3])
            contacts.add(other)
            if other not in self.past_contacts:
                new_contacts.setdefault(other, contact)
        if tracking_serve and not (contacts & self.blades.keys()):
            hand = next(iter(hands)) if len(hands) == 1 else None
            carrier = self.bodies.get(self.service.carrier)
            behind = False
            if carrier is not None:
                side = 1 if data.xpos[carrier.pelvis, 1] > self.center[1] else -1
                behind = legal_before_strike(self.server_frame(position, side))
            supporting = upward >= .5 * self.ball_weight
            self.service.observe(data.time, position, velocity, floor=self.floor in contacts,
                                 at_start=np.linalg.norm(position[:2] - self.ball_home) < .12,
                                 hand=hand, supporting=supporting, free_palm=bool(contacts) and contacts <= self.free_palms,
                                 behind=behind, obstructed=len(hands) > 1 or bool(contacts - self.hands.keys()))
        for other, contact in new_contacts.items():
            if other in self.blades:
                face = data.geom_xmat[other].reshape(3, 3)[:, 2]
                if tracking_serve and len(contacts) > 1:
                    self._stop("obstructed_serve")
                elif abs(face @ contact.frame[:3]) >= .68:
                    self._strike(data, other)
                elif self.state not in ("waiting", "ended") or self.service.release is not None:
                    self._stop("paddle_edge")
            elif other == self.table:
                self._bounce(data, contact)
            elif other == self.net:
                if self.state in ("serve_own", "serve_receiver"):
                    self.serve_judge.contact("net", self.server_frame(position, self.server_side), self.previous_velocity, 0)
            elif self.state not in ("waiting", "ended"):
                self._stop("ground" if other == self.floor else "other_contact")
            if self.state == "complete":
                break
        self.previous_velocity[:] = velocity
        self.past_contacts = contacts
        if self.state not in ("waiting", "ended", "complete"):
            relative = data.xpos[self.ball_body] - self.center
            if abs(relative[0]) > self.half[0] + .8 or abs(relative[1]) > self.half[1] + 1.:
                self._stop("out")

    def status(self):
        return {"ball": self.BALL, "state": self.state, "last_hit": self.last_hitter,
                "shots": self.shots, "returns": self.returns, "best": self.best,
                "goal": self.TARGET_RETURNS, "reason": self.reason, "returners": list(self.returners),
                "courtside_start": self.service.started_on_floor, "ball_picked_up_by": self.service.last_picker,
                "server": self.server, "legal_serve": self.legal_serve}
