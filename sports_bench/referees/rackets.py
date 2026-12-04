"""Score racket pickups from contact forces on the existing free bodies."""

import mujoco
import numpy as np


class RacketPickups:
    def __init__(self, names):
        self.names = tuple(names)
        self.pickups = {}
        self.candidate = {}
        self.held = {}
        self.available = set()
        self.force = np.empty(6)

    def bind(self, model, bodies):
        self.ids = {model.body(name).id: name for name in self.names}
        self.racket_geoms = np.isin(model.geom_bodyid, list(self.ids))
        self.palms = {pad: body.handle for body in bodies if hasattr(body, "pads") for pad in body.pads}
        for body in bodies:
            if getattr(body, "pickup", None) is not None:
                self.palms.update(dict.fromkeys(body.pickup.jaw_geoms, body.handle))
        self.floor = model.geom("floor").id

    def observe(self, model, data):
        supports = {}
        for index in np.flatnonzero(self.racket_geoms[data.contact.geom].any(axis=1)):
            contact = data.contact[index]
            if contact.efc_address < 0:
                continue
            a, b = contact.geom
            sign = -1 if self.racket_geoms[a] else 1
            gear, other = (a, b) if sign < 0 else (b, a)
            body = int(model.geom_bodyid[gear])
            if other == self.floor:
                self.available.add(self.ids[body])
            if data.xpos[body, 2] < .12:
                continue
            mujoco.mj_contactForce(model, data, index, self.force)
            upward = sign * (contact.frame[2::3] @ self.force[:3])
            hand = self.palms.get(other)
            forces = supports.setdefault(body, {})
            forces[hand] = forces.get(hand, 0.) + upward

        held = {}
        candidates = {}
        for body, forces in supports.items():
            name = self.ids[body]
            weight = -model.body_mass[body] * model.opt.gravity[2]
            for hand, up in forces.items():
                if hand is None or up < .6 * weight:
                    continue
                if any(force > .2 * weight for owner, force in forces.items() if owner != hand):
                    continue
                key = (hand, name)
                since = self.candidate.get(key, data.time)
                candidates[key] = since
                if data.time - since >= .20:
                    held[name] = hand
                    if name in self.available:
                        self.available.remove(name)
                        self.pickups[key] = self.pickups.get(key, 0) + 1
        self.candidate = candidates
        self.held = held

    def status(self, handle):
        return {"held": sorted(name for name, owner in self.held.items() if owner == handle),
                "pickups": {name: count for (owner, name), count in self.pickups.items() if owner == handle}}
