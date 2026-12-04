"""Observe the match ball from courtside pickup to the first descending strike."""

import math

import numpy as np


class TableService:
    def __init__(self):
        self.started_on_floor = False
        self.last_picker = None
        self.reset_point()

    def reset_point(self):
        self.lifting = self.carrier = None
        self.reset_toss()

    def reset_toss(self):
        self.still_since = None
        self.set = False
        self.last_palm = None
        self.release = None
        self.rise = 0.
        self.descending = False

    def observe(self, now, position, velocity, *, floor, at_start, hand, supporting, free_palm, behind, obstructed):
        """hand identifies the sole player touching the ball. supporting measures upward force."""
        z = position[2]
        if floor:
            if at_start and np.linalg.norm(velocity) < .08:
                self.started_on_floor = True
            self.reset_point()
        if not self.started_on_floor:
            return
        if hand is not None and z < .06:
            self.lifting = hand
        if self.lifting != hand:
            self.lifting = None
        if self.lifting is not None and supporting and not obstructed and z >= .12:
            self.carrier = self.last_picker = self.lifting
        if self.carrier is None:
            return
        if hand is not None and hand != self.carrier:
            self.reset_point()
            return
        if obstructed or not behind:
            self.reset_toss()
            return
        if hand is not None:
            if self.release is not None or not free_palm:
                self.reset_toss()
            if not free_palm:
                return
            if supporting and np.linalg.norm(velocity) < .08:
                if self.still_since is None:
                    self.still_since = now
                if now - self.still_since >= .12:
                    self.set = True
            elif not self.set:
                self.still_since = None
            self.last_palm = position.copy()
            return
        if not self.set:
            self.still_since = None
            return
        if self.release is None:
            # This tolerance makes "near vertical" measurable for the park.
            if velocity[2] <= 0. or np.linalg.norm(velocity[:2]) > velocity[2] * math.tan(math.radians(25)):
                self.reset_toss()
                return
            self.release = self.last_palm
        self.rise = max(self.rise, z - self.release[2])
        self.descending = velocity[2] < 0.

    def can_strike(self, hitter):
        return hitter == self.carrier and self.release is not None and self.rise >= .16 and self.descending
