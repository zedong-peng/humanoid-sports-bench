"""Timing gates for the level out-and-back running courses."""
import math


class OutAndBack:
    def __init__(self, length, center_y, half_width, *, stay_on_course=False):
        self.length, self.turn_x = length, length / 2
        self.center_y, self.half_width = center_y, half_width
        self.stay_on_course = stay_on_course
        self.phase = "ready"
        self.previous = self.signal = self.finish_seconds = None
        self.distance_m = 0.

    def start(self, now, x, y):
        if (self.phase != "ready" or not all(map(math.isfinite, (now, x, y)))
                or not -1 <= x <= 0 or abs(y - self.center_y) > self.half_width):
            raise ValueError("Start the run once, behind its surveyed gate")
        self.signal, self.previous = now, (now, x, y)
        self.phase = "outbound"

    def observe(self, now, x, y, *, external_support=False):
        if self.phase not in ("outbound", "return"):
            return
        then, old_x, old_y = self.previous
        if not all(map(math.isfinite, (now, x, y))) or now <= then:
            raise ValueError("Run samples must be finite with increasing time")
        if external_support:
            self.phase = "outside_support"
            return
        outward = self.phase == "outbound"
        gate = self.turn_x if outward else 0.
        crossed = old_x < gate <= x if outward else old_x > gate >= x
        if crossed:
            fraction = (gate - old_x) / (x - old_x)
            crossing_y = old_y + fraction * (y - old_y)
            if abs(crossing_y - self.center_y) <= self.half_width:
                if outward:
                    self.phase = "return"
                else:
                    self.finish_seconds = then + fraction * (now - then) - self.signal
                    self.phase = "finished"
        if self.stay_on_course and self.phase != "finished" and (
            abs(y - self.center_y) > self.half_width or not -1 <= x <= self.turn_x + self.half_width
        ):
            self.phase = "left_course"
            return
        progress = x if outward else self.length - x
        limit = self.turn_x if outward else self.length
        self.distance_m = max(self.distance_m, min(max(0., progress), limit))
        self.previous = (now, x, y)
