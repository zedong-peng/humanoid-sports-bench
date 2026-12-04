"""Lane-one straight, with an approach from the common entrance and a starter signal."""


class Sprint100:
    START = -57.805
    FINISH = START + 100.
    INNER_Y = -32.5
    LANE_WIDTH = 1.22

    def __init__(self):
        self.phase = "approach"
        self.set_since = self.signal_at = self.finish_s = None
        self.previous = None
        self.metres = 0.

    def observe(self, now, x, y, speed, upright, grounded, lane_fault=False, outside_help=False):
        if self.phase in ("finished", "false_start", "left_lane", "fell", "outside_support"):
            return
        in_lane = self.INNER_Y - self.LANE_WIDTH <= y <= self.INNER_Y
        in_start = in_lane and self.START - .80 <= x <= self.START
        if self.phase == "approach":
            if in_start and upright and grounded and not (outside_help or lane_fault) and speed < .15:
                if self.set_since is None:
                    self.set_since = now
                if now - self.set_since >= .4:
                    self.signal_at = now + .6
                    self.phase = "set"
            else:
                self.set_since = None
        if self.phase == "set":
            if self.previous and self.previous[1] <= self.START < x:
                prev_t, prev_x = self.previous
                crossed = prev_t + (now - prev_t) * (self.START - prev_x) / (x - prev_x)
                if crossed < self.signal_at:
                    self.phase = "false_start"
            if self.phase == "set":
                if outside_help:
                    self.phase = "outside_support"
                elif not in_lane or lane_fault:
                    self.phase = "left_lane"
                elif now >= self.signal_at:
                    self.phase = "running"
        if self.phase == "running":
            if outside_help:
                self.phase = "outside_support"
            elif not in_lane or lane_fault:
                self.phase = "left_lane"
            elif not upright:
                self.phase = "fell"
            else:
                self.metres = max(self.metres, min(100., x - self.START))
                if self.previous and self.previous[1] < self.FINISH <= x:
                    prev_t, prev_x = self.previous
                    crossed = prev_t + (now - prev_t) * (self.FINISH - prev_x) / (x - prev_x)
                    self.finish_s = crossed - self.signal_at
                    self.phase = "finished"
        self.previous = (now, x)

    def status(self):
        return {"phase": self.phase, "distance_m": round(self.metres, 3),
                "time_s": self.finish_s, "signal_sim_s": self.signal_at}
