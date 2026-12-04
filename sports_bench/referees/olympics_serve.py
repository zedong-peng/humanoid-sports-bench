"""Contact referee adapted from Embodied First Exam's Embodied Olympics. See THIRD_PARTY.md.

The upstream minimum service depth remains the class default. The park uses zero.
The source's projection device and match scoring are outside this module.
"""
from __future__ import annotations

import numpy as np

BALL_R = .02
END_Y = 1.37
HALF_X = .7625
SERVE_MIN_DEPTH = .2


def legal_before_strike(p) -> bool:
    """Law 2.6.4 on the whole ball, server's frame: above the level of the playing surface, behind the end line."""
    return bool(p[2] >= BALL_R and p[1] <= -(END_Y + BALL_R))


def towards_court(p, v, horizon_s=0.5) -> bool:
    """Whether a ball at p moving with v is over the receiver's court (y > 0, server's frame) or its straight-line path
    reaches it within horizon_s (obstruction, Law 2.5.8)."""
    for t in np.linspace(0.0, horizon_s, 26):
        x, y = p[0] + v[0] * t, p[1] + v[1] * t
        if abs(x) <= HALF_X and 0.0 <= y <= END_Y:
            return True
    return False


class ServeJudge:
    """The service from the toss to its verdict, fed with the ball's contacts in the server's frame:
    paddle_server, robot_server, paddle_receiver, robot_receiver, table_server, table_receiver (top surface only),
    table_side, net, floor, other; plus the 2.6.4 position check. verdict: None (pending), "good", "let" or
    "fault" / "obstruction" (with `why`)."""

    def __init__(self, toss_k: int, *, minimum_depth: float = SERVE_MIN_DEPTH):
        self.minimum_depth = minimum_depth
        self.toss_k = toss_k
        self.projected = False
        self.struck = False
        self.stage = 0                 # after the strike: 0 expects the server's court, 1 the receiver's
        self.net = False
        self.verdict, self.why = None, ""
        self.code = ""                 # the fault's reason code (serve_fault:<code>; sport.toml [spec] serve)
        self.strike = None

    def _end(self, verdict, why, code=""):
        if self.verdict is None:
            self.verdict, self.why, self.code = verdict, why, code

    def position(self, p_server_frame):
        """At every physics step until the strike (Law 2.6.4)."""
        if self.verdict is None and not self.struck and not legal_before_strike(p_server_frame):
            y, z = p_server_frame[1], p_server_frame[2]
            self._end("fault", "the toss fell below the playing surface without being struck (Laws 2.6.4, 2.10.1.1)"
                      if z < BALL_R else "the ball went in front of the end line before it was struck (Law 2.6.4)"
                      if y > -(END_Y + BALL_R) else "the toss broke Law 2.6.4",
                      "dropped" if z < BALL_R else "in_front" if y > -(END_Y + BALL_R) else "position")

    def contact(self, kind, p, v_pre, k):
        if self.verdict is not None:
            return
        if not self.struck:
            if kind != "paddle_server":
                self._end("fault", f"the toss touched {kind.replace('_', ' ')} before it was struck (Law 2.6.2)", "toss_touched")
            elif not self.projected:
                self._end("fault", "the ball was struck before it was projected (Law 2.6.2)", "not_projected")
            elif v_pre[2] >= 0.0:
                self._end("fault", "the ball was struck while it was rising, not falling (Law 2.6.3)", "rising")
            else:
                self.struck = True
                self.strike = {"k": int(k), "pos": [round(float(x), 4) for x in p]}
            return
        if kind == "net":
            self.net = True
            return
        if kind == "paddle_server":
            self._end("fault", "the server struck the ball twice (Laws 2.6.3, 2.10.1.7)", "double_hit")
            return
        if kind in ("paddle_receiver", "robot_receiver"):
            if self.stage == 1 and towards_court(p, v_pre):
                self._end("let" if self.net else "obstruction",
                          "the service touched the net and the receiver obstructed it (Law 2.9.1.1)" if self.net else
                          "the receiver obstructed the service (Laws 2.5.8, 2.10.1.6)")
            else:
                self._end("fault", "the service touched the receiver's robot without bouncing on its court first "
                                   "(it was going out; Law 2.6.3)", "out")
            return
        if self.stage == 0:
            if kind == "table_server":
                self.stage = 1
                return
            self._end("fault", f"the service did not touch the server's court first ({kind.replace('_', ' ')}; Law 2.6.3)", "not_own_court")
            return
        if kind == "table_receiver":
            if float(p[1]) < self.minimum_depth:
                self._end("fault", f"the service bounced on the receiver's court {float(p[1]):.2f} m from the net, closer than "
                          f"{self.minimum_depth:.2f} m (deviation D13)", "short")
                return
            self._end("let" if self.net else "good", "the service touched the net assembly, otherwise correct: a let "
                      "(Law 2.9.1.1)" if self.net else "good service")
            return
        self._end("fault", f"after the server's court the service touched {kind.replace('_', ' ')} instead of the "
                           "receiver's court (Law 2.6.3)", "out")
