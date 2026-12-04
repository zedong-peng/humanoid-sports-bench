"""Reference controls for checking the interface and failure attribution."""
import numpy as np


def hold(obs, info):
    return obs["target"]


def open_grip(obs, info):
    target = obs["target"].copy()
    target[np.asarray(info["jaw_indices"], dtype=int)] = .024
    return target
