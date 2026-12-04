"""Dry sliding coefficients for the gym's configurable contacts."""

from collections.abc import Mapping
from numbers import Real

import numpy as np

from .mjcf import node

CONTACT_MU = {
    "dumbbell_floor": 0.8,
    "finger_pad": 0.8,
    "bar_sleeve": 0.20,
    "collar_cam": 0.75,
}


def starting_geometry(model, data, robot_geoms):
    """Measure the deepest active robot contact before the first dynamics step."""
    contacts = (c for c in data.contact if c.efc_address >= 0 and robot_geoms.intersection(c.geom))
    deepest = min(contacts, key=lambda contact: contact.dist, default=None)
    overlap = max(0., -float(deepest.dist)) if deepest is not None else 0.
    return dict(max_overlap_m=overlap, tolerance_m=.002, admitted=overlap <= .002,
                deepest_pair=[] if deepest is None else [model.geom(int(g)).name for g in deepest.geom])


def dumbbell_floor_contacts(root):
    contacts = root.find("contact")
    for geom in root.findall(".//worldbody//geom[@material='rubber']"):
        name = geom.get("name", "")
        if name.startswith("dumbbell_") and "_head_" in name:
            mu = CONTACT_MU["dumbbell_floor"]
            node(
                contacts,
                "pair",
                name="floor_" + name,
                geom1="floor",
                geom2=name,
                condim=4,
                friction=(mu, mu, 0.006, 0.0002, 0.0002),
            )


def contact_settings(overrides):
    if not isinstance(overrides, Mapping) or set(overrides) - CONTACT_MU.keys():
        raise ValueError(f"contact_mu accepts {tuple(CONTACT_MU)}")
    settings = CONTACT_MU.copy()
    for key, value in overrides.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not np.isfinite(value)
            or not 0 < value <= 2
        ):
            raise ValueError(
                f"contact_mu[{key}] must be finite, above zero and at most two"
            )
        settings[key] = float(value)
    return settings
