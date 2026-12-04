import hashlib
import unittest

import mujoco
import numpy as np

from sports_bench.gym.aft_venue import venue_xml
from sports_bench.gym.build import DATA
from sports_bench.gym.nfl_venue import venue_xml as nfl_venue_xml


class ArmyEquipmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = mujoco.MjSpec.from_string(venue_xml())
        spec.modelfiledir = str(DATA)+"/"
        cls.model = spec.compile()
        cls.data = mujoco.MjData(cls.model)
        mujoco.mj_forward(cls.model,cls.data)

    def test_measured_loads_and_geometry(self):
        m,d = self.model,self.data
        for weight in (60,*range(80,351,10)):
            self.assertAlmostEqual(m.body(f"aft_hex_{weight}").mass[0],(weight+.5)*.45359237,delta=1e-6)
        left,right = (d.geom("aft_hex_150_"+s+"_handle").xpos for s in ("left","right"))
        self.assertAlmostEqual(np.linalg.norm(left-right),.635)
        for side in ("left","right"):
            handle=m.geom("aft_hex_150_"+side+"_handle").id
            sleeve=m.geom("aft_hex_150_"+side+"_sleeve").id
            self.assertGreater(mujoco.mj_geomDistance(m,d,handle,sleeve,.25,None),.10)
            self.assertGreaterEqual(2*m.geom_size[sleeve,1],4*.09525+.028)
            self.assertAlmostEqual(m.body("aft_bell_"+side).mass[0],40*.45359237)
        self.assertAlmostEqual(m.body("aft_sled").mass[0]-1.,90*.45359237)
        self.assertAlmostEqual(d.geom("aft_run_turn").xpos[0]-d.geom("aft_run_start_finish").xpos[0],1609.344)
        self.assertAlmostEqual(d.geom("aft_sdc_turn").xpos[0]-d.geom("aft_sdc_start").xpos[0],25.)

    def test_one_rope_can_slide_at_the_ring(self):
        m = self.model
        d = mujoco.MjData(m)
        mujoco.mj_forward(m,d)
        ring = d.site("aft_sled_ring").xpos.copy()
        before = d.ten_length[0]
        for side,extension in (("left",.22),("right",-.22)):
            end = d.site("aft_strap_"+side+"_end").xpos
            delta = end-ring
            d.joint("aft_strap_"+side+"_free").qpos[:3] += extension*delta/np.linalg.norm(delta)
        mujoco.mj_forward(m,d)
        self.assertEqual(m.ntendon,1)
        self.assertAlmostEqual(d.ten_length[0],before)
        self.assertAlmostEqual(m.tendon_range[0,1],2.3368)

    def test_shared_builder_reproduces_the_published_nfl_field(self):
        self.assertEqual(hashlib.sha256(nfl_venue_xml().encode()).hexdigest(),
                         "2cdcfb3f79dac22b4b5bf0e4840f0e691e490966474105c4b8d1b4751c5225f0")
