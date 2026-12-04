"""Analytic statics controls for the same contact optimization used on the G1."""
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np

from tools.whole_body_equilibrium import Contact,equilibrate


class WholeBodyEquilibriumTests(unittest.TestCase):
    def arena(self,load_x=0.):
        xml=f'''<mujoco><option cone="elliptic"/><worldbody>
          <body name="robot" pos="0 0 .3"><freejoint/><geom size=".1" mass="10"/></body>
          <body name="load" pos="{load_x} 0 .6"><freejoint/><geom size=".05" mass="2"/></body>
          <body name="second" pos="0 0 .8"><freejoint/><geom size=".05" mass="2"/></body>
          </worldbody></mujoco>'''
        model=mujoco.MjModel.from_xml_string(xml)
        data=mujoco.MjData(model)
        mujoco.mj_forward(model,data)
        no_motors=np.array([],dtype=int)
        robot=SimpleNamespace(root_dof=0,pelvis=1,dofs=no_motors,qpos=no_motors,motors=no_motors,
                              joint_names=(),jaw_indices=())
        arena=SimpleNamespace(model=model,data=data,robot=robot,action_space=SimpleNamespace(low=no_motors,high=no_motors))
        return arena

    def contact(self,point,normal,load=None):
        frame=np.array([[0.,1.,0.],[0.,0.,1.],[normal,0.,0.]])
        return Contact('robot',np.array(point),frame,np.array([.8,.8,.01,.001,.001]),3,1,load,0.)

    def test_reaction_load_fraction_and_two_independent_objects(self):
        a=self.arena()
        ground=[self.contact((x,y,0.),1.) for x in (-.1,.1) for y in (-.1,.1)]
        grasp=self.contact((0.,0.,.5),-1.,0)
        record=equilibrate(a,[2],ground+[grasp])
        self.assertAlmostEqual(record['fraction'],1.)
        self.assertLess(record['equilibrium_residual'],1e-7)
        self.assertAlmostEqual(record['ground_and_bench_reaction_N'][2],12*9.81)
        self.assertAlmostEqual(record['support_polygon_margin_m'],.1)
        for outer in (False,True):
            two=equilibrate(a,[2,3],ground+[grasp],outer=outer)
            self.assertAlmostEqual(two['fraction'],0.)

    def test_static_load_outside_both_feet_tips_the_free_base(self):
        a=self.arena(load_x=1.)
        ground=[self.contact((x,y,0.),1.) for x in (-.1,.1) for y in (-.1,.1)]
        grip=self.contact((1.,0.,.6),-1.,0)
        for outer in (False,True):
            record=equilibrate(a,[2],ground+[grip],outer=outer)
            self.assertAlmostEqual(record['fraction'],10*.1/(2*.9),places=6)
            self.assertAlmostEqual(record['support_polygon_margin_m'],0.,places=6)
