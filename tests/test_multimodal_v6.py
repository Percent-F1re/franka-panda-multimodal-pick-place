"""Run from project root: python -m unittest -v test_multimodal_v6"""
import unittest
import xml.etree.ElementTree as ET
from types import SimpleNamespace
import numpy as np
from tactile_sensor import add_touch_sites, ContactDecoder
from multimodal_tracker import TactileTracker
from rgbd_policy import robot_input, KNOWN


class Tests(unittest.TestCase):
    def test_independent_hysteresis(self):
        d=ContactDecoder(.2,.1)
        np.testing.assert_array_equal(d.step([.25,0]),[1,0])
        np.testing.assert_array_equal(d.step([.15,.3]),[1,1])
        np.testing.assert_array_equal(d.step([.1,.15]),[0,1])
        np.testing.assert_array_equal(d.step([0,0]),[0,0])
        with self.assertRaises(ValueError): d.step([float('nan'),0])

    def test_site_generation(self):
        root=ET.fromstring('<mujoco><default/><worldbody><body name="left_finger"/><body name="right_finger"/></worldbody></mujoco>')
        specs=[('0 .0055 .0445','.0085 .004 .0085'),('.0055 .002 .05','.003 .002 .003'),('-.0055 .002 .05','.003 .002 .003'),('.0055 .002 .0395','.003 .002 .0035'),('-.0055 .002 .0395','.003 .002 .0035')]
        for i,(pos,size) in enumerate(specs,1):
            cls=f'fingertip_pad_collision_{i}'
            default=ET.SubElement(root.find('default'),'default',{'class':cls}); ET.SubElement(default,'geom',type='box',pos=pos,size=size)
            for body in root.findall('.//body'): ET.SubElement(body,'geom',{'class':cls})
        before=[ET.tostring(g) for g in root.findall('.//geom')]
        report=add_touch_sites(root)
        self.assertEqual(len(report),2)
        self.assertEqual(len(root.findall('sensor/touch')),2)
        self.assertEqual(before,[ET.tostring(g) for g in root.findall('.//geom')])
        np.testing.assert_allclose(report[0]['center_m'],[0,.00475,.0445])
        np.testing.assert_allclose(report[0]['half_size_m'],[.010,.00625,.010])
        with self.assertRaises(ValueError): add_touch_sites(root)

    def test_reconstruct_no_oracle(self):
        obs=np.arange(46,dtype=np.float32); obs[21:24]=[.5,0,.5]
        changed=obs.copy(); changed[np.setdiff1d(np.arange(46),KNOWN)]=9999
        r=robot_input(obs); r2=robot_input(changed)
        np.testing.assert_array_equal(r,r2)
        p=np.array([.5,0,.5]); d=SimpleNamespace(position=p)
        results=[]
        for rob in (r,r2):
            t=TactileTracker(.04,.44)
            pos,v,c,h,_=t.step(d,rob,np.eye(3),np.zeros(3),[1,0]); y=t.observation(rob,pos,v,c,h)
            self.assertEqual(y.shape,(46,)); self.assertEqual(y.dtype,np.float32)
            np.testing.assert_array_equal(y[44:46],[1,0]); np.testing.assert_allclose(y[36:38],[0,.06])
            results.append(y)
        np.testing.assert_array_equal(*results)

    def test_lost_and_release(self):
        r=np.zeros(30,np.float32); r[21:24]=[.5,0,.5]
        t=TactileTracker(.04,.44,max_missing=1)
        t.step(SimpleNamespace(position=np.array([.5,0,.5])),r,np.eye(3),np.zeros(3),[1,1])
        r[21]+=.01
        p,v,c,h,src=t.step(SimpleNamespace(position=None),r,np.eye(3),np.zeros(3),[1,1])
        self.assertEqual(src,'hand_tracking'); np.testing.assert_allclose(p,r[21:24],atol=1e-7)
        self.assertIsNone(t.step(SimpleNamespace(position=None),r,np.eye(3),np.zeros(3),[0,0])[0])
        self.assertIsNone(t.anchor)

if __name__=='__main__': unittest.main()
