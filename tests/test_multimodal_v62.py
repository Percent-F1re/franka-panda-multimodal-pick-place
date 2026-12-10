"""Pure tests plus optional native MuJoCo tests (skipped if unavailable)."""
import unittest,importlib.util,xml.etree.ElementTree as ET
from types import SimpleNamespace as NS
from pathlib import Path
from unittest.mock import patch
import numpy as np
from table_sensor_v62 import add_table_site,SupportDecoder,TABLE_SENSOR
from sensor_state_v62 import FusionTracker,OnlineStop,History
from online_rollout_v62 import advance,evaluate_online,robot_measurement
from legacy_exact_rules import BenchmarkRules
from rgbd_policy import KNOWN

class Tests(unittest.TestCase):
    def test_table_xml_no_geometry_change(self):
        root=ET.fromstring('<mujoco><worldbody><geom name="table_top" type="box" pos="0.6 0 0.345" size="0.3 0.28 0.035"/></worldbody></mujoco>')
        before=ET.tostring(root.find('worldbody/geom')); report=add_table_site(root)
        self.assertEqual(before,ET.tostring(root.find('worldbody/geom')))
        np.testing.assert_allclose(report['center_m'],[.6,0,.38]); np.testing.assert_allclose(report['half_size_m'],[.3,.28,.003])
        self.assertEqual(root.find('sensor/touch').get('name'),TABLE_SENSOR)
        with self.assertRaises(ValueError): add_table_site(root)
    def test_support_hysteresis(self):
        d=SupportDecoder(); self.assertFalse(d.step(.09)); self.assertTrue(d.step(.1)); self.assertTrue(d.step(.07)); self.assertFalse(d.step(.05))
    def test_fusion_and_target(self):
        t=FusionTracker(.04,.38); r=np.zeros(30,np.float32); r[21:24]=[.58,0,.4]; p=r[21:24].copy()
        p,v,c,h,s=t.step(p,r,np.eye(3),np.zeros(3),[1,0],True)
        y=t.observation(r,p,v,c,h); self.assertEqual(y.shape,(46,)); self.assertEqual(y.dtype,np.float32)
        np.testing.assert_array_equal(y[KNOWN],r); np.testing.assert_array_equal(y[43:46],[1,1,0]); np.testing.assert_allclose(y[36:38],[0,.06],atol=1e-7)
        # Force alone is not target contact; geometry gate rejects distant surface/object.
        p,v,c,h,s=t.step(np.array([.58,0,.48]),r,np.eye(3),np.zeros(3),[1,1],True)
        np.testing.assert_array_equal(c,[0,0,0])
    def test_history_stale_reset_and_latch(self):
        h=History(2); start=np.array([0.,0.,.4]); p=start+[0,0,.05]; c=[0,1,1]
        np.testing.assert_array_equal(h.step(p,start,c,True),[0,0]); h.step(p,start,c,False)
        np.testing.assert_array_equal(h.step(p,start,c,True),[0,0]); np.testing.assert_array_equal(h.step(p,start,c,True),[1,0])
        np.testing.assert_array_equal(h.step(p+[0,.04,0],start,c,True),[1,1]); np.testing.assert_array_equal(h.step(start,start,[1,0,0],False),[1,1])
    def test_occlusion_and_release(self):
        t=FusionTracker(.04,.38,max_missing=2); r=np.zeros(30,np.float32); r[21:24]=[.58,0,.4]
        t.step(r[21:24],r,np.eye(3),np.zeros(3),[1,1],True)
        r[21]+=.01; p,v,c,h,s=t.step(None,r,np.eye(3),np.zeros(3),[1,1],False)
        self.assertEqual(s,'hand_tracking'); np.testing.assert_allclose(p,r[21:24],atol=1e-7)
        self.assertEqual(t.step(None,r,np.eye(3),np.zeros(3),[1,0],False)[-1],'last_position'); self.assertIsNone(t.anchor)
        self.assertEqual(t.step(None,r,np.eye(3),np.zeros(3),[0,0],False)[-1],'lost')
    def test_termination_only_fresh_stable(self):
        t=OnlineStop(3,.38); p=np.array([.58,.06,.4]); v=np.zeros(3); c=[1,0,0]; h=[1,1]; target=p[:2]
        for _ in range(5): self.assertIsNone(t.step(p,v,c,h,target,'last_position'))
        for _ in range(4): self.assertIsNone(t.step(p,v,c,h,target,'rgbd'))
        self.assertEqual(t.step(p,v,c,h,target,'rgbd'),'sensor_place')
        self.assertEqual(t.step(None,None,None,None,None,'lost'),'tracking_lost')
    def test_advance_no_legacy_step(self):
        n=[]; env=NS(hand_target=np.zeros(3),workspace_low=np.full(3,-.005),workspace_high=np.full(3,.005),max_xyz_step_m=.01,gripper_open=1.,gripper_closed=0.,raw_env=NS(advance_one_policy_step=lambda:n.append(1)),step_count=0)
        advance(env,[1,-1,0,-.5]); np.testing.assert_allclose(env.hand_target,[.005,-.005,0]); self.assertEqual(env.gripper_target,.25); self.assertEqual(env.step_count,1); self.assertEqual(n,[1])
    def test_robot_reader_exact_layout(self):
        # No object attributes exist on this mock. Only proprioceptive values.
        data=NS(qpos=np.arange(9,dtype=float),qvel=np.arange(7,dtype=float)*.1)
        e=NS(data=data,model=object(),hand=1,jacp=np.ones((3,7)),jacr=np.zeros((3,7)),dof_ids=np.arange(7),qpos_ids=np.arange(7),q_cmd=np.arange(7)+.25,finger_qpos_ids=[7,8],gripper_open=1.,gripper_closed=0.,gripper_target=.5,step_count=3,max_episode_steps=600,_pose=lambda:(np.array([.5,0,.4]),np.eye(3)))
        with patch.dict('sys.modules',{'mujoco':NS(mj_jacBody=lambda *args:None)}): r,R=robot_measurement(e)
        self.assertEqual(r.shape,(30,)); np.testing.assert_allclose(r[:7],np.arange(7)); np.testing.assert_allclose(r[24:27],[2.1]*3); np.testing.assert_allclose(r[27:],[15,.5,.005]); self.assertEqual(r.dtype,np.float32)
    def test_online_loop_ignores_reset_truth_and_audit(self):
        def run(truth):
            e=NS(controller='dls',max_episode_steps=3,step_count=0,hand_target=np.zeros(3),data=NS(xpos=np.zeros((1,3)),qpos=np.zeros(7)),hand=0,q_cmd=np.zeros(7),qpos_ids=np.arange(7),finger_qpos_ids=[],controller_diagnostics=lambda:{})
            e.reset=lambda **kw:(np.full(46,truth),{'is_success':bool(truth)})
            class P:
                def __init__(self): self.rows=[]
                def online_decision(self):
                    self.rows.append({}); return (None,'sensor_place') if len(self.rows)==3 else (np.zeros(4,np.float32),None)
            p=P(); snap=dict(time_s=.04,cube_xyz=np.array([0.,0.,0.]),rise_mm=truth,horizontal_moved_mm=0.,xy_error_mm=0.,bottom_gap_mm=0.,table_contacts=1,left_contacts=0,right_contacts=0,speed_m_s=0.)
            def step(env,a): env.step_count+=1
            with patch('online_rollout_v62.advance',step),patch('online_rollout_v62.sample_physics',lambda env:snap),patch('online_rollout_v62.hold_final_target_for_one_second',lambda *args,**kwargs:[snap,snap]):
                result,_=evaluate_online(p,e,seed=0,offset=[0,0],rules=BenchmarkRules(),save_trace=False)
            return result['steps'],result['stop_reason'],[r['action_executed'] for r in p.rows]
        self.assertEqual(run(0),run(999)); self.assertEqual(run(0),(2,'sensor_place',[1,1,0]))

@unittest.skipUnless(importlib.util.find_spec('mujoco'),'native MuJoCo not installed')
class NativeTests(unittest.TestCase):
    def test_native_world_touch(self):
        import mujoco as mj
        from table_sensor_v62 import TableReader
        root=ET.fromstring('<mujoco><option timestep=".002"/><worldbody><geom name="table_top" type="box" pos="0 0 .1" size=".3 .3 .1"/><body pos="0 0 .225"><freejoint/><geom type="sphere" size=".025" mass=".08"/></body></worldbody></mujoco>')
        add_table_site(root); m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode')); d=mj.MjData(m); reader=TableReader(m)
        for _ in range(500): mj.mj_step(m,d)
        self.assertGreater(reader.read(d),.1)
        d.qpos[2]=.4; d.qvel[:]=0; mj.mj_forward(m,d); self.assertLess(reader.read(d),.05)
    def test_local_scene_compile(self):
        import mujoco as mj
        from table_sensor_v62 import derive_scene,TableReader
        from tactile_sensor import TouchReader
        if not Path('envs/dual_scene_core.py').exists(): self.skipTest('run from actual project root')
        if importlib.util.find_spec('robosuite') is None: self.skipTest('robosuite not installed')
        path,_=derive_scene(); m=mj.MjModel.from_xml_path(str(path)); TableReader(m); TouchReader(m); self.assertEqual(m.nu,8)

if __name__=='__main__': unittest.main()
