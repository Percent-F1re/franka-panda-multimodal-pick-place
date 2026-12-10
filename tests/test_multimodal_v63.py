import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from legacy_exact_rules import BenchmarkRules
from online_rollout_v63 import ForceMonitor,Confirmation,hold_with_sensors,evaluate_online
from eval_multimodal_v63 import PolicyV63

RULES=BenchmarkRules()

def frame(t=0.,**kw):
    d=dict(time_s=t,source='rgbd',est_x=.58,est_y=.06,est_z=.4,est_vx=0.,est_vy=0.,est_vz=0.,target_x=.58,target_y=.06,est_lift=1,est_transfer=1,est_table=1,est_left=0,est_right=0,touch_left=0,touch_right=0,touch_table=1,table_force_n=.7848)
    d.update(kw); return d

def env_mock(controller='dls'):
    e=NS(controller=controller,max_episode_steps=3,step_count=0,control_dt=.04,hand_target=np.zeros(3),data=NS(time=0.,ctrl=np.arange(8,dtype=float),xpos=np.zeros((1,3)),qpos=np.zeros(7)),model=NS(opt=NS(timestep=.002)),hand=0,q_cmd=np.zeros(7),qpos_ids=np.arange(7),finger_qpos_ids=[],controller_diagnostics=lambda:{})
    e.n=0; e.osc_n=0
    def step(): e.n+=1; e.data.time+=.002
    def osc(): e.osc_n+=1
    e.raw_env=NS(sim=NS(step=step)); e._osc_bridge=NS(hold_goal_substep=osc)
    e.reset=lambda **kw:(np.full(46,999.),{'is_success':True})
    return e

def snap(e):
    return dict(time_s=e.data.time,cube_xyz=np.array([.58,.06,.4]),rise_mm=50.,horizontal_moved_mm=60.,xy_error_mm=0.,bottom_gap_mm=0.,table_contacts=1,left_contacts=0,right_contacts=0,speed_m_s=0.)

class Tests(unittest.TestCase):
    def test_force_streak(self):
        m=ForceMonitor(100,2)
        for x in (101,99,100): self.assertIsNone(m.step(x))
        self.assertEqual(m.step(110),'table_overload'); self.assertEqual(m.peak,110)
        self.assertEqual(m.step(float('nan')),'invalid_sensor')
    def test_confirmation_fresh_stable(self):
        c=Confirmation(RULES,.38)
        for i in range(26): c.add(frame(i*.04,true_left=999,true_table=0))
        self.assertTrue(c.finish(True))
    def test_confirmation_recontact(self):
        c=Confirmation(RULES,.38)
        for i in range(26): c.add(frame(i*.04,touch_left=int(i==24)))
        self.assertFalse(c.finish(True)); self.assertEqual(c.failures['finger_contact'],1)
    def test_confirmation_stale_and_drift(self):
        c=Confirmation(RULES,.38)
        for i in range(26): c.add(frame(i*.04,source='last_position' if i==8 else 'rgbd',est_x=.58+(.015 if i>=20 else 0)))
        self.assertFalse(c.finish(True)); self.assertEqual(c.failures['tracking_not_fresh'],1); self.assertEqual(c.failures['drift'],1)
    def test_hold_exact_substeps_both(self):
        for ctrl in ('dls','osc'):
            e=env_mock(ctrl); c=Confirmation(RULES,.38); c.add(frame())
            p=NS(verification_sample=lambda:frame(e.data.time))
            with patch('online_rollout_v63.sample_physics',snap):
                samples,complete,reason,count=hold_with_sensors(e,p,RULES,ForceMonitor(),c)
            self.assertEqual((len(samples),e.n,count),(500,500,25)); self.assertTrue(complete); self.assertIsNone(reason); self.assertTrue(c.finish(complete)); self.assertEqual(e.osc_n,500 if ctrl=='osc' else 0)
    def test_hold_abort_no_extra_steps(self):
        e=env_mock(); p=NS(verification_sample=lambda:frame(e.data.time,table_force_n=120.))
        with patch('online_rollout_v63.sample_physics',snap):
            samples,complete,reason,count=hold_with_sensors(e,p,RULES,ForceMonitor())
        self.assertEqual((len(samples),count,reason),(40,2,'table_overload')); self.assertFalse(complete)
    def test_verification_does_not_call_actor_or_stopper(self):
        p=PolicyV63.__new__(PolicyV63); p.calls=0; p.rows=[]
        p.online_sense=lambda: (frame(),[0,0],True)
        p.fusion=lambda row,t,s,**kw: self.assertEqual(kw,{'measure_only':True})
        p.log_truth=lambda row:p.rows.append(row)
        self.assertEqual(p.verification_sample()['action_source'],'held_target')
    def test_running_abort_is_not_full_audit(self):
        e=env_mock(); p=NS(rows=[],calls=0,force_limit_n=100,force_consecutive=2,track=NS(table_z=.38))
        def decision():
            p.rows.append(frame(e.data.time,table_force_n=120)); p.calls+=1; return np.zeros(4),None
        p.online_decision=decision
        with patch('online_rollout_v63.advance',lambda env,a:setattr(env.data,'time',env.data.time+.04)),patch('online_rollout_v63.sample_physics',snap):
            result,_=evaluate_online(p,e,seed=0,offset=[0,0],rules=RULES,save_trace=False)
        self.assertEqual(result['steps'],1); self.assertEqual(result['stop_reason'],'table_overload'); self.assertFalse(result['audit_complete']); self.assertIsNone(result['physical_audit_success']); self.assertFalse(result['unified_success']); self.assertEqual(e.n,0)
    def test_candidate_confirmation_separate_from_audit(self):
        e=env_mock(); p=NS(rows=[],calls=0,force_limit_n=100,force_consecutive=2,track=NS(table_z=.38))
        def decision():
            p.rows.append(frame(e.data.time)); p.calls+=1; return None,'sensor_place'
        def verify():
            r=frame(e.data.time,touch_right=int(e.n==480)); p.rows.append(r); p.calls+=1; return r
        p.online_decision=decision;p.verification_sample=verify
        with patch('online_rollout_v63.sample_physics',snap):
            result,_=evaluate_online(p,e,seed=0,offset=[0,0],rules=RULES,save_trace=False)
        self.assertTrue(result['candidate_success']); self.assertFalse(result['online_success']); self.assertTrue(result['audit_complete']); self.assertEqual(result['stop_reason'],'verification_failed'); self.assertEqual(e.n,500); self.assertEqual(p.calls,26)

if __name__=='__main__': unittest.main()
