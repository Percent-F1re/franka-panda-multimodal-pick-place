"""V6.4 logic tests (no MuJoCo required). Native integration is a separate smoke run."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from legacy_exact_rules import BenchmarkRules
from online_rollout_v64 import CommonMonitor, ReleaseConfirmation, evaluate_episode
from eval_multimodal_v64 import PolicyV64, paired_comparisons, MODES, VISION
from online_rollout_v63 import hold_with_sensors

RULES=BenchmarkRules()

def frame(t=0., **kw):
    d=dict(time_s=t,source='rgbd',est_x=.58,est_y=.06,est_z=.4,
           est_vx=0.,est_vy=0.,est_vz=0.,target_x=.58,target_y=.06,
           est_lift=1,est_transfer=1,est_table=1,est_left=0,est_right=0,
           touch_left=0,touch_right=0,touch_table=1,table_force_n=.7848,
           left_force_n=0.,right_force_n=0.)
    d.update(kw); return d

def env_mock(controller):
    e=NS(controller=controller,max_episode_steps=3,step_count=0,control_dt=.04,
         hand_target=np.zeros(3),data=NS(time=0.,ctrl=np.arange(8,dtype=float),xpos=np.zeros((1,3)),qpos=np.zeros(7)),
         model=NS(opt=NS(timestep=.002)),hand=0,q_cmd=np.zeros(7),qpos_ids=np.arange(7),finger_qpos_ids=[],controller_diagnostics=lambda:{})
    e.n=0; e.osc_n=0; e.legacy_steps=0
    def step(): e.n+=1; e.data.time+=.002
    def osc(): e.osc_n+=1
    e.raw_env=NS(sim=NS(step=step)); e._osc_bridge=NS(hold_goal_substep=osc)
    obs=np.zeros(46,np.float32); info=dict(is_success=True,has_lifted=True,has_transferred=True)
    e.reset=lambda **kw:(obs,info)
    def legacy_step(a):
        e.legacy_steps+=1; e.data.time+=.04
        return obs,0.,e.legacy_steps==3,False,info
    e.step=legacy_step
    return e

def snap(e):
    return dict(time_s=e.data.time,cube_xyz=np.array([.58,.06,.4]),rise_mm=50.,horizontal_moved_mm=60.,xy_error_mm=0.,bottom_gap_mm=0.,table_contacts=1,left_contacts=0,right_contacts=0,speed_m_s=0.)

def mock_policy(e, mode, running_forces, hold_force=.78, finger_force=0.):
    p=NS(is_clean=mode.startswith('clean'),guarded=mode.endswith('_guarded'),rows=[],calls=0,
         force_limit_n=100.,force_consecutive=2,release_threshold_n=.01,track=NS(table_z=.38))
    def sample(**kw):
        row=frame(e.data.time,**kw); p.rows.append(row); p.calls+=1; return row
    def decision():
        i=p.calls; sample(table_force_n=running_forces[min(i,len(running_forces)-1)])
        return (None,'sensor_place') if i==3 else (np.zeros(4),None)
    def clean_decision(obs,terminal=False):
        i=p.calls; sample(table_force_n=running_forces[min(i,len(running_forces)-1)])
        return (None,None) if terminal else (np.zeros(4),None)
    p.online_decision=decision; p.clean_decision=clean_decision
    p.verification_sample=lambda:sample(table_force_n=hold_force,left_force_n=finger_force)
    return p

class Tests(unittest.TestCase):
    def test_monitor_mode_counts_without_stopping(self):
        a=CommonMonitor(100,2,False); b=CommonMonitor(100,2,True)
        vals=[110,99,100,120,130,0,101,102]
        self.assertTrue(all(a.step(v) is None for v in vals))
        stops=[b.step(v) for v in vals]
        self.assertEqual(stops,[None,None,None,'table_overload','table_overload',None,None,'table_overload'])
        self.assertEqual((a.overload_events,a.overload_samples,a.max_streak,a.peak),(2,6,3,130))
        self.assertEqual((a.overload_events,a.overload_samples),(b.overload_events,b.overload_samples))
    def test_invalid_sensor_aborts_both(self):
        for guard in (True,False):
            for force in (float('nan'),float('inf'),-1.):
                self.assertEqual(CommonMonitor(guarded=guard).step(force),'invalid_sensor')
    def test_release_accepts_small_finite_forces(self):
        c=ReleaseConfirmation(RULES,.38)
        for i in range(26): c.add(frame(i*.04,left_force_n=.009,right_force_n=.005,true_left=1))
        self.assertTrue(c.finish(True))
    def test_weak_contact_rejected_in_either_finger(self):
        for side in ('left','right'):
            c=ReleaseConfirmation(RULES,.38)
            for i in range(26): c.add(frame(i*.04,**{side+'_force_n':.01 if i==20 else 0.}))
            self.assertFalse(c.finish(True)); self.assertEqual(c.failures['weak_finger_contact'],1)
    def test_missing_force_rejected(self):
        c=ReleaseConfirmation(RULES,.38); row=frame(); del row['left_force_n']; c.add(row)
        self.assertFalse(c.finish(True)); self.assertEqual(c.failures['release_force_invalid'],1)
    def test_actor_contact_threshold_unchanged(self):
        from tactile_sensor import ContactDecoder
        self.assertEqual(ContactDecoder(.2,.1).step([.03,.02]).tolist(),[0.,0.])
        c=ReleaseConfirmation(RULES,.38); c.add(frame(left_force_n=.03)); self.assertEqual(c.failures['weak_finger_contact'],1)
    def test_all_modes_same_initial_terminal_and_hold_sampling(self):
        for controller in ('dls','osc'):
            for mode in MODES:
                e=env_mock(controller); p=mock_policy(e,mode,[.78]*4)
                with patch('online_rollout_v64.advance',lambda env,a:setattr(env.data,'time',env.data.time+.04)),patch('online_rollout_v64.sample_physics',snap),patch('online_rollout_v63.sample_physics',snap):
                    result,_=evaluate_episode(p,e,seed=1,offset=[0,0],rules=RULES,save_trace=True)
                self.assertEqual((result['steps'],result['running_sensor_samples'],result['post_hold_samples'],e.n),(3,4,25,500))
                self.assertEqual(e.legacy_steps,3 if p.is_clean else 0)
                self.assertEqual(e.osc_n,500 if controller=='osc' else 0)
                self.assertTrue(result['audit_complete']); self.assertEqual(p.calls,29)
                self.assertEqual(result['online_success'],None if p.is_clean else True)
    def test_guard_matched_running_abort_and_monitor_continuation(self):
        for mode in MODES:
            e=env_mock('dls'); p=mock_policy(e,mode,[120,120,0,0])
            with patch('online_rollout_v64.advance',lambda env,a:setattr(env.data,'time',env.data.time+.04)),patch('online_rollout_v64.sample_physics',snap),patch('online_rollout_v63.sample_physics',snap):
                r,_=evaluate_episode(p,e,seed=1,offset=[0,0],rules=RULES,save_trace=False)
            self.assertTrue(r['overload_detected'])
            self.assertEqual(r['audit_complete'],not p.guarded)
            if p.guarded:
                self.assertEqual((r['steps'],r['stop_reason'],e.n),(1,'table_overload',0))
                self.assertIsNone(r['physical_audit_success']); self.assertFalse(r['unified_success'])
    def test_guard_matched_hold_abort(self):
        for mode in MODES:
            e=env_mock('osc'); p=mock_policy(e,mode,[0]*4,hold_force=120.)
            with patch('online_rollout_v64.advance',lambda env,a:setattr(env.data,'time',env.data.time+.04)),patch('online_rollout_v64.sample_physics',snap),patch('online_rollout_v63.sample_physics',snap):
                r,_=evaluate_episode(p,e,seed=1,offset=[0,0],rules=RULES,save_trace=False)
            self.assertEqual(e.n,40 if p.guarded else 500)
            self.assertEqual(r['audit_complete'],not p.guarded)
            if p.guarded: self.assertEqual(r['stop_reason'],'table_overload')
    def test_confirmation_does_not_add_second_hold(self):
        e=env_mock('dls'); p=mock_policy(e,'multimodal_full',[0]*4,finger_force=.02)
        with patch('online_rollout_v64.advance',lambda env,a:setattr(env.data,'time',env.data.time+.04)),patch('online_rollout_v64.sample_physics',snap),patch('online_rollout_v63.sample_physics',snap):
            r,_=evaluate_episode(p,e,seed=1,offset=[0,0],rules=RULES,save_trace=False)
        self.assertTrue(r['candidate_success']); self.assertFalse(r['online_success']); self.assertTrue(r['audit_complete']); self.assertEqual(e.n,500)
        self.assertEqual(r['verification_failures']['weak_finger_contact'],25)
    def test_clean_terminal_does_not_call_actor(self):
        p=PolicyV64.__new__(PolicyV64)
        p.online_sense=lambda:(frame(),[0,0],True)
        p.model=NS(predict=lambda *a,**kw:self.fail('Actor called at terminal'))
        p.log_truth=lambda row,obs:None
        self.assertEqual(p.clean_decision(np.zeros(46),True),(None,None))
    def test_pairing_and_holm(self):
        rows=[dict(controller=c,condition=m,seed=s,unified_success=(m!='clean_guarded'),confirmed_and_audited=(m in VISION)) for c in ('dls','osc') for m in MODES for s in range(4)]
        results=paired_comparisons(rows,['dls','osc']); self.assertEqual(len(results),16)
        self.assertTrue(all(x['mcnemar_p_raw']<=x['mcnemar_p_holm']<=1 for x in results))
        target=next(x for x in results if x['base_mode']=='clean_guarded' and x['other_mode']=='multimodal_guarded')
        self.assertEqual((target['gains'],target['losses'],target['delta_pp']),(4,0,100))
        with self.assertRaises(ValueError): paired_comparisons(rows[1:],['dls','osc'])

if __name__=='__main__': unittest.main()
