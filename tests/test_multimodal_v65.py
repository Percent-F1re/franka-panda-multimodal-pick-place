import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from return_supervisor_v65 import ReturnSettings,ReleaseGate,ReturnPath,descent_check
from online_rollout_v65 import rebase,advance_return,evaluate_return,HomeConfirmation
from legacy_exact_rules import BenchmarkRules
from eval_multimodal_v65 import choose_offsets

S=ReturnSettings(); R=BenchmarkRules()
def frame(**kw):
    d=dict(source='rgbd',est_x=.6,est_y=.06,est_z=.4,est_vx=0.,est_vy=0.,est_vz=0.,target_x=.6,target_y=.06,est_lift=1,est_transfer=1,est_table=1,est_left=0,est_right=0,touch_table=1,touch_left=0,touch_right=0,table_force_n=.785,left_force_n=0.,right_force_n=0.,time_s=0.)
    d.update(kw); return d
def robot(p=(.6,.06,.5)):
    r=np.zeros(30,np.float32); r[21:24]=p; r[27:29]=[.06,.9]; return r

class Tests(unittest.TestCase):
    def test_release_two_samples_and_truth_ignored(self):
        g=ReleaseGate(S,.38,R); self.assertFalse(g.update(frame(true_left=1),robot())); self.assertTrue(g.update(frame(true_left=1,true_table=0),robot()))
    def test_release_rejects_incomplete_and_resets(self):
        for k,v in [('source','last_position'),('est_lift',0),('est_transfer',0),('est_table',0),('est_left',1),('est_right',1),('est_x',.7),('est_vz',.4)]:
            g=ReleaseGate(S,.38,R); g.update(frame(),robot()); self.assertFalse(g.update(frame(**{k:v}),robot())); self.assertEqual(g.streak,0)
    def test_opening_and_command_required(self):
        for idx,val in [(27,.04),(28,.5)]:
            g=ReleaseGate(S,.38,R); r=robot(); r[idx]=val; self.assertFalse(g.update(frame(),r)); self.assertEqual(g.streak,0)
    def test_vertical_before_horizontal(self):
        p=ReturnPath([.4,0,.6],[.6,.06,.5],[0,-1,0],[1,1,1],S,.04)
        for _ in range(100):
            target=p.next([.6,.06,.5],[0,0,0]); self.assertEqual(p.phase,'retreat'); np.testing.assert_allclose(target[:2],[.6,.06]); self.assertLessEqual(target[2],.515000001)
    def test_path_converges_and_bounded(self):
        pos=np.array([.6,.06,.5]); p=ReturnPath([.4,0,.55],pos,[0,-1,0],[1,1,1],S,.04); phases=set()
        for _ in range(500):
            target=p.next(pos,np.zeros(3)); phases.add(p.phase)
            if p.done: break
            self.assertLessEqual(np.linalg.norm(target-pos),S.max_reference_lead_m+1e-9); pos=target
        self.assertTrue(p.done); self.assertEqual(phases,{'retreat','return_xy','return_home','home_reached'}); self.assertLessEqual(np.linalg.norm(pos-p.home),S.home_tol_m)
    def test_unreachable_rejected(self):
        with self.assertRaises(ValueError): ReturnPath([.4,0,.55],[.6,.06,.5],[0,-1,0],[1,1,.55],S,.04)
    def test_near_xy_high_home_allowed(self):
        row=frame(true_left=1,true_table=0)
        reason,diag=descent_check(row,[.6,0,.65],[.6,0,.648],[.6,0,.61777],.38,S)
        self.assertIsNone(reason); self.assertGreater(diag['descent_object_clearance_mm'],20.)
        self.assertGreater(diag['descent_table_clearance_mm'],20.)
    def test_low_home_object_rejected(self):
        reason,_=descent_check(frame(),[.6,.06,.65],[.6,.06,.648],[.6,.06,.55],.38,S)
        self.assertEqual(reason,'home_descent_object_clearance')
    def test_low_home_table_rejected(self):
        reason,_=descent_check(frame(),[.2,0,.65],[.2,0,.648],[.2,0,.50],.38,S)
        self.assertEqual(reason,'home_descent_table_clearance')
    def test_segment_interior_checked(self):
        # Endpoints have clearance, but the segment passes close to the cube.
        reason,_=descent_check(frame(est_z=.55),[.35,.06,.60],[.85,.06,.60],[.85,.06,.60],.38,S)
        self.assertEqual(reason,'home_descent_object_clearance')
    def test_descent_requires_fresh_valid_geometry(self):
        for row,expected in [(frame(source='last_position'),'home_descent_no_fresh_rgbd'),(frame(est_z=float('nan')),'home_descent_invalid_geometry')]:
            reason,_=descent_check(row,[.6,0,.65],[.6,0,.648],[.6,0,.61777],.38,S)
            self.assertEqual(reason,expected)
    def test_rebase_both_no_teleport(self):
        for ctrl in ('dls','osc'):
            e=NS(controller=ctrl,qlo=np.full(7,-1),qhi=np.ones(7),q_cmd=np.ones(7),hand_target=np.ones(3),gripper_open=255.,_osc_bridge=NS(last_goal_step=9),data=NS(qpos=np.arange(7.),ctrl=np.arange(8.)))
            r=robot(); old=e.data.qpos.copy(); oldctrl=e.data.ctrl.copy(); rebase(e,r)
            np.testing.assert_array_equal(e.q_cmd,r[:7]); np.testing.assert_array_equal(e.data.qpos,old); np.testing.assert_array_equal(e.data.ctrl,oldctrl); self.assertEqual(e.gripper_target,255.)
            if ctrl=='osc': self.assertIsNone(e._osc_bridge.last_goal_step)
    def test_home_confirmation_rejects_moving_home(self):
        c=HomeConfirmation(R,.38,.01,np.zeros(3),S)
        for i in range(26): c.add(frame(time_s=i*.04,home_ok=i!=12))
        self.assertFalse(c.finish(True)); self.assertEqual(c.failures['home_not_stable'],1)
    def test_reference_seed_requires_offsets(self):
        with self.assertRaises(ValueError): choose_offsets(NS(reference=None,seeds='660073',seed=1,episodes=5))
    def test_loop_handover_and_guard(self):
        # Fake sensor/robot states: no simulation dependency. Actual state follows return target instantly.
        for overload,blocked in ((False,False),(True,False),(False,True)):
            state=NS(p=np.array([.6,0,.55 if blocked else .61777]),time=0.,calls=0,actor_calls=0,advanced=0)
            e=NS(controller='dls',control_dt=.04,max_episode_steps=600,workspace_low=np.array([0,-1,0]),workspace_high=np.array([1,1,1]),qlo=np.full(7,-2.),qhi=np.full(7,2.),q_cmd=np.zeros(7),hand_target=state.p.copy(),gripper_open=255.,step_count=0,hand=0,qpos_ids=np.arange(7),data=NS(xpos=np.array([state.p]),qpos=np.zeros(7)),reset=lambda **kw:None,controller_diagnostics=lambda:{})
            def move(target):
                state.p=np.asarray(target).copy(); e.data.xpos[0]=state.p; e.hand_target=state.p.copy(); state.time+=.04; state.advanced+=1
            e.raw_env=NS(advance_one_policy_step=lambda:move(e.hand_target))
            def pred(*a,**kw): state.actor_calls+=1; return np.zeros(4,np.float32),None
            def sense(): return frame(time_s=state.time,est_lift=int(state.advanced>0),est_transfer=int(state.advanced>0),table_force_n=120. if overload and state.advanced>=2 else .785),[0,0],True
            pol=NS(track=NS(table_z=.38,target=np.array([.6,.06]),observation=lambda *a:np.zeros(46)),stopper=NS(step=lambda *a:None),force_limit_n=100.,force_consecutive=2,guarded=True,release_threshold_n=.01,rows=[],model=NS(predict=pred),online_sense=sense,fusion=lambda *a,**kw:None)
            pol.log_truth=lambda row:pol.rows.append(row)
            pol.verification_sample=lambda:frame(time_s=state.time)
            def snap(env): return dict(time_s=state.time,cube_xyz=np.array([.6,.06,.4]),rise_mm=0.,horizontal_moved_mm=60.,xy_error_mm=0.,bottom_gap_mm=0.,table_contacts=1,left_contacts=0,right_contacts=0,speed_m_s=0.)
            def hold(env,policy,rules,monitor,confirmation):
                post=[]
                for _ in range(25):
                    state.time+=.04; row=policy.verification_sample(); row['phase']='verification'; pol.rows.append(row); confirmation.add(row); post.append(snap(env))
                return post,True,None,25
            with patch('online_rollout_v65.robot_measurement',lambda e:(robot(state.p),np.eye(3))),patch('online_rollout_v65.advance',lambda e,a:move([.6,.06,.5])),patch('online_rollout_v65.sample_physics',snap),patch('online_rollout_v65.hold_with_sensors',hold):
                res,_=evaluate_return(pol,e,seed=1,offset=[0,0],rules=R,settings=S)
            self.assertEqual(state.actor_calls,2); self.assertEqual(res['release_step'],2)
            if overload: self.assertEqual(res['stop_reason'],'table_overload'); self.assertFalse(res['audit_complete'])
            elif blocked:
                self.assertEqual(res['stop_reason'],'home_descent_object_clearance')
                self.assertGreater(res['return_steps'],0); self.assertGreater(res['descent_checks'],0)
                self.assertFalse(res['audit_complete']); self.assertFalse(res['home_success'])
                self.assertGreaterEqual(state.p[2],.575)
                self.assertEqual(pol.rows[-1]['action_executed'],0)
            else:
                self.assertTrue(res['home_success']); self.assertTrue(res['online_success']); self.assertEqual(res['post_hold_samples'],25)
                self.assertGreater(res['descent_checks'],0)

if __name__=='__main__': unittest.main()
