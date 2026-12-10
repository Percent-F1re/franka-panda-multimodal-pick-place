import csv,io,json,unittest
from types import SimpleNamespace as NS
import numpy as np
from domain_randomization_v651 import SCENARIOS,generate_design,CommandedTargetTracker,CaseResetMixin,statistics
from sensor_state_v62 import FusionTracker
from eval_domain_randomization_v651 import baseline_check
from return_supervisor_v65 import ReleaseGate,ReturnSettings
from legacy_exact_rules import BenchmarkRules

class FakeEnv:
    def __init__(self):
        self.cube=0; self.cube_start=np.array([.6,.01,.4]); self._affected_friction_geom_ids=np.array([0,1]);
        self._nominal_physics=dict(cube_mass=.08,cube_inertia=np.array([1.,2.,3.]),friction=np.array([[1.,.01,.001],[2.,.02,.002]]))
        self.model=NS(body_mass=np.array([.08]),body_inertia=np.zeros((1,3)),geom_friction=np.zeros((2,3)))
    def reset(self,*,seed=None,options=None):
        self.options=options or {}; m=self.options.get('mass_scale',1.); f=self.options.get('friction_scale',1.)
        self.model.body_mass[0]=.08*m; self.model.body_inertia[0]=self._nominal_physics['cube_inertia']*m; self.model.geom_friction[:]=self._nominal_physics['friction']*f
        self.target_xy=self.cube_start[:2]+[0.,.06]+self.options.get('target_delta_xy',[0.,0.]); return np.zeros(46),{}
class E(CaseResetMixin,FakeEnv): pass

def rollout(c):
    e=E()
    with e.bind_case(c): e.reset(seed=c['seed'],options={'xy_offset':np.array(c['xy_offset'])})
    return e

class Tests(unittest.TestCase):
    def test_original_baseline_prng(self):
        d=generate_design(42000,100)
        np.testing.assert_array_equal([c['xy_offset'] for c in d['baseline']],np.random.default_rng(42000).uniform(-.04,.04,(100,2)))
    def test_full_design_ranges_and_count(self):
        d=generate_design(690000,100); self.assertEqual(sum(map(len,d.values()))*2,1400)
        for s,g in d.items():
            m,f,x,t=SCENARIOS[s]
            for c in g:
                self.assertTrue(m[0]<=c['mass_scale']<=m[1]); self.assertTrue(f[0]<=c['friction_scale']<=f[1]); self.assertLessEqual(max(map(abs,c['xy_offset'])),x); self.assertLessEqual(max(map(abs,c['target_delta_xy'])),t)
    def test_stream_pairing_order_and_prefix(self):
        d=generate_design(123,100); q=generate_design(123,5,('combined_hard','baseline'))
        self.assertEqual(q['baseline'],d['baseline'][:5]); self.assertEqual(q['combined_hard'],d['combined_hard'][:5])
        for i in range(100):
            self.assertEqual(d['mass_random'][i]['mass_scale'],d['combined_hard'][i]['mass_scale']); self.assertEqual(d['friction_random'][i]['friction_scale'],d['combined_hard'][i]['friction_scale']); np.testing.assert_allclose(d['object_position_wide'][i]['xy_offset'],np.array(d['baseline'][i]['xy_offset'])*1.5)
    def test_nominal_estimator_bit_identical(self):
        x=FusionTracker(.04,.38); y=CommandedTargetTracker(.04,.38,target_delta_xy=[0.,0.]); self.assertIsNone(y.target)
        x.start=y.start=np.array([.61,.02,.4]); r=np.zeros(30,np.float32); v=np.zeros(3); c=np.array([1.,0.,0.]); h=np.ones(2)
        np.testing.assert_array_equal(x.target,y.target); np.testing.assert_array_equal(x.observation(r,x.start,v,c,h),y.observation(r,y.start,v,c,h))
    def test_target_command_actor_indices(self):
        d=[.012,-.018]; t=CommandedTargetTracker(.04,.38,target_delta_xy=d); d[0]=99.; t.start=np.array([.6,.02,.4]); p=np.array([.605,.05,.4]); r=np.zeros(30,np.float32)
        np.testing.assert_allclose(t.target,[.612,.062]); y=t.observation(r,p,np.zeros(3),[1,0,0],[1,1]); self.assertEqual(y.shape,(46,)); np.testing.assert_allclose(y[36:38],[.007,.012],atol=1e-8)
    def test_invalid_target_rejected(self):
        for d in ([.1,0],[np.nan,0],[0]):
            with self.assertRaises(ValueError): CommandedTargetTracker(.04,.38,target_delta_xy=d)
    def test_baseline_does_not_inject_physics(self):
        c=generate_design(1,1)['baseline'][0]; e=rollout(c); self.assertEqual(set(e.options),{'xy_offset'}); self.assertEqual(e._case_audit['cube_mass_kg'],.08)
    def test_reset_injects_and_reuses_without_accumulation(self):
        c,d=generate_design(1,2)['combined_hard']; e=rollout(c)
        with e.bind_case(d): e.reset(seed=d['seed'],options={'xy_offset':d['xy_offset']})
        self.assertAlmostEqual(e._case_audit['cube_mass_kg'],.08*d['mass_scale']); self.assertAlmostEqual(e._case_audit['physical_target_y_m'],.07+d['target_delta_xy'][1])
    def test_wrong_or_second_reset_fails(self):
        c=generate_design(1,1)['combined_hard'][0]; e=E()
        with self.assertRaises(RuntimeError):
            with e.bind_case(c): e.reset(seed=99,options={'xy_offset':c['xy_offset']})
        with self.assertRaises(RuntimeError):
            with e.bind_case(c):
                for _ in range(2): e.reset(seed=c['seed'],options={'xy_offset':c['xy_offset']})
        self.assertIsNone(e._case)
    def test_no_reset_fails(self):
        with self.assertRaises(RuntimeError):
            with E().bind_case(generate_design(1,1)['baseline'][0]): pass
    def test_statistics_denominator_and_pairing(self):
        rows=[]
        for s in ('baseline','mass_random'):
            for c in ('dls','osc'):
                for i in range(3):
                    ok=(i!=0 or s=='mass_random'); rows.append(dict(scenario=s,controller=c,seed=i,unified_success=ok,confirmed_and_audited=ok,pick_place_return_success=ok,online_success=ok,home_success=ok,audit_complete=ok,stop_reason='confirmed_success' if ok else 'table_overload',table_force_peak_n=1.))
        a,b=statistics(rows,['baseline','mass_random'],['dls','osc']); self.assertEqual(len(a),4); self.assertEqual(len(b),12); self.assertEqual(a[0]['successes'],2); self.assertEqual(b[0]['gains'],1); self.assertEqual(b[0]['n'],3)
        with self.assertRaises(ValueError): statistics(rows[:-1],['baseline','mass_random'],['dls','osc'])
    def test_baseline_reference_check(self):
        d=generate_design(10,1,['baseline']); c=d['baseline'][0]; row=dict(scenario='baseline',controller='dls',seed=10,unified_success=True,online_success=True,home_success=True,stop_reason='confirmed_success',actor_steps=80,return_steps=100,final_xy_error_mm=2.,table_force_peak_n=5.,final_home_error_mm=1.)
        def csvtext(rows):
            f=io.StringIO(); w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows); return f.getvalue()
        files={'offsets.csv':csvtext([dict(seed=10,offset_x_m=c['xy_offset'][0],offset_y_m=c['xy_offset'][1])]),'episodes.csv':csvtext([dict(condition='v65_return',**row)])}
        self.assertTrue(baseline_check(files.__getitem__,[row],d)['all_match']); row['actor_steps']=81; self.assertFalse(baseline_check(files.__getitem__,[row],d)['all_match'])

if __name__=='__main__': unittest.main()
