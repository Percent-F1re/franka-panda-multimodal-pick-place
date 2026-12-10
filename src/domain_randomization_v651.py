"""V6.5.1 test-time DR; original V3 scenario ranges and paired PRNG.
No simulator imports here. Only target displacement reaches the estimator.
"""
from contextlib import contextmanager
import numpy as np
from sensor_state_v62 import FusionTracker

# Source: original project robustness_scenarios.json / robustness_design.py.
# (mass bounds, friction bounds, object XY half-range m, target XY half-range m)
SCENARIOS = {
    'baseline': ((1.,1.), (1.,1.), .04, 0.),
    'mass_random': ((.6,1.4), (1.,1.), .04, 0.),
    'friction_random': ((1.,1.), (.5,1.5), .04, 0.),
    'object_position_wide': ((1.,1.), (1.,1.), .06, 0.),
    'target_position_random': ((1.,1.), (1.,1.), .04, .02),
    'combined_mild': ((.8,1.2), (.8,1.2), .05, .015),
    'combined_hard': ((.6,1.4), (.5,1.5), .06, .03),
}

def generate_design(seed, n, scenarios=tuple(SCENARIOS)):
    if not 1 <= n <= 1000 or not 0 <= seed <= 2**32-n:
        raise ValueError('Invalid seed/episodes')
    if not scenarios or len(set(scenarios)) != len(scenarios) or set(scenarios)-SCENARIOS.keys():
        raise ValueError('Invalid or duplicate scenarios')
    xy = np.random.default_rng(seed).uniform(-.04,.04,(n,2))
    def stream(k,shape):
        return np.random.default_rng(np.random.SeedSequence([seed,k])).uniform(-1.,1.,size=(n,)+shape)
    mu,fu,tu = stream(1051,()),stream(1052,()),stream(1053,(2,))
    def scale(u,b): return b[0]+.5*(u+1.)*(b[1]-b[0])
    out={}
    for s in scenarios:
        m,f,x,t=SCENARIOS[s]
        out[s]=[dict(scenario=s,index=i+1,seed=seed+i,xy_offset=(xy[i]*(x/.04)).tolist(),
                     mass_scale=float(scale(mu[i],m)),friction_scale=float(scale(fu[i],f)),
                     target_delta_xy=(tu[i]*t).tolist()) for i in range(n)]
    return out

class CommandedTargetTracker(FusionTracker):
    """Same frozen estimator; target displacement is an external task command."""
    def __init__(self, *args, target_delta_xy, **kwargs):
        super().__init__(*args,**kwargs)
        d=np.array(target_delta_xy,dtype=float,copy=True)
        if d.shape!=(2,) or not np.isfinite(d).all() or np.any(np.abs(d)>.05):
            raise ValueError('Invalid commanded target displacement')
        d.setflags(write=False)
        self._target_delta=d
    @property
    def target(self):
        p=super().target
        if p is None or not np.any(self._target_delta): return p
        return p+self._target_delta

class CaseResetMixin:
    """Bind exactly one reset to the design, without modifying evaluate_return.
    Constructor and SB3 setup resets run normally before any case is bound.
    """
    _case=None
    _case_used=False
    _case_audit=None
    @contextmanager
    def bind_case(self,case):
        if self._case is not None: raise RuntimeError('Nested case')
        self._case=case; self._case_used=False; self._case_audit=None
        try:
            yield
            if not self._case_used: raise RuntimeError('Case reset was not executed')
        finally:
            self._case=None
    def reset(self, *, seed=None, options=None):
        c=self._case
        if c is None: return super().reset(seed=seed,options=options)
        if self._case_used: raise RuntimeError('Unexpected second reset in one episode')
        opts=dict(options or {})
        if seed!=c['seed'] or set(opts)!={'xy_offset'} or not np.array_equal(opts['xy_offset'],c['xy_offset']):
            raise RuntimeError('Rollout reset does not match paired design')
        if c['scenario']!='baseline':
            opts.update(mass_scale=c['mass_scale'],friction_scale=c['friction_scale'],target_delta_xy=c['target_delta_xy'])
        elif c['mass_scale']!=1 or c['friction_scale']!=1 or np.any(c['target_delta_xy']):
            raise ValueError('Baseline must be nominal')
        obs,info=super().reset(seed=seed,options=opts)
        self._case_used=True
        # Simulator truth is used ONLY for checking experiment configuration / offline audit.
        expected=self.cube_start[:2]+np.array([0.,.06])+np.asarray(c['target_delta_xy'])
        if not np.allclose(self.target_xy,expected,rtol=0,atol=1e-10):
            raise RuntimeError('Physical target command was not applied')
        mass=float(self.model.body_mass[self.cube])
        if c['scenario']!='baseline':
            base=self._nominal_physics; ids=self._affected_friction_geom_ids
            if not (np.isclose(mass,base['cube_mass']*c['mass_scale'],rtol=1e-10,atol=1e-12)
                    and np.allclose(self.model.body_inertia[self.cube],base['cube_inertia']*c['mass_scale'],rtol=1e-10,atol=1e-12)
                    and np.allclose(self.model.geom_friction[ids],base['friction']*c['friction_scale'],rtol=1e-10,atol=1e-12)):
                raise RuntimeError('Physical randomization was not applied exactly')
        self._case_audit=dict(cube_mass_kg=mass,physical_target_x_m=float(self.target_xy[0]),physical_target_y_m=float(self.target_xy[1]),
                              physical_start_x_m=float(self.cube_start[0]),physical_start_y_m=float(self.cube_start[1]))
        return obs,info


def statistics(rows, scenarios, controllers):
    """Strict complete-pair analysis. Bonferroni per endpoint/contrast family."""
    from legacy_exact_rules import wilson_interval
    from math import comb
    groups={}; summary=[]; comparisons=[]
    def avg(g,k):
        vals=[float(r[k]) for r in g if r.get(k) is not None and np.isfinite(float(r[k]))]
        return float(np.mean(vals)) if vals else None
    endpoints=('unified_success','confirmed_and_audited','pick_place_return_success')
    for s in scenarios:
        for c in controllers:
            g=[r for r in rows if r['scenario']==s and r['controller']==c]
            if not g: continue
            ix={r['seed']:r for r in g}
            if len(ix)!=len(g): raise ValueError('Duplicate case')
            groups[s,c]=ix; n=len(g); k=sum(bool(r['unified_success']) for r in g)
            lo,hi=wilson_interval(k,n)
            q=dict(scenario=s,controller=c,n=n,successes=k,success_rate=k/n,ci_low=lo,ci_high=hi,
                   stop_reasons={v:sum(r['stop_reason']==v for r in g) for v in sorted({r['stop_reason'] for r in g})})
            for key in ('online_success','confirmed_and_audited','pick_place_return_success','home_success','return_reached','audit_complete','unified_lift','unified_transfer','overload_detected'):
                q[key+'_n']=sum(bool(r.get(key)) for r in g)
            q.update(overload_aborts=sum(r['stop_reason']=='table_overload' for r in g),
                     release_detected_n=sum(r.get('release_step') is not None for r in g),
                     false_online_n=sum(bool(r['online_success']) and not bool(r['unified_success']) for r in g),
                     physical_success_unconfirmed_n=sum(bool(r['unified_success']) and not bool(r['online_success']) for r in g),
                     mean_final_xy_error_mm=avg(g,'final_xy_error_mm'),mean_audited_xy_error_mm=avg([r for r in g if r['audit_complete']],'final_xy_error_mm'),
                     mean_peak_table_force_n=avg(g,'table_force_peak_n'),max_peak_table_force_n=max(r['table_force_peak_n'] for r in g),
                     mean_successful_home_error_mm=avg([r for r in g if r['home_success']],'final_home_error_mm'),
                     mean_successful_return_s=avg([r for r in g if r['home_success']],'return_duration_s'))
            summary.append(q)
    def compare(family,a,b,endpoint):
        x,y=groups[a],groups[b]
        if x.keys()!=y.keys(): raise ValueError('Unpaired cases')
        both=sum(bool(x[k][endpoint]) and bool(y[k][endpoint]) for k in x)
        gains=sum(not bool(x[k][endpoint]) and bool(y[k][endpoint]) for k in x)
        losses=sum(bool(x[k][endpoint]) and not bool(y[k][endpoint]) for k in x)
        n=gains+losses; p=min(1.,2*sum(comb(n,i) for i in range(min(gains,losses)+1))/2**n) if n else 1.
        comparisons.append(dict(family=family,endpoint=endpoint,base_scenario=a[0],base_controller=a[1],other_scenario=b[0],other_controller=b[1],n=len(x),both_success=both,both_failure=len(x)-both-gains-losses,gains=gains,losses=losses,delta_pp=100*(gains-losses)/len(x),mcnemar_p_raw=p))
    for e in endpoints:
        if 'baseline' in scenarios:
            for c in controllers:
                for s in scenarios:
                    if s!='baseline': compare('stress_vs_baseline',('baseline',c),(s,c),e)
        if set(controllers)=={'dls','osc'}:
            for s in scenarios: compare('controller',(s,'dls'),(s,'osc'),e)
    for r in comparisons:
        m=sum(q['family']==r['family'] and q['endpoint']==r['endpoint'] for q in comparisons)
        r['mcnemar_p_bonferroni']=min(1.,m*r['mcnemar_p_raw'])
    return summary,comparisons
