"""V6.4 final paired experiment: four modes, identical force supervisor sampling."""
import argparse,inspect,os,platform
from pathlib import Path
import numpy as np
from tactile_sensor import TouchReader,ContactDecoder
from table_sensor_v62 import derive_scene,TableReader,SupportDecoder
from online_rollout_v64 import evaluate_episode,CommonMonitor
from eval_multimodal_v63 import PolicyV63
from eval_multimodal_sac import confusion
from eval_rgbd_sac import js,csvout,sha,paired,metrics
from rgbd_geometry import RGBDCameraRig

MODES=('clean','multimodal_full','clean_guarded','multimodal_guarded')
VISION=('multimodal_full','multimodal_guarded')

class PolicyV64(PolicyV63):
    def __init__(self,model,env,mode,rig,a,finger,table,table_z):
        self.is_clean=mode in ('clean','clean_guarded')
        self.guarded=mode.endswith('_guarded')
        self.release_threshold_n=a.release_contact_threshold_n
        super().__init__(model,env,'clean' if self.is_clean else 'multimodal_full',rig,a,finger,table,table_z)

    def clean_decision(self,obs,terminal=False):
        row,touch,support=self.online_sense()
        if touch is None: return None,'invalid_sensor'
        action=None
        if not terminal:
            action,_=self.model.predict(obs,deterministic=True)
            action=np.asarray(action,np.float32)
            if action.shape!=(4,) or not np.isfinite(action).all(): raise ValueError('Invalid action')
            row.update(actor_table=int(obs[43]),actor_left=int(obs[44]),actor_right=int(obs[45]),action_source='actor')
        else:
            row['action_source']='stop'
        self.log_truth(row,obs)
        return action,None

    def verification_sample(self):
        if not self.is_clean: return super().verification_sample()
        row,touch,support=self.online_sense()
        if touch is None: return row
        row['action_source']='held_target'
        self.log_truth(row)
        return row


def paired_comparisons(rows,ctrls):
    """Predefined contrasts, Holm correction separately within each family."""
    out=[]
    def values(ctrl,mode,endpoint):
        group=[r for r in rows if r['controller']==ctrl and r['condition']==mode]
        result={r['seed']:bool(r[endpoint]) for r in group}
        if not group or len(result)!=len(group): raise ValueError('Empty/duplicate group')
        return result
    def compare(family,c0,m0,c1,m1,endpoint='unified_success'):
        a,b=values(c0,m0,endpoint),values(c1,m1,endpoint)
        stat=paired(a,b)
        out.append(dict(family=family,base_controller=c0,base_mode=m0,other_controller=c1,other_mode=m1,endpoint=endpoint,n=len(a),base_successes=sum(a.values()),other_successes=sum(b.values()),both_success=sum(a[k] and b[k] for k in a),both_failure=sum(not a[k] and not b[k] for k in a),**stat))
    for c in ctrls:
        compare('observation',c,'clean',c,'multimodal_full')
        compare('observation',c,'clean_guarded',c,'multimodal_guarded')
        compare('guard',c,'clean',c,'clean_guarded')
        compare('guard',c,'multimodal_full',c,'multimodal_guarded')
        compare('guard_confirmed',c,'multimodal_full',c,'multimodal_guarded','confirmed_and_audited')
    if len(ctrls)==2:
        for m in MODES: compare('controller','dls',m,'osc',m)
        for m in VISION: compare('controller_confirmed','dls',m,'osc',m,'confirmed_and_audited')
    for family in {r['family'] for r in out}:
        ranked=sorted([r for r in out if r['family']==family],key=lambda r:r['mcnemar_p_raw'])
        last=0.
        for i,r in enumerate(ranked):
            last=max(last,min(1.,(len(ranked)-i)*r['mcnemar_p_raw']))
            r['mcnemar_p_holm']=last
    return out

def summary_group(group,pred,base):
    other={r['seed']:bool(r['unified_success']) for r in group}; n=len(other); count=sum(other.values())
    from legacy_exact_rules import wilson_interval
    lo,hi=wilson_interval(count,n)
    q=dict(controller=group[0]['controller'],condition=group[0]['condition'],n=n,successes=count,success_rate=count/n,ci_low=lo,ci_high=hi,**paired(base,other))
    for k in ('unified_lift','unified_transfer','xy_ok','z_ok','table_contact_ok','speed_ok','drift_ok','fingers_released_ok'):
        vals=[r[k] for r in group if r[k] is not None]
        q[k+'_rate']=float(np.mean(vals)) if vals else None
        q[k+'_n']=len(vals)
    valid=[r for r in group if r.get('audit_complete',True)]
    q['final_xy_mean_mm']=float(np.mean([r['final_xy_error_mm'] for r in valid])) if valid else None
    q['audit_complete_n']=len(valid)
    q['audit_incomplete_n']=n-len(valid)
    q['audited_success_rate']=float(np.mean([r['unified_success'] for r in valid])) if valid else None
    running=[r for r in pred if r.get('phase','running')=='running']
    verification=[r for r in pred if r.get('phase')=='verification']
    q['contact_metrics']={s:{'sensor':confusion(running,'true_'+s,'touch_'+s),'actor':confusion([r for r in running if r.get('action_executed',1)],'true_'+s,'actor_'+s)} for s in ('table','left','right')}
    if running and all('detected' in r for r in running): q['perception']=metrics(running)
    if verification:
        q['verification_contact_metrics']={s:confusion(verification,'true_'+s,'touch_'+s) for s in ('table','left','right')}
        q['release_contact_metrics']={s:confusion(verification,'true_'+s,'release_contact_'+s) for s in ('left','right')}
    if group[0]['condition'] in VISION:
        q['stop_counts']={x:sum(r['stop_reason']==x for r in group) for x in ('confirmed_success','verification_failed','tracking_lost','time_limit','table_overload','invalid_sensor')}
        q['online_success_rate']=float(np.mean([r['online_success'] for r in group]))
        q['false_online_successes']=sum(r['online_success'] and not r['unified_success'] for r in group)
        q['false_online_failures']=sum(not r['online_success'] and r['unified_success'] for r in group)
        q['candidate_successes']=sum(r['candidate_success'] for r in group)
        q['confirmed_and_audited_successes']=sum(r['online_success'] and r['unified_success'] for r in group)
        q['confirmed_and_audited_rate']=q['confirmed_and_audited_successes']/n
        q['confirmed_and_audited_vs_clean']=paired(base,{r['seed']:bool(r['online_success'] and r['unified_success']) for r in group})
    q['comparison_baseline']='clean_guarded' if group[0]['guard_enabled'] else 'clean'
    q.update(guard_enabled=group[0]['guard_enabled'], overload_episodes=sum(r['overload_detected'] for r in group), overload_aborts=sum(r['stop_reason']=='table_overload' for r in group), invalid_sensor_aborts=sum(r['stop_reason']=='invalid_sensor' for r in group), mean_peak_table_force_n=float(np.mean([r['table_force_peak_n'] for r in group])), median_peak_table_force_n=float(np.median([r['table_force_peak_n'] for r in group])), max_table_force_n=max(r['table_force_peak_n'] for r in group))
    return q


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='models/sac_pickplace_best.zip'); p.add_argument('--out',required=True)
    p.add_argument('--controller',choices=['dls','osc','both'],default='both'); p.add_argument('--episodes',type=int,default=5); p.add_argument('--seed',type=int,default=660000)
    p.add_argument('--modes',default=','.join(MODES)); p.add_argument('--width',type=int,default=320); p.add_argument('--height',type=int,default=240); p.add_argument('--color',choices=['blue'],default='blue')
    p.add_argument('--force-on',type=float,default=.2); p.add_argument('--force-off',type=float,default=.1); p.add_argument('--site-margin-mm',type=float,default=1.5)
    p.add_argument('--table-on',type=float,default=.1); p.add_argument('--table-off',type=float,default=.05); p.add_argument('--table-half-depth-mm',type=float,default=3.)
    p.add_argument('--table-force-limit-n',type=float,default=100.); p.add_argument('--force-consecutive',type=int,default=2)
    p.add_argument('--release-contact-threshold-n',type=float,default=.01)
    p.add_argument('--save-physics-traces',action='store_true'); a=p.parse_args(argv)
    CommonMonitor(a.table_force_limit_n,a.force_consecutive)
    if not np.isfinite(a.release_contact_threshold_n) or not 0<a.release_contact_threshold_n<a.force_off: p.error('Release threshold must be positive and below actor contact-off')
    if not 1<=a.episodes<=1000 or a.seed<0 or min(a.width,a.height)<64 or max(a.width,a.height)>1024: p.error('Invalid settings')
    ContactDecoder(a.force_on,a.force_off); SupportDecoder(a.table_on,a.table_off)
    requested=list(dict.fromkeys(m.strip() for m in a.modes.split(',')))
    if set(requested)!=set(MODES): p.error('V6.4 final design requires all four modes; use --episodes 5 for regression')
    modes=list(MODES)
    out=Path(a.out)
    if out.exists() and any(out.iterdir()): p.error('Use new/empty output directory')
    import mujoco,cv2
    from envs.panda_dual_controller import PandaDualControllerEnv
    from legacy_dual_benchmark import eval_one
    from legacy_exact_rules import BenchmarkRules
    from legacy_sac_checkpoint import load_legacy_sac
    scene,report=derive_scene(a.site_margin_mm/1000,a.table_half_depth_mm/1000)
    out.mkdir(parents=True,exist_ok=True); (out/'traces').mkdir(exist_ok=True)
    offsets=np.random.default_rng(a.seed).uniform(-.04,.04,(a.episodes,2)); rules=BenchmarkRules(); ctrls=['dls','osc'] if a.controller=='both' else [a.controller]
    config=dict(settings=vars(a),complete=False,modes=modes,version='6.4',guard={m:m.endswith('_guarded') for m in modes},release_scope='raw bilateral forces below threshold at every candidate/hold sample; no actor change',sampling='initial, every policy step including terminal, and every control period during original hold',safety_scope='simulation policy-rate table force supervisor; aborts count as task failures; incomplete physical audit is null',termination={m:'sensor_only_confirmed_hold' if m in VISION else 'legacy_ground_truth_diagnostic' for m in modes},scene=report,xml_sha256={k:sha(report[k]) for k in ('base_scene','base_robot','scene','robot')},model_sha256=sha(a.model),rules=vars(rules),mujoco=mujoco.__version__,opencv=cv2.__version__,numpy=np.__version__,python=platform.python_version(),platform=platform.platform(),MUJOCO_GL=os.environ.get('MUJOCO_GL'),source_sha256={f.__name__:sha(inspect.getfile(f)) for f in (PandaDualControllerEnv,eval_one,BenchmarkRules,load_legacy_sac)},patch_sha256={name:sha(Path(__file__).parent/name) for name in ('eval_multimodal_v64.py','online_rollout_v64.py','eval_multimodal_v63.py','online_rollout_v63.py','table_sensor_v62.py','sensor_state_v62.py','online_rollout_v62.py','eval_multimodal_v62.py','tactile_sensor.py','multimodal_tracker.py','eval_multimodal_sac.py','rgbd_policy.py','rgbd_geometry.py','eval_rgbd_sac.py')})
    js(out/'config.json',config); csvout(out/'offsets.csv',[dict(seed=a.seed+i,offset_x_m=float(off[0]),offset_y_m=float(off[1])) for i,off in enumerate(offsets)])
    rows=[]; summary=[]
    for ctrl in ctrls:
        env=PandaDualControllerEnv(controller=ctrl,task='pickplace',max_episode_steps=600,osc_kp=150.,osc_damping_ratio=1.,scene_path=scene); rig=None
        try:
            if tuple(env.observation_space.shape)!=(46,) or tuple(env.action_space.shape)!=(4,) or env.model.nu!=8 or not np.isclose(env.control_dt,.04) or not np.isclose(env.s4.CUBE_HALF_WIDTH,.02) or not np.allclose(env.transfer_xy,[0,.06]) or not np.isclose(env.table_z,report['table']['table_z_m']): raise RuntimeError('Unexpected environment geometry/interface')
            finger=TouchReader(env.model); table=TableReader(env.model)
            if any(m in VISION for m in modes): rig=RGBDCameraRig(env.model,env.data,a.width,a.height)
            model=load_legacy_sac(a.model,env); model.policy.set_training_mode(False); bases={}
            for mode in modes:
                group=[]; pred=[]
                for i,off in enumerate(offsets):
                    pol=PolicyV64(model,env,mode,rig,a,finger,table,report['table']['table_z_m'])
                    result,trace=evaluate_episode(pol,env,seed=a.seed+i,offset=off,rules=rules,save_trace=a.save_physics_traces)
                    if result['running_sensor_samples']!=result['steps']+1 or pol.calls!=result['running_sensor_samples']+result['post_hold_samples']: raise RuntimeError('Unexpected sensor sample count')
                    row=dict(condition=mode,offset_x_m=float(off[0]),offset_y_m=float(off[1]),**result)
                    rows.append(row); group.append(row); pred.extend(pol.rows); csvout(out/'episodes.csv',rows)
                    stem=f'{ctrl}_{mode}_{a.seed+i}'; csvout(out/'traces'/f'{stem}_sensors.csv',pol.rows); csvout(out/'traces'/f'{stem}_physics.csv',trace)
                    if mode in VISION: csvout(out/'traces'/f'{stem}_verification.csv',[r for r in pol.rows if r.get('phase')=='verification' or r.get('candidate_frame')==1])
                    print(ctrl,mode,i+1,a.episodes,'success',result['unified_success'],'stop',result['stop_reason'],flush=True)
                if mode in ('clean','clean_guarded'): bases[mode]={r['seed']:bool(r['unified_success']) for r in group}
                base=bases['clean_guarded' if mode.endswith('_guarded') else 'clean']
                summary.append(summary_group(group,pred,base)); js(out/'summary_partial.json',summary)
        finally:
            if rig is not None: rig.close()
            env.close()
    comparisons=paired_comparisons(rows,ctrls)
    js(out/'paired_comparisons.json',comparisons); csvout(out/'paired_comparisons.csv',comparisons)
    paired_ctrl=[r for r in comparisons if r['family']=='controller']
    if len(rows)!=len(ctrls)*len(modes)*a.episodes: raise RuntimeError('Incomplete experiment matrix')
    js(out/'summary.json',summary); js(out/'controller_paired.json',paired_ctrl); csvout(out/'summary.csv',[{k:v for k,v in r.items() if not isinstance(v,dict)} for r in summary]); config['complete']=True; js(out/'config.json',config)

if __name__=='__main__': main()
