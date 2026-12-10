"""V6.3: sensor-confirmed success in original hold window, frozen SAC."""
import argparse,inspect,os,platform
from pathlib import Path
import numpy as np
from tactile_sensor import TouchReader,ContactDecoder
from table_sensor_v62 import derive_scene,TableReader,SupportDecoder
from sensor_state_v62 import FusionTracker,OnlineStop,History
from online_rollout_v62 import robot_measurement
from online_rollout_v63 import evaluate_online,ForceMonitor
from eval_multimodal_sac import DiagnosticPolicy,confusion
from eval_rgbd_sac import js,csvout,sha,paired,metrics
from rgbd_geometry import RGBDCameraRig,Locator

MODES=('clean','tactile_only','table_touch_only','full_kf','rgbd_tactile','rgbd_tactile_table','multimodal_full')
VISION=('full_kf','rgbd_tactile','rgbd_tactile_table','multimodal_full')
FUSION=('rgbd_tactile_table','multimodal_full')

class PolicyV63:
    def __init__(self,model,env,mode,rig,a,finger,table,table_z):
        self.model=model; self.env=env; self.mode=mode; self.rig=rig; self.finger=finger; self.table=table
        self.fdec=ContactDecoder(a.force_on,a.force_off); self.tdec=SupportDecoder(a.table_on,a.table_off)
        self.rows=[]; self.calls=0
        self.force_limit_n=a.table_force_limit_n; self.force_consecutive=a.force_consecutive
        self.old=DiagnosticPolicy(model,env,mode,rig,a.color,finger,a.force_on,a.force_off) if mode in ('clean','tactile_only','full_kf','rgbd_tactile') else None
        self.loc=Locator(rig,table_z,a.color) if mode in FUSION else None
        self.track=FusionTracker(env.control_dt,table_z,env.hold_lift_steps) if self.loc is not None else None
        self.stopper=OnlineStop(env.place_window_steps,table_z) if mode=='multimodal_full' else None
        # Only used by offline logger; independent of sensor history.
        self.audit_history=History(env.hold_lift_steps); self.audit_start=None

    def sense(self):
        f=self.finger.read(self.env.data); t=self.table.read(self.env.data)
        touch=self.fdec.step(f); support=self.tdec.step(t)
        row=dict(policy_step=self.calls,time_s=float(self.env.data.time),left_force_n=float(f[0]),right_force_n=float(f[1]),table_force_n=float(t),touch_left=int(touch[0]),touch_right=int(touch[1]),touch_table=int(support))
        return row,touch,support

    def fusion(self,row,touch,support,online=False,measure_only=False):
        # Robot reader explicitly selects proprioception, commands, and kinematics.
        r,R=robot_measurement(self.env)
        if self.rig.data is not self.env.data: raise RuntimeError('Simulation data replaced after reset')
        detection,_=self.loc.locate(); p,v,c,h,source=self.track.step(detection.position,r,R,self.env.grasp_local,touch,support)
        row.update(source=source,detected=int(detection.position is not None),reason=detection.reason,points=detection.points)
        if detection.position is not None:
            row.update(raw_x=float(detection.position[0]),raw_y=float(detection.position[1]),raw_z=float(detection.position[2]))
        if p is not None:
            row.update(est_x=float(p[0]),est_y=float(p[1]),est_z=float(p[2]),est_vx=float(v[0]),est_vy=float(v[1]),est_vz=float(v[2]),est_table=int(c[0]),est_left=int(c[1]),est_right=int(c[2]),est_lift=int(h[0]),est_transfer=int(h[1]),target_x=float(self.track.target[0]),target_y=float(self.track.target[1]))
        if measure_only: return None,None,None
        stop=self.stopper.step(p,v,c,h,self.track.target,source) if online else None
        if stop is not None:
            row.update(action_source='stop',stop_reason=stop); return None,None,stop
        if p is None or source=='last_position':
            # Simulation fallback holds high-level target and current grip command.
            a=np.r_[np.zeros(3),np.clip(2*r[28]-1,-1,1)].astype(np.float32); state=None
            row['action_source']='hold'
        else:
            y=self.track.observation(r,p,v,c,h); a,state=self.model.predict(y,deterministic=True)
            row.update(action_source='actor',actor_table=int(c[0]),actor_left=int(c[1]),actor_right=int(c[2]))
        return a,state,None

    def log_truth(self,row,obs=None):
        """Diagnostic only. Called AFTER online decision. Never modifies estimator."""
        if obs is not None:
            pos=np.asarray(obs[27:30]); vel=np.asarray(obs[30:33]); c=np.asarray(obs[43:46]); h=np.asarray(obs[40:42])
        else:
            # The legacy history is not maintained in the online loop. Rebuild
            # truth history separately for diagnostic labels, never use for stop.
            from legacy_exact_benchmark import sample_physics
            s=sample_physics(self.env); pos=s['cube_xyz']; vel=self.env._cube_velocity()
            c=np.array([s['table_contacts']>0,s['left_contacts']>0,s['right_contacts']>0])
            if self.audit_start is None: self.audit_start=pos.copy()
            h=self.audit_history.step(pos,self.audit_start,c,True)
        row.update(true_table=int(c[0]),true_left=int(c[1]),true_right=int(c[2]),true_lift=int(h[0]),true_transfer=int(h[1]))
        if 'est_vx' in row:
            e=(np.array([row['est_x'],row['est_y'],row['est_z']])-pos)*1000
            row.update(xy_error_mm=float(np.linalg.norm(e[:2])),xyz_error_mm=float(np.linalg.norm(e)),dx_mm=float(e[0]),dy_mm=float(e[1]),dz_mm=float(e[2]),vel_error_m_s=float(np.linalg.norm(np.array([row['est_vx'],row['est_vy'],row['est_vz']])-vel)))
        if 'raw_x' in row: row['raw_xy_error_mm']=float(np.linalg.norm(np.array([row['raw_x'],row['raw_y']])-pos[:2])*1000)
        self.rows.append(row); self.calls+=1

    def predict(self,obs,deterministic=True):
        if not deterministic or self.mode=='multimodal_full': raise ValueError('Wrong rollout mode')
        row,touch,support=self.sense()
        if self.old is not None:
            a,state=self.old.predict(obs,deterministic=True); row.update(self.old.rows[-1]); row.update(table_force_n=float(row['table_force_n']),touch_table=int(support))
            if self.mode in ('clean','tactile_only'): row['actor_table']=int(obs[43])
            elif 'est_table' in row: row['actor_table']=int(row['est_table'])
        elif self.mode=='table_touch_only':
            y=obs.copy(); y[43]=float(support); a,state=self.model.predict(y,deterministic=True)
            row.update(actor_table=int(support),actor_left=int(y[44]),actor_right=int(y[45]))
        else: a,state,_=self.fusion(row,touch,support)
        a=np.asarray(a,np.float32)
        if a.shape!=(4,) or not np.isfinite(a).all(): raise ValueError('Invalid action')
        self.log_truth(row,obs); return a,state

    def online_sense(self):
        try: return self.sense()
        except FloatingPointError as exc:
            row=dict(policy_step=self.calls,time_s=float(self.env.data.time),table_force_n=float('nan'),source='lost',detected=0,reason='invalid_sensor',sensor_error=str(exc))
            self.log_truth(row)
            return row,None,None

    def verification_sample(self):
        row,touch,support=self.online_sense()
        if touch is None: return row
        self.fusion(row,touch,support,measure_only=True)
        row['action_source']='held_target'
        self.log_truth(row)
        return row

    def online_decision(self):
        row,touch,support=self.online_sense()
        if touch is None: return None,'invalid_sensor'
        a,_,stop=self.fusion(row,touch,support,online=True)
        if a is not None:
            a=np.asarray(a,np.float32)
            if a.shape!=(4,) or not np.isfinite(a).all(): raise ValueError('Invalid action')
        self.log_truth(row) # no decision ever consumes these labels
        return a,stop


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
    if verification: q['verification_contact_metrics']={s:confusion(verification,'true_'+s,'touch_'+s) for s in ('table','left','right')}
    if group[0]['condition']=='multimodal_full':
        q['stop_counts']={x:sum(r['stop_reason']==x for r in group) for x in ('confirmed_success','verification_failed','tracking_lost','time_limit','table_overload','invalid_sensor')}
        q['online_success_rate']=float(np.mean([r['online_success'] for r in group]))
        q['false_online_successes']=sum(r['online_success'] and not r['unified_success'] for r in group)
        q['false_online_failures']=sum(not r['online_success'] and r['unified_success'] for r in group)
        q['candidate_successes']=sum(r['candidate_success'] for r in group)
        q['confirmed_and_audited_successes']=sum(r['online_success'] and r['unified_success'] for r in group)
        q['confirmed_and_audited_rate']=q['confirmed_and_audited_successes']/n
        q['confirmed_and_audited_vs_clean']=paired(base,{r['seed']:bool(r['online_success'] and r['unified_success']) for r in group})
    return q


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='models/sac_pickplace_best.zip'); p.add_argument('--out',required=True)
    p.add_argument('--controller',choices=['dls','osc','both'],default='both'); p.add_argument('--episodes',type=int,default=5); p.add_argument('--seed',type=int,default=42000)
    p.add_argument('--modes',default='clean,table_touch_only'); p.add_argument('--width',type=int,default=320); p.add_argument('--height',type=int,default=240); p.add_argument('--color',choices=['blue'],default='blue')
    p.add_argument('--force-on',type=float,default=.2); p.add_argument('--force-off',type=float,default=.1); p.add_argument('--site-margin-mm',type=float,default=1.5)
    p.add_argument('--table-on',type=float,default=.1); p.add_argument('--table-off',type=float,default=.05); p.add_argument('--table-half-depth-mm',type=float,default=3.)
    p.add_argument('--table-force-limit-n',type=float,default=100.); p.add_argument('--force-consecutive',type=int,default=2)
    p.add_argument('--save-physics-traces',action='store_true'); a=p.parse_args(argv)
    ForceMonitor(a.table_force_limit_n,a.force_consecutive)
    if not 1<=a.episodes<=1000 or a.seed<0 or min(a.width,a.height)<64 or max(a.width,a.height)>1024: p.error('Invalid settings')
    ContactDecoder(a.force_on,a.force_off); SupportDecoder(a.table_on,a.table_off)
    modes=['clean']+list(dict.fromkeys(m for m in a.modes.split(',') if m!='clean'))
    if set(modes)-set(MODES): p.error('Invalid modes')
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
    config=dict(settings=vars(a),complete=False,modes=modes,version='6.3',safety_scope='simulation policy-rate table force supervisor; aborts count as task failures; incomplete physical audit is null',termination={m:'sensor_only_confirmed_hold' if m=='multimodal_full' else 'legacy_ground_truth_diagnostic' for m in modes},scene=report,xml_sha256={k:sha(report[k]) for k in ('base_scene','base_robot','scene','robot')},model_sha256=sha(a.model),rules=vars(rules),mujoco=mujoco.__version__,opencv=cv2.__version__,numpy=np.__version__,python=platform.python_version(),platform=platform.platform(),MUJOCO_GL=os.environ.get('MUJOCO_GL'),source_sha256={f.__name__:sha(inspect.getfile(f)) for f in (PandaDualControllerEnv,eval_one,BenchmarkRules,load_legacy_sac)},patch_sha256={name:sha(Path(__file__).parent/name) for name in ('eval_multimodal_v63.py','online_rollout_v63.py','table_sensor_v62.py','sensor_state_v62.py','online_rollout_v62.py','eval_multimodal_v62.py','tactile_sensor.py','multimodal_tracker.py','eval_multimodal_sac.py','rgbd_policy.py','rgbd_geometry.py','eval_rgbd_sac.py')})
    js(out/'config.json',config); csvout(out/'offsets.csv',[dict(seed=a.seed+i,offset_x_m=float(off[0]),offset_y_m=float(off[1])) for i,off in enumerate(offsets)])
    rows=[]; summary=[]; paired_ctrl=[]
    for ctrl in ctrls:
        env=PandaDualControllerEnv(controller=ctrl,task='pickplace',max_episode_steps=600,osc_kp=150.,osc_damping_ratio=1.,scene_path=scene); rig=None
        try:
            if tuple(env.observation_space.shape)!=(46,) or tuple(env.action_space.shape)!=(4,) or env.model.nu!=8 or not np.isclose(env.control_dt,.04) or not np.isclose(env.s4.CUBE_HALF_WIDTH,.02) or not np.allclose(env.transfer_xy,[0,.06]) or not np.isclose(env.table_z,report['table']['table_z_m']): raise RuntimeError('Unexpected environment geometry/interface')
            finger=TouchReader(env.model); table=TableReader(env.model)
            if any(m in VISION for m in modes): rig=RGBDCameraRig(env.model,env.data,a.width,a.height)
            model=load_legacy_sac(a.model,env); model.policy.set_training_mode(False); base=None
            for mode in modes:
                group=[]; pred=[]
                for i,off in enumerate(offsets):
                    pol=PolicyV63(model,env,mode,rig,a,finger,table,report['table']['table_z_m'])
                    if mode=='multimodal_full':
                        result,trace=evaluate_online(pol,env,seed=a.seed+i,offset=off,rules=rules,save_trace=a.save_physics_traces)
                        if result['running_sensor_samples']!=result['steps']+1 or pol.calls!=result['running_sensor_samples']+result['post_hold_samples']: raise RuntimeError('Unexpected online sample count')
                    else:
                        result,trace=eval_one(pol,env,seed=a.seed+i,offset=off,post_hold='target',rules=rules,save_trace=a.save_physics_traces)
                        if pol.calls!=result['steps']: raise RuntimeError('Unexpected diagnostic sample count')
                        result.update(stop_reason='legacy_success' if result['original_is_success'] else 'legacy_time_limit',audit_complete=True,physical_audit_success=bool(result['unified_success']))
                    row=dict(condition=mode,offset_x_m=float(off[0]),offset_y_m=float(off[1]),**result)
                    rows.append(row); group.append(row); pred.extend(pol.rows); csvout(out/'episodes.csv',rows)
                    stem=f'{ctrl}_{mode}_{a.seed+i}'; csvout(out/'traces'/f'{stem}_sensors.csv',pol.rows); csvout(out/'traces'/f'{stem}_physics.csv',trace)
                    if mode=='multimodal_full': csvout(out/'traces'/f'{stem}_verification.csv',[r for r in pol.rows if r.get('phase')=='verification'])
                    print(ctrl,mode,i+1,a.episodes,'success',result['unified_success'],'stop',result['stop_reason'],flush=True)
                if base is None: base={r['seed']:bool(r['unified_success']) for r in group}
                summary.append(summary_group(group,pred,base)); js(out/'summary_partial.json',summary)
        finally:
            if rig is not None: rig.close()
            env.close()
    if len(ctrls)==2:
        for mode in modes:
            d={r['seed']:bool(r['unified_success']) for r in rows if r['controller']=='dls' and r['condition']==mode}; o={r['seed']:bool(r['unified_success']) for r in rows if r['controller']=='osc' and r['condition']==mode}
            paired_ctrl.append(dict(condition=mode,comparison='OSC minus DLS',endpoint='unified_success',**paired(d,o)))
            if mode=='multimodal_full':
                d={r['seed']:bool(r['online_success'] and r['unified_success']) for r in rows if r['controller']=='dls' and r['condition']==mode}
                o={r['seed']:bool(r['online_success'] and r['unified_success']) for r in rows if r['controller']=='osc' and r['condition']==mode}
                paired_ctrl.append(dict(condition=mode,comparison='OSC minus DLS',endpoint='confirmed_and_audited',**paired(d,o)))
    js(out/'summary.json',summary); js(out/'controller_paired.json',paired_ctrl); csvout(out/'summary.csv',[{k:v for k,v in r.items() if not isinstance(v,dict)} for r in summary]); config['complete']=True; js(out/'config.json',config)

if __name__=='__main__': main()
