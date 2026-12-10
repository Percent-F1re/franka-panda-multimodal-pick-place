"""V6.1 diagnostic: native tactile sensing + frozen SAC; legacy audit/termination.
NOT the final oracle-free rollout. No training, no changes to existing files.
"""
import argparse
import inspect
import platform
import os
from pathlib import Path
import numpy as np
from tactile_sensor import tactile_scene, TouchReader, ContactDecoder
from multimodal_tracker import TactileTracker
from rgbd_policy import robot_input
from rgbd_geometry import RGBDCameraRig, Locator
from eval_rgbd_sac import Policy, make_env, js, csvout, sha, paired, metrics

MODES=('clean','tactile_only','full_kf','rgbd_tactile')


class DiagnosticPolicy:
    def __init__(self, model, env, mode, rig, color, reader, on, off):
        self.model=model; self.env=env; self.mode=mode; self.rig=rig
        self.reader=reader; self.decoder=ContactDecoder(on,off); self.rows=[]; self.calls=0
        self.legacy=Policy(model,env,'full_kf',rig,color) if mode=='full_kf' else None
        self.loc=Locator(rig,env.table_z,color) if mode=='rgbd_tactile' else None
        self.tracker=TactileTracker(env.control_dt,env.table_z,env.hold_lift_steps) if self.loc is not None else None

    def predict(self, obs, deterministic=True):
        if not deterministic: raise ValueError('Deterministic policy required')
        force=self.reader.read(self.env.data); touch=self.decoder.step(force)
        row=dict(policy_step=self.calls,time_s=float(self.env.data.time),left_force_n=float(force[0]),right_force_n=float(force[1]),touch_left=int(touch[0]),touch_right=int(touch[1]))
        if self.mode=='clean':
            action,state=self.model.predict(obs,deterministic=True)
        elif self.mode=='tactile_only':
            # Diagnostic only: all other 44 inputs deliberately remain unchanged.
            y=obs.copy(); y[44:46]=touch
            action,state=self.model.predict(y,deterministic=True)
            row.update(actor_left=int(touch[0]),actor_right=int(touch[1]))
        elif self.mode=='full_kf':
            action,state=self.legacy.predict(obs,deterministic=True)
            row.update(self.legacy.rows[-1])
            if 'est_left' in row: row.update(actor_left=row['est_left'],actor_right=row['est_right'])
        else:
            r=robot_input(obs)
            if self.rig.data is not self.env.data: raise RuntimeError('Simulation data replaced after reset')
            detection,_=self.loc.locate(); _,R=self.env._pose()
            p,v,c,h,source=self.tracker.step(detection,r,R,self.env.grasp_local,touch)
            row.update(source=source,detected=int(detection.position is not None),reason=detection.reason,points=detection.points)
            if p is None:
                # Legacy simulation fallback: hold XYZ reference and previous grip command.
                action=np.r_[np.zeros(3),np.clip(2*r[28]-1,-1,1)].astype(np.float32); state=None
            else:
                y=self.tracker.observation(r,p,v,c,h)
                action,state=self.model.predict(y,deterministic=True)
                err=(p-obs[27:30])*1000 # audit only, after action construction
                row.update(est_x=float(p[0]),est_y=float(p[1]),est_z=float(p[2]),xy_error_mm=float(np.linalg.norm(err[:2])),xyz_error_mm=float(np.linalg.norm(err)),dx_mm=float(err[0]),dy_mm=float(err[1]),dz_mm=float(err[2]),vel_error_m_s=float(np.linalg.norm(v-obs[30:33])),est_table=int(c[0]),est_left=int(c[1]),est_right=int(c[2]),est_lift=int(h[0]),est_transfer=int(h[1]),actor_left=int(c[1]),actor_right=int(c[2]))
            if detection.position is not None: row['raw_xy_error_mm']=float(np.linalg.norm(detection.position[:2]-obs[27:29])*1000)
        a=np.asarray(action,np.float32)
        if a.shape!=(4,) or not np.isfinite(a).all(): raise ValueError('Invalid action')
        # Ground truth is logged only for offline comparison (except named oracle baselines).
        row.update(true_left=int(obs[44]),true_right=int(obs[45]),true_table=int(obs[43]),true_lift=int(obs[40]),true_transfer=int(obs[41]))
        self.rows.append(row); self.calls+=1
        return a,state


def confusion(rows, truth, pred):
    pairs=[(bool(r[truth]),bool(r[pred])) for r in rows if pred in r]
    tp=sum(t and p for t,p in pairs); tn=sum(not t and not p for t,p in pairs)
    fp=sum(not t and p for t,p in pairs); fn=sum(t and not p for t,p in pairs)
    ratio=lambda a,b: a/b if b else None
    return dict(n=len(pairs),tp=tp,tn=tn,fp=fp,fn=fn,accuracy=ratio(tp+tn,len(pairs)),precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),specificity=ratio(tn,tn+fp),f1=ratio(2*tp,2*tp+fp+fn))


def contact_metrics(rows):
    return {side:{'sensor':confusion(rows,'true_'+side,'touch_'+side),'actor':confusion(rows,'true_'+side,'actor_'+side)} for side in ('left','right')}


def summarize_group(rows, pred, base):
    other={r['seed']:bool(r['unified_success']) for r in rows}
    n=len(other); k=sum(other.values()); rate=k/n; z=1.95996398454
    den=1+z*z/n; mid=(rate+z*z/(2*n))/den; half=z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/den
    q=dict(controller=rows[0]['controller'],condition=rows[0]['condition'],n=n,successes=k,success_rate=rate,ci_low=max(0.,mid-half),ci_high=min(1.,mid+half),**paired(base,other))
    for key in ('unified_lift','unified_transfer','xy_ok','speed_ok','drift_ok','fingers_released_ok','original_is_success'):
        q[key+'_rate']=float(np.mean([r[key] for r in rows]))
    q['final_xy_mean_mm']=float(np.mean([r['final_xy_error_mm'] for r in rows]))
    q['contact_metrics']=contact_metrics(pred)
    if any('detected' in r for r in pred): q['perception']=metrics(pred)
    return q


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='models/sac_pickplace_best.zip'); p.add_argument('--out',required=True)
    p.add_argument('--controller',choices=['dls','osc','both'],default='both'); p.add_argument('--episodes',type=int,default=5); p.add_argument('--seed',type=int,default=42000)
    p.add_argument('--modes',default='clean,tactile_only'); p.add_argument('--width',type=int,default=320); p.add_argument('--height',type=int,default=240); p.add_argument('--color',choices=['blue','chromatic'],default='blue')
    p.add_argument('--force-on',type=float,default=.2); p.add_argument('--force-off',type=float,default=.1); p.add_argument('--site-margin-mm',type=float,default=1.5)
    p.add_argument('--save-physics-traces',action='store_true')
    a=p.parse_args(argv)
    if not 1<=a.episodes<=1000 or a.seed<0 or min(a.width,a.height)<64 or max(a.width,a.height)>1024: p.error('Invalid settings')
    ContactDecoder(a.force_on,a.force_off)
    modes=['clean']+list(dict.fromkeys(m for m in a.modes.split(',') if m!='clean'))
    if set(modes)-set(MODES): p.error('Invalid modes')
    out=Path(a.out)
    if out.exists() and any(out.iterdir()): p.error('Use new/empty output directory')
    import mujoco,cv2
    from envs.panda_dual_controller import PandaDualControllerEnv
    from legacy_dual_benchmark import eval_one
    from legacy_exact_rules import BenchmarkRules
    from legacy_sac_checkpoint import load_legacy_sac
    out.mkdir(parents=True,exist_ok=True); (out/'traces').mkdir(exist_ok=True)
    offsets=np.random.default_rng(a.seed).uniform(-.04,.04,(a.episodes,2)); rules=BenchmarkRules()
    config=dict(settings=vars(a),complete=False,termination='legacy_ground_truth_diagnostic',model_sha256=sha(a.model),rules=vars(rules),mujoco=mujoco.__version__,opencv=cv2.__version__,numpy=np.__version__,python=platform.python_version(),platform=platform.platform(),MUJOCO_GL=os.environ.get('MUJOCO_GL'),modes=modes,source_sha256={f.__name__:sha(inspect.getfile(f)) for f in (PandaDualControllerEnv,eval_one,BenchmarkRules,load_legacy_sac)},patch_sha256={name:sha(Path(__file__).parent/name) for name in ('tactile_sensor.py','multimodal_tracker.py','eval_multimodal_sac.py','rgbd_policy.py','rgbd_geometry.py','eval_rgbd_sac.py')})
    rows=[]; summary=[]; paired_ctrl=[]
    js(out/'config.json',config); csvout(out/'offsets.csv',[dict(seed=a.seed+i,offset_x_m=float(off[0]),offset_y_m=float(off[1])) for i,off in enumerate(offsets)])
    ctrls=['dls','osc'] if a.controller=='both' else [a.controller]
    with tactile_scene(a.site_margin_mm/1000) as scene:
        config['scene']=scene
        config['xml_sha256']={kind:{k:sha(v) for k,v in scene[kind].items() if Path(v).is_file()} for kind in ('original_files','derived_files')}
        js(out/'config.json',config)
        for ctrl in ctrls:
            env=make_env(ctrl,a,{},{}); rig=None
            try:
                reader=TouchReader(env.model)
                if any(m in ('full_kf','rgbd_tactile') for m in modes): rig=RGBDCameraRig(env.model,env.data,a.width,a.height)
                model=load_legacy_sac(a.model,env); model.policy.set_training_mode(False); base=None
                for mode in modes:
                    group=[]; pred=[]
                    for i,off in enumerate(offsets):
                        pol=DiagnosticPolicy(model,env,mode,rig,a.color,reader,a.force_on,a.force_off)
                        result,trace=eval_one(pol,env,seed=a.seed+i,offset=off,post_hold='target',rules=rules,save_trace=a.save_physics_traces,episode_options={})
                        if pol.calls!=result['steps']: raise RuntimeError('Unexpected policy call count')
                        row=dict(condition=mode,offset_x_m=float(off[0]),offset_y_m=float(off[1]),**result)
                        rows.append(row); group.append(row); pred.extend(pol.rows)
                        csvout(out/'episodes.csv',rows)
                        stem=f'{ctrl}_{mode}_{a.seed+i}'
                        csvout(out/'traces'/f'{stem}_sensors.csv',pol.rows)
                        csvout(out/'traces'/f'{stem}_physics.csv',trace)
                        print(ctrl,mode,i+1,a.episodes,'success',result['unified_success'],'XY',result['final_xy_error_mm'],flush=True)
                    if base is None: base={r['seed']:bool(r['unified_success']) for r in group}
                    summary.append(summarize_group(group,pred,base)); js(out/'summary_partial.json',summary)
            finally:
                if rig is not None: rig.close()
                env.close()
    if len(ctrls)==2:
        for mode in modes:
            d={r['seed']:bool(r['unified_success']) for r in rows if r['controller']=='dls' and r['condition']==mode}
            o={r['seed']:bool(r['unified_success']) for r in rows if r['controller']=='osc' and r['condition']==mode}
            paired_ctrl.append(dict(condition=mode,comparison='OSC minus DLS',**paired(d,o)))
    js(out/'summary.json',summary); js(out/'controller_paired.json',paired_ctrl)
    csvout(out/'summary.csv',[{k:v for k,v in r.items() if not isinstance(v,dict)} for r in summary])
    config['complete']=True; js(out/'config.json',config)


if __name__=='__main__': main()
