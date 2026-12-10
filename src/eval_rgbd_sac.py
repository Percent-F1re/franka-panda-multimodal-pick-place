"""Original frozen SAC + classical RGB-D localization. No training.
Requires original project envs and legacy_dual_benchmark / legacy_sac_checkpoint.
"""
import argparse,csv,hashlib,inspect,json,math
from pathlib import Path
import numpy as np
from rgbd_geometry import RGBDCameraRig,Locator
from rgbd_policy import robot_input,Tracker,actor_obs

MODES=('clean','teacher_geometry','position','position_velocity','position_contacts','full_command','full_zero','full_kf')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p,x):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');tmp.replace(p)
def csvout(p,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r));tmp=p.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    tmp.replace(p)

def parse_json(text,allowed):
    d=json.loads(text if text.lstrip().startswith('{') else Path(text).read_text(encoding='utf-8-sig'))
    if not isinstance(d,dict) or set(d)-set(allowed):raise ValueError('Unsupported options: '+str(d))
    return d


class Appearance:
    """Experiment setup only. No object IDs used by locator or controller."""
    def __init__(self,e,opts):
        self.m=e.model;self.opts=opts;self.ids={}
        for name,body,primary in [('cube_rgb',e.cube,e.cube_geom),('table_rgb',self.m.geom_bodyid[e.table_geom],e.table_geom)]:
            ids=[int(primary)] if body==0 else np.where(self.m.geom_bodyid==body)[0].tolist()
            self.ids[name]=[i for i in ids if self.m.geom_rgba[i,3]>.01 and (self.m.geom_matid[i]<0 or self.m.mat_rgba[self.m.geom_matid[i],3]>.01)]
        self.rgba=self.m.geom_rgba.copy();self.mat=self.m.geom_matid.copy();self.lights={k:getattr(self.m,'light_'+k).copy() for k in ('ambient','diffuse','specular')};self.head={k:getattr(self.m.vis.headlight,k).copy() for k in self.lights}
    def restore(self):
        self.m.geom_rgba[:]=self.rgba;self.m.geom_matid[:]=self.mat
        for k,v in self.lights.items():getattr(self.m,'light_'+k)[:]=v;getattr(self.m.vis.headlight,k)[:]=self.head[k]
    def apply(self):
        for k,ids in self.ids.items():
            if k in self.opts:
                if not ids:raise ValueError('No visible geoms for appearance '+k)
                x=np.asarray(self.opts[k],float)
                if x.shape!=(3,) or not np.isfinite(x).all() or np.any((x<0)|(x>1)):raise ValueError('Invalid color')
                self.m.geom_matid[ids]=-1;self.m.geom_rgba[ids,:3]=x
        scale=float(self.opts.get('light_scale',1.));tint=np.asarray(self.opts.get('light_rgb_scale',[1,1,1]),float)
        if not .35<=scale<=1.6 or tint.shape!=(3,) or not np.isfinite(tint).all() or np.any((tint<.5)|(tint>1.5)):raise ValueError('Invalid light options')
        for k,v in self.lights.items():getattr(self.m,'light_'+k)[:]=np.clip(v*scale*tint,0,1);getattr(self.m.vis.headlight,k)[:]=np.clip(self.head[k]*scale*tint,0,1)


def make_env(ctrl,a,appearance,dr):
    from envs.panda_dual_controller import PandaDualControllerEnv
    if dr:
        from envs.panda_domain_randomization import RobustPandaDualControllerEnv as Base
    else:Base=PandaDualControllerEnv
    class Env(Base):
        def reset(self,**kw):
            ap=getattr(self,'rgbd_appearance',None)
            if ap:ap.restore()
            result=super().reset(**kw)
            if ap:ap.apply()
            return result
        def close(self):
            ap=getattr(self,'rgbd_appearance',None)
            if ap:ap.restore()
            super().close()
    e=Env(controller=ctrl,task='pickplace',max_episode_steps=600,osc_kp=150.,osc_damping_ratio=1.)
    try:
        if tuple(e.observation_space.shape)!=(46,) or tuple(e.action_space.shape)!=(4,) or e.model.nu!=8 or not np.isclose(e.control_dt,.04):raise ValueError('Wrong original environment')
        if not np.isclose(float(e.s4.CUBE_HALF_WIDTH),.02):raise ValueError('Expected 40 mm cube')
        if not np.allclose(e.transfer_xy,[0,.06]):raise ValueError('Unexpected task displacement')
        if appearance:e.rgbd_appearance=Appearance(e,appearance)
        return e
    except BaseException:e.close();raise


def save_frames(path,frames,mode='blue'):
    import cv2
    path.mkdir(parents=True,exist_ok=True)
    from rgbd_geometry import color_mask
    for i,f in enumerate(frames):
        cv2.imwrite(str(path/f'view{i}_rgb.png'),cv2.cvtColor(f.rgb,cv2.COLOR_RGB2BGR));np.save(path/f'view{i}_depth_m.npy',f.depth,allow_pickle=False)
        cv2.imwrite(str(path/f'view{i}_mask.png'),color_mask(f.rgb,mode).astype(np.uint8)*255)
        js(path/f'view{i}_camera.json',dict(origin=f.origin.tolist(),forward=f.forward.tolist(),up=f.up.tolist(),near=f.near,top=f.top,bottom=f.bottom,center=f.center,half_width=f.half_width))


class Policy:
    def __init__(self,m,e,mode,rig,color,preview=None):
        self.m=m;self.e=e;self.mode=mode;self.rig=rig;self.color=color;self.preview=preview;self.loc=None;self.tracker=None;self.rows=[];self.target=None;self.calls=0
    def predict(self,obs,deterministic=True):
        if not deterministic:raise ValueError('Deterministic policy required')
        self.calls+=1
        if self.mode=='clean':return self.m.predict(obs,deterministic=True)
        r=robot_input(obs)
        if self.loc is None:
            # table height is known fixed scene geometry, not cube truth.
            self.loc=Locator(self.rig,self.e.table_z,self.color);self.tracker=Tracker(self.e.control_dt,self.e.table_z,self.e.hold_lift_steps)
        if self.rig.data is not self.e.data:raise RuntimeError('Simulation data changed after reset')
        d,frames=self.loc.locate()
        if self.preview is not None and self.calls==1:save_frames(self.preview,frames,self.color)
        # Hand orientation comes from robot kinematics, not object state.
        _,R=self.e._pose();p,v,c,h,source=self.tracker.step(d,r,R,self.e.grasp_local)
        if self.mode=='teacher_geometry':y=obs # diagnostic only; not autonomous
        elif p is None:y=None
        else:
            if self.target is None:
                # True target is used ONLY in explicitly named diagnostic modes.
                self.target=(self.tracker.start[:2]+np.array([0,.06])) if self.mode in ('full_zero','full_kf') else self.e.target_xy.copy()
            y=actor_obs(self.mode,obs,r,p,v,c,h,self.target)
        if y is None:action=np.r_[np.zeros(3),np.clip(2*r[28]-1,-1,1)].astype(np.float32);state=None
        else:action,state=self.m.predict(y,deterministic=True)
        action=np.asarray(action,np.float32)
        if action.shape!=(4,) or not np.isfinite(action).all():raise ValueError('Invalid action')
        # Evaluation-only truth, AFTER policy action is constructed. Never fed back.
        truth=np.asarray(obs)[27:30];row={'policy_step':self.calls-1,'source':source,'detected':int(d.position is not None),'reason':d.reason,'points':d.points,'rank':d.rank,'plane_residual_mm':d.residual_mm,'truth_x':float(truth[0]),'truth_y':float(truth[1]),'truth_z':float(truth[2]),'true_lift':int(obs[40]),'true_transfer':int(obs[41]),'true_table':int(obs[43]),'true_left':int(obs[44]),'true_right':int(obs[45])}
        if p is not None:
            err=(p-truth)*1000;row.update(est_x=float(p[0]),est_y=float(p[1]),est_z=float(p[2]),xy_error_mm=float(np.linalg.norm(err[:2])),xyz_error_mm=float(np.linalg.norm(err)),dx_mm=float(err[0]),dy_mm=float(err[1]),dz_mm=float(err[2]),vel_error_m_s=float(np.linalg.norm(v-obs[30:33])),est_table=int(c[0]),est_left=int(c[1]),est_right=int(c[2]),est_lift=int(h[0]),est_transfer=int(h[1]))
        if d.position is not None:row['raw_xy_error_mm']=float(np.linalg.norm(d.position[:2]-truth[:2])*1000)
        if self.target is not None:row['target_error_mm']=float(np.linalg.norm(self.target-self.e.target_xy)*1000)
        self.rows.append(row)
        return action,state


def metrics(rows):
    if not rows:return {}
    def group(rs):
        good=[r for r in rs if 'xy_error_mm' in r];raw=[r['raw_xy_error_mm'] for r in rs if 'raw_xy_error_mm' in r]
        return dict(n=len(rs),detected=sum(r['detected'] for r in rs),valid=len(good),coverage=len(good)/len(rs) if rs else None,raw_coverage=len(raw)/len(rs) if rs else None,xy_rmse_mm=float(np.sqrt(np.mean([r['xy_error_mm']**2 for r in good]))) if good else None,xy_p95_mm=float(np.percentile([r['xy_error_mm'] for r in good],95)) if good else None,xyz_rmse_mm=float(np.sqrt(np.mean([r['xyz_error_mm']**2 for r in good]))) if good else None,raw_xy_rmse_mm=float(np.sqrt(np.mean(np.square(raw)))) if raw else None)
    q=group(rows);q['first']=group([r for r in rows if r['policy_step']==0]);q['held']=group([r for r in rows if r['true_left'] and r['true_right'] and not r['true_table']]);q['prelift']=group([r for r in rows if not r['true_lift']]);q['sources']={s:sum(r['source']==s for r in rows) for s in ('rgbd','hand_tracking','last_position','lost')}
    good=[r for r in rows if 'dx_mm' in r]
    if good:
        q['axis_bias_mm']=[float(np.mean([r[k] for r in good])) for k in ('dx_mm','dy_mm','dz_mm')]
        q['velocity_xyz_rmse_m_s']=float(np.sqrt(np.mean([r['vel_error_m_s']**2 for r in good]))) if 'vel_error_m_s' in good[0] else None
        if 'est_table' in good[0]:
            q['flag_metrics']={}
            for k in ('table','left','right','lift','transfer'):
                truth=np.array([r['true_'+k] for r in good],bool);pred=np.array([r['est_'+k] for r in good],bool)
                q['flag_metrics'][k]=dict(accuracy=float(np.mean(truth==pred)),recall=float(np.mean(pred[truth])) if truth.any() else None,specificity=float(np.mean(~pred[~truth])) if (~truth).any() else None)
    return q


def paired(base,other):
    if set(base)!=set(other):raise ValueError('Unpaired seeds')
    g=sum(not base[k] and other[k] for k in base);l=sum(base[k] and not other[k] for k in base);n=g+l
    p=min(1.,2*sum(math.comb(n,i)*.5**n for i in range(min(g,l)+1))) if n else 1.
    return dict(gains=g,losses=l,delta_pp=100*(g-l)/len(base),mcnemar_p_raw=p)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--phase',choices=['static','eval'],required=True);p.add_argument('--out',required=True);p.add_argument('--model',default='models/sac_pickplace_best.zip');p.add_argument('--controller',choices=['dls','osc','both'],default='dls');p.add_argument('--episodes',type=int,default=30);p.add_argument('--seed',type=int,default=640000);p.add_argument('--width',type=int,default=320);p.add_argument('--height',type=int,default=240);p.add_argument('--color',choices=['blue','chromatic'],default='blue');p.add_argument('--modes',default='clean,teacher_geometry,position');p.add_argument('--appearance',default='{}');p.add_argument('--physics',default='{}');p.add_argument('--save-physics-traces',action='store_true');a=p.parse_args(argv)
    if not 1<=a.episodes<=1000 or a.seed<0 or min(a.width,a.height)<64 or max(a.width,a.height)>1024:p.error('Invalid settings')
    modes=list(dict.fromkeys(a.modes.split(',')));modes=['clean']+[m for m in modes if m!='clean']
    if set(modes)-set(MODES):p.error('Invalid mode')
    appearance=parse_json(a.appearance,('cube_rgb','table_rgb','light_scale','light_rgb_scale'));dr=parse_json(a.physics,('mass_scale','friction_scale'))
    out=Path(a.out)
    if out.exists() and any(out.iterdir()):p.error('Use new/empty output directory')
    from legacy_dual_benchmark import eval_one
    from legacy_exact_rules import BenchmarkRules
    from legacy_sac_checkpoint import load_legacy_sac
    import mujoco,cv2
    from envs.panda_dual_controller import PandaDualControllerEnv
    out.mkdir(parents=True,exist_ok=True);rules=BenchmarkRules();ctrls=['dls','osc'] if a.controller=='both' else [a.controller]
    offsets=np.random.default_rng(a.seed).uniform(-.04,.04,(a.episodes,2));config={'settings':vars(a),'model_sha256':sha(a.model) if a.phase=='eval' else None,'source_sha256':{f.__name__:sha(inspect.getfile(f)) for f in (PandaDualControllerEnv,eval_one,BenchmarkRules,load_legacy_sac)},'rules':vars(rules),'camera':{'lookat':[.58,.03,.47],'distance':.72,'az_el':[[90,-48],[210,-55]]},'patch_sha256':{name:sha(Path(__file__).parent/name) for name in ('rgbd_geometry.py','rgbd_policy.py','eval_rgbd_sac.py')},'mujoco':mujoco.__version__,'opencv':cv2.__version__,'modes':modes,'complete':False}
    js(out/'config.json',config);csvout(out/'offsets.csv',[dict(seed=a.seed+i,offset_x_m=float(off[0]),offset_y_m=float(off[1])) for i,off in enumerate(offsets)])
    rows=[];summary=[]
    for ctrl in ctrls:
        e=make_env(ctrl,a,appearance,dr);rig=None
        try:
            if a.phase=='static' or any(m!='clean' for m in modes):rig=RGBDCameraRig(e.model,e.data,a.width,a.height)
            if a.phase=='static':
                for i,off in enumerate(offsets):
                    obs,_=e.reset(seed=a.seed+i,options=dict(dr,xy_offset=off));
                    if rig.data is not e.data:raise RuntimeError('Simulation data changed after reset')
                    d,frames=Locator(rig,e.table_z,a.color).locate();truth=obs[27:30];row=dict(controller=ctrl,seed=a.seed+i,policy_step=0,detected=int(d.position is not None),reason=d.reason,rank=d.rank,points=d.points,plane_residual_mm=d.residual_mm,truth_x=float(truth[0]),truth_y=float(truth[1]),truth_z=float(truth[2]),true_left=int(obs[44]),true_right=int(obs[45]),true_table=int(obs[43]),true_lift=int(obs[40]),source='rgbd' if d.position is not None else 'lost')
                    if d.position is not None:
                        err=(d.position-truth)*1000;row.update(est_x=float(d.position[0]),est_y=float(d.position[1]),est_z=float(d.position[2]),xy_error_mm=float(np.linalg.norm(err[:2])),raw_xy_error_mm=float(np.linalg.norm(err[:2])),xyz_error_mm=float(np.linalg.norm(err)),dx_mm=float(err[0]),dy_mm=float(err[1]),dz_mm=float(err[2]))
                    rows.append(row);csvout(out/'static.csv',rows)
                    if i<3 or d.position is None:save_frames(out/'previews'/f'{ctrl}_{i}',frames,a.color)
                    print(ctrl,i+1,a.episodes,d.reason,row.get('xy_error_mm'),flush=True)
                rs=[r for r in rows if r['controller']==ctrl];m=metrics(rs);summary.append({'controller':ctrl,**m,'screen_pass':bool(m['coverage']>=.99 and m['xy_rmse_mm'] is not None and m['xy_rmse_mm']<=5 and m['xy_p95_mm']<=10 and m['xyz_rmse_mm']<=9)})
            else:
                m=load_legacy_sac(a.model,e);m.policy.set_training_mode(False);base=None
                for mode in modes:
                    mode_rows=[];all_pred=[]
                    for i,off in enumerate(offsets):
                        pol=Policy(m,e,mode,rig,a.color,out/'previews'/f'{ctrl}_{mode}' if i==0 else None)
                        result,trace=eval_one(pol,e,seed=a.seed+i,offset=off,post_hold='target',rules=rules,save_trace=a.save_physics_traces,episode_options=dr)
                        if pol.calls!=result['steps']:raise RuntimeError('Unexpected policy call count')
                        q=metrics(pol.rows);row=dict(condition=mode,offset_x_m=float(off[0]),offset_y_m=float(off[1]),**result)
                        if q:row.update({k:v for k,v in q.items() if not isinstance(v,dict)});row.update(first_xy_error_mm=q['first']['xy_rmse_mm'],held_xy_rmse_mm=q['held']['xy_rmse_mm']);all_pred.extend(pol.rows)
                        rows.append(row);mode_rows.append(row);csvout(out/'episodes.csv',rows)
                        dest=out/'traces';dest.mkdir(exist_ok=True);csvout(dest/f'{ctrl}_{mode}_{a.seed+i}_perception.csv',pol.rows);csvout(dest/f'{ctrl}_{mode}_{a.seed+i}_physics.csv',trace)
                        print(ctrl,mode,i+1,a.episodes,'success',result['unified_success'],'XY',result['final_xy_error_mm'],flush=True)
                    other={r['seed']:bool(r['unified_success']) for r in mode_rows}
                    if base is None:base=other
                    count=sum(other.values());n=len(other);z=1.95996398454;rate=count/n;den=1+z*z/n;mid=(rate+z*z/(2*n))/den;half=z*math.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/den
                    q=dict(controller=ctrl,condition=mode,n=n,successes=count,success_rate=rate,ci_low=max(0,mid-half),ci_high=min(1,mid+half),**paired(base,other))
                    for k in ('unified_lift','unified_transfer','xy_ok','speed_ok','drift_ok','fingers_released_ok','original_is_success'):q[k+'_rate']=float(np.mean([r[k] for r in mode_rows]))
                    q['final_xy_mean_mm']=float(np.mean([r['final_xy_error_mm'] for r in mode_rows]));q['perception']=metrics(all_pred)
                    biases=[r['axis_bias_mm'] for r in mode_rows if 'axis_bias_mm' in r]
                    if biases:q['perception']['episode_bias_axis_rmse_mm']=np.sqrt(np.mean(np.square(biases),axis=0)).tolist()
                    summary.append(q);js(out/'summary_partial.json',summary)
        finally:
            if rig:rig.close()
            e.close()
    js(out/'summary.json',summary);csvout(out/'summary.csv',[{k:v for k,v in r.items() if not isinstance(v,dict)} for r in summary]);config['complete']=True;js(out/'config.json',config)

if __name__=='__main__':main()
