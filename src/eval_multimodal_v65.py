"""Paired V6.4 vs V6.5.1; optional dual-view MP4, no extra camera renders."""
import argparse,csv,io,json,zipfile,platform,os,inspect
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from return_supervisor_v65 import ReturnSettings


def read_reference(path):
    path=Path(path)
    if path.is_dir(): return lambda name:(path/name).read_text(encoding='utf-8-sig')
    with zipfile.ZipFile(path) as z:
        names=[n for n in z.namelist() if n.rsplit('/',1)[-1]=='config.json']
        if len(names)!=1: raise ValueError('Expected one reference config')
        prefix=names[0][:-len('config.json')]
    def read(name):
        with zipfile.ZipFile(path) as z: return z.read(prefix+name).decode('utf-8-sig')
    return read


def choose_offsets(args):
    if args.reference:
        read=read_reference(args.reference); cfg=json.loads(read('config.json'))
        if cfg.get('version')!='6.4' or not cfg.get('complete'): raise ValueError('Completed V6.4 reference required')
        rows=list(csv.DictReader(io.StringIO(read('offsets.csv')))); offsets={int(r['seed']):[float(r['offset_x_m']),float(r['offset_y_m'])] for r in rows}
        if len(offsets)!=len(rows): raise ValueError('Duplicate reference seeds')
        seeds=[int(x) for x in args.seeds.split(',')] if args.seeds else sorted(offsets)
        if len(set(seeds))!=len(seeds) or not set(seeds)<=offsets.keys(): raise ValueError('Unknown or duplicate reference seeds')
        return [(s,offsets[s]) for s in seeds],cfg
    if args.seeds: raise ValueError('--seeds requires --reference; a seed alone does not reconstruct the original offset')
    return [(args.seed+i,off.tolist()) for i,off in enumerate(np.random.default_rng(args.seed).uniform(-.04,.04,(args.episodes,2)))],None


def write_video(path,runs,cv2,limit):
    fps=25; w=640; h=440
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w*len(runs),h))
    if not writer.isOpened(): writer.release(); raise RuntimeError('Cannot open MP4 writer')
    try:
        for i in range(max(len(run['rows']) for run in runs)+50):
            panels=[]
            for run in runs:
                j=min(i,len(run['rows'])-1); row=run['rows'][j]; im=run['frames'][j]; final=run['result']; last=j==len(run['rows'])-1
                panel=np.full((h,w,3),24,np.uint8)
                if im is not None:
                    for k,rgb in enumerate(im): panel[65:305,k*320:(k+1)*320]=cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),(320,240))
                def text(s,y,color=(235,235,235),scale=.52): cv2.putText(panel,str(s),(10,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
                text(f"{final['controller'].upper()} | {run['mode']} | seed {final['seed']}",23,scale=.60)
                text(f"t={float(row['time_s'])-float(run['rows'][0]['time_s']):.2f}s | {row.get('phase','')} | sample {j}",47)
                force=float(row['table_force_n']); text(f"Table: {force:.2f} N | limit {limit:g} N | streak {row.get('force_streak',0)}",327,(80,110,255) if force>=limit else (120,225,150))
                text(f"Fingers L/R: {float(row.get('left_force_n',float('nan'))):.3f} / {float(row.get('right_force_n',float('nan'))):.3f} N",350)
                text(f"Home error: {float(row.get('home_error_mm',float('nan'))):.1f} mm | release streak {row.get('release_streak','-')}",373)
                if last:
                    text(f"STOP: {final['stop_reason']} | audit {final['unified_success']}",396,(120,225,150) if final['unified_success'] else (80,110,255))
                    text(f"Home: {final.get('home_success','N/A')} | confirmed: {final['online_success']} | XY {final['final_xy_error_mm']:.2f} mm",420)
                else: text('Frames are actual policy camera images; no extra render.',400,scale=.45)
                panels.append(panel)
            writer.write(np.hstack(panels))
    finally: writer.release()
    if not path.is_file() or path.stat().st_size==0: raise RuntimeError('No video created')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller',choices=['dls','osc','both'],default='both'); p.add_argument('--reference'); p.add_argument('--seeds'); p.add_argument('--seed',type=int,default=670000); p.add_argument('--episodes',type=int,default=5)
    p.add_argument('--model',default=None); p.add_argument('--out',required=True); p.add_argument('--video',action='store_true'); p.add_argument('--monitor-only',action='store_true',help='Simulation-only diagnostic; both arms of comparison use same rule')
    a=p.parse_args(argv)
    if not 1<=a.episodes<=1000 or a.seed<0: p.error('Invalid episodes/seed')
    pairs,cfg=choose_offsets(a)
    if a.video and len(pairs)>20: p.error('Video intended for <=20 cases; omit --video for main runs')
    out=Path(a.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())): p.error('Use a new/empty output directory')
    from eval_multimodal_v64 import PolicyV64
    from online_rollout_v64 import evaluate_episode
    from online_rollout_v65 import evaluate_return
    from tactile_sensor import TouchReader
    from table_sensor_v62 import derive_scene,TableReader
    from rgbd_geometry import RGBDCameraRig
    from eval_rgbd_sac import js,csvout,sha,paired
    from legacy_exact_rules import BenchmarkRules,wilson_interval
    from legacy_sac_checkpoint import load_legacy_sac
    from envs.panda_dual_controller import PandaDualControllerEnv
    import mujoco,cv2
    defaults=dict(model='models/sac_pickplace_best.zip',width=320,height=240,color='blue',force_on=.2,force_off=.1,site_margin_mm=1.5,table_on=.1,table_off=.05,table_half_depth_mm=3.,table_force_limit_n=100.,force_consecutive=2,release_contact_threshold_n=.01)
    if cfg: defaults.update({k:cfg['settings'][k] for k in defaults if k in cfg['settings']})
    if a.model: defaults['model']=a.model
    settings=ReturnSettings(); b=SimpleNamespace(**defaults); rules=BenchmarkRules(**cfg['rules']) if cfg else BenchmarkRules()
    if cfg and sha(b.model)!=cfg['model_sha256']: raise RuntimeError('Model differs from V6.4 reference')
    if cfg:
        for name,expected in cfg.get('patch_sha256',{}).items():
            if sha(Path(__file__).resolve().parent/name)!=expected: raise RuntimeError('Frozen source mismatch: '+name)
    scene,report=derive_scene(b.site_margin_mm/1000,b.table_half_depth_mm/1000)
    if cfg:
        for key,expected in cfg.get('xml_sha256',{}).items():
            if sha(report[key])!=expected: raise RuntimeError('Scene mismatch: '+key)
    out.mkdir(parents=True,exist_ok=True); (out/'traces').mkdir(); (out/'videos').mkdir() if a.video else None
    meta=dict(version='6.5.1',complete=False,cli=vars(a),settings=defaults,return_settings=vars(settings),rules=vars(rules),model_sha256=sha(b.model),xml_sha256={k:sha(report[k]) for k in ('base_scene','base_robot','scene','robot')},source_sha256={name:sha(Path(__file__).parent/name) for name in ('eval_multimodal_v65.py','online_rollout_v65.py','return_supervisor_v65.py','eval_multimodal_v64.py','online_rollout_v64.py','online_rollout_v63.py','online_rollout_v62.py','sensor_state_v62.py','rgbd_geometry.py','rgbd_policy.py')},env_sha256=sha(inspect.getfile(PandaDualControllerEnv)),mujoco=mujoco.__version__,opencv=cv2.__version__,python=platform.python_version(),MUJOCO_GL=os.environ.get('MUJOCO_GL'),scope='simulation only; V6.5.1 changes task protocol by adding return before final audit')
    js(out/'config.json',meta); csvout(out/'offsets.csv',[dict(seed=s,offset_x_m=o[0],offset_y_m=o[1]) for s,o in pairs])
    class RecordingRig(RGBDCameraRig):
        last_rgb=None
        def capture(self):
            frames=super().capture()
            if a.video: self.last_rgb=tuple(f.rgb.copy() for f in frames)
            return frames
    class RecordingPolicy(PolicyV64):
        def __init__(self,*args): super().__init__(*args); self.frames=[]
        def online_sense(self): self.rig.last_rgb=None; return super().online_sense()
        def log_truth(self,row,obs=None):
            super().log_truth(row,obs)
            if a.video: self.frames.append(self.rig.last_rgb)
    rows=[]; ctrls=['dls','osc'] if a.controller=='both' else [a.controller]
    for ctrl in ctrls:
        env=PandaDualControllerEnv(controller=ctrl,task='pickplace',max_episode_steps=600,osc_kp=150.,osc_damping_ratio=1.,scene_path=scene); rig=None
        try:
            if tuple(env.observation_space.shape)!=(46,) or tuple(env.action_space.shape)!=(4,) or not np.isclose(env.control_dt,.04) or env.model.nu!=8 or not np.isclose(env.s4.CUBE_HALF_WIDTH,.02) or not np.allclose(env.transfer_xy,[0,.06]): raise RuntimeError('Unexpected environment interface')
            rig=RecordingRig(env.model,env.data,b.width,b.height); finger=TouchReader(env.model); table=TableReader(env.model); model=load_legacy_sac(b.model,env); model.policy.set_training_mode(False)
            for seed,off in pairs:
                runs=[]
                for mode in ('v64_baseline','v65_return'):
                    policy=RecordingPolicy(model,env,'multimodal_full' if a.monitor_only else 'multimodal_guarded',rig,b,finger,table,report['table']['table_z_m'])
                    kwargs=dict(seed=seed,offset=off,rules=rules,save_trace=True)
                    result,trace=evaluate_episode(policy,env,**kwargs) if mode=='v64_baseline' else evaluate_return(policy,env,settings=settings,**kwargs)
                    result=dict(condition=mode,offset_x_m=off[0],offset_y_m=off[1],**result); rows.append(result); csvout(out/'episodes.csv',rows)
                    stem=f'{ctrl}_{mode}_{seed}'; csvout(out/'traces'/f'{stem}_sensors.csv',policy.rows); csvout(out/'traces'/f'{stem}_physics.csv',trace)
                    if a.video:
                        if len(policy.frames)!=len(policy.rows): raise RuntimeError('Frame/log mismatch')
                        runs.append(dict(mode=mode,result=result,rows=policy.rows,frames=policy.frames))
                    print(ctrl,seed,mode,'stop',result['stop_reason'],'physical',result['unified_success'],'home',result.get('home_success'),flush=True)
                if a.video: write_video(out/'videos'/f'{ctrl}_{seed}_comparison.mp4',runs,cv2,b.table_force_limit_n)
        finally:
            if rig is not None: rig.close()
            env.close()
    summary=[]; comparisons=[]
    for ctrl in ctrls:
        groups={m:[r for r in rows if r['controller']==ctrl and r['condition']==m] for m in ('v64_baseline','v65_return')}
        for mode,g in groups.items():
            n=len(g); k=sum(r['unified_success'] for r in g); lo,hi=wilson_interval(k,n)
            summary.append(dict(controller=ctrl,condition=mode,n=n,successes=k,success_rate=k/n,ci_low=lo,ci_high=hi,online_successes=sum(r['online_success'] for r in g),confirmed_and_audited=sum(r['confirmed_and_audited'] for r in g),home_successes=sum(r['home_success'] for r in g) if mode=='v65_return' else None,pick_place_return_successes=sum(r['pick_place_return_success'] for r in g) if mode=='v65_return' else None,overload_aborts=sum(r['stop_reason']=='table_overload' for r in g),overload_episodes=sum(r['overload_detected'] for r in g),mean_peak_table_force_n=float(np.mean([r['table_force_peak_n'] for r in g])),audit_complete=sum(r['audit_complete'] for r in g)))
        for endpoint in ('unified_success','confirmed_and_audited'):
            x,y=({r['seed']:bool(r[endpoint]) for r in groups[m]} for m in groups)
            comparisons.append(dict(controller=ctrl,endpoint=endpoint,**paired(x,y)))
    js(out/'summary.json',summary); csvout(out/'summary.csv',summary); js(out/'paired_comparisons.json',comparisons); csvout(out/'paired_comparisons.csv',comparisons)
    meta['complete']=True; js(out/'config.json',meta)

if __name__=='__main__': main()
