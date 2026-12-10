"""Independent test-time DR for frozen V6.5.1. No training or core edits."""
import argparse,csv,io,inspect,json,hashlib,os,platform
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from domain_randomization_v651 import SCENARIOS,generate_design,CommandedTargetTracker,CaseResetMixin,statistics
from eval_multimodal_v65 import read_reference
from return_supervisor_v65 import ReturnSettings
from legacy_exact_rules import BenchmarkRules
from eval_rgbd_sac import js,csvout,sha


def read_frozen(reference,model_override=None):
    read=read_reference(reference); cfg=json.loads(read('config.json'))
    if cfg.get('version')!='6.5.1' or not cfg.get('complete') or cfg['cli'].get('monitor_only'):
        raise ValueError('Need completed guarded V6.5.1 reference')
    defaults=dict(cfg['settings']); settings=ReturnSettings(**cfg['return_settings']); rules=BenchmarkRules(**cfg['rules'])
    if defaults['table_force_limit_n']!=100. or defaults['force_consecutive']!=2: raise ValueError('Expected frozen 100 N / 2-sample guard')
    if model_override: defaults['model']=model_override
    if sha(defaults['model'])!=cfg['model_sha256']: raise RuntimeError('Frozen checkpoint hash mismatch')
    for name,h in cfg['source_sha256'].items():
        if sha(Path(__file__).resolve().parent/name)!=h: raise RuntimeError('Frozen source mismatch: '+name)
    return read,cfg,defaults,settings,rules


def baseline_check(read,rows,design):
    """Check matching reference offsets and endpoints, never use outcomes to tune."""
    old={int(r['seed']):r for r in csv.DictReader(io.StringIO(read('offsets.csv')))}
    ref={(r['controller'],int(r['seed'])):r for r in csv.DictReader(io.StringIO(read('episodes.csv'))) if r['condition']=='v65_return'}
    cases={c['seed']:c for c in design.get('baseline',[])}
    checks=[]
    for r in rows:
        if r['scenario']!='baseline' or r['seed'] not in old or (r['controller'],r['seed']) not in ref: continue
        oldoff=old[r['seed']]; c=cases[r['seed']]
        if not np.array_equal(c['xy_offset'],[float(oldoff['offset_x_m']),float(oldoff['offset_y_m'])]): continue
        before=ref[r['controller'],r['seed']]; diff=[]
        for k in ('unified_success','online_success','home_success','stop_reason','actor_steps','return_steps'):
            if str(r[k])!=before[k]: diff.append(k)
        for k in ('final_xy_error_mm','table_force_peak_n','final_home_error_mm'):
            if not np.isclose(float(r[k]),float(before[k]),atol=1e-8,rtol=0): diff.append(k)
        checks.append(dict(controller=r['controller'],seed=r['seed'],matches=not diff,differences=diff))
    return dict(matched_cases=len(checks),all_match=all(r['matches'] for r in checks) if checks else None,checks=checks)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller',choices=['both','dls','osc'],default='both')
    p.add_argument('--scenarios',default='all',help='all or comma-separated: '+','.join(SCENARIOS))
    p.add_argument('--episodes',type=int,default=5); p.add_argument('--seed',type=int,default=680000)
    p.add_argument('--reference',default='results/v651_paired_100',help='V6.5.1 completed result directory or ZIP; frozen hashes/settings')
    p.add_argument('--model',help='Optional checkpoint path override, must match SHA256')
    p.add_argument('--out',required=True); p.add_argument('--design-only',action='store_true',help='Save the exact paired plan without simulator/model')
    a=p.parse_args(argv); scenarios=list(SCENARIOS) if a.scenarios=='all' else [s.strip() for s in a.scenarios.split(',')]
    design=generate_design(a.seed,a.episodes,scenarios)
    ctrls=['dls','osc'] if a.controller=='both' else [a.controller]
    out=Path(a.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())): p.error('Use a new/empty output directory')
    out.mkdir(parents=True,exist_ok=True)
    js(out/'design.json',design)
    cases=[c for group in design.values() for c in group]
    csvout(out/'design.csv',[dict(scenario=c['scenario'],index=c['index'],seed=c['seed'],offset_x_m=c['xy_offset'][0],offset_y_m=c['xy_offset'][1],mass_scale=c['mass_scale'],friction_scale=c['friction_scale'],target_delta_x_m=c['target_delta_xy'][0],target_delta_y_m=c['target_delta_xy'][1],commanded_transfer_mm=1000*float(np.linalg.norm(np.array([0.,.06])+c['target_delta_xy']))) for c in cases])
    if a.design_only: print('Design saved:',len(cases),'cases;',len(cases)*len(ctrls),'planned episodes'); return
    read,cfg,defaults,settings,rules=read_frozen(a.reference,a.model)
    b=SimpleNamespace(**defaults)
    from eval_multimodal_v64 import PolicyV64
    from online_rollout_v65 import evaluate_return
    from tactile_sensor import TouchReader
    from table_sensor_v62 import derive_scene,TableReader
    from rgbd_geometry import RGBDCameraRig
    from eval_rgbd_sac import metrics
    from legacy_sac_checkpoint import load_legacy_sac
    from envs.panda_dual_controller import PandaDualControllerEnv
    from envs.panda_domain_randomization import RobustPandaDualControllerEnv
    import mujoco,cv2,robosuite
    if sha(inspect.getfile(PandaDualControllerEnv))!=cfg['env_sha256']: raise RuntimeError('Original environment hash mismatch')
    scene,report=derive_scene(b.site_margin_mm/1000,b.table_half_depth_mm/1000)
    xml={k:sha(report[k]) for k in cfg['xml_sha256']}
    if xml!=cfg['xml_sha256']: raise RuntimeError('Frozen XML mismatch')
    class BaselineEnv(CaseResetMixin,PandaDualControllerEnv): pass
    class RandomizedEnv(CaseResetMixin,RobustPandaDualControllerEnv): pass
    meta=dict(version='6.5.1-domain-randomization',complete=False,cli=vars(a),scenarios={s:SCENARIOS[s] for s in scenarios},settings=defaults,return_settings=vars(settings),rules=vars(rules),model_sha256=cfg['model_sha256'],xml_sha256=xml,env_sha256=cfg['env_sha256'],frozen_source_sha256=cfg['source_sha256'],dr_env_sha256=sha(inspect.getfile(RobustPandaDualControllerEnv)),new_source_sha256={n:sha(Path(__file__).parent/n) for n in ('domain_randomization_v651.py','eval_domain_randomization_v651.py')},design_sha256=sha(out/'design.json'),expected_episodes=len(cases)*len(ctrls),mujoco=mujoco.__version__,robosuite=getattr(robosuite,'__version__','unknown'),opencv=cv2.__version__,numpy=np.__version__,python=platform.python_version(),MUJOCO_GL=os.environ.get('MUJOCO_GL'),scope='test-time physics/task randomization only; no true object input to actor, no sensor noise, not hardware validation')
    js(out/'config.json',meta); (out/'traces').mkdir()
    rows=[]; perception=[]
    for s in scenarios:
        path=out/'traces'/s; path.mkdir()
        for ctrl in ctrls:
            cls=BaselineEnv if s=='baseline' else RandomizedEnv
            env=cls(controller=ctrl,task='pickplace',max_episode_steps=600,random_xy_range_m=max(.04,SCENARIOS[s][2]),osc_kp=150.,osc_damping_ratio=1.,scene_path=scene); rig=None; frames=[]
            try:
                if tuple(env.observation_space.shape)!=(46,) or tuple(env.action_space.shape)!=(4,) or env.model.nu!=8 or not np.isclose(env.control_dt,.04) or not np.isclose(env.s4.CUBE_HALF_WIDTH,.02) or not np.allclose(env.transfer_xy,[0.,.06]) or not np.isclose(env.table_z,report['table']['table_z_m']): raise RuntimeError('Unexpected environment interface')
                rig=RGBDCameraRig(env.model,env.data,b.width,b.height); finger=TouchReader(env.model); table=TableReader(env.model)
                model=load_legacy_sac(b.model,env); model.policy.set_training_mode(False)
                for c in design[s]:
                    pol=PolicyV64(model,env,'multimodal_guarded',rig,b,finger,table,report['table']['table_z_m'])
                    # The only DR quantity received by the policy: task-specified target displacement.
                    pol.track=CommandedTargetTracker(env.control_dt,pol.track.table_z,env.hold_lift_steps,target_delta_xy=c['target_delta_xy'])
                    with env.bind_case(c):
                        res,trace=evaluate_return(pol,env,seed=c['seed'],offset=c['xy_offset'],rules=rules,settings=settings,save_trace=True)
                    res.update(scenario=s,index=c['index'],offset_x_m=c['xy_offset'][0],offset_y_m=c['xy_offset'][1],mass_scale=c['mass_scale'],friction_scale=c['friction_scale'],target_delta_x_m=c['target_delta_xy'][0],target_delta_y_m=c['target_delta_xy'][1],commanded_transfer_mm=1000*float(np.linalg.norm(np.array([0.,.06])+c['target_delta_xy'])),return_duration_s=res['return_steps']*env.control_dt,**env._case_audit)
                    # Verify target stays based on the initial sensor estimate, including final confirmation.
                    for row in pol.rows:
                        if 'target_x' in row:
                            if not np.allclose([row['target_x'],row['target_y']],pol.track.target,rtol=0,atol=1e-12): raise RuntimeError('Target drift within episode')
                    stem=f'{ctrl}_{c["seed"]}'; csvout(path/f'{stem}_sensors.csv',pol.rows)
                    if trace: csvout(path/f'{stem}_physics.csv',trace)
                    else: (path/f'{stem}_physics.csv').write_text('step,time_s,phase\n',encoding='utf-8-sig')
                    res['commanded_transfer_below_audit_min']=bool(res['commanded_transfer_mm']<rules.min_transfer_mm)
                    rows.append(res); csvout(out/'episodes.csv',rows)
                    frames.extend(r for r in pol.rows if r.get('actor_executed') and 'true_table' in r and 'detected' in r)
                    print(s,ctrl,c['seed'],res['stop_reason'],'success=',res['unified_success'],'home=',res['home_success'],flush=True)
                perception.append(dict(scenario=s,controller=ctrl,actor_frames=len(frames),metrics=metrics(frames)))
                js(out/'perception.json',perception)
            finally:
                if rig is not None: rig.close()
                env.close()
    if len(rows)!=meta['expected_episodes']: raise RuntimeError('Incomplete experiment')
    summary,comparisons=statistics(rows,scenarios,ctrls)
    js(out/'summary.json',summary); csvout(out/'summary.csv',summary); js(out/'paired_comparisons.json',comparisons); csvout(out/'paired_comparisons.csv',comparisons)
    check=baseline_check(read,rows,design); js(out/'baseline_reference_check.json',check)
    meta['complete']=True; meta['baseline_reference_match']=check['all_match']; js(out/'config.json',meta)
    if check['all_match'] is False: print('WARNING: baseline differs from reference; review before formal run',flush=True)
    print('Complete:',len(rows),'episodes;',out,flush=True)

if __name__=='__main__': main()
