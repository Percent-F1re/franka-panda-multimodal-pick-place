"""Record a selected, historically paired RGB-D-assisted demonstration.
Run from the repository root. Only policy camera frames are recorded; the final
frame is captured after the unchanged physics audit has completed.
"""
import argparse, csv, json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT / "src"))
from eval_rgbd_sac import Policy,make_env,sha
from rgbd_geometry import RGBDCameraRig,color_mask
from legacy_exact_rules import BenchmarkRules
from legacy_dual_benchmark import eval_one


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='models/sac_pickplace_best.zip'); p.add_argument('--seed',type=int,default=42000)
    p.add_argument('--out',type=Path,default=Path('evaluation/demo_rgbd'))
    a=p.parse_args();ref=ROOT/'results/rgbd_dual_main_100'
    cfg=json.loads((ref/'config.json').read_text(encoding='utf-8-sig'))
    if sha(a.model)!=cfg['model_sha256']:p.error('Checkpoint does not match the recorded experiment.')
    for name,h in cfg['patch_sha256'].items():
        if sha(ROOT / "src" / name)!=h: p.error('Frozen RGB-D source mismatch: '+name)
    with (ref/'offsets.csv').open(encoding='utf-8-sig') as f: offs={int(r['seed']):[float(r['offset_x_m']),float(r['offset_y_m'])] for r in csv.DictReader(f)}
    with (ref/'episodes.csv').open(encoding='utf-8-sig') as f: expected={r['controller']:r for r in csv.DictReader(f) if r['condition']=='position_velocity' and int(r['seed'])==a.seed}
    if a.seed not in offs or set(expected)!={'dls','osc'}:p.error('Unknown paired seed.')
    if a.out.exists() and any(a.out.iterdir()):p.error('Use a new/empty output directory.')
    a.out.mkdir(parents=True,exist_ok=True)
    import cv2
    from legacy_sac_checkpoint import load_legacy_sac
    class Rig(RGBDCameraRig):
        def __init__(self,*args):super().__init__(*args);self.panels=[]
        def capture(self):
            frames=super().capture(); views=[]
            for f in frames:
                rgb=cv2.cvtColor(f.rgb,cv2.COLOR_RGB2BGR); mask=color_mask(f.rgb,'blue')
                overlay=rgb.copy(); overlay[mask]=(overlay[mask].astype(float)*.6+np.array([70,210,255])*.4).astype(np.uint8)
                views.append(np.hstack([rgb,overlay]))
            self.panels.append(np.vstack(views));return frames
    runs={};report={}
    for ctrl in ('dls','osc'):
        env=make_env(ctrl,SimpleNamespace(),{},{}); rig=None
        try:
            rig=Rig(env.model,env.data,320,240);model=load_legacy_sac(a.model,env);model.policy.set_training_mode(False)
            policy=Policy(model,env,'position_velocity',rig,'blue')
            result,_=eval_one(policy,env,seed=a.seed,offset=offs[a.seed],post_hold='target',rules=BenchmarkRules(**cfg['rules']))
            if len(rig.panels)!=len(policy.rows):raise RuntimeError('Frame/log mismatch')
            rig.capture();runs[ctrl]=(rig.panels,policy.rows,result)
            report[ctrl]={'result':result,'historical_success':expected[ctrl]['unified_success'],'success_matches':str(result['unified_success'])==expected[ctrl]['unified_success'],'historical_final_xy_mm':float(expected[ctrl]['final_xy_error_mm'])}
        finally:
            if rig:rig.close()
            env.close()
    # Separate panels for controllers; use actual pre-action samples at 25 Hz.
    path=a.out/'rgbd_comparison.mp4';w=1280;h=555
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),25,(w,h))
    if not writer.isOpened():raise RuntimeError('Cannot open MP4 writer')
    try:
        for i in range(max(len(x[0]) for x in runs.values())+50):
            panels=[]
            for ctrl,(frames,rows,result) in runs.items():
                j=min(i,len(frames)-1);last=j==len(frames)-1;im=np.full((h,640,3),24,np.uint8);im[40:520]=frames[j]
                def text(s,y,col=(230,230,230)):cv2.putText(im,s,(10,y),cv2.FONT_HERSHEY_SIMPLEX,.54,col,1,cv2.LINE_AA)
                text(f'{ctrl.upper()} | RGB-D assisted | seed {a.seed} | RGB / raw HSV overlay',25)
                if last:text(f'POST-AUDIT | success={result["unified_success"]} | XY={result["final_xy_error_mm"]:.2f} mm',542)
                else:
                    row=rows[j];text(f'Policy step {j} | tracking: {row["source"]}',542)
                panels.append(im)
            writer.write(np.hstack(panels))
    finally:writer.release()
    (a.out/'demo_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(path);print('Review the actual video and demo_report.json before publishing.')

if __name__=='__main__':main()
