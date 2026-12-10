"""Generate README figures from the archived experiment exports; no simulation."""
from pathlib import Path
import csv, json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import Patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT / "src"))
from legacy_exact_rules import wilson_interval
from rgbd_geometry import Frame, extract, fit_cube
OUT=ROOT/'assets/plots'; OUT.mkdir(parents=True,exist_ok=True)
BLUE='#3979c5'; GREEN='#159780'; GRAY='#9ca3af'; ORANGE='#d97706'; DARK='#243244'
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':DARK,'axes.titlecolor':DARK,'xtick.color':DARK,'ytick.color':DARK,'text.color':DARK,'figure.facecolor':'white','savefig.facecolor':'white','axes.grid':False,'font.family':'DejaVu Sans'})
def rows(dataset):
    with (ROOT/'results'/dataset/'episodes.csv').open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def subset(rs,**kw):return [r for r in rs if all(r[k]==str(v) for k,v in kw.items())]
def rate(rs):
    n=len(rs); k=sum(r['unified_success']=='True' for r in rs); lo,hi=wilson_interval(k,n); return k/n, k/n-lo,hi-k/n
def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=200,bbox_inches='tight',pad_inches=.15); plt.close(fig)
def bars(ax,groups,series):
    x=np.arange(len(groups)); width=.34
    for i,(name,color,values) in enumerate(series):
        a=np.array(values); b=ax.bar(x+(i-.5)*width,a[:,0],width,color=color,label=name,yerr=a[:,1:].T,capsize=3,error_kw={'lw':1.1,'capthick':1.1},zorder=3)
        for rect,v in zip(b,a[:,0]): ax.text(rect.get_x()+width/2,v-.145,f'{v:.0%}',ha='center',va='center',fontsize=10,color='white',weight='bold')
    ax.set_xticks(x,groups); ax.set_ylim(0,1.13); ax.set_yticks(np.arange(0,1.01,.2));ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.18,zorder=0);ax.legend(frameon=False,loc='upper center',ncols=2,bbox_to_anchor=(.5,1.04))
# 1: observation sources, with Stage II target caveat in caption/README.
fig,ax=plt.subplots(figsize=(9,3.1),layout='constrained'); labels=['State-based','RGB-D assisted','Multimodal']
values=np.array([[30,0,16],[30,11,5],[30,16,0]]); colors=[GRAY,BLUE,ORANGE]; left=np.zeros(3)
for i,(c,l) in enumerate(zip(colors,['Robot state / command history','Reconstructed object dimensions','Direct object-state dimensions'])):
    ax.barh(labels,values[:,i],left=left,color=c,height=.55,label=l)
    for j,v in enumerate(values[:,i]):
        if v:ax.text(left[j]+v/2,j,f'{v}D',ha='center',va='center',color='white',weight='bold')
    left+=values[:,i]
ax.invert_yaxis();ax.set_xlim(0,46);ax.set_xlabel('SAC observation dimensions (46 total)');ax.set_xticks([0,10,20,30,40,46]);ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.27),ncol=3,fontsize=9);ax.set_title('Progressive observation reconstruction',loc='left',weight='bold');save(fig,'observation_reconstruction')
# 2: RGB-D recorded preview, back-projected mask points, no synthetic imagery.
base=ROOT/'results/rgbd_dual_main_100/previews/dls_position_velocity'
fig=plt.figure(figsize=(11,5.2),layout='constrained'); gs=fig.add_gridspec(2,4,width_ratios=[1,1,1,1.45]); clouds=[]; origins=[]
for i in range(2):
    pre=base/f'view{i}'; rgb=plt.imread(str(pre)+'_rgb.png'); dep=np.load(str(pre)+'_depth_m.npy',allow_pickle=False); mask=plt.imread(str(pre)+'_mask.png')>0.5; camera=json.loads(Path(str(pre)+'_camera.json').read_text());
    if mask.ndim==3:mask=mask[...,0]
    rgb8=(rgb[...,:3]*255).astype(np.uint8) if rgb.dtype.kind=='f' else rgb[...,:3]
    frame=Frame(rgb8,dep,**camera); clouds.append(extract(frame,.38,'blue')); origins.append(frame.origin);
    for j,(im,title) in enumerate([(rgb8,'RGB'),(dep,'Depth (relative color)' ),(mask,'HSV mask')]):
        a=fig.add_subplot(gs[i,j]);a.imshow(im,cmap='viridis' if j==1 else 'gray' if j==2 else None);a.set_title(f'View {i+1} · {title}',fontsize=10);a.axis('off')
ax=fig.add_subplot(gs[:,3],projection='3d');
for i,c in enumerate(clouds):
    ax.scatter(*(c.T*1000),s=2,alpha=.6,c=[BLUE,GREEN][i],label=f'View {i+1}')
d=fit_cube(clouds,origins)
if d.position is not None:
    ax.scatter(*(d.position*1000),marker='x',s=85,c=ORANGE,label='Estimated center')
ax.set(xlabel='X (mm)',ylabel='Y (mm)',zlabel='Z (mm)',title='Filtered 3D points + fit');ax.legend(loc='upper left',fontsize=8,frameon=False);ax.view_init(22,40)
fig.suptitle('Dual-view RGB-D perception · recorded simulation frames',weight='bold');save(fig,'rgbd_pipeline')
# 3: formal retreat ablation with sampled force and count, exact paired records.
rs=rows('v651_paired_100'); groups=['DLS','OSC']; modes=['v64_baseline','v65_return']; fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained');
bars(axes[0],groups,[(n,c,[rate(subset(rs,controller=g.lower(),condition=m)) for g in groups]) for m,n,c in zip(modes,['Without return','With return'],[GRAY,GREEN])]);axes[0].set_title('Physical success',loc='left',weight='bold');
for ax,title,func,fmt in [(axes[1],'Force-triggered aborts',lambda r:sum(x['stop_reason']=='table_overload' for x in r),'{:.0f}'),(axes[2],'Mean sampled peak force (N)',lambda r:np.mean([float(x['table_force_peak_n']) for x in r]),'{:.1f}')]:
    x=np.arange(2)
    for i,(m,c) in enumerate(zip(modes,[GRAY,GREEN])):
        vals=[func(subset(rs,controller=g.lower(),condition=m)) for g in groups]; b=ax.bar(x+(i-.5)*.34,vals,.34,color=c);ax.bar_label(b,labels=[fmt.format(v) for v in vals],padding=3,fontsize=10)
    ax.set_xticks(x,groups);ax.set_ylim(0,max(1,ax.get_ylim()[1])*1.18);ax.set_title(title,loc='left',weight='bold');ax.grid(axis='y',alpha=.15)
fig.suptitle('Post-placement retreat ablation · 100 paired cases per controller',weight='bold');save(fig,'retreat_ablation')
# 4: representative trace: same original offset and seed.
fig,ax=plt.subplots(figsize=(9,3.5),layout='constrained')
for m,c,n in zip(modes,[GRAY,GREEN],['Without return','With return']):
    p=ROOT/'results/v651_paired_100/traces'/f'dls_{m}_680003_sensors.csv'; rr=list(csv.DictReader(p.open(encoding='utf-8-sig'))); t=np.array([float(r['time_s']) for r in rr]);t-=t[0]; f=[float(r['table_force_n']) for r in rr];ax.plot(t,f,label=n,color=c,lw=1.7)
    if m=='v65_return':
        ids=[i for i,r in enumerate(rr) if r.get('handover')=='True' or r.get('phase')=='retreat'];
        if ids:ax.axvline(t[ids[0]],color=GREEN,ls=':',lw=1.2,label='Return begins')
ax.axhline(100,ls='--',color=ORANGE,label='100 N rule (two samples)');ax.set(xlabel='Simulation time (s)',ylabel='Sampled table force (N)',title='DLS example · paired seed 680003');ax.legend(frameon=False,ncol=2);ax.grid(alpha=.15);save(fig,'retreat_force_example')
# 5: seven scenarios, Wilson intervals and observed perception metrics.
rs=rows('v651_dr_final_100'); scenarios=['baseline','mass_random','friction_random','object_position_wide','target_position_random','combined_mild','combined_hard'];names=['Baseline','Mass','Friction','Object XY','Target XY','Mild','Hard'];fig,ax=plt.subplots(figsize=(10,4),layout='constrained');bars(ax,names,[(c.upper(),col,[rate(subset(rs,scenario=s,controller=c)) for s in scenarios]) for c,col in [('dls',BLUE),('osc',GREEN)]]);ax.set_title('Physical domain randomization · 1,400 episodes',loc='left',weight='bold');save(fig,'multimodal_domain_randomization')
print('Generated',len(list(OUT.glob('*.png'))),'PNG figures in',OUT)
