"""Estimator and online termination take only sensor/kinematic data, no env."""
from collections import deque
import numpy as np
from rgbd_policy import VelocityKF, rebuild

class History:
    """Match original actor semantics (not the independent audit dwell)."""
    def __init__(self,n=5): self.n=n; self.streak=0; self.lift=False; self.transfer=False
    def step(self,p,start,c,fresh):
        if not fresh:
            self.streak=0
        else:
            airborne=not c[0] and p[2]-start[2]>=.04
            self.streak=self.streak+1 if airborne and c[1] and c[2] else 0
            self.lift=self.lift or self.streak>=self.n
            self.transfer=self.transfer or (self.lift and airborne and np.linalg.norm(p[:2]-start[:2])>=.035)
        return np.array([self.lift,self.transfer],np.float32)

class FusionTracker:
    def __init__(self,dt,table_z,hold_steps=5,max_missing=5,table_gate=.012,finger_gate=.035):
        self.dt=dt; self.table_z=table_z; self.hist=History(hold_steps); self.kf=VelocityKF(dt)
        self.max_missing=max_missing; self.table_gate=table_gate; self.finger_gate=finger_gate
        self.start=None; self.p=None; self.anchor=None; self.missing=0
    @property
    def target(self): return None if self.start is None else self.start[:2]+np.array([0.,.06])
    def step(self,position,r,R,grasp_local,touch,support):
        hand=r[21:24].astype(float); R=np.asarray(R,float); grasp=hand+R@grasp_local
        touch=np.asarray(touch,np.float32)
        if touch.shape!=(2,) or not np.isin(touch,[0,1]).all(): raise ValueError('Invalid touch flags')
        if position is not None:
            self.p=np.asarray(position,float).copy()
            if self.p.shape!=(3,) or not np.isfinite(self.p).all(): raise ValueError('Invalid position')
            self.missing=0; source='rgbd'
            if self.start is None: self.start=self.p.copy()
            self.anchor=R.T@(self.p-hand) if np.all(touch) and np.linalg.norm(self.p-grasp)<=self.finger_gate else None
        else:
            self.missing+=1
            if self.p is None or self.missing>self.max_missing:
                self.anchor=None; self.kf.step(None); self.hist.streak=0
                return None,None,None,None,'lost'
            if self.anchor is not None and np.all(touch):
                self.p=hand+R@self.anchor; source='hand_tracking'
            else:
                self.anchor=None; source='last_position'
        v=self.kf.step(self.p if source=='rgbd' else None)
        if source=='hand_tracking': v=r[24:27].astype(float)
        if source=='last_position': v=np.zeros(3)
        fingers=touch if np.linalg.norm(self.p-grasp)<=self.finger_gate else np.zeros(2,np.float32)
        table=bool(support and abs(self.p[2]-self.table_z-.02)<=self.table_gate)
        c=np.r_[float(table),fingers].astype(np.float32)
        h=self.hist.step(self.p,self.start,c,source!='last_position')
        return self.p.copy(),v,c,h,source
    def observation(self,r,p,v,c,h): return rebuild(r,p,v,c,h,self.target)

class OnlineStop:
    """Sensor-only place streak; missing/stale frames cannot certify stability.
    This is a simulation stop proposal, not a certified hardware safety system.
    """
    def __init__(self,window_steps,table_z):
        self.window=deque(maxlen=window_steps); self.streak=0; self.table_z=table_z
    def step(self,p,v,c,h,target,source):
        if source=='lost':
            self.window.clear(); self.streak=0; return 'tracking_lost'
        if source!='rgbd':
            self.window.clear(); self.streak=0; return None
        self.window.append(np.asarray(p,float).copy())
        drift=np.max(np.linalg.norm(np.asarray(self.window)-self.window[0],axis=1))
        ok=(len(self.window)==self.window.maxlen and np.all(h) and c[0] and not c[1] and not c[2]
            and np.linalg.norm(p[:2]-target)<=.02 and abs(p[2]-self.table_z-.02)<=.01
            and np.linalg.norm(v)<=.03 and drift<=.01)
        self.streak=self.streak+1 if ok else 0
        return 'sensor_place' if self.streak>=3 else None
