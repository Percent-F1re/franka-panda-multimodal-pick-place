"""Minimal tactile ablation of the existing RGB-D tracker.
Estimator takes sensor/kinematic values only; never receives env or truth obs.
"""
import numpy as np
from rgbd_policy import VelocityKF, History, rebuild


class TactileTracker:
    def __init__(self, dt, table_z, hold_steps=5, max_missing=5):
        self.table_z=float(table_z); self.kf=VelocityKF(dt)
        self.hist=History(hold_steps); self.max_missing=max_missing
        self.start=None; self.p=None; self.anchor=None; self.missing=0

    def step(self, detection, r, hand_R, grasp_local, touch):
        hand=r[21:24].astype(float); R=np.asarray(hand_R,float)
        grasp=hand+R@grasp_local
        touch=np.asarray(touch,dtype=np.float32)
        if touch.shape != (2,) or not np.isin(touch,[0,1]).all():
            raise ValueError('Expected two decoded contact flags')
        if detection.position is not None:
            self.p=np.asarray(detection.position,float).copy(); self.missing=0; source='rgbd'
            if self.start is None: self.start=self.p.copy()
            # Require target vicinity to reduce unrelated finger contacts.
            valid_touch=touch if np.linalg.norm(self.p-grasp)<=.035 else np.zeros(2,np.float32)
            self.anchor=R.T@(self.p-hand) if np.all(valid_touch) else None
        else:
            self.missing+=1; source='lost'
            if self.p is None or self.missing>self.max_missing:
                self.anchor=None; self.kf.step(None)
                # A lost observation cannot contribute to a continuous lift streak.
                self.hist.streak=0
                return None,None,None,None,source
            if self.anchor is not None and np.all(touch):
                self.p=hand+R@self.anchor; source='hand_tracking'
            else:
                self.anchor=None; source='last_position'
        v=self.kf.step(self.p if source=='rgbd' else None)
        if source=='hand_tracking': v=r[24:27].astype(float)
        if source=='last_position': v=np.zeros(3)
        valid_touch=touch if np.linalg.norm(self.p-grasp)<=.035 else np.zeros(2,np.float32)
        c=np.r_[float(abs(self.p[2]-(self.table_z+.02))<=.012),valid_touch].astype(np.float32)
        # Stale position is not evidence of a new physical event.
        if source=='last_position':
            self.hist.streak=0; h=np.array([self.hist.lift,self.hist.transfer],np.float32)
        else: h=self.hist.update(self.p,self.start,c)
        return self.p.copy(),v,c,h,source

    def observation(self, r,p,v,c,h):
        return rebuild(r,p,v,c,h,self.start[:2]+np.array([0.,.06]))
