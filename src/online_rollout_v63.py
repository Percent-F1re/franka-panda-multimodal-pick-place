"""V6.3 sensor confirmation within the existing one-second hold.
Simulation-only supervisory stop; not a hardware safety controller.
"""
import math
from collections import Counter
import numpy as np
from online_rollout_v62 import advance
from legacy_exact_benchmark import sample_physics
from legacy_exact_rules import audit_events, audit_final


class ForceMonitor:
    """Consecutive policy-rate samples above a provisional table force limit."""
    def __init__(self, limit_n=100., consecutive=2):
        if not np.isfinite(limit_n) or limit_n <= 0 or consecutive < 1:
            raise ValueError('Invalid force monitor settings')
        self.limit_n=float(limit_n); self.consecutive=int(consecutive)
        self.streak=0; self.peak=0.

    def step(self, force):
        if not np.isfinite(force) or force < 0:
            return 'invalid_sensor'
        self.peak=max(self.peak,float(force))
        self.streak=self.streak+1 if force >= self.limit_n else 0
        return 'table_overload' if self.streak >= self.consecutive else None


def confirmation_failures(row, rules, table_z):
    """Check fresh sensor-only evidence; no true_* fields are read."""
    if row.get('source') != 'rgbd': return ['tracking_not_fresh']
    required=('est_x','est_y','est_z','est_vx','est_vy','est_vz','target_x','target_y',
              'est_lift','est_transfer','est_table','est_left','est_right','touch_left','touch_right','touch_table')
    if any(k not in row for k in required) or not np.isfinite([row[k] for k in required]).all():
        return ['invalid_estimate']
    p=np.array([row['est_x'],row['est_y'],row['est_z']]); v=np.array([row['est_vx'],row['est_vy'],row['est_vz']])
    failures=[]
    if not (row['est_lift'] and row['est_transfer']): failures.append('history')
    if not (row['est_table'] and row['touch_table']): failures.append('support')
    if any(row[k] for k in ('est_left','est_right','touch_left','touch_right')): failures.append('finger_contact')
    if np.linalg.norm(p[:2]-[row['target_x'],row['target_y']])*1000 > rules.xy_tol_mm: failures.append('xy')
    if abs(p[2]-table_z-.02)*1000 > rules.z_tol_mm: failures.append('z')
    if np.linalg.norm(v) > rules.speed_tol_m_s: failures.append('speed')
    return failures


class Confirmation:
    """Conservative: any bad sampled frame invalidates a candidate; no retry."""
    def __init__(self,rules,table_z):
        self.rules=rules; self.table_z=table_z; self.frames=[]; self.failures=Counter()
    def add(self,row):
        failures=confirmation_failures(row,self.rules,self.table_z)
        if not failures or all(k in row for k in ('est_x','est_y','est_z')) and row.get('source')=='rgbd':
            self.frames.append((float(row['time_s']),np.array([row['est_x'],row['est_y'],row['est_z']],float)))
        self.failures.update(failures)
        row['verification_frame_ok']=int(not failures)
        row['verification_failures']=';'.join(failures)
    def finish(self,complete):
        if not complete: self.failures['hold_incomplete']+=1
        if len(self.frames)<2: self.failures['drift_unavailable']+=1
        else:
            end=self.frames[-1][0]; cutoff=end-self.rules.drift_window_s
            # Include nearest sample at or before cutoff to span full window.
            before=[i for i,(t,_) in enumerate(self.frames) if t<=cutoff+1e-9]
            if not before: self.failures['drift_unavailable']+=1
            else:
                p=np.array([x for _,x in self.frames[before[-1]:]])
                drift=float(np.max(np.linalg.norm(p-p[0],axis=1))*1000)
                if not np.isfinite(drift) or drift>self.rules.drift_tol_mm: self.failures['drift']+=1
        return complete and not self.failures


def hold_with_sensors(env,policy,rules,monitor,confirmation=None):
    """Same feedback/raw-control physics substeps as legacy hold. No new SAC actions.
    Sensor samples every original control period and at the final substep.
    For abnormal force, abort simulation advancement and mark audit incomplete.
    """
    held=env.data.ctrl.copy(); dt=float(env.model.opt.timestep)
    n=max(1,round(rules.post_observation_s/dt)); stride=max(1,round(env.control_dt/dt))
    if not np.isclose(stride*dt,env.control_dt): raise ValueError('Nonintegral control period')
    samples=[]; reason=None; count=0
    for i in range(1,n+1):
        if env.controller=='osc': env._osc_bridge.hold_goal_substep()
        else: env.data.ctrl[:]=held
        env.raw_env.sim.step()
        samples.append(sample_physics(env)) # audit only
        if i%stride==0 or i==n:
            row=policy.verification_sample(); count+=1
            row.update(phase='verification' if confirmation is not None else 'post_hold',action_executed=0)
            reason=monitor.step(row['table_force_n'])
            row['force_streak']=monitor.streak
            if confirmation is not None: confirmation.add(row)
            if reason:
                row['stop_reason']=reason; break
    return samples, len(samples)==n and reason is None, reason, count


def evaluate_online(policy,env,*,seed,offset,rules,save_trace):
    env.reset(seed=seed,options={'xy_offset':np.asarray(offset,float)})
    samples=[]; trace=[]; max_hand=0.; max_joint=0.; reason='time_limit'; steps=0
    monitor=ForceMonitor(policy.force_limit_n,policy.force_consecutive)
    candidate=False; running_abort=False
    for k in range(env.max_episode_steps+1):
        action,stop=policy.online_decision()
        row=policy.rows[-1]; row.update(phase='running',action_executed=0)
        abnormal=monitor.step(row['table_force_n']); row['force_streak']=monitor.streak
        if abnormal:
            reason=abnormal; row['stop_reason']=reason; running_abort=True; break
        if stop is not None:
            candidate=stop=='sensor_place'; reason=stop; break
        if k==env.max_episode_steps: break
        advance(env,action); steps+=1; row['action_executed']=1
        snap=sample_physics(env); samples.append(snap)
        hand=1000*float(np.linalg.norm(env.hand_target-env.data.xpos[env.hand])); joint=float(np.max(np.abs(env.q_cmd-env.data.qpos[env.qpos_ids])))
        max_hand=max(max_hand,hand); max_joint=max(max_joint,joint)
        if save_trace:
            trace.append(dict(step=steps,time_s=snap['time_s'],action_x=float(action[0]),action_y=float(action[1]),action_z=float(action[2]),action_gripper=float(action[3]),hand_target_error_mm=hand,q_cmd_minus_q_max_rad=joint,cube_rise_mm=snap['rise_mm'],cube_xy_error_mm=snap['xy_error_mm'],table_contacts=snap['table_contacts'],left_contacts=snap['left_contacts'],right_contacts=snap['right_contacts'],finger_aperture_mm=1000*sum(float(env.data.qpos[j]) for j in env.finger_qpos_ids),cube_speed_m_s=snap['speed_m_s']))
    running_samples=policy.calls
    confirm=Confirmation(rules,policy.track.table_z) if candidate else None
    if confirm is not None: confirm.add(policy.rows[-1])
    post=[]; complete=False; count=0; hold_reason=None
    if not running_abort:
        post,complete,hold_reason,count=hold_with_sensors(env,policy,rules,monitor,confirm)
    confirmed=confirm.finish(complete) if confirm is not None else False
    if hold_reason: reason=hold_reason
    elif candidate: reason='confirmed_success' if confirmed else 'verification_failed'
    lift,transfer=audit_events(samples,rules)
    # Do not report an incomplete hold as a standard physical audit. The
    # intention-to-test task endpoint counts all aborts as failures; raw audit
    # success is nullable and the final-state snapshot is labelled separately.
    phys=audit_final(post if complete else [sample_physics(env)],lift,transfer,rules)
    audit_success=bool(phys['unified_success']) if complete else None
    if not complete:
        for key in ('unified_stable_place','xy_ok','z_ok','table_contact_ok','fingers_released_ok','speed_ok','drift_ok','post_drift_mm'):
            phys[key]=None
        phys['unified_success']=False
    result=dict(controller=env.controller,seed=int(seed),steps=steps,stop_reason=reason,online_success=bool(confirmed),candidate_success=bool(candidate),audit_complete=bool(complete),physical_audit_success=audit_success,verification_samples=count if candidate else 0,post_hold_samples=count,running_sensor_samples=running_samples,verification_failures=dict(confirm.failures) if confirm is not None else {},table_force_peak_n=monitor.peak,original_is_success=None,original_lift=None,original_transfer=None,max_hand_target_error_mm=round(max_hand,6),max_q_cmd_minus_q_rad=round(max_joint,8),post_hold='target',**phys)
    # Physical audit outputs are only consumed here, after all online decisions.
    cd=env.controller_diagnostics()
    for key in ('torque_saturated_substeps','torque_substeps','torque_saturation_fraction','peak_unclipped_torque_nm'): result[key]=cd.get(key)
    return result,trace
