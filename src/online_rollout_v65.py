"""Frozen SAC until release, then measured-state Cartesian retreat and return.
MuJoCo-only experimental supervisor. No hardware safety certification.
"""
import numpy as np
from online_rollout_v62 import advance, robot_measurement
from online_rollout_v64 import CommonMonitor, ReleaseConfirmation
from online_rollout_v63 import hold_with_sensors
from legacy_exact_benchmark import sample_physics
from legacy_exact_rules import audit_events,audit_final
from return_supervisor_v65 import ReleaseGate,ReturnPath,descent_check


def rebase(env,r):
    # Discard accumulated q reference; no qpos writes, no teleport, no motor-mode change.
    # OSC will consume a new absolute goal through its normal next policy callback.
    env.q_cmd=np.clip(np.asarray(r[:7],float),env.qlo,env.qhi)
    env.hand_target=np.asarray(r[21:24],float).copy()
    env.gripper_target=env.gripper_open
    if env.controller=='osc': env._osc_bridge.last_goal_step=None


def advance_return(env,target):
    # Original native DLS/OSC callback. Absolute target avoids SAC delta integration.
    env.hand_target=np.asarray(target,float).copy()
    env.gripper_target=env.gripper_open
    env.raw_env.advance_one_policy_step(); env.step_count+=1

class HomeConfirmation(ReleaseConfirmation):
    def __init__(self,rules,table_z,threshold,home,settings):
        super().__init__(rules,table_z,threshold); self.home=home; self.s=settings
    def add(self,row):
        super().add(row)
        if not row.get('home_ok',False):
            self.failures['home_not_stable']+=1; row['verification_frame_ok']=0
            row['verification_failures']=';'.join(filter(None,[row['verification_failures'],'home_not_stable']))


def annotate_robot(row,r,home,s):
    err=float(np.linalg.norm(r[21:24]-home)); speed=float(np.linalg.norm(r[24:27]))
    row.update(ee_x=float(r[21]),ee_y=float(r[22]),ee_z=float(r[23]),ee_speed_m_s=speed,opening_m=float(r[27]),open_command_frac=float(r[28]),home_error_mm=1000*err,home_ok=bool(err<=s.home_tol_m and speed<=s.home_speed_m_s and r[27]>=s.opening_m and r[28]>=s.open_command_frac))


def evaluate_return(policy,env,*,seed,offset,rules,settings,save_trace=True):
    env.reset(seed=seed,options={'xy_offset':np.asarray(offset,float)})
    r,_=robot_measurement(env); home=r[21:24].astype(float).copy()
    gate=ReleaseGate(settings,policy.track.table_z,rules)
    monitor=CommonMonitor(policy.force_limit_n,policy.force_consecutive,policy.guarded)
    path=None; samples=[]; trace=[]; steps=actor_steps=return_steps=0; release_step=None
    reason='time_limit'; abort=False; arrived=False; max_hand=max_joint=0.; last=None
    max_return=int(np.ceil(settings.return_timeout_s/env.control_dt))
    # Same V6.4 sensor/stopper ordering until takeover, except release gate precedes actor.
    while True:
        r,_=robot_measurement(env)
        row,touch,support=policy.online_sense(); last=row
        row.update(phase='running' if path is None else path.phase,action_executed=0,actor_executed=0)
        annotate_robot(row,r,home,settings)
        # Capture the terminal image too, without advancing physics or calling SAC.
        if touch is not None: policy.fusion(row,touch,support,measure_only=True)
        abnormal=monitor.step(row['table_force_n']); row['force_streak']=monitor.streak
        if abnormal or touch is None:
            reason=abnormal or 'invalid_sensor'; abort=True
            if touch is not None: policy.log_truth(row)
            break
        # Single acquisition and single estimator update, then decide using its outputs.
        action=None; target=None
        if path is None:
            released=gate.update(row,r); row['release_streak']=gate.streak
            p=v=c=h=None
            if row.get('source')!='lost':
                p=np.array([row['est_x'],row['est_y'],row['est_z']]); v=np.array([row['est_vx'],row['est_vy'],row['est_vz']]); c=np.array([row['est_table'],row['est_left'],row['est_right']],np.float32); h=np.array([row['est_lift'],row['est_transfer']],np.float32)
            legacy_stop=policy.stopper.step(p,v,c,h,policy.track.target,row.get('source'))
            if released:
                try:
                    path=ReturnPath(home,r[21:24],env.workspace_low,env.workspace_high,settings,env.control_dt)
                except ValueError as exc:
                    reason=str(exc); abort=True
                if not abort:
                    release_step=steps; row['handover']=1; rebase(env,r)
            elif row.get('source')=='lost': reason='tracking_lost'; abort=True
            elif legacy_stop=='sensor_place': reason='release_gate_not_met'; abort=True
            elif actor_steps>=env.max_episode_steps: reason='time_limit'; abort=True
            else:
                # Recreate V6.4 actor/fallback from the already updated estimator; no second capture.
                if row.get('source')=='last_position':
                    action=np.r_[np.zeros(3),np.clip(2*r[28]-1,-1,1)].astype(np.float32); row['action_source']='hold'
                else:
                    action,_=policy.model.predict(policy.track.observation(r,p,v,c,h),deterministic=True)
                    action=np.asarray(action,np.float32); row.update(action_source='actor',actor_table=int(c[0]),actor_left=int(c[1]),actor_right=int(c[2]))
        if path is not None and not abort:
            if row.get('source')=='lost': reason='tracking_lost_return'; abort=True
            elif return_steps>=max_return: reason='return_timeout'; abort=True
            else:
                target=path.next(r[21:24],r[24:27]); row['phase']=path.phase; row['action_source']='return_controller'
                # Only check when the preceding vertical and horizontal legs
                # have settled. Recheck the remaining path each descent sample.
                # If blocked, do not advance a new reference or run the hold;
                # leave audit incomplete, exactly like other simulation aborts.
                if path.phase in ('return_home','home_reached'):
                    blocked,diag=descent_check(row,r[21:24],home if target is None else target,home,policy.track.table_z,settings)
                    row.update(diag,descent_check_ok=int(blocked is None))
                    if blocked: reason=blocked; abort=True
                if path.done and not abort: arrived=True; reason='home_reached' 
        # Audit logger is downstream, no truth field consumed by decisions.
        policy.log_truth(row)
        if abort or arrived: break
        if target is not None:
            row.update(return_target_x=float(target[0]),return_target_y=float(target[1]),return_target_z=float(target[2]))
            advance_return(env,target); return_steps+=1
        else:
            advance(env,action); actor_steps+=1; row['actor_executed']=int(row.get('action_source')=='actor')
        steps+=1; row['action_executed']=1
        snap=sample_physics(env); samples.append(snap)
        hand=1000*float(np.linalg.norm(env.hand_target-env.data.xpos[env.hand])); joint=float(np.max(np.abs(env.q_cmd-env.data.qpos[env.qpos_ids])))
        max_hand=max(max_hand,hand); max_joint=max(max_joint,joint)
        if save_trace:
            trace.append(dict(step=steps,time_s=snap['time_s'],phase=row['phase'],action_source=row.get('action_source'),action_x=None if target is not None else float(action[0]),action_y=None if target is not None else float(action[1]),action_z=None if target is not None else float(action[2]),action_gripper=1. if target is not None else float(action[3]),target_x=float(env.hand_target[0]),target_y=float(env.hand_target[1]),target_z=float(env.hand_target[2]),hand_target_error_mm=hand,q_cmd_minus_q_max_rad=joint,cube_rise_mm=snap['rise_mm'],cube_xy_error_mm=snap['xy_error_mm'],table_contacts=snap['table_contacts'],left_contacts=snap['left_contacts'],right_contacts=snap['right_contacts'],cube_speed_m_s=snap['speed_m_s']))
    last['stop_reason']=reason
    # Final hold once, after arrival only. No second SAC call, no recovery actions.
    post=[]; complete=False; count=0; confirmed=False; confirm=None
    if arrived and not abort:
        confirm=HomeConfirmation(rules,policy.track.table_z,policy.release_threshold_n,home,settings)
        last['candidate_frame']=1; confirm.add(last)
        original=policy.verification_sample
        def verification():
            row=original(); r,_=robot_measurement(env); annotate_robot(row,r,home,settings); return row
        policy.verification_sample=verification
        try: post,complete,hold_reason,count=hold_with_sensors(env,policy,rules,monitor,confirm)
        finally: policy.verification_sample=original
        confirmed=confirm.finish(complete)
        reason=hold_reason or ('confirmed_success' if confirmed else 'verification_failed')
    lift,transfer=audit_events(samples,rules)
    phys=audit_final(post if complete else [sample_physics(env)],lift,transfer,rules)
    audit_success=bool(phys['unified_success']) if complete else None
    if not complete:
        for key in ('unified_stable_place','xy_ok','z_ok','table_contact_ok','fingers_released_ok','speed_ok','drift_ok','post_drift_mm'): phys[key]=None
        phys['unified_success']=False
    checked=[r for r in policy.rows if 'descent_check_ok' in r]
    final_r,_=robot_measurement(env); final_home={}; annotate_robot(final_home,final_r,home,settings)
    home_success=bool(arrived and complete and final_home['home_ok'] and all(r.get('home_ok',False) for r in policy.rows if r.get('phase')=='verification'))
    result=dict(descent_checks=len(checked),min_descent_object_clearance_mm=min((r['descent_object_clearance_mm'] for r in checked if 'descent_object_clearance_mm' in r),default=None),min_descent_table_clearance_mm=min((r['descent_table_clearance_mm'] for r in checked if 'descent_table_clearance_mm' in r),default=None),controller=env.controller,seed=int(seed),steps=steps,actor_steps=actor_steps,return_steps=return_steps,release_step=release_step,return_reached=arrived,home_success=home_success,final_home_error_mm=final_home['home_error_mm'],home_x=float(home[0]),home_y=float(home[1]),home_z=float(home[2]),stop_reason=reason,guard_enabled=policy.guarded,candidate_success=arrived,online_success=bool(confirmed),confirmed_and_audited=bool(confirmed and phys['unified_success']),pick_place_return_success=bool(home_success and phys['unified_success']),audit_complete=bool(complete),physical_audit_success=audit_success,verification_samples=count,post_hold_samples=count,table_force_peak_n=monitor.peak,overload_detected=bool(monitor.overload_events),overload_events=monitor.overload_events,overload_samples=monitor.overload_samples,max_force_streak=monitor.max_streak,verification_failures=dict(confirm.failures) if confirm else {},max_hand_target_error_mm=max_hand,max_q_cmd_minus_q_rad=max_joint,**phys)
    result.update(env.controller_diagnostics()); return result,trace
