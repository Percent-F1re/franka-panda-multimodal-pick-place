"""V6.4 common simulation-only supervisor, original 1 s physical audit.
No new actions during hold. Monitor-only is a simulation diagnostic, NOT hardware safety.
"""
import numpy as np
from online_rollout_v62 import advance
from online_rollout_v63 import ForceMonitor, Confirmation, hold_with_sensors
from legacy_exact_benchmark import sample_physics
from legacy_exact_rules import audit_events, audit_final


class CommonMonitor(ForceMonitor):
    def __init__(self, limit_n=100., consecutive=2, guarded=False):
        super().__init__(limit_n, consecutive)
        self.guarded = bool(guarded)
        self.overload_samples = 0
        self.overload_events = 0
        self.max_streak = 0

    def step(self, force):
        reason = super().step(force)
        if reason == 'invalid_sensor':
            return reason  # invalid data aborts in ALL groups
        self.max_streak = max(self.max_streak, self.streak)
        if force >= self.limit_n:
            self.overload_samples += 1
        if self.streak == self.consecutive:
            self.overload_events += 1
        return reason if self.guarded else None


class ReleaseConfirmation(Confirmation):
    """Independent confirmation threshold, never changes actor contacts."""
    def __init__(self, rules, table_z, release_threshold_n=.01):
        super().__init__(rules, table_z)
        if not np.isfinite(release_threshold_n) or release_threshold_n <= 0:
            raise ValueError('Invalid release threshold')
        self.release_threshold_n = float(release_threshold_n)

    def add(self, row):
        super().add(row)
        vals = [row.get(k, float('nan')) for k in ('left_force_n','right_force_n')]
        if not np.isfinite(vals).all() or min(vals) < 0:
            reason = 'release_force_invalid'
        elif max(vals) >= self.release_threshold_n:
            reason = 'weak_finger_contact'
        else:
            reason = None
        for side, value in zip(('left','right'),vals):
            if np.isfinite(value) and value>=0:
                row['release_contact_'+side] = int(value>=self.release_threshold_n)
        row['release_force_ok'] = int(reason is None)
        if reason:
            self.failures[reason] += 1
            row['verification_frame_ok'] = 0
            row['verification_failures'] = ';'.join(filter(None, [row['verification_failures'],reason]))


def evaluate_episode(policy, env, *, seed, offset, rules, save_trace):
    """Same sampling schedule in all groups. Only clean sees legacy obs/term.
    Truth audit snapshots are never passed to a multimodal policy decision.
    """
    reset_obs, reset_info = env.reset(seed=seed, options={'xy_offset':np.asarray(offset,float)})
    clean = policy.is_clean
    obs, info = (reset_obs, reset_info) if clean else (None, None)
    del reset_obs, reset_info
    monitor = CommonMonitor(policy.force_limit_n, policy.force_consecutive, policy.guarded)
    samples, trace = [], []
    steps = 0; max_hand = max_joint = 0.; candidate = False
    reason = 'time_limit'; running_abort = False; term = trunc = False
    for k in range(env.max_episode_steps+1):
        if clean:
            # Sample also at the final pre-hold state. No extra actor action.
            action, stop = policy.clean_decision(obs, terminal=term or trunc or k==env.max_episode_steps)
        else:
            action, stop = policy.online_decision()
        row = policy.rows[-1]
        row.update(phase='running', action_executed=0)
        abnormal = monitor.step(row['table_force_n'])
        row['force_streak'] = monitor.streak
        if abnormal:
            reason = abnormal; running_abort = True; break
        if clean and (term or trunc):
            reason = 'legacy_success' if term else 'legacy_time_limit'; break
        if stop is not None:
            candidate = not clean and stop=='sensor_place'; reason = stop; break
        if k == env.max_episode_steps:
            break
        if clean:
            obs, _, term, trunc, info = env.step(action)
            if not np.isfinite(obs).all():
                raise FloatingPointError('Nonfinite legacy observation')
        else:
            advance(env, action)
        steps += 1; row['action_executed'] = 1
        snap = sample_physics(env); samples.append(snap)
        hand=1000*float(np.linalg.norm(env.hand_target-env.data.xpos[env.hand]))
        joint=float(np.max(np.abs(env.q_cmd-env.data.qpos[env.qpos_ids])))
        max_hand=max(max_hand,hand); max_joint=max(max_joint,joint)
        if save_trace:
            trace.append(dict(step=steps,time_s=snap['time_s'],action_x=float(action[0]),action_y=float(action[1]),action_z=float(action[2]),action_gripper=float(action[3]),hand_target_error_mm=hand,q_cmd_minus_q_max_rad=joint,cube_rise_mm=snap['rise_mm'],cube_xy_error_mm=snap['xy_error_mm'],table_contacts=snap['table_contacts'],left_contacts=snap['left_contacts'],right_contacts=snap['right_contacts'],finger_aperture_mm=1000*sum(float(env.data.qpos[j]) for j in env.finger_qpos_ids),cube_speed_m_s=snap['speed_m_s']))
    policy.rows[-1]['stop_reason'] = reason
    running_samples = policy.calls
    confirm = ReleaseConfirmation(rules,policy.track.table_z,policy.release_threshold_n) if candidate else None
    if confirm is not None:
        policy.rows[-1]['candidate_frame'] = 1
        confirm.add(policy.rows[-1])
    post, complete, count, hold_reason = [], False, 0, None
    if not running_abort:
        post,complete,hold_reason,count = hold_with_sensors(env,policy,rules,monitor,confirm)
    confirmed = confirm.finish(complete) if confirm is not None else False
    if hold_reason:
        reason = hold_reason
    elif candidate:
        reason = 'confirmed_success' if confirmed else 'verification_failed'
    lift, transfer = audit_events(samples,rules)
    phys = audit_final(post if complete else [sample_physics(env)],lift,transfer,rules)
    audit_success = bool(phys['unified_success']) if complete else None
    if not complete:
        for key in ('unified_stable_place','xy_ok','z_ok','table_contact_ok','fingers_released_ok','speed_ok','drift_ok','post_drift_mm'):
            phys[key] = None
        phys['unified_success'] = False
    result = dict(controller=env.controller,seed=int(seed),steps=steps,stop_reason=reason,
        guard_enabled=policy.guarded, candidate_success=None if clean else bool(candidate),
        online_success=None if clean else bool(confirmed),
        confirmed_and_audited=None if clean else bool(confirmed and phys['unified_success']),
        audit_complete=bool(complete),physical_audit_success=audit_success,
        verification_samples=count if candidate else 0,post_hold_samples=count,
        post_hold_physics_steps=len(post),running_sensor_samples=running_samples,
        verification_failures=dict(confirm.failures) if confirm is not None else {},
        table_force_peak_n=monitor.peak,overload_detected=bool(monitor.overload_events),
        overload_events=monitor.overload_events,overload_samples=monitor.overload_samples,
        max_force_streak=monitor.max_streak,
        original_is_success=bool(info['is_success']) if clean else None,
        original_lift=bool(info['has_lifted']) if clean else None,
        original_transfer=bool(info['has_transferred']) if clean else None,
        max_hand_target_error_mm=round(max_hand,6),max_q_cmd_minus_q_rad=round(max_joint,8),post_hold='target',**phys)
    cd=env.controller_diagnostics()
    for key in ('torque_saturated_substeps','torque_substeps','torque_saturation_fraction','peak_unclipped_torque_nm'):
        result[key]=cd.get(key)
    return result,trace
