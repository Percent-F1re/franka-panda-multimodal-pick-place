"""Use original action-to-controller mapping, without legacy truth termination."""
import numpy as np
from legacy_exact_benchmark import sample_physics
from legacy_exact_rules import audit_events,audit_final
from legacy_dual_benchmark import hold_final_target_for_one_second

def robot_measurement(env):
    # Same layout and float32 conversion as _get_obs()[KNOWN]; no object fields.
    import mujoco
    p,R=env._pose()
    mujoco.mj_jacBody(env.model,env.data,env.jacp,env.jacr,env.hand)
    vel=env.jacp[:,env.dof_ids]@env.data.qvel[env.dof_ids]
    opening=sum(float(env.data.qpos[i]) for i in env.finger_qpos_ids)
    denom=env.gripper_open-env.gripper_closed
    frac=(env.gripper_target-env.gripper_closed)/denom if abs(denom)>1e-9 else 0.
    r=np.concatenate([env.data.qpos[env.qpos_ids],env.data.qvel[env.dof_ids],env.q_cmd,p,vel,[opening,frac,env.step_count/env.max_episode_steps]]).astype(np.float32)
    if r.shape!=(30,) or not np.isfinite(r).all(): raise ValueError('Invalid robot measurement')
    return r,R

def advance(env,action):
    # Exact pre-reward portion of uploaded panda_dual_controller.py step().
    a=np.asarray(action,dtype=np.float32)
    if a.shape!=(4,) or not np.isfinite(a).all(): raise ValueError('Invalid action')
    a=np.clip(a,-1.,1.)
    env.hand_target=np.clip(env.hand_target+env.max_xyz_step_m*a[:3],env.workspace_low,env.workspace_high)
    env.gripper_target=(0.5*(float(a[3])+1)*env.gripper_open+0.5*(1-float(a[3]))*env.gripper_closed)
    env.raw_env.advance_one_policy_step(); env.step_count+=1

def evaluate_online(policy,env,*,seed,offset,rules,save_trace):
    # Reset may use truth to initialize the simulation; its returned observation
    # and info are discarded. No legacy step() or legacy termination thereafter.
    env.reset(seed=seed,options={'xy_offset':np.asarray(offset,float)})
    samples=[]; trace=[]; max_hand=0.; max_joint=0.; reason='time_limit'; steps=0
    # Observe at t=0 and after every action, including the final action.
    for k in range(env.max_episode_steps+1):
        action,stop=policy.online_decision()
        if stop is not None: reason=stop; policy.rows[-1]['action_executed']=0; break
        if k==env.max_episode_steps:
            policy.rows[-1]['action_executed']=0; break
        advance(env,action); steps+=1; policy.rows[-1]['action_executed']=1
        # Audit only: these values never reach policy or stopping condition.
        snap=sample_physics(env); samples.append(snap)
        hand=1000*float(np.linalg.norm(env.hand_target-env.data.xpos[env.hand])); joint=float(np.max(np.abs(env.q_cmd-env.data.qpos[env.qpos_ids])))
        max_hand=max(max_hand,hand); max_joint=max(max_joint,joint)
        if save_trace:
            trace.append(dict(step=steps,time_s=snap['time_s'],action_x=float(action[0]),action_y=float(action[1]),action_z=float(action[2]),action_gripper=float(action[3]),hand_target_error_mm=hand,q_cmd_minus_q_max_rad=joint,cube_rise_mm=snap['rise_mm'],cube_xy_error_mm=snap['xy_error_mm'],table_contacts=snap['table_contacts'],left_contacts=snap['left_contacts'],right_contacts=snap['right_contacts'],finger_aperture_mm=1000*sum(float(env.data.qpos[j]) for j in env.finger_qpos_ids),cube_speed_m_s=snap['speed_m_s']))
    lift,transfer=audit_events(samples,rules)
    post=hold_final_target_for_one_second(env,rules,hold='target')
    phys=audit_final(post,lift,transfer,rules)
    result=dict(controller=env.controller,seed=int(seed),steps=steps,stop_reason=reason,online_success=reason=='sensor_place',original_is_success=None,original_lift=None,original_transfer=None,max_hand_target_error_mm=round(max_hand,6),max_q_cmd_minus_q_rad=round(max_joint,8),post_hold='target',**phys)
    cd=env.controller_diagnostics()
    for key in ('torque_saturated_substeps','torque_substeps','torque_saturation_fraction','peak_unclipped_torque_nm'): result[key]=cd.get(key)
    return result,trace
