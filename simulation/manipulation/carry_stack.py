"""Evaluate rolling loaded FetchMan without a scripted retreat/turn, using SONIC."""
import argparse
from collections import deque
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from boundary_common import live_data
from build_downstream_inputs import capture,digest,load
from carry_native_executor import simulator
from ikea.sonic_arm_clearance import FixtureContacts
from ikea.pico_web_viewer import PreviewPose
from loaded_grip_teacher import LoadedGripTeacher
from controlled_carry_grip import StackCarryGrip
from native_loaded_pulse_settle import pulse
from native_loaded_pulse_fine import pulse as fine_pulse
from native_loaded_yaw_guard import plan_turn
from native_loaded_pulse_reserve import pulse as reserve_pulse
from planted_manip_support import PlantedManipSupport
from shifted_shelf_full_chain import Chain, __file__ as chain_file
from train_loaded_carry import FrozenDINO,planar_rotate,quat_yaw,state_input,vision_summary,wrap
from train_rolling_loaded_fetchman import DT,ENCODER,HORIZONS,INTERVAL,STATES,WaypointCarry,sha
from validate_loaded_carry import image
from stack_place import StackPlacement, save as save_stack
from stack_preview_policy import place_with_preview
from stack_world import LOWER, restore_augmented
from precenter_sonic import pulse as stack_front_pulse


def read(p):
    return json.loads(Path(p).read_text())


def put(path,data):
    out=path.with_suffix('.part')
    out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    out.replace(path)


def bounded(v,cap):
    return v*min(1.,cap/max(np.linalg.norm(v),1.e-8))


def palms_if(s,d):
    return len(s.contacts(d,s.box)&s.palms)


def refresh_stack_observation(model,data):
    """Refresh derived kinematics without advancing the physical stack entry."""
    flag=mujoco.mjtState.mjSTATE_INTEGRATION
    before=np.empty(mujoco.mj_stateSize(model,flag))
    mujoco.mj_getState(model,data,before,flag)
    mujoco.mj_forward(model,data)
    # Forward dynamics can update the solver's warm-start buffer. Hold
    # the physical continuation state exactly as it arrived from carrying.
    mujoco.mj_setState(model,data,before,flag)
    after=np.empty_like(before)
    mujoco.mj_getState(model,data,after,flag)
    assert np.array_equal(before,after)


class RollingModel:
    def __init__(self,path,encoder,device='cuda'):
        assert device=='cuda'
        self.ck=torch.load(path,map_location='cpu',weights_only=True)
        self.cfg=self.ck['config']
        assert self.cfg['architecture']=='k1_loaded_fetchman_local_waypoint_v1'
        assert self.cfg['encoder_sha256']==sha(encoder/'model.safetensors')
        self.model=WaypointCarry(self.ck['dim']).cuda().eval()
        self.model.load_state_dict(self.ck['state_dict'])
        self.encoder=FrozenDINO(encoder).cuda().eval()
        self.sha=sha(path)

    @torch.inference_mode()
    def infer(self,cam,d,s,start,ix,history):
        prop=np.r_[d.qpos[ix],d.qvel[3:6],s.sole_support(d)].astype(np.float32)
        v=vision_summary(self.encoder(image(cam,d))).float()
        history.append((prop,v))
        p0,v0=history[0]
        tensor=state_input(prop,p0,d.qpos,start,d.qvel[:2],np.array(d.time)-history.started)
        xy,yaw,state,goal=self.model(torch.stack((v,v0),1),torch.from_numpy(tensor)[None].cuda())
        xy,yaw,goal=(x[0].float().cpu().numpy() for x in (xy,yaw,goal))
        probs=state[0].softmax(-1).cpu().numpy()
        if not all(np.isfinite(x).all() for x in (xy,yaw,goal,probs)):raise ValueError('nonfinite rolling prediction')
        return xy,np.arctan2(yaw[:,1],yaw[:,0]),goal,probs


class History(deque):
    def __init__(self,t):
        super().__init__(maxlen=5)
        self.started=t


def run(a,row,policy):
    case=row['case']
    out=a.out/f'ep{case:03d}'
    out.mkdir(parents=True,exist_ok=False)
    path=a.inputs/f'case_{case:02d}'/'carry.npz'
    boundary=row['boundaries']['carry']['snapshot_sha256']
    assert sha(path)==boundary
    provenance=read(row['provenance_path'])
    live=row.get('kind')=='live_xr1_grasp'
    if live:
        assert provenance['snapshot_sha256']==boundary and provenance['exported_before_loaded_walk']
        assert provenance['palm_contacts']==2 and all(provenance['feet_supported'])
        reference=None
    else:
        assert provenance['verified'] and provenance['replay']['passed'] and provenance['teacher']['carry_passed']
        ref=provenance['teacher']
        reference=(np.asarray(ref['learned_placement_waypoint_world']),np.deg2rad(ref['learned_placement_facing_deg']))
    pick=simulator(a.augmented_scene);s=pick.sim;m=s.model;p=s.policy
    old=mujoco.MjModel.from_xml_path(str(a.scene))
    lower=None if a.table_only else m.geom(LOWER).id
    lower_xyz=(np.zeros(3) if lower is None else
               m.geom_pos[lower].copy()+m.body_pos[m.geom_bodyid[lower]].copy())
    snap=load(path)
    m.geom_solref[s.sole_geoms]=snap['sole_solref']
    m.opt.impratio=float(snap['impratio'])
    m.opt.disableflags=int(snap['disableflags'])
    m.opt.enableflags=int(snap['enableflags'])
    m.actuator_ctrllimited[:]=snap['actuator_ctrllimited']
    s.no_slip=int(snap['no_slip'])
    s.approach_noslip_iterations=int(snap['approach_noslip_iterations'])
    if live:
        assert provenance['scene_sha256']==sha(a.augmented_scene)
        assert snap['qpos'].shape==(m.nq,) and snap['qvel'].shape==(m.nv,)
        d=live_data(s,snap)
        assert np.array_equal(snap['qpos'],d.qpos) and np.array_equal(snap['qvel'],d.qvel)
    else:
        d=restore_augmented(old,s,snap)
        assert np.array_equal(snap['qpos'],d.qpos[:old.nq]) and np.array_equal(snap['qvel'],d.qvel[:old.nv])
    assert len(s.contacts(d,s.box)&s.palms)==2 and all(s.sole_support(d))
    z0=row['box_before_lift_z_m']
    selected_hold='default'
    if a.robust_carry_profile:
        # A high carton has less travel before the wrist nears the bottom of
        # the grasp surface in a turn. Choose from the measured lift, not a case index.
        source_lift=float(d.geom_xpos[s.box,2]-z0)
        a=argparse.Namespace(**vars(a))
        if source_lift>=.215:
            selected_hold='stronger_high_hold'
            a.squeeze=max(a.squeeze,.024);a.tuck=max(a.tuck,.032);a.grip_lift=max(a.grip_lift,.045)
        else:
            a.live_grip_recovery=False
    p.last_target=d.ctrl[p.actuators].copy()/p.kp
    t0=float(d.time);q0=d.qpos.copy();heading0=float(quat_yaw(q0[3:7]))
    table_cal=read(a.table_calibration)
    assert table_cal['schema']=='k1_fixed_table_fit_calibration_v1' and len(table_cal['fit_ids'])==45
    task=read(a.assets/'manifest.json')['episodes'][0]['drawer_transfer']
    audit=FixtureContacts(s,t0,t0,1e6)
    e=SimpleNamespace(sim=s,pol=p,d=d,audit=audit,reference={'qpos':q0[None]},
        config=task,args=SimpleNamespace(out=out),contacts=0,last_target=p.last_target.copy(),
        pick=pick,drawer=m.geom(task['source_support']).id)
    preview_contacts=set()
    def observe(x):
        audit.sample(x)
        lower_contact=lower is not None and any({int(c.geom1),int(c.geom2)}=={lower,s.box} and c.dist<=0. for c in x.contact)
        if lower_contact:
            audit.counts['carry']['box_recontact']+=1
        e.contacts=sum(v['arm']+v['body']+v['box_recontact'] for v in audit.counts.values())
        if e.contacts and len(preview_contacts)<32:
            for c in x.contact:
                if c.dist>0.:
                    continue
                li,ri=int(c.geom1),int(c.geom2)
                if ({li,ri}=={lower,s.box} or
                        (li in audit.robot and ri in audit.fixtures) or (ri in audit.robot and li in audit.fixtures)):
                    preview_contacts.add(tuple(sorted((m.geom(li).name or str(li),m.geom(ri).name or str(ri)))))
    e.observe=observe
    opts=read(Path(chain_file).parent/'best_continuous_grasp.json')
    opts.update(carry_balance_ticks=0,carry_gait_height_m=a.transition_height,carry_arm_reference_mix=a.arm_reference_mix,
        smooth_loaded_wrists=True,loaded_arm_joint_step_rad=.019,loaded_arm_joint_accel_step_rad=.005,
        carry_wrist_clearance_m=.025,grasp_contact_pattern='symmetric_sides',
        place_native_stance=False,place_reset_stance_reference=True)
    chain=Chain(e,out,profile=opts)
    chain.box_origin[2]=z0
    chain.start('carry')
    # Fixed loaded impedance is set once at the handoff. There is no
    # per-tick supporting-leg residual after releasing the planted hold.
    legs=p.leg_indices
    p.kp[legs]*=a.leg_kp_scale
    p.kd[legs]*=a.leg_kd_scale
    m.actuator_biasprm[p.actuators[legs],1]=-p.kp[legs]
    m.actuator_biasprm[p.actuators[legs],2]=-p.kd[legs]
    options=dict(level_gain=a.stack_level_gain) if a.stack_level_gain else {}
    grip_type=StackCarryGrip if options else LoadedGripTeacher
    grip=grip_type(e,SimpleNamespace(palms=chain.palms,arm_columns=chain.armsets),
        a.squeeze,lift_m=a.grip_lift,lift_seconds=.64,chest_grip=True,tuck_m=a.tuck,preserve_preload=.86,**options)
    math_yaw=lambda:float(quat_yaw(d.qpos[3:7]))
    terminal_lift_start=None
    grip_recovery_time=None
    grip_recovery_ticks=0
    grip_recovery_peak_slip=0.
    def gripper(state=None):
        state=d if state is None else state
        prev=p.last_target.copy(); e.last_target=prev
        squeeze0,lift0,tuck0=grip.squeeze,grip.lift_m,grip.tuck_m
        if a.grip_slip_comp and state.time-t0>=1.2:
            body=Rotation.from_quat(state.qpos[[4,5,6,3]])
            rel=body.inv().apply(state.geom_xpos[s.box]-state.qpos[:3])
            slide=max(0.,float(grip.nominal_body_box[2]-rel[2]))
            w=float(np.clip((slide-.025)/.055,0.,1.))
            grip.squeeze=squeeze0+w*a.grip_slip_comp
            grip.lift_m=lift0-.016*w
        if a.live_grip_recovery and state.time-t0>=1.2:
            body=Rotation.from_quat(state.qpos[[4,5,6,3]])
            rel=body.inv().apply(state.geom_xpos[s.box]-state.qpos[:3])
            slide=float(grip.nominal_body_box[2]-rel[2])
            hit=float(np.clip((slide-.018)/.060,0.,1.))
            grip.squeeze+=.013*hit
            grip.lift_m+=.013*hit
            grip.tuck_m+=.011*hit
        traveled=float(np.linalg.norm(state.qpos[:2]-q0[:2]))
        q=float(np.clip((traveled-a.raise_start_m)/(a.raise_end_m-a.raise_start_m),0.,1.))
        stack_offset=(np.zeros(2) if lower is None else
                      state.geom_xpos[lower,:2]-state.geom_xpos[s.box,:2])
        stack_gap=float(np.linalg.norm(stack_offset))
        if a.raise_by_stack_gap:
            # Preserve the known loaded grip through the retreat and turn.
            # Raise only as the carried carton nears the physical stack base.
            q=float(np.clip((.39-stack_gap)/.14,0.,1.))
        gain=q*q*(3.-2.*q)
        grip.lift_m+=gain*a.clearance_raise_m
        if terminal_lift_start is not None:
            u=float(np.clip((state.time-terminal_lift_start)/.62,0.,1.))
            grip.lift_m+=u*u*(3.-2.*u)*a.stack_terminal_extra_lift_m
            grip.tuck_m+=u*u*(3.-2.*u)*a.stack_terminal_extra_tuck_m
        level=getattr(grip,'level_gain',0.)
        if level and a.level_by_stack_gap:
            yaw=float(quat_yaw(state.qpos[3:7]))
            direction=np.array([np.cos(yaw),np.sin(yaw)])
            toward=float(direction@stack_offset)/max(stack_gap,.001)
            stage=float(np.clip((.49-stack_gap)/.26,0.,1.))
            facing=float(np.clip((toward-.16)/.54,0.,1.))
            grip.level_gain=level*stage*stage*(3.-2.*stage)*facing
        try:
            return chain.carry_self_clearance(chain.carry_clearance(grip.propose(state)[chain.arms]))
        finally:
            grip.squeeze,grip.lift_m,grip.tuck_m=squeeze0,lift0,tuck0
            if level and a.level_by_stack_gap:
                grip.level_gain=level
    support=PlantedManipSupport(s,d) if a.handoff=='planted' else None
    if support is not None:
        support.problem.nv=old.nv-6
    nav=np.array([m.joint(n).qposadr.item() for n in policy.cfg['navigation_joint_order']])
    m.vis.global_.offwidth=320;m.vis.global_.offheight=240;m.vis.quality.offsamples=0
    history=History(t0);targets=deque(maxlen=9);starting_goals=[];way_directions=deque(maxlen=6);tr=[];poses=[]
    choices=[]
    freeze=False
    velocity=np.zeros(2);heading=heading0
    streak=stance_streak=0;handoff_time=None
    best=float('inf')
    why=None
    updates=0
    is_moving=False
    goal_est=None
    stack_destination_active=False
    stack_local_goal=(lower_xyz[:2]+np.array([-a.stack_standoff_m,0.]), 0.)
    safety_filters=0
    pulse_log=[]
    last_pulse=-10.
    yaw_previews=[]
    latest_yaw_preview=-10.
    terminal_seen=False
    terminal_yaw_active=False
    terminal_yaw_recoveries=0
    t_ready=None
    world_cmd=np.zeros(2)
    state=0;prob=np.zeros(4)
    xy=np.zeros((2,2));yaw=np.zeros(2)
    world_waypoints=np.zeros((2,2))
    step=int(round(INTERVAL/DT))
    preview=PreviewPose.for_inference(DT)
    try:
        with mujoco.Renderer(m,height=240,width=320) as cam:
            for k in range(round(34./DT)):
                if preview is not None:
                    preview.publish(d)
                age=float(d.time-t0); hy=math_yaw()
                if age>=34.-1.e-7:
                    break
                if k%step==0:
                    xy,yaw,goal,prob=policy.infer(cam,d,s,q0,nav,history);updates+=1
                    if preview is not None:
                        preview.policy_rgb()
                    world_waypoints=d.qpos[:2]+np.stack([planar_rotate(w,hy) for w in xy])
                    dest=d.qpos[:2]+planar_rotate(goal[:2],hy)
                    dyaw=hy+np.arctan2(goal[3],goal[2])
                    targets.append((dest,dyaw))
                    if age<=1.04:starting_goals.append((dest.copy(),float(dyaw)))
                    cen=np.median(np.stack([z[0] for z in targets]),axis=0)
                    head=float(np.angle(np.exp(1j*np.asarray([z[1] for z in targets])).mean()))
                    if a.stable_goal and age>1.04 and len(starting_goals)>=8:
                        org=np.median(np.stack([z[0] for z in starting_goals]),axis=0)
                        org_yaw=float(np.angle(np.exp(1j*np.asarray([z[1] for z in starting_goals])).mean()))
                        # The terminal table target is static during this task.
                        # Keep a robust prior from the unobstructed lift view;
                        # short waypoint commands still use every live frame.
                        cen=org+.18*bounded(cen-org,.055)
                        head=org_yaw+.22*float(np.clip(wrap(head-org_yaw),-.14,.14))
                    if len(starting_goals)>=5:
                        # Calibrate the fixed table's x/yaw on fit scenes only.
                        # Lane still responds to current hold and head RGB.
                        lane=q0[1]+table_cal['held_entry_lane_offset_m']
                        lane=np.clip(lane,*table_cal['observed_lane_y_m'])
                        cen=np.array([table_cal['table_standoff_world_x_m'],.69*lane+.31*cen[1]])
                        med=table_cal['table_facing_world_rad']
                        head=med+.27*float(np.clip(wrap(head-med),-.12,.12))
                    goal_est=(cen,head)
                    world_cmd=planar_rotate((.83*xy[0]/HORIZONS[0]+.17*xy[1]/HORIZONS[1]),hy)
                    way_directions.append(world_cmd.copy())
                    command_yaw=hy+float(yaw[0])
                    state=int(np.argmax(prob))
                arm=gripper()
                if a.live_grip_recovery and age>=1.2:
                    body=Rotation.from_quat(d.qpos[[4,5,6,3]])
                    rel=body.inv().apply(d.geom_xpos[s.box]-d.qpos[:3])
                    slip=float(grip.nominal_body_box[2]-rel[2])
                    grip_recovery_peak_slip=max(grip_recovery_peak_slip,slip)
                    if slip>.018:
                        grip_recovery_ticks+=1
                        if grip_recovery_time is None:grip_recovery_time=age
                physical=(all(s.sole_support(d)) and len(s.contacts(d,s.box)&s.palms)==2 and
                          np.linalg.norm(d.qvel[:2])<.070 and np.linalg.norm(d.qvel[3:6])<.30)
                if handoff_time is None:
                    stance_streak=stance_streak+1 if physical else 0
                    if age>=a.handoff_min and stance_streak>=15:
                        handoff_time=age
                        chain.profile['carry_gait_height_m']=None
                        if support is not None:
                            support.close()
                            support=None
                            p.begin_target_transition(.42)
                    elif age>=1.46:
                        why='handoff_not_stable';break
                    else:
                        if support is not None:
                            if a.warm_sonic:
                                ref=s.planner.reference(chain.phase_tick*DT,np.zeros(2),facing_yaw=0.)
                                p.sense(d,ref[2][0])
                                _,native_raw,_=p.predict(ref)
                                p.raw=native_raw
                            support.step(d,arm,chain.guard)
                            chain.phase_tick+=1
                        else:chain.tick(0,np.zeros(2),0.,arm)
                        chain.grasp_guard(True)
                        continue
                # This is a generic waypoint tracker. No movement is chosen
                # from a fixed retreat/turn table, and the score reference is
                # not used below to compute velocity, facing or any handoff.
                if (a.stack_standoff_m and age>=4.0 and abs(wrap(hy-goal_est[1]))<=.33
                        and np.linalg.norm(d.qpos[:2]-lower_xyz[:2])<.81):
                    stack_destination_active=True
                if stack_destination_active:
                    goal_est=stack_local_goal
                g,gh=goal_est
                delta=g-d.qpos[:2]
                gap=float(np.linalg.norm(delta))
                facing_error=abs(wrap(gh-hy))
                cmd=world_cmd.copy()
                if stack_destination_active:
                    toward=bounded(1.17*delta-.20*d.qvel[:2],.175)
                    if gap>=.10 and np.linalg.norm(toward)>.01:
                        toward*=max(1.,.117/np.linalg.norm(toward))
                    agreeing=(np.dot(cmd,delta)>0)
                    cmd=.84*toward+(.16*cmd if agreeing else 0.)
                    command_yaw=gh
                cap=a.max_speed
                # Allow the learned table goal to brake the local command
                # only in its terminal capture region and after learned intent.
                terminal=prob[2]+prob[3]
                aligns=abs(wrap(command_yaw-hy))<=.17 and abs(d.qvel[5])<.30
                norm=np.linalg.norm(cmd)
                consistent=(len(way_directions)==way_directions.maxlen and norm>=.035 and
                    sum(np.dot(q,cmd)>max(.0012,.70*np.linalg.norm(q)*norm) for q in way_directions)>=5)
                # SONIC's loaded translation has a low-speed dead zone.
                # Rescale a persistent learned translation but never prescribe its direction.
                goal_consistent=(facing_error<.32 and np.dot(cmd,delta)>.32*norm*gap)
                if a.movement_floor and consistent and aligns and gap>=.090 and norm<a.movement_floor and (
                        goal_consistent or not a.goal_aligned_floor):
                    cmd*=a.movement_floor/norm
                if a.align_tracking and goal_consistent and aligns and gap>=.11:
                    follow=bounded(1.1*delta-.18*d.qvel[:2],max(a.movement_floor,.12))
                    cmd=.66*cmd+.34*follow
                capture_region=(gap<=.19 and facing_error<.39 and (terminal>=.54 or (a.stable_goal and aligns
                                  and gap<=.135 and np.dot(cmd,delta)>=-.0012)))
                table_intent=(a.arrival_drive and goal_consistent and consistent and facing_error<.29
                              and .045<gap<=.37 and norm>=.038)
                if table_intent:
                    direction=delta/max(gap,1.e-6)
                    toward=float(np.dot(d.qvel[:2],direction))
                    coast=.28*max(0.,toward)
                    if gap-coast>.052:
                        drive=direction*min(a.max_speed,max(.148,1.40*(gap-.035)))
                        cmd=.32*cmd+.68*drive
                        command_yaw=gh
                        capture_region=True
                if capture_region:
                    if a.terminal_servo:
                        if not table_intent or gap<=.082:
                            cmd=.30*cmd+.70*bounded(1.35*delta-.22*d.qvel[:2],.107)
                        command_yaw=gh
                    if gap<=a.brake_gap and facing_error<=.19:
                        freeze=True
                    if freeze and (gap>.084 or facing_error>.24):
                        freeze=False
                    if freeze:
                        cmd[:]=0.;command_yaw=gh
                else:
                    freeze=False
                if age>=5.0 and facing_error<=.34 and abs(wrap(command_yaw-hy))<=.27:
                    terminal_seen=True
                if a.recover_terminal_yaw:
                    if terminal_yaw_active and (facing_error<.175 or gap>.34):
                        terminal_yaw_active=False
                    if (not terminal_yaw_active and 12.<=age<29. and gap<.25 and .30<facing_error<.81
                            and terminal>=.64 and physical):
                        terminal_yaw_active=True
                        terminal_yaw_recoveries+=1
                    if terminal_yaw_active:
                        cmd[:]=0.
                        command_yaw=gh
                turn_active=terminal_yaw_active or (
                    facing_error>.53 and (abs(wrap(command_yaw-hy))>.135 or abs(d.qvel[5])>.36))
                if (a.turn_preview and turn_active and .045<gap<.40 and age>1.6
                        and age-latest_yaw_preview>=.36 and len(yaw_previews)<24):
                    latest_yaw_preview=age
                    rescue,report=plan_turn(chain,grip,gripper,g,gh,bounded(cmd,a.max_speed),command_yaw,
                                           velocity,heading,t0+34.,a.yaw_slew)
                    if report is not None:
                        yaw_previews.append(dict(elapsed_s=age,goal_gap_cm=100.*gap,**report))
                        if not report['safe_nominal'] and rescue is None:
                            cmd[:]=0.;command_yaw=hy
                    if rescue is not None:
                        for tm,pose,stepvel,stepface,pl,feet,h0,spd in rescue['frames']:
                            theta=float(quat_yaw(pose[3:7]))
                            relative=planar_rotate(g-pose[:2],-theta)
                            rem=float(np.linalg.norm(relative))
                            tr.append((tm-t0,*pose[:3],theta,*relative,float(wrap(command_yaw-theta)),float(prob[state]),
                                       'native_turn_collision_guard',*stepvel,stepface,*g,gh,rem,spd,pl,int(feet),h0,0))
                            poses.append(pose.copy())
                        streak=0
                        velocity=rescue['final_vel'].copy()
                        heading=rescue['heading']
                        continue
                motion_ready=(all(s.sole_support(d)) and palms_if(s,d)==2 and
                              np.linalg.norm(d.qvel[:2])<.083 and np.linalg.norm(d.qvel[3:6])<.36)
                near_limit=.056 if len(pulse_log)>=5 else .044
                if a.pulse and gap<=near_limit and facing_error<=.19 and motion_ready:
                    # A geometrically reached learned goal takes precedence
                    # over another small, noisy predicted displacement.
                    cmd[:]=0.
                    command_yaw=gh
                    capture_region=True
                    freeze=True
                elif (a.pulse and max(.047,near_limit)<gap<(.66 if terminal_seen and age>=8. else .44)
                      and facing_error<=.30 and motion_ready and age-last_pulse>=.84 and len(pulse_log)<16):
                    last_pulse=age
                    fine=gap<.132 and len(pulse_log)>=3 and not any(x['executed'] for x in pulse_log[-2:])
                    reserve=terminal_seen and (gap>=.44 or (age>=12. and len(pulse_log)>=4 and
                              not any(x['executed'] for x in pulse_log[-3:])))
                    choose=reserve_pulse if reserve else (fine_pulse if fine else pulse)
                    v,p_log=choose(chain,grip,gripper,g,gh,t0+34.,last_velocity=velocity,last_heading=heading,boxes=z0)
                    pulse_log.append(dict(elapsed_s=age,goal=tuple(map(float,g)),start_gap_cm=100.*gap,
                                          executed=v is not None, fine_search=fine,reserve_search=reserve,variants=p_log))
                    if v is not None:
                        pulse_streak=0
                        for tm,pose,cmd_step,face_step,pl,feet,h0,spd in v['marks']:
                            theta=float(quat_yaw(pose[3:7]))
                            relative=planar_rotate(g-pose[:2],-theta)
                            rem=float(np.linalg.norm(relative))
                            stable=(rem<=.056 and abs(wrap(gh-theta))<=.21 and feet and pl==2 and h0>=.045
                                    and spd<=.065 and np.linalg.norm(cmd_step)<=.025)
                            pulse_streak=pulse_streak+1 if stable else 0
                            tr.append((tm-t0,*pose[:3],theta,*relative,float(wrap(gh-theta)),float(prob[state]),
                                       'native_waypoint_pulse',*cmd_step,face_step,*g,gh,rem,spd,pl,int(feet),h0,pulse_streak))
                            poses.append(pose.copy())
                        streak=pulse_streak
                        velocity=v['final_cmd'].copy()
                        heading=v['face']
                        if streak>=15:
                            break
                        continue
                # After a physically settled terminal probe, noisy local velocities
                # pointing away from the already observed table are not accepted
                # as the next short waypoint.
                if terminal_seen and age>=16. and facing_error<.26 and gap<.45 and len(pulse_log)>=4:
                    if np.dot(cmd,delta)<.40*np.linalg.norm(cmd)*gap:
                        cmd[:]=0.
                        command_yaw=gh
                scaled=bounded(cmd,cap)*min(1.,(age-handoff_time)/.52)
                magnitude=np.linalg.norm(scaled)
                is_moving=magnitude>=(a.walk_deadband*.55 if is_moving else a.walk_deadband)
                if not is_moving:scaled[:]=0.
                velocity+=bounded(scaled-velocity,.016)
                if np.linalg.norm(scaled)<.0025 and np.linalg.norm(velocity)<.016:
                    velocity[:]=0.
                heading+=float(np.clip(wrap(command_yaw-heading),-a.yaw_slew,a.yaw_slew))
                chain.records['carry']['current_short_phase']=STATES[state]
                chain.tick(0,planar_rotate(velocity,-heading0),float(wrap(heading-heading0)),arm)
                chain.grasp_guard(True)
                speed=float(np.linalg.norm(d.qvel[:2]))
                palms=len(s.contacts(d,s.box)&s.palms)
                support_now=bool(all(s.sole_support(d)))
                lift=float(d.geom_xpos[s.box,2])-z0
                if (np.linalg.norm(d.qpos[:2]-q0[:2])>.90 or abs(d.qpos[1]-q0[1])>.37):
                    safety_filters+=1
                    raise RuntimeError('outside loaded safety corridor')
                ready=(gap<=.065 and facing_error<=.21 and speed<=.065 and support_now and
                       palms==2 and lift>=.045 and (terminal>=.54 or (a.stable_goal and capture_region))
                       and np.linalg.norm(velocity)<=.025)
                streak=streak+1 if ready else 0
                if ready and t_ready is None:t_ready=age
                best=min(best,gap)
                tr.append((age,*d.qpos[:3],hy,*xy[0],float(yaw[0]),float(prob[state]),STATES[state],
                          *velocity,heading,*g,gh,gap,speed,palms,int(support_now),lift,streak))
                poses.append(d.qpos.copy())
                if k%step==0:
                    choices.append(dict(t_s=age,model_waypoint_xy_m=xy.tolist(),model_relative_yaw_rad=yaw.tolist(),
                        model_waypoint_world_xy_m=world_waypoints.tolist(),
                        predicted_phase=STATES[state],predicted_state_probability=float(prob[state])))
                if streak>=15:break
            if preview is not None:
                preview.publish(d,force=True)
    except (ValueError,RuntimeError,np.linalg.LinAlgError) as err:
        why=str(err)
    finally:
        if support is not None:support.close()
    if goal_est is None:
        raise RuntimeError('no loaded inference')
    actual_goal,actual_yaw=goal_est if reference is None or a.stack_standoff_m else reference
    if a.stack_standoff_m:
        actual_goal,actual_yaw=stack_local_goal
    xyerr=float(np.linalg.norm(d.qpos[:2]-actual_goal))
    yawerr=float(abs(wrap(math_yaw()-actual_yaw)))
    ready=why is None and streak>=15 and not e.contacts
    passed=ready and xyerr<=.065 and yawerr<=.21
    if why is None and not passed:why='reference_arrival_envelope' if ready else 'learned_arrival_timeout'
    table_alignment=None
    if passed and a.table_only and a.table_pose_recovery:
        # Estimate payload overhang from the measured table and carton. No case ID or reference target.
        frame=d.geom_xmat[s.table].reshape(3,3)
        box_R=frame.T@d.geom_xmat[s.box].reshape(3,3)
        top_extent=m.geom_size[s.table,:2]
        bx_extent=(np.abs(box_R)@m.geom_size[s.box])[:2]
        box_world=d.geom_xpos[s.box,:2].copy()
        local=(frame.T@(d.geom_xpos[s.box]-d.geom_xpos[s.table]))[:2]
        margin=top_extent-np.abs(local)-bx_extent
        if float(margin.min())<-.065:
            lim=np.maximum(.02,top_extent-bx_extent-.015)
            correction=np.clip(local,-lim,lim)-local
            correction=frame[:2,:2]@bounded(correction,.107)
            base=d.qpos[:2].copy(); actual_face=math_yaw()
            try:
                candidate,menu=stack_front_pulse(chain,grip,gripper,base+correction,actual_face,
                        float(d.time)+4.7,last_velocity=np.zeros(2),last_heading=actual_face,boxes=z0,
                        payload_goal=box_world+correction,min_progress_m=.018)
                table_alignment=dict(executed=candidate is not None,method='collision_checked_gear_sonic_waypoint',
                        initial_margin_m=margin.tolist(),goal_xy_m=(base+correction).tolist(),preview=menu,
                        actual_payload_delta_m=(d.geom_xpos[s.box,:2]-box_world).tolist())
                if candidate is not None:
                    g=base+correction
                    for tm,pose,cmd_step,face_step,pl,feet,h0,spd in candidate['marks']:
                        theta=float(quat_yaw(pose[3:7]))
                        relative=planar_rotate(g-pose[:2],-theta)
                        tr.append((tm-t0,*pose[:3],theta,*relative,float(wrap(actual_face-theta)),0.,
                                   'native_table_recovery',*cmd_step,face_step,*g,actual_face,
                                   float(np.linalg.norm(relative)),spd,pl,int(feet),h0,0))
                        poses.append(pose.copy())
            except (RuntimeError,ValueError,np.linalg.LinAlgError) as exc:
                # A replay after a selected preview is always live. A real failure is not rolled back.
                passed=False;why=str(exc)
    with (out/'trace.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(('sim_elapsed_s','x','y','z','body_yaw_rad','waypoint_dx_m','waypoint_dy_m','want_yaw_delta_rad',
                    'predicted_phase_prob','predicted_phase','sonic_world_vx','sonic_world_vy','sonic_desired_yaw_rad',
                    'learned_goal_world_x','learned_goal_world_y','learned_goal_yaw_rad','learned_goal_gap_m','speed_m_s',
                    'palm_contacts','both_feet_supported','box_lift_m','ready_streak'))
        w.writerows(tr)
    np.savez_compressed(out/'execution.npz',qpos=np.asarray(poses),t_s=np.asarray([x[0] for x in tr]))
    terminal_snapshot=None
    if passed:
        dest=out/'place.npz'
        capture(s,d,dest)
        terminal_snapshot={'snapshot_sha256':sha(dest),'sim_s':float(d.time)}
    result=dict(case=case,case_name=row.get('case_name'),split=row.get('split'),carry_pass=bool(passed),failure=why,
        plan_relative_pass=bool(ready),elapsed_carry_s=float(d.time-t0),ready_ticks=streak,first_ready_s=t_ready,
        final_position_error_cm=100*xyerr,final_facing_error_deg=float(np.rad2deg(yawerr)),
        learned_target_error_cm=100.*float(np.linalg.norm(d.qpos[:2]-goal_est[0])),
        best_learned_target_error_cm=None if not np.isfinite(best) else 100*best,
        model_sha256=policy.sha,initial_state_sha256=boundary,rollout_updates=updates,
        transition_stabilizer=a.handoff,transition_completed_s=handoff_time,
        post_transition_leg_control='gear_sonic_only_velocity_preview_optional_no_manual_phase_sequence',
        native_command_previews=pulse_log,turn_collision_previews=yaw_previews,
        table_fit_calibration_sha256=sha(a.table_calibration),
        fixed_leg_impedance_at_handoff=[a.leg_kp_scale,a.leg_kd_scale],
        arm_reference_mix=a.arm_reference_mix,grip_lift_m=a.grip_lift,grip_slip_compensation_m=a.grip_slip_comp,transition_height_m=a.transition_height,
        extra_clearance_raise_m=a.clearance_raise_m,clearance_raise_by_box_gap=a.raise_by_stack_gap,
        box_level_gain=a.stack_level_gain,level_by_stack_gap=a.level_by_stack_gap,
        terminal_yaw_recoveries=terminal_yaw_recoveries,
        warm_sonic_during_initial_support=a.warm_sonic,
        bounded_terminal_tracker=a.terminal_servo,stable_learned_table_goal=a.stable_goal,
        movement_floor_m_s=a.movement_floor,goal_aligned_floor=a.goal_aligned_floor,align_tracking=a.align_tracking,
        learned_destination_drive=a.arrival_drive,
        unexpected_contacts=audit.counts,fixture_contact_substeps=e.contacts,safety_stops=safety_filters,
        final_palm_contacts=len(s.contacts(d,s.box)&s.palms),final_box_lift_cm=100*(d.geom_xpos[s.box,2]-z0),
        final_stage_snapshot=terminal_snapshot,waypoint_history=choices,
        table_alignment_recovery=table_alignment,hold_profile=selected_hold,
        live_grip_recovery=dict(enabled=a.live_grip_recovery,ticks=grip_recovery_ticks,
                first_s=grip_recovery_time,peak_slip_m=grip_recovery_peak_slip))
    if a.table_only:
        result.update(terminal_task='table_placement',scene_sha256=sha(a.augmented_scene),
                      placement_robot_target_world=actual_goal.tolist(),
                      rejected_preview_contact_pairs=[list(x) for x in sorted(preview_contacts)],
                      stack_pass=False)
        put(out/'report.json',result)
        return result
    result.update(stack_pass=False,stack_reason='carry_not_stable',stack_controller='geometric_contact_gated',stack_lower_xyz=lower_xyz.tolist(),
                  stack_specific_body_target_used=bool(stack_destination_active),placement_robot_target_world=actual_goal.tolist())
    precenter=[]
    transfer=[(float(d.time),d.qpos.copy())]
    def mark_transfer(candidate):
        if candidate is not None:
            transfer.extend((float(t),pos.copy()) for t,pos,*_ in candidate['marks'])
    if passed and a.stack_precenter:
        loaded_since=float(d.time)
        for _ in range(a.stack_precenter):
            upper=d.geom_xpos[s.box,:2].copy()
            offset=lower_xyz[:2]-upper
            if np.linalg.norm(offset)<=.065:
                break
            desired=d.qpos[:2]+bounded(offset,.137)
            candidate,menu=stack_front_pulse(chain,grip,gripper,desired,math_yaw(),loaded_since+11.,
                                  last_velocity=np.zeros(2),last_heading=math_yaw(),boxes=z0,payload_goal=lower_xyz[:2])
            precenter.append(dict(start_box_error_m=float(np.linalg.norm(offset)),valid=candidate is not None,
                                  final_box_error_m=float(np.linalg.norm(d.geom_xpos[s.box,:2]-lower_xyz[:2])),
                                  candidate_audit=menu))
            mark_transfer(candidate)
            if candidate is None:
                break
    result['stack_precenter']=precenter
    stack_align=[]
    if passed and a.stack_terminal_align:
        deadline=float(d.time)+(10. if a.stack_terminal_align_iterations==1 else 17.)
        if a.stack_terminal_lineup:
            # For an oblique arrival, first move along the front of the
            # table while remaining farther from it. Then use the ordinary
            # approach planner on the measured new state.
            deadline=float(d.time)+24.
            table_basis=d.geom_xmat[s.table].reshape(3,3)
            fwd=table_basis[:2,0].copy()
            target_stack=d.geom_xpos[lower,:2].copy()
            fwd*=np.sign(fwd@(target_stack-d.qpos[:2])) or 1.
            fwd/=max(np.linalg.norm(fwd),1e-8)
            side=np.array([-fwd[1],fwd[0]])
            yaw=float(np.arctan2(fwd[1],fwd[0]))
            if a.stack_terminal_extra_lift_m or a.stack_terminal_extra_tuck_m:
                terminal_lift_start=float(d.time)
            for step_index in range(2):
                error=target_stack-d.qpos[:2]
                lateral=float(error@side)
                if abs(lateral)<.061:
                    break
                root=d.qpos[:2].copy()
                retreat=min(0.,float(error@fwd)-.482)
                target=root+retreat*fwd+float(np.clip(lateral-np.sign(lateral)*.035,-.14,.14))*side
                earlier=math_yaw()
                facing=earlier+float(np.clip(wrap(yaw-earlier),-.31,.31))
                candidate,menu=stack_front_pulse(chain,grip,gripper,target,facing,deadline,
                    last_velocity=np.zeros(2),last_heading=earlier,boxes=z0,min_progress_m=.014)
                stack_align.append(dict(iteration=step_index,mode='lineup',goal_world=target.tolist(),
                    target_yaw_rad=facing,executed=candidate is not None,initial_distance_m=float(np.linalg.norm(error)),
                    initial_yaw_error_rad=float(wrap(facing-earlier)),
                    actual_distance_m=float(np.linalg.norm(target_stack-d.qpos[:2])),preview=menu))
                mark_transfer(candidate)
                if candidate is None:
                    break
        for attempt in range(a.stack_terminal_align_iterations):
            delta=d.geom_xpos[lower,:2]-d.qpos[:2]
            distance=float(np.linalg.norm(delta))
            desired_angle=float(np.arctan2(delta[1],delta[0]))
            starting_heading=math_yaw()
            yaw_error=float(wrap(desired_angle-starting_heading))
            too_close=a.stack_terminal_allow_retreat and distance<=.366
            payload_offset=d.geom_xpos[lower,:2]-d.geom_xpos[s.box,:2]
            payload_needed=a.stack_terminal_payload_align and np.linalg.norm(payload_offset)>.074
            if not (too_close or distance>=.446 or (abs(yaw_error)>=.18 and distance>=.390) or payload_needed):
                break
            # Large stand-off or a sideways handoff makes the stack pose
            # marginal for both wrists. Reposition using measured geometry
            # and an ordinary collision-checked SONIC pulse.
            unit=delta/max(distance,1e-6)
            sideways=np.array([-unit[1],unit[0]])
            world_goal=d.geom_xpos[lower,:2].copy()
            facing=starting_heading+float(np.clip(yaw_error,-.24,.24))
            if terminal_lift_start is None and (a.stack_terminal_extra_lift_m or a.stack_terminal_extra_tuck_m):
                terminal_lift_start=float(d.time)
            radius0=a.stack_terminal_goal_m
            spread=radius0+.014
            executed=False
            step=a.stack_terminal_side_step_m
            goal_options=[]
            if payload_needed:
                goal_options.append(('payload',d.qpos[:2]+bounded(payload_offset,.118)))
            for radius,shift in ((radius0,0.),(spread,-step),(spread,step)):
                goal_options.append(('base',world_goal-radius*unit+shift*sideways))
            if a.stack_terminal_detour:
                for sign in (1.,-1.):
                    goal_options.append(('detour',d.qpos[:2]+sideways*(sign*.073)-.017*unit))
            for mode,target in goal_options:
                candidate,menu=stack_front_pulse(chain,grip,gripper,target,facing,deadline,
                    last_velocity=np.zeros(2),last_heading=starting_heading,boxes=z0,
                    payload_goal=world_goal if mode=='payload' else None,
                    min_progress_m=a.stack_terminal_progress_m)
                stack_align.append(dict(iteration=attempt,mode=mode,goal_world=target.tolist(),target_yaw_rad=facing,executed=candidate is not None,
                    initial_distance_m=distance,initial_yaw_error_rad=yaw_error,
                    actual_distance_m=float(np.linalg.norm(world_goal-d.qpos[:2])),preview=menu))
                mark_transfer(candidate)
                if candidate is not None:
                    executed=True
                    break
            if not executed:
                break
    result['stack_terminal_alignment']=stack_align
    if passed:
        if a.canonical_stack_entry:
            refresh_stack_observation(m,d)
        # Save the exact placement boundary for diagnostics. The scored
        # rollout still executes stacking on the live carry state below.
        if not (any(x['valid'] for x in precenter) or any(x['executed'] for x in stack_align)):
            boundary_file=out/'place.npz'
        else:
            boundary_file=out/'stack_entry.npz'
            capture(s,d,boundary_file)
        result['stack_entry_snapshot']=dict(
            file=boundary_file.name,snapshot_sha256=sha(boundary_file),sim_s=float(d.time),
            canonical_observation=a.canonical_stack_entry)
        stack_config=read(a.stack_recipe) if a.stack_recipe else {}
        if isinstance(stack_config,list) or 'seed_recipes' in stack_config:
            stack_r=place_with_preview(s,d,lower_xyz,stack_config,out/'stack')
            if a.stack_reach_pulse and not stack_r['success'] and not stack_r.get('executed_stack_motion'):
                from stack_reach import recommend_stack_stance
                viable,diagnostic=recommend_stack_stance(s,d,lower)
                attempts=[]
                recovery_deadline=float(d.time)+9.
                for option in viable[:2]:
                    desired=d.qpos[:2]+np.asarray(option['offset_world_m'])
                    candidate,menu=stack_front_pulse(chain,grip,gripper,desired,math_yaw(),recovery_deadline,
                        last_velocity=np.zeros(2),last_heading=math_yaw(),boxes=z0)
                    attempts.append(dict(target=option,executed=candidate is not None,preview=menu))
                    if candidate is not None:
                        mark_transfer(candidate)
                        (out/'stack').rename(out/'stack_before_reach')
                        if a.canonical_stack_entry:
                            refresh_stack_observation(m,d)
                        reach_entry=out/'stack_entry_after_reach.npz'
                        capture(s,d,reach_entry)
                        result['stack_entry_snapshot']=dict(file=reach_entry.name,snapshot_sha256=sha(reach_entry),sim_s=float(d.time))
                        stack_r=place_with_preview(s,d,lower_xyz,stack_config,out/'stack')
                        break
                result['stack_reach_recovery']=dict(kinematic_candidates=diagnostic,sonic_attempts=attempts)
        else:
            solver=StackPlacement(s,d,lower_xyz,stack_config)
            stack_r=solver.solve()
            save_stack(out/'stack',solver,stack_r)
        result.update(stack_pass=stack_r['success'],stack_reason=stack_r['failure'],stack_results=stack_r)
        result['fixture_contact_substeps']=e.contacts
    result['rejected_preview_contact_pairs']=[list(x) for x in sorted(preview_contacts)]
    if len(transfer)>1:
        np.savez_compressed(out/'stack_transition.npz',time_s=np.array([t for t,_ in transfer]),
                            qpos=np.array([q for _,q in transfer]))
    put(out/'report.json',result)
    return result


def main(a):
    torch.set_num_threads(2)
    a.out.mkdir(parents=True,exist_ok=False)
    policy=RollingModel(a.model,a.encoder)
    inputs=read(a.inputs/'cases.json')['cases']
    ordered=[x for x in inputs if not a.cases or x['case'] in a.cases]
    assert len(ordered)==(len(a.cases) if a.cases else len(inputs))
    rows=[]
    for row in ordered:
        r=run(a,row,policy)
        rows.append(r);put(a.out/'summary.json',dict(planned=len(ordered),evaluated=len(rows),
                        carry_passed=sum(x['carry_pass'] for x in rows),passed=sum(x['stack_pass'] for x in rows),cases=rows))
        print(json.dumps(r),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('out','inputs','model','scene','assets'):
        ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--augmented-scene',type=Path,required=True)
    ap.add_argument('--table-only',action='store_true')
    ap.add_argument('--table-pose-recovery',action='store_true')
    ap.add_argument('--live-grip-recovery',action='store_true')
    ap.add_argument('--robust-carry-profile',action='store_true')
    ap.add_argument('--stack-recipe',type=Path)
    ap.add_argument('--clearance-raise-m',type=float,default=.060)
    ap.add_argument('--stack-precenter',type=int,default=0)
    ap.add_argument('--stack-reach-pulse',action='store_true')
    ap.add_argument('--stack-terminal-align',action='store_true')
    ap.add_argument('--stack-terminal-allow-retreat',action='store_true')
    ap.add_argument('--stack-terminal-align-iterations',type=int,default=1)
    ap.add_argument('--stack-terminal-goal-m',type=float,default=.397)
    ap.add_argument('--stack-terminal-side-step-m',type=float,default=.027)
    ap.add_argument('--stack-terminal-progress-m',type=float,default=0.)
    ap.add_argument('--stack-terminal-extra-lift-m',type=float,default=0.)
    ap.add_argument('--stack-terminal-extra-tuck-m',type=float,default=0.)
    ap.add_argument('--stack-terminal-payload-align',action='store_true')
    ap.add_argument('--stack-terminal-detour',action='store_true')
    ap.add_argument('--stack-terminal-lineup',action='store_true')
    ap.add_argument('--canonical-stack-entry',action='store_true')
    ap.add_argument('--stack-standoff-m',type=float,default=0.)
    ap.add_argument('--stack-level-gain',type=float,default=0.)
    ap.add_argument('--level-by-stack-gap',action='store_true')
    ap.add_argument('--raise-start-m',type=float,default=.13)
    ap.add_argument('--raise-end-m',type=float,default=.26)
    ap.add_argument('--raise-by-stack-gap',action='store_true')
    ap.add_argument('--encoder',type=Path,default=ENCODER)
    ap.add_argument('--cases',type=int,nargs='+')
    ap.add_argument('--handoff',choices=('planted','sonic-hold'),default='planted')
    ap.add_argument('--handoff-min',type=float,default=.54)
    ap.add_argument('--warm-sonic',action='store_true')
    ap.add_argument('--squeeze',type=float,default=.014)
    ap.add_argument('--tuck',type=float,default=.017)
    ap.add_argument('--grip-lift',type=float,default=.018)
    ap.add_argument('--grip-slip-comp',type=float,default=0.)
    ap.add_argument('--arm-reference-mix',type=float,default=.65)
    ap.add_argument('--transition-height',type=float,default=.785)
    ap.add_argument('--walk-deadband',type=float,default=.024)
    ap.add_argument('--movement-floor',type=float,default=0.)
    ap.add_argument('--goal-aligned-floor',action='store_true')
    ap.add_argument('--align-tracking',action='store_true')
    ap.add_argument('--arrival-drive',action='store_true')
    ap.add_argument('--pulse',action='store_true')
    ap.add_argument('--turn-preview',action='store_true')
    ap.add_argument('--table-calibration',type=Path,default=Path(__file__).resolve().parent.parent/'rolling_loaded_table_fit.json')
    ap.add_argument('--leg-kp-scale',type=float,default=1.)
    ap.add_argument('--leg-kd-scale',type=float,default=1.)
    ap.add_argument('--stable-goal',action='store_true')
    ap.add_argument('--recover-terminal-yaw',action='store_true')
    ap.add_argument('--max-speed',type=float,default=.202)
    ap.add_argument('--yaw-slew',type=float,default=.024)
    ap.add_argument('--brake-gap',type=float,default=.050)
    ap.add_argument('--terminal-servo',action=argparse.BooleanOptionalAction,default=True)
    main(ap.parse_args())
