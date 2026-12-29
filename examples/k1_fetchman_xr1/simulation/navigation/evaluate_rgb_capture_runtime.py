"""Ablate rolling K1 labels and native-style tracking without changing the V2 benchmark."""
import argparse
from collections import deque
from contextlib import nullcontext
import csv
import json
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image
import torch

from ikea.sonic_box_capture import Pickup
from ikea.sonic_control import DT, heading_rotation
from ikea.sonic_landing_reference import FootBrake, ForwardCycle
from ikea.pico_web_viewer import PreviewPose
from ikea.sonic_waypoints import WaypointWalk, angle_error, planar_rotation
from k1_initial_visual_route import predict as initial_vision_predict
from train_k1_rolling_waypoints import ARCH, RollingWaypointHead, angles
from train_k1_native_waypoint import ARCH as FIXED_ARCH, POS_SCALE, FrozenDINO, NativeWaypointHead, write


def yaw(d):
    return float(heading_rotation(d.qpos[3:7]).as_rotvec()[2])


try:
    from evaluate_k1_rolling_waypoints_direct import RollingFollower, params
except ModuleNotFoundError as exc:
    if exc.name != "evaluate_k1_rolling_waypoints_direct":
        raise
    from evaluate_k1_rolling_waypoints import RollingFollower, params
from k1_rolling_refinement import NativeRollingFollower, GuardedRollingFollower, CommandTeacher, RolloutLabels, read_teacher_route


@torch.inference_mode()
def run(a):
    a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    offset,original_goal,original_yaw=params(a.episode)
    if a.change_episode:
        new_offset,true_goal,true_yaw=params(a.change_episode)
        assert a.change_at>1 and abs(new_offset-offset)>1.
    else:
        new_offset=None;true_goal,true_yaw=original_goal,original_yaw
    initial=json.loads(a.initial.read_text())
    original_session=ort.InferenceSession
    def small_session(path,sess_options=None,*args,**kwargs):
        opt=ort.SessionOptions() if sess_options is None else sess_options
        opt.enable_cpu_mem_arena=opt.enable_mem_pattern=False
        opt.intra_op_num_threads=opt.inter_op_num_threads=1
        return original_session(path,opt,*args,**kwargs)
    ort.InferenceSession=small_session
    try:
        pick=Pickup(a.scene.parents[2])
    finally:
        ort.InferenceSession=original_session
    sim=pick.sim; m,p,planner=sim.model,sim.policy,sim.planner
    d=sim.reset();d.qpos[:]=initial["qpos"];d.qvel[:]=initial["qvel"]
    d.qpos[:2]+=np.asarray(a.start_xy)
    cos,sin=np.cos(np.deg2rad(a.start_yaw)/2),np.sin(np.deg2rad(a.start_yaw)/2)
    w,x,y,z=d.qpos[3:7].copy();d.qpos[3:7]=[cos*w-sin*z,cos*x-sin*y,cos*y+sin*x,cos*z+sin*w]
    d.qpos[-6]=-.24+offset/100.
    mujoco.mj_forward(m,d);heading0=yaw(d)
    sim.set_sole_contact_time(.009);sim.approach_noslip_iterations=12;m.opt.impratio=11.
    p.set_impedance(m,leg_scale=1.08);p.set_target_filter(.085)
    planner.periodic_commands=True;planner.replan_seconds=.57;planner.easing=.35
    with np.load(a.stack/"runtime/local/gear_sonic_reference/walking_reference.npz",allow_pickle=False) as z:
        offsets=z["offsets_rad"].copy()
    with np.load(a.stack/"data/datasets/ikea_sonic_gear_walk_pickup/episode_000000.npz",allow_pickle=False) as z:
        neutral=z["g1_reference_pos"][45,0].copy()
    cycle=ForwardCycle(sim,offsets,neutral,cycle=1.,stride=1.38,amplitude=.78); brake=FootBrake(sim,18.)
    arm=[planner.joint_names.index(p.names[i]) for i in p.arm_indices]
    joint=m.jnt_qposadr[m.actuator_trnid[:,0]]
    robot={i for i in range(m.ngeom) if "_collision_" in m.geom(i).name and
           m.geom(i).name.startswith(("left_","right_","pelvis","waist","torso","chest"))}
    contacts=set()
    expected_box=d.geom_xpos[sim.box].copy()
    preview = PreviewPose.for_inference(DT)
    if preview is not None:
        preview.publish(d, force=True)
    def audit(state):
        if preview is not None and state is d:
            preview.publish(state)
        for c in state.contact:
            i,j=int(c.geom1),int(c.geom2)
            if c.dist>0 or (i in robot)==(j in robot): continue
            r,o=(i,j) if i in robot else (j,i)
            if o!=sim.floor or r not in (sim.soles[0]|sim.soles[1]): contacts.add((m.geom(r).name,m.geom(o).name))
    m.vis.quality.offsamples=0;m.vis.global_.offwidth=320;m.vis.global_.offheight=240
    oracle=a.input in {"oracle_short","oracle_full"}
    rolling=a.mode=="rolling"
    if oracle and (a.change_episode or a.start_yaw or any(a.start_xy)):
        raise ValueError("Oracle diagnostics only use the nominal reset")
    if not oracle:
        ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True,mmap=True)
        assert ck["architecture"] == (ARCH if rolling else FIXED_ARCH)
        model=(RollingWaypointHead if rolling else NativeWaypointHead)(ck["dim"])
        model.load_state_dict(ck["state_dict"],strict=True);model.eval().cuda()
        enc=FrozenDINO(a.encoder).cuda();history=deque(maxlen=5)
    teacher=None
    labels=None
    if oracle or a.dataset:
        teacher=CommandTeacher(read_teacher_route(a.episode),d.qpos[:2].copy(),heading0,original_yaw)
        assert np.linalg.norm(teacher.walk.points[-1]-original_goal)<.001
        if not oracle:
            episode=int(a.episode.parent.name.rsplit("_",1)[1])
            labels=RolloutLabels(episode,teacher)
            if a.capture_fit and json.loads((a.dataset/"dataset.json").read_text())["split"][str(episode)]!="fit":
                raise ValueError(f"Cannot collect recovery images on {episode}, which is not fitting data")
    optical_cfg=None
    if a.optical_dock and not oracle:
        assert rolling
        from k1_rolling_rgb_dock import predict as optical_predict
        optical_cfg=json.loads(a.optical_dock.read_text())
        cid=m.camera("head_realsense_rgb").id
    if a.calibrated_terminal_yaw:
        assert optical_cfg and "dock_yaw_rad" in optical_cfg
    calibrated_yaw=optical_cfg["dock_yaw_rad"] if a.calibrated_terminal_yaw else None
    follower_type={"baseline":RollingFollower,"native":NativeRollingFollower,"guarded":GuardedRollingFollower}[a.tracker]
    follower=follower_type(heading0,optical_cfg is not None,calibrated_yaw,a.adaptive_handoff,a.terminal_preposition,a.optical_fusion) if rolling else None
    executed=[]; initial_route_locked=None; shift_time=None; fixed_brake=None; reason=None; ready=0
    with (nullcontext() if oracle else mujoco.Renderer(m,height=240,width=320)) as camera:
        def predict(initial_frame=False):
            if oracle:
                point,angle,shelf,shelf_yaw,_,enter=teacher.target(d.qpos[:2],yaw(d))
                follower.observe(float(d.time),d.qpos[:2].copy(),yaw(d),point,angle,shelf,shelf_yaw,float(enter))
                return float(enter),0
            camera.update_scene(d,camera="head_realsense_rgb")
            camera.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=False
            camera.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION]=False
            rgb=camera.render()
            if preview is not None:
                preview.policy_rgb()
            im=Image.fromarray(rgb).resize((112,84),Image.Resampling.BOX)
            img=np.array(im)
            x=enc(torch.from_numpy(img).cuda()[None].permute(0,3,1,2));history.append(x)
            foot=sim.sole_support(d)
            proprio=np.r_[d.qpos[joint],d.qvel[3:6],foot].astype(np.float32)
            prop=torch.from_numpy(proprio).cuda()[None]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                output=model(torch.stack((x,history[0]),dim=1),prop)
            if rolling:
                plan,shelf,stage=(v[0].float() for v in output)
                optic=optical_predict(optical_cfg,rgb,d.cam_xpos[cid],d.cam_xmat[cid].reshape(3,3),m.cam_fovy[cid],d.qpos[:2]) if optical_cfg else None
                observation=(plan[:,:2].cpu().numpy(),angles(plan[:,2:]).cpu().numpy(),shelf[:2].cpu().numpy(),
                             float(angles(shelf[2:4])),float(shelf[4].sigmoid()))
                follower.observe(float(d.time),d.qpos[:2].copy(),yaw(d),*observation,optic)
                if labels is not None:
                    if a.capture_fit:labels.capture(img,proprio,float(d.time),d.qpos[:2],yaw(d),observation)
                    else:labels.measure(float(d.time),d.qpos[:2],yaw(d),observation)
                return observation[-1],int(stage.argmax())
            assert initial_frame
            _,_,r,dy,_,_,_=output
            guess=initial_vision_predict(ck["initial_visual_route"],rgb,from_renderer=True)
            local,target_yaw=(guess[0],guess[1]) if guess is not None else (r[0].float().cpu().numpy()*POS_SCALE,float(angles(dy[0])))
            points=d.qpos[:2]+local@planar_rotation(yaw(d)).T
            return points,yaw(d)+target_yaw,guess is not None

        if rolling:
            prob,stage=predict()
        else:
            if oracle:points,target_yaw=teacher.walk.points,original_yaw
            else:points,target_yaw,initial_route_locked=predict(True)
            walk=WaypointWalk(points,d.qpos[:2],heading0,target_yaw,speed=.40,rate=1.55,corner=.18,
                dock=.27,tol=.06,min_dock=.155,settle=20,replan_seconds=.57,yaw_tolerance=np.deg2rad(6.))
            prob,stage=None,None
        for tick in range(round(a.seconds/DT)):
            t=tick*DT; xy=d.qpos[:2].copy();current=yaw(d)
            if teacher is not None and a.input!="oracle_full":
                teacher.step(t,xy,current)
            if new_offset is not None and t>=a.change_at and shift_time is None:
                # Only the evaluation environment knows the scripted perturbation.
                d.qpos[-6]=-.24+new_offset/100.;d.qvel[-6:]=0.;mujoco.mj_forward(m,d)
                expected_box=d.geom_xpos[sim.box].copy();shift_time=t
            if rolling:
                if tick and tick%4==0: prob,stage=predict()
                cmd=follower.command(t,xy,current); heading=follower.heading
                dock,dock_yaw,brake_time=follower.goal,follower.dock_yaw,follower.brake
                target=follower.active_target
                planner.replan_seconds=.57
                ref=planner.reference(t,planar_rotation(angle_error(heading,heading0))@cmd,facing_yaw=angle_error(heading,heading0))
            else:
                dock,dock_yaw=walk.points[-1],walk.final_yaw
                if walk.index==len(walk.points)-1 and np.linalg.norm(dock-xy)<=.125 and abs(angle_error(dock_yaw,current))<.235 and fixed_brake is None:
                    fixed_brake=t;walk.stopping=True
                cmd=walk.command(t,xy,current).copy();heading=walk.heading;brake_time=fixed_brake
                target=walk.points[walk.index];ref=walk.reference(planner,t,heading0)
            wv=planar_rotation(heading)@cmd; vel=planar_rotation(-current)@wv
            q,dq,rot=ref;q=q.copy();dq=dq.copy();q[:,arm]=pick.ready;dq[:,arm]=0.
            sim.step(d,(q,dq,rot),refine=lambda state,refs:brake.adjust(state,cycle.adjust(state,refs,vel)),observe_substep=audit)
            stage_range=rolling and follower.staged
            # A wider approach-capture envelope is used only if the learned
            # target itself called for a slow handoff after persistent stalling.
            # It does not alter the final scoring envelope or stability streak.
            wide_capture=stage_range and getattr(follower,'wide_capture',False)
            stable=(brake_time is not None and dock is not None and t-brake_time>.66 and
                np.linalg.norm(d.qpos[:2]-dock)<=(.335 if wide_capture else (.235 if stage_range else .145)) and abs(angle_error(dock_yaw,yaw(d)))<(.33 if stage_range else .26) and
                np.linalg.norm(d.qvel[:2])<=.055 and np.linalg.norm(d.qvel[3:6])<=.23 and
                all(sim.sole_support(d)) and np.linalg.norm(wv)<.026)
            ready=ready+1 if stable else 0
            if tick%4==0:
                executed.append((float(d.time),*d.qpos[:2],yaw(d),*target,heading,*(dock if dock is not None else (None,None)),
                    dock_yaw,prob,stage,ready,float(np.linalg.norm(d.qvel[:2])),*cmd,
                    None if brake_time is None else float(brake_time),
                    None if teacher is None else teacher.walk.index))
            if tick%100==0:
                write(a.out/"progress.json",dict(t_s=float(d.time),xy=d.qpos[:2].tolist(),target=target.tolist(),dock=dock is not None,prob=prob))
            if contacts or d.qpos[2]<.64 or d.warning.number.any(): reason="fixture_contact_or_unstable_base";break
            if np.linalg.norm(d.geom_xpos[sim.box]-expected_box)>.006: reason="uncommanded_carton_motion";break
            if ready>=15: break

    coarse_pos=d.qpos[:2].copy();coarse_yaw=yaw(d);coarse_ready=ready;fine=None;intermediate=[];direct_preview=None
    if a.stance_template and ready>=15 and reason is None:
        from k1_dock_feasibility import align
        def refine(dest,target_yaw):
            return align(sim,d,dest,target_yaw,deadline=a.seconds,audit=audit,box_xy=expected_box,contacts=contacts,
                on_tick=lambda _:None,template=a.stance_template,stable_yaw_max=.075)
        if a.direct_staged_plan and rolling and follower.staged and .137<np.linalg.norm(dock-d.qpos[:2])<=.213:
            from k1_fine_dock_rolling_extended import align as extended
            trial=mujoco.MjData(m);mujoco.mj_copyData(trial,m,d)
            trial_contacts=set(); saved_bias=m.actuator_biasprm.copy();saved_gain=m.actuator_gainprm.copy();saved_noslip=m.opt.noslip_iterations
            def trial_audit(state):
                for c in state.contact:
                    i,j=int(c.geom1),int(c.geom2)
                    if c.dist>0 or (i in robot)==(j in robot):continue
                    r,o=(i,j) if i in robot else (j,i)
                    if o!=sim.floor or r not in (sim.soles[0]|sim.soles[1]):trial_contacts.add((m.geom(r).name,m.geom(o).name))
            xargs=dict(deadline=a.seconds,box_xy=expected_box,on_tick=lambda _:None,stable_yaw_max=.075)
            try:
                simulated=extended(sim,trial,dock,dock_yaw,audit=trial_audit,contacts=trial_contacts,**xargs)
            finally:
                m.actuator_biasprm[:]=saved_bias;m.actuator_gainprm[:]=saved_gain;m.opt.noslip_iterations=saved_noslip
            near=float(np.linalg.norm(trial.qpos[:2]-dock))
            valid=simulated["ready_ticks"]>=15 and simulated["error"] is None and not trial_contacts and near<=.035
            direct_preview=dict(projected_target_error_m=near,elapsed_s=float(trial.time),feasible=valid,detail=simulated,
                unexpected_contacts=sorted(trial_contacts))
            if valid:
                fine=extended(sim,d,dock,dock_yaw,audit=audit,contacts=contacts,**xargs)
                fine["controller"]="previewed_direct_footholds";ready=fine["ready_ticks"];reason=fine["error"]
        if fine is None and rolling and follower.staged:
            for _ in range(3 if getattr(follower,'wide_capture',False) else 2):
                diff=dock-d.qpos[:2];gap=np.linalg.norm(diff); rot=angle_error(dock_yaw,yaw(d))
                if gap<=.137 and abs(rot)<.245:break
                target=d.qpos[:2]+diff*min(1.,.100/max(gap,1e-9))
                yaw_ref=yaw(d)+np.clip(rot,-.17,.17)
                mid=refine(target,yaw_ref);intermediate.append(mid)
                if mid["ready_ticks"]<15 or mid["error"]:
                    reason=mid["error"] or "intermediate_capture_failed";ready=0;break
        if fine is None and reason is None:
            fine=refine(dock,dock_yaw);ready=fine["ready_ticks"];reason=fine["error"]
    if preview is not None:
        preview.publish(d, force=True)
    xy_err=float(np.linalg.norm(d.qpos[:2]-true_goal)); yaw_err=abs(float(angle_error(true_yaw,yaw(d))))
    lim_xy=.05 if a.stance_template else .145;lim_yaw=np.deg2rad(5.) if a.stance_template else .26
    success=bool(ready>=15 and xy_err<=lim_xy and yaw_err<lim_yaw and not contacts and reason is None)
    result=dict(mode=a.mode,input_source=a.input,tracker=a.tracker,success=success,
        failure=None if success else reason or "reference_envelope_or_timeout",
        checkpoint_step=None if oracle else ck["step"],initial_route_locked=initial_route_locked,online_replans=follower.replans if rolling else 0,
        dock_updates=follower.goal_updates if rolling else 0,dock_target_world=dock.tolist() if dock is not None else None,
        dock_target_error_m=float(np.linalg.norm(dock-true_goal)) if dock is not None else None,
        endpoint_xy_error_m=xy_err,endpoint_yaw_error_deg=float(np.rad2deg(yaw_err)),ready_ticks=ready,
        coarse_xy_error_m=float(np.linalg.norm(coarse_pos-true_goal)),coarse_yaw_error_deg=float(np.rad2deg(abs(angle_error(true_yaw,coarse_yaw)))),
        coarse_ready_ticks=coarse_ready,unexpected_contacts=sorted(contacts),elapsed_s=float(d.time),
        optical_observations=follower.optical_hits if rolling else 0,optical_dock_calibrated=optical_cfg is not None,
        calibrated_terminal_yaw=a.calibrated_terminal_yaw,intermediate_refinements=intermediate,
        neural_dock_confirmations=follower.neural_confirmations if rolling else 0,
        direct_staged_preview=direct_preview,
        terminal_preposition_ticks=follower.preposition_ticks if rolling else 0,
        initial_offset_cm=offset,intervention_offset_cm=new_offset,intervention_time_s=shift_time,
        start_xy_m=a.start_xy,start_yaw_deg=a.start_yaw,score_threshold_xy_m=lim_xy,score_threshold_yaw_deg=float(np.rad2deg(lim_yaw)),
        fine=fine,nearest_xy_m=min((float(np.linalg.norm(np.asarray(r[1:3])-true_goal)) for r in executed),default=None),
        recorded_fit_observations=len(labels.rows) if labels is not None else 0)
    with (a.out/"trace.csv").open("w") as f:
        w=csv.writer(f);w.writerow(("t","x","y","yaw","next_x","next_y","desired_yaw","dock_x","dock_y","dock_yaw","dock_entry_prob","predicted_stage","ready","speed","cmd_forward","cmd_lateral","brake_at","tutor_segment"));w.writerows(executed)
    if labels is not None: labels.save(a.out)
    write(a.out/"report.json",result);print(json.dumps(result),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("stack","scene","episode","initial","checkpoint","encoder","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--mode",choices=("fixed","rolling"),required=True)
    p.add_argument("--start-xy",nargs=2,type=float,default=(0.,0.))
    p.add_argument("--start-yaw",type=float,default=0.)
    p.add_argument("--change-episode",type=Path)
    p.add_argument("--change-at",type=float,default=11.)
    p.add_argument("--seconds",type=float,default=42.)
    p.add_argument("--stance-template",type=Path,help="run the separately validated precision refinement")
    p.add_argument("--optical-dock",type=Path,help="fit-only shelf-plane RGB calibration for docking")
    p.add_argument("--calibrated-terminal-yaw",action="store_true",help="use the fit-only shelf normal at terminal alignment")
    p.add_argument("--adaptive-handoff",action="store_true",help="if rolling lateral walking stalls, stop and use bounded precision transfers")
    p.add_argument("--terminal-preposition",action="store_true",help="use a short pre-dock point when the learned align pose is sideways")
    p.add_argument("--optical-fusion",action="store_true",help="use neural target when confirmed by live RGB, otherwise wait for a closer optical target")
    p.add_argument("--direct-staged-plan",action="store_true",help="preflight a single bounded foothold plan before two-stage correction")
    p.add_argument("--input",choices=("vision","oracle_short","oracle_full"),default="vision")
    p.add_argument("--tracker",choices=("baseline","native","guarded"),default="baseline")
    p.add_argument("--dataset",type=Path,help="audit physical rollout against the causal tutor, without affecting control")
    p.add_argument("--capture-fit",action="store_true",help="save rollout RGB and tutor labels only on fitting episodes")
    a=p.parse_args()
    if (a.input=="oracle_full" and a.mode!="fixed") or (a.input=="oracle_short" and a.mode!="rolling"):
        p.error("Full oracle requires fixed mode, short oracle requires rolling mode")
    if a.capture_fit and (a.input!="vision" or a.dataset is None or a.mode!="rolling"):
        p.error("Recovery capture requires a rolling vision policy and fitting dataset")
    run(a)


if __name__=="__main__":main()
