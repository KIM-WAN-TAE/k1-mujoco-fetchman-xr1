"""A/B policy execution after an exact measured FetchMan/SONIC approach on novel offsets."""
import argparse
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import csv
import hashlib
import json
import math
import time

import mujoco
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from safetensors.torch import load_file

from ikea.sonic_arm_clearance import FixtureContacts
from ikea.sonic_control import DT, SonicShowroom, heading_rotation
from ikea.sonic_waypoints import angle_error, planar_rotation
from stance_hold import StanceHold
from planted_manip_support import PlantedManipSupport
from loaded_grip_teacher import LoadedGripTeacher
from train_k1_native_waypoint import ARCH, POS_SCALE, FrozenDINO, NativeWaypointHead, pred_heading
from train_near_table_xr1 import BODY_LIMIT, messages
from train_xr1_grasp import ACTION_EPS, HORIZON, WIDTH, CustomCollate, atomic_json, cuda_batch, normalize_quantile, resize_image, xr1


def sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def heading(d):
    return float(heading_rotation(d.qpos[3:7]).as_rotvec()[2])


def rgb(renderer,d):
    renderer.update_scene(d,camera="head_realsense_rgb")
    for flag in (mujoco.mjtRndFlag.mjRND_SHADOW,mujoco.mjtRndFlag.mjRND_REFLECTION):
        renderer.scene.flags[flag]=False
    return renderer.render().copy()


class XR:
    def __init__(self,path,base,variant):
        cfg=json.loads((path/"config.json").read_text())
        snap=json.loads((path/"snapshot.json").read_text())
        self.checkpoint=path/"model.safetensors"
        self.step=snap["step"]
        self.checkpoint_sha=sha(self.checkpoint)
        assert cfg["variant"]==variant==snap["variant"] and cfg["architecture"]=="xr1_near_table_ab_v1"
        assert cfg["fit_episodes"]==snap["fit_episodes"]==100 and cfg["steps"]==100000 and cfg["fit_only"]
        assert 30000<=self.step<=100000 and snap["checkpoint"]==self.checkpoint.name and snap["checkpoint_sha256"]==self.checkpoint_sha
        assert snap["dataset_sha256"]==cfg["data_sha256"]=="5638185b8b0d8e3944248c317441009ebe6b6cee3f9963c87e04132c43b3d0ad"
        stats=json.loads((path/"normalization.json").read_text())
        self.names=stats["joint_order"]
        self.prompts=cfg["prompts"]
        self.mean,self.std=(torch.as_tensor(stats[k],device="cuda",dtype=torch.float32)
                            for k in ("mean_per_action_step","std_per_action_step"))
        self.lo,self.hi=(np.asarray(stats[k],np.float32) for k in ("state_q01","state_q99"))
        with torch.device("cuda"):
            self.model=xr1(freq_coefficient=1.,freq_excluded_dims=[],ffn_gradient_checkpointing=False,
                async_train=False,action_dim=WIDTH,state_dim=WIDTH,action_length=HORIZON)
        state=torch.load(base,map_location="cpu",mmap=True,weights_only=True)["module"]
        self.model.load_state_dict({k.removeprefix("model."):v for k,v in state.items()},strict=True)
        del state
        patch=load_file(self.checkpoint)
        pars=dict(self.model.named_parameters())
        assert set(patch)==set(cfg["trainable_keys"])
        with torch.no_grad():
            for k,v in patch.items():
                assert not k.startswith("vlm.") and v.shape==pars[k].shape
                pars[k].copy_(v)
        self.model.requires_grad_(False).eval()
        self.collate=CustomCollate()
        self.mask=torch.zeros((1,HORIZON,WIDTH),dtype=torch.bool,device="cuda")
        self.mask[:,:,cfg["active_indices"]]=True
        print("XR-1 loaded",variant,"checkpoint sha256",sha(self.checkpoint),flush=True)

    @torch.inference_mode()
    def __call__(self,image,joints,place):
        image=resize_image(Image.fromarray(image),factor=32,max_pixels=80000)
        b=self.collate.processor.apply_chat_template(messages(image,self.prompts[place]),
            tokenize=True,return_dict=True,return_tensors="pt",do_resize=False)
        b["position_ids"]=self.collate._position_ids(b)
        state=torch.zeros(1,1,WIDTH)
        state[0,0,:23]=torch.as_tensor(normalize_quantile(joints,self.lo,self.hi))
        b.update(action=torch.zeros(1,HORIZON,WIDTH,dtype=torch.bfloat16),action_mask=self.mask,state=state)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            p=self.model.generate(cuda_batch(b))[0,:,:26].float()
        p=(p*(self.std+ACTION_EPS)+self.mean).cpu().numpy()
        if not np.isfinite(p).all():
            raise FloatingPointError("nonfinite XR-1 prediction")
        return p


class FetchMan:
    def __init__(self,path,encoder):
        ck=torch.load(path,map_location="cpu",mmap=True,weights_only=True)
        assert ck["architecture"]==ARCH and "initial_visual_route" in ck
        self.model=NativeWaypointHead(ck["dim"])
        self.model.load_state_dict(ck["state_dict"],strict=True)
        self.model.eval().cuda()
        self.encoder=FrozenDINO(encoder).cuda()
        self.history=deque(maxlen=5)
        self.step=int(ck["step"])

    @torch.inference_mode()
    def __call__(self,rgb,proprio):
        im=Image.fromarray(rgb).resize((112,84),Image.Resampling.BOX)
        image=torch.from_numpy(np.array(im)).cuda().permute(2,0,1)[None]
        vec=self.encoder(image)
        self.history.append(vec)
        prop=torch.from_numpy(proprio).cuda()[None]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            xy,y,_,fy,phase,_,carry=self.model(torch.stack((vec,self.history[0]),dim=1),prop)
        xy=xy[0].float().cpu().numpy()*POS_SCALE
        ang=float(pred_heading(y.float())[0])
        fin=float(pred_heading(fy.float())[0])
        prob=phase.float().softmax(-1)[0].cpu().numpy()
        stage=carry.float().softmax(-1)[0].cpu().numpy()
        return xy,ang,fin,prob,stage


def ort_small_session():
    original=ort.InferenceSession
    def small(path,opts=None,*args,**kw):
        opt=ort.SessionOptions() if opts is None else opts
        opt.enable_cpu_mem_arena=False
        opt.enable_mem_pattern=False
        opt.intra_op_num_threads=1
        opt.inter_op_num_threads=1
        return original(path,opt,*args,**kw)
    ort.InferenceSession=small
    return original


def box_metrics(s,d):
    m=s.model
    touch=s.contacts(d,s.box)
    box=d.geom_xpos[s.box]
    r=d.geom_xmat[s.box].reshape(3,3)
    t=d.geom_xmat[s.table].reshape(3,3)
    local=t.T@(box-d.geom_xpos[s.table])
    extent=np.abs((t.T@r)[:2])@m.geom_size[s.box]
    margin=float(np.min(m.geom_size[s.table,:2]-np.abs(local[:2])-extent))
    tilt=math.degrees(math.acos(np.clip(r[2,2],-1,1)))
    supported=int(s.table in touch)
    return len(touch&s.palms),float(box[2]),margin,tilt,supported


def restore(s,snapshot):
    d=s.reset()
    m,p=s.model,s.policy
    m.actuator_gainprm[:]=snapshot["actuator_gainprm"]
    m.actuator_biasprm[:]=snapshot["actuator_biasprm"]
    p.kp[:]=-m.actuator_biasprm[p.actuators,1]
    p.kd[:]=-m.actuator_biasprm[p.actuators,2]
    assert (p.kp>0).all()
    m.opt.noslip_iterations=int(snapshot["niter"].item())
    flag=mujoco.mjtState.mjSTATE_INTEGRATION
    mujoco.mj_setState(m,d,snapshot["integration"],flag)
    mujoco.mj_forward(m,d)
    mujoco.mj_setState(m,d,snapshot["integration"],flag)
    state=np.empty_like(snapshot["integration"])
    mujoco.mj_getState(m,d,state,flag)
    assert np.array_equal(state,snapshot["integration"])
    assert np.array_equal(d.qpos,snapshot["qpos"]) and np.array_equal(d.qvel,snapshot["qvel"])
    assert np.array_equal(d.eq_active,snapshot["eq_active"]) and d.time==snapshot["time"].item()
    return d


def execute(a,case,folder,s,skill,nav):
    out=folder/a.variant
    out.mkdir(parents=True,exist_ok=True)
    handoff_folder=a.handoffs/folder.name
    fine_path=handoff_folder/"fine"/"report.json"
    state_path=handoff_folder/"fine"/"handoff.npz"
    deadline=time.monotonic()+480
    while not state_path.is_file():
        if time.monotonic()>deadline:
            raise TimeoutError(f"Missing measured handoff {state_path}")
        time.sleep(2)
    fine=json.loads(fine_path.read_text())
    assert fine["source_episode"]==910000+case["case"] and fine["full_reset_prefix_exactly_restored"]
    info=dict(case=case["case"],offset_cm=case["offset_cm"],box_y_world_m=case["box_y_world_m"],
        variant=a.variant,fetchman_sha256=a.fetchman_sha,fetchman_step=nav.step,xr1_steps=skill.step,
        xr1_sha256=a.xr1_sha,handoff_sha256=sha(state_path),approach_pass=bool(fine["success"]),
        approach_xy_cm=100*fine["endpoint_xy_error_m"],approach_yaw_deg=fine["endpoint_yaw_error_deg"],
        approach_sim_s=fine["stop_duration_s"],approach_failure=fine["failure"])
    with np.load(state_path,allow_pickle=False) as z:
        if z["failed"] or z["ready"]<15:
            ret=dict(info,execution="completed",success=False,last_phase="approach",
                grasp_lift=False,carried=False,placement=False,failure=fine["failure"] or "no_safe_handoff",
                xr1_queries=0,fetchman_post_handoff_queries=0)
            atomic_json(out/"report.json",ret)
            return ret
        d=restore(s,z)
    rng=2903+case["case"]
    torch.manual_seed(rng)
    torch.cuda.manual_seed(rng)
    nav.history.clear()
    m,p,planner=s.model,s.policy,s.planner
    p.set_target_filter(.085)
    planner.reset()
    planner.periodic_commands=True
    planner.replan_seconds=.20
    planner.easing=.35
    m.vis.quality.offsamples=0
    arm=np.asarray(p.arm_indices)
    skill_arm=np.asarray([skill.names.index(p.names[i]) for i in arm])
    skill_qpos=np.asarray([m.jnt_qposadr[m.joint(name).id] for name in skill.names])
    nav_qpos=np.asarray(m.jnt_qposadr[m.actuator_trnid[:,0]])
    limits=m.jnt_range[m.actuator_trnid[p.actuators[arm],0]]
    motor=d.ctrl[p.actuators].copy()/p.kp
    arms=motor[arm].copy()
    # The real measured end of the shared closed-loop prefix supplies the starting target.
    start_t=float(d.time)
    z0=float(d.geom_xpos[s.box,2])
    anchor=facing=heading(d)
    v=np.zeros(2)
    phase="shelf_align" if a.variant=="B" else "grasp"
    phase_at=0
    stance=None
    stance_target=motor.copy()
    audit=FixtureContacts(s,start_t,1e6,1e6+1)
    plan=None
    plan_at=-100
    learned=None
    event=[]
    support=None
    grip=None
    settle_s=.60 if a.carry_assist=="settle-grip" else 0.
    qpos=[]
    trace=[]
    lift_streak=release_streak=drop_streak=ready=0
    lifted=carried=placed=False
    maximum_both=0
    max_lift=0.
    best_margin=-10.
    qxr=qnav=b_body_ticks=0
    reason=None

    def change(new,tick):
        nonlocal phase,phase_at,plan,stance,stance_target,anchor,facing,grip
        phase=new
        phase_at=tick+1
        plan=None
        event.append({"phase":new,"sim_s":float(d.time)})
        stance=None
        stance_target=motor.copy()
        if new=="carry":
            audit.stages=(start_t,float(d.time),1e6+1)
        if new in ("table_align","place"):
            audit.stages=(start_t,audit.stages[1],float(d.time))
        if new in ("carry","table_align"):
            planner.reset()
            p.reset(clear_target=False)
            p.begin_target_transition(.42)
            anchor=facing=heading(d)
        if new=="carry" and a.carry_assist!="none":
            sides=("left","right")
            palms=[next(i for i in s.palms if m.geom(i).name.startswith(side+"_")) for side in sides]
            columns=[np.asarray([i for i in arm if p.names[i].startswith(side+"_")]) for side in sides]
            trial=SimpleNamespace(sim=s,pol=p,d=d,last_target=p.last_target.copy())
            grip=LoadedGripTeacher(trial,SimpleNamespace(palms=palms,arm_columns=columns),.011,
                chest_grip=True,tuck_m=.012,preserve_preload=.78)

    event.append({"phase":phase,"sim_s":start_t})
    with mujoco.Renderer(m,height=240,width=320) as renderer:
        for tick in range(round(70/DT)):
            age=(tick-phase_at)*DT
            hy=heading(d)
            sole=s.sole_support(d)
            speed=float(np.linalg.norm(d.qvel[:2]))
            body=np.zeros(3)
            image=None
            if tick%4==0:
                image=rgb(renderer,d)
                prop=np.r_[d.qpos[nav_qpos],d.qvel[3:6],sole].astype(np.float32)
                learned=nav(image,prop)
                qnav+=1
            if phase in ("shelf_align","grasp","table_align","place"):
                if plan is None or tick-plan_at>=10:
                    image=rgb(renderer,d) if image is None else image
                    plan=skill(image,d.qpos[skill_qpos],int(phase in ("table_align","place")))
                    plan_at=tick
                    qxr+=1
                action=plan[min((tick-plan_at)//2,HORIZON-1)]
                arms+=np.clip(np.clip(action[skill_arm],limits[:,0]+.005,limits[:,1]-.005)-arms,-.04,.04)
                if a.variant=="B" and phase in ("shelf_align","table_align"):
                    body=np.clip(action[23:26],-BODY_LIMIT,BODY_LIMIT)
            elif phase=="carry":
                delta,d_yaw,end_yaw,prob,carry=learned
                body=np.r_[delta,d_yaw]
                if grip is not None:
                    arms=grip.propose(d)[arm]
            else:
                raise RuntimeError(f"Unexpected phase {phase}")

            align=phase in ("shelf_align","table_align")
            stabilizing_egress=phase=="carry" and age<settle_s
            do_move=(phase=="carry" and not stabilizing_egress) or (align and age<1.4 and
                (np.linalg.norm(body[:2])>=.015 or abs(body[2])>=.05))
            if align and do_move:
                b_body_ticks+=1
            online_support = a.stance in ("planted","planted-grasp") and (phase=="grasp" or stabilizing_egress or (a.stance=="planted" and phase=="place"))
            if not online_support and support is not None:
                support.close()
                support=None
            if do_move:
                goal_v=body[:2]/.64
                cap=.21 if phase=="carry" else .10
                if phase=="carry" and a.carry_assist=="settle-grip":
                    cap=.09+.09*np.clip((age-settle_s)/1.8,0.,1.)
                goal_v*=min(1.,cap/max(np.linalg.norm(goal_v),1.e-8))
                # Preserve separated movement and facing signals through the SONIC adapter.
                goal_yaw=hy+float(np.clip(body[2],-.65,.65))
                v+=np.clip(goal_v-v,-.014,.014)
                facing+=float(np.clip(angle_error(goal_yaw,facing),-.020,.020))
                ref=planner.reference(d.time,planar_rotation(hy-anchor)@v,facing_yaw=angle_error(facing,anchor))
                p.sense(d,ref[2][0])
                motor=p.apply(d,ref).copy()
                stance=None
                stance_target=motor.copy()
            elif not online_support:
                if stance is None:
                    stance=StanceHold(s,d)
                motor=stance_target.copy()
                motor[stance.leg]+=stance.correction(d)
                v[:]=0.
            if online_support:
                if support is None:
                    support=PlantedManipSupport(s,d)
                support.step(d,arms,audit.sample)
            else:
                motor[arm]=arms
                p.last_target=motor.copy()
                d.ctrl[p.actuators]=p.kp*motor
                s.advance(d,observe_substep=audit.sample)
            palms,bz,margin,tilt,table=box_metrics(s,d)
            max_lift=max(max_lift,bz-z0)
            maximum_both=max(maximum_both,palms)
            bilateral_lift=palms==2 and bz-z0>=.035 and tilt<=13.
            lift_streak=lift_streak+1 if bilateral_lift else 0
            zclear=bz-z0
            physical_place=bool(table and palms==0 and margin>=.005 and tilt<=12.)
            best_margin=max(best_margin,margin) if table else best_margin
            release_streak=release_streak+1 if physical_place else 0
            stand_now=all(s.sole_support(d)) and np.linalg.norm(d.qvel[:2])<.07
            ready=ready+1 if stand_now else 0
            if tick%4==0:
                trace.append((d.time,phase,*d.qpos[:3],heading(d),*body,palms,bz,tilt,table,margin,
                              int(lifted),int(carried),int(physical_place)))
                qpos.append(d.qpos.copy())
            impacts=sum(z["arm"]+z["body"] for z in audit.counts.values())
            if impacts:
                reason="robot_fixture_contact"
                break
            if d.qpos[2]<.63 or d.warning.number.any():
                reason="fall_or_physics_warning"
                break
            if phase=="shelf_align":
                if (not do_move and ready>=8) or age>2.4:
                    if not stand_now:
                        reason="unstable_B_shelf_adjustment";break
                    change("grasp",tick)
            elif phase=="grasp":
                if lift_streak>=25:
                    lifted=True
                    change("carry",tick)
                elif age>12:
                    reason="no_sustained_two_hand_lift";break
            elif phase=="carry":
                delta,d_yaw,end_yaw,prob,carry=learned
                drop_streak=drop_streak+1 if palms<2 or zclear<.028 else 0
                if drop_streak>=25:
                    reason="lost_payload_during_transfer";break
                # Placement entry is a learned table-side decision with measured speed/support.
                near=(age>3. and (prob[4]+prob[5])>=.38 and carry[2]>=.32 and
                    np.linalg.norm(delta)<=.16 and abs(end_yaw)<=.26 and stand_now and palms==2)
                if near:
                    carried=True
                    change("table_align" if a.variant=="B" else "place",tick)
                elif age>34:
                    reason="learned_table_handoff_timeout";break
            elif phase=="table_align":
                if (not do_move and ready>=8) or age>2.4:
                    if not stand_now:
                        reason="unstable_B_table_adjustment";break
                    change("place",tick)
            elif phase=="place":
                if release_streak>=25:
                    placed=True
                    break
                if age>12:
                    reason="no_stable_table_release";break
    if support is not None:
        support.close()
    if reason is None and not (lifted and carried and placed):
        reason="time_budget"
    with (out/"trace.csv").open("w") as f:
        w=csv.writer(f)
        w.writerow(("sim_s","phase","base_x","base_y","base_z","heading_rad","body_dx_m","body_dy_m",
                    "facing_delta_rad","palm_contacts","box_z","box_tilt_deg","table_support",
                    "box_edge_margin_m","lifted","carried","physical_place"))
        w.writerows(trace)
    np.savez_compressed(out/"xr1_simulated_qpos.npz",qpos=np.asarray(qpos),time_s=np.asarray([r[0] for r in trace]))
    ret=dict(info,stance_adapter=a.stance,carry_assist=a.carry_assist,execution="completed",success=reason is None and lifted and carried and placed,
        failure=reason,last_phase=phase,grasp_lift=lifted,carried=carried,placement=placed,
        peak_lift_cm=100*max_lift,peak_palm_contacts=maximum_both,table_margin_cm=None if best_margin==-10. else 100*best_margin,
        stable_release_s=release_streak*DT,fixture_contacts=audit.counts, xr1_queries=qxr,fetchman_post_handoff_queries=qnav,
        variant_b_base_command_ticks=b_body_ticks,sim_s=float(d.time),events=event,
        inputs="live head RGB, joint angles, IMU angular velocity, foot/palm contacts; no recorded actions or goal replay")
    atomic_json(out/"report.json",ret)
    return ret


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("run","handoffs","scene","fetchman","encoder","xr1","base"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--variant",choices=("A","B"),required=True)
    p.add_argument("--cases",nargs="+",type=int)
    p.add_argument("--stance",choices=("stock","planted","planted-grasp"),default="planted")
    p.add_argument("--carry-assist",choices=("none","grip","settle-grip"),default="none")
    a=p.parse_args()
    torch.set_num_threads(2)
    a.fetchman_sha=sha(a.fetchman)
    assert a.fetchman_sha=="16200595b31dc5294817c5b894ad1a2d93a7ee42456eaa3d23634c54a9c669c5"
    skill=XR(a.xr1,a.base,a.variant)
    a.xr1_sha=skill.checkpoint_sha
    assert a.xr1_sha==json.loads((a.xr1/"snapshot.json").read_text())["checkpoint_sha256"]
    nav=FetchMan(a.fetchman,a.encoder)
    original=ort_small_session()
    try:
        s=SonicShowroom(a.scene)
    finally:
        ort.InferenceSession=original
    s.set_sole_contact_time(.009)
    s.approach_noslip_iterations=12
    s.model.opt.impratio=11.
    protocol=json.loads((a.run/"cases.json").read_text())
    for case in protocol["cases"]:
        i=case["case"]
        if a.cases and i not in a.cases:
            continue
        folder=a.run/f"case_{i:02d}"
        print("Starting simulated policy",a.variant,i,case["offset_cm"],flush=True)
        completed=folder/a.variant/"report.json"
        if completed.is_file():
            r=json.loads(completed.read_text())
            assert r["xr1_sha256"]==a.xr1_sha and r["xr1_steps"]==skill.step and r["stance_adapter"]==a.stance and r["carry_assist"]==a.carry_assist
        else:
            r=execute(a,case,folder,s,skill,nav)
        print(json.dumps({k:r.get(k) for k in ("variant","case","approach_pass","grasp_lift","carried","placement",
                           "failure","last_phase","xr1_queries","success")}),flush=True)

if __name__=="__main__":
    main()
