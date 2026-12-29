"""Place the carried carton directly on the table using XR-1's stock place prompt."""
import argparse
import csv
import json
import os
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import torch
from evaluate_latest_xr1 import DT, HORIZON, XR, atomic_json, box_metrics, ort_small_session, restore, rgb, sha
from ikea.pico_web_viewer import PreviewPose
from ikea.sonic_arm_clearance import FixtureContacts
from ikea.sonic_box_capture import Pickup
from planted_manip_support import PlantedManipSupport
from table_guard import TableGuard


def load_boundary(a,report):
    carry=json.loads(report.read_text())
    snapshot=report.parent/'place.npz'
    digest=sha(snapshot)
    assert carry['carry_pass'] and carry['terminal_task']=='table_placement'
    assert digest==carry['final_stage_snapshot']['snapshot_sha256']
    assert carry['scene_sha256']==a.scene_sha256
    original=ort_small_session()
    try:
        pickup=Pickup(a.scene.parents[2])
        sim=pickup.sim
        sim.e2e_pickup=pickup
    finally:
        ort.InferenceSession=original
    m,p=sim.model,sim.policy
    m.vis.global_.offwidth=320;m.vis.global_.offheight=240;m.vis.quality.offsamples=0
    assert 'ikea_stack_base_free' not in {m.joint(j).name for j in range(m.njnt)}
    with np.load(snapshot,allow_pickle=False) as z:
        m.geom_solref[sim.sole_geoms]=z['sole_solref']
        m.opt.impratio=float(z['impratio'])
        m.opt.disableflags=int(z['disableflags']);m.opt.enableflags=int(z['enableflags'])
        m.actuator_ctrllimited[:]=z['actuator_ctrllimited']
        sim.no_slip=int(z['no_slip']);sim.approach_noslip_iterations=int(z['approach_noslip_iterations'])
        d=restore(sim,z)
        assert np.array_equal(d.qpos,z['qpos']) and np.array_equal(d.qvel,z['qvel'])
    assert len(sim.contacts(d,sim.box)&sim.palms)==2 and all(sim.sole_support(d))
    return carry,sim,d,digest


def run(a, skill, report, seed_offset, out, *, entry=None, use_guard=None,
        tape=None, replay_tape=None):
    carry,sim,d,digest=load_boundary(a,report) if entry is None else entry
    m,p=sim.model,sim.policy
    start=float(d.time)
    audit=FixtureContacts(sim,0,0,start)
    p.last_target=d.ctrl[p.actuators].copy()/p.kp
    arm=np.asarray(p.arm_indices)
    order=np.asarray([skill.names.index(p.names[i]) for i in arm])
    qids=np.asarray([m.joint(name).qposadr.item() for name in skill.names])
    limits=m.jnt_range[m.actuator_trnid[p.actuators[arm],0]]
    arms=p.last_target[arm].copy()
    dof=m.joint('ikea_box_free').dofadr.item()
    seed=2903+int(carry['case'])+seed_offset
    torch.manual_seed(seed);torch.cuda.manual_seed(seed)
    poses=[];rows=[];streak=best=queries=0
    fail=None

    def sample():
        palms,z,margin,tilt,table=box_metrics(sim,d)
        return dict(time_s=float(d.time),box_z_m=z,table_supported=bool(table),palm_contacts=palms,
                    robot_box_contacts=len(sim.contacts(d,sim.box)&audit.robot),
                    table_margin_m=margin,tilt_deg=tilt,
                    carton_speed_m_s=float(np.linalg.norm(d.qvel[dof:dof+3])),
                    carton_angular_rad_s=float(np.linalg.norm(d.qvel[dof+3:dof+6])),
                    two_feet=bool(all(sim.sole_support(d))),stable_ticks=streak)

    rows.append(sample());poses.append(d.qpos.copy())
    support=PlantedManipSupport(sim,d)
    support.problem.nv=m.nv-6
    guard=TableGuard(sim,support,audit,limits) if (a.live_recovery if use_guard is None else use_guard) else None
    forecast_cursor=0;forecast_chunks=0;discarded_tape=False
    preview=PreviewPose.for_inference(DT) if out is not None else None
    try:
        with mujoco.Renderer(m,height=240,width=320) as camera:
            for k in range(round(12./DT)):
                if preview is not None:
                    preview.publish(d)
                if k%10==0:
                    previous_queries = queries
                    if replay_tape is not None and not discarded_tape and forecast_cursor<len(replay_tape):
                        pk,pq,pc=replay_tape[forecast_cursor]
                        if pk==k and np.max(np.abs(pq-d.qpos))<=2.e-6:
                            plan=pc
                            forecast_cursor+=1;forecast_chunks+=1
                        else:
                            discarded_tape=True
                            plan=skill(rgb(camera,d),d.qpos[qids],1);queries+=1
                    else:
                        plan=skill(rgb(camera,d),d.qpos[qids],1);queries+=1
                    if preview is not None and queries != previous_queries:
                        preview.policy_rgb()
                    if tape is not None:tape.append((k,d.qpos.copy(),plan.copy()))
                action=plan[min((k%10)//2,HORIZON-1),order]
                raw=arms+np.clip(np.clip(action,limits[:,0]+.005,limits[:,1]-.005)-arms,-.04,.04)
                if guard is not None:
                    raw=guard.shape(d,arms,raw,rows[-1])
                    if raw is None:
                        fail='no_safe_xr1_placement_action';break
                arms=raw
                support.step(d,arms,audit.sample)
                r=sample()
                good=(r['table_supported'] and r['robot_box_contacts']==0 and r['table_margin_m']>=.005
                      and r['tilt_deg']<=12 and r['carton_speed_m_s']<=.04 and r['carton_angular_rad_s']<=.20
                      and r['two_feet'] and np.linalg.norm(d.qvel[:2])<.07)
                streak=streak+1 if good else 0
                best=max(best,streak)
                r['stable_ticks']=streak
                rows.append(r);poses.append(d.qpos.copy())
                if any(x['arm']+x['body']+x['box_recontact'] for x in audit.counts.values()):
                    fail='robot_fixture_contact_or_box_recontact';break
                if d.qpos[2]<.63 or d.warning.number.any():
                    fail='fall_or_physics_warning';break
                if streak>=25:
                    break
            if preview is not None:
                preview.publish(d,force=True)
    finally:
        support.close()
    ok=streak>=25 and fail is None
    if not ok and fail is None:
        fail='no_stable_release_on_table'
    result=dict(case=carry['case'],success=ok,failure=fail,final=rows[-1],duration_s=float(d.time-start),
                stable_release_s=streak*DT,peak_stable_release_s=best*DT,
                carry_exit_sha256=digest,exact_state_restore=True,seed=seed,seed_offset=seed_offset,
                xr1_sha256=skill.checkpoint_sha,xr1_steps=skill.step,xr1_queries=queries,
                forecast_verified_action_chunks=forecast_chunks,forecast_state_diverged=discarded_tape,
                prompt=skill.prompts[1],fixture_contacts=audit.counts)
    if guard is not None:
        result['live_guard']=guard.metrics()
    if out is not None:
        out.mkdir(parents=True)
        with (out/'trace.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        np.savez_compressed(out/'trajectory.npz',time_s=np.asarray([r['time_s'] for r in rows]),qpos=np.asarray(poses))
        atomic_json(out/'report.json',result)
    return result


def forward_check(a,skill,path,out):
    """Try control proposals in shadow plant copies, never rewind the executed plant."""
    carry,sim,live,digest=load_boundary(a,path)
    p,m=sim.policy,sim.model
    probes=[]
    def search(phase):
        flag=mujoco.mjtState.mjSTATE_INTEGRATION
        physical=np.empty(mujoco.mj_stateSize(m,flag));check=physical.copy()
        mujoco.mj_getState(m,live,physical,flag)
        kp,kd,bias,gain=p.kp.copy(),p.kd.copy(),m.actuator_biasprm.copy(),m.actuator_gainprm.copy()
        options=(m.opt.noslip_iterations,m.opt.impratio,m.opt.disableflags,m.opt.enableflags)
        def clean():
            p.kp[:]=kp;p.kd[:]=kd;m.actuator_biasprm[:]=bias;m.actuator_gainprm[:]=gain
            m.opt.noslip_iterations,m.opt.impratio,m.opt.disableflags,m.opt.enableflags=options
            mujoco.mj_getState(m,live,check,flag)
            if not np.array_equal(check,physical):raise RuntimeError('proposal mutated the live plant')
        # The same bank for all scenes. Nominal is always preferred when verified.
        order=[(0,False),(0,True)]+[(seed,False) for seed in range(1,a.forecast_seeds)]
        if a.forecast_seeds>2:order += [(1,True),(2,True)]
        work=mujoco.MjData(m);best=None
        for seed,guard in order:
            mujoco.mj_copyData(work,m,live);tape=[]
            try:
                result=run(a,skill,path,seed,None,entry=(carry,sim,work,digest),use_guard=guard,tape=tape)
            finally:
                clean()
            f=result['final']
            notes=dict(phase=phase,seed_offset=seed,geom_guard=guard,projected_success=result['success'],
                       projected_failure=result['failure'],simulated_release_s=result['peak_stable_release_s'],
                       table_margin_m=f['table_margin_m'],contacts=sum(z['arm']+z['body']+z['box_recontact'] for z in result['fixture_contacts'].values()))
            probes.append(notes)
            if result['success']:
                return (seed,guard,tape),True
            rank=(int(notes['contacts']==0),result['peak_stable_release_s'],int(f['table_supported']),
                  f['table_margin_m'],int(guard))
            if best is None or rank>best[0]:best=(rank,(seed,guard,tape))
        return best[1],False

    selected,valid=search('carry_arrival')
    alignment=None;alignment_traj=None
    if not valid and a.sonic_realign:
        from native_table_transfer import realign
        alignment,alignment_traj=realign(sim.e2e_pickup,live,carry,a.teacher_assets,out)
        if alignment_traj is not None:
            selected,valid=search('after_sonic_realignment')
    seed,guard,tape=selected
    trial=out/'live'
    result=run(a,skill,path,seed,trial,entry=(carry,sim,live,digest),use_guard=guard,replay_tape=tape)
    aligned_path=out/'native_table_realign.npz'
    if alignment_traj is not None:np.savez_compressed(aligned_path,**alignment_traj)
    summary=dict(**result,first_pass=bool(result['success'] and len(probes)==1 and alignment is None),attempts=1,
                 no_live_reset=True,forecast_depth='full_candidate_in_copied_simulation',
                 forecast_candidates=probes,forecast_selected_plan_passed=valid,selected_plan_uses_guard=guard,
                 sonic_realignment=alignment,sonic_trajectory=str(aligned_path) if alignment_traj is not None else None,
                 trajectory=str(trial/'trajectory.npz'),trials=[result])
    atomic_json(out/'report.json',summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('scene','xr1','base','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--carry-reports',nargs='+',type=Path,required=True)
    parser.add_argument('--seed-offsets',nargs='+',type=int,default=[0])
    parser.add_argument('--campaign-layout',action='store_true')
    parser.add_argument('--forward-check',action='store_true')
    parser.add_argument('--sonic-realign',action='store_true')
    parser.add_argument('--teacher-assets',type=Path)
    parser.add_argument('--forecast-seeds',type=int,default=5,choices=range(1,13))
    a=parser.parse_args()
    if a.sonic_realign and (not a.forward_check or a.teacher_assets is None):
        parser.error('SONIC correction needs predictive placement and local task assets')
    a.live_recovery=os.environ.get('K1_E2E_LIVE_RECOVERY')=='1'
    if a.live_recovery and a.seed_offsets!=[0]:
        parser.error('live recovery must not restore a failed placement to try another seed')
    a.scene_sha256=sha(a.scene)
    torch.set_num_threads(2)
    skill=XR(a.xr1,a.base,'A')
    assert skill.checkpoint_sha=='cd2a4161f3e1cd5b5d8dad1715461efc38578b7f13f8f9dc6062d3229ebdc015'
    for path in a.carry_reports:
        i=int(json.loads(path.read_text())['case'])
        out=a.out/f'case{i:03d}'
        if a.campaign_layout:
            out/=out.name
        if a.forward_check:
            r=forward_check(a,skill,path,out)
            print(json.dumps(r),flush=True)
            continue
        trials=[]
        for offset in a.seed_offsets:
            trial=out/f'seed_{offset:02d}'
            r=run(a,skill,path,offset,trial)
            trials.append(r)
            print(json.dumps(r),flush=True)
            if r['success']:
                break
        atomic_json(out/'report.json',dict(**trials[-1],first_pass=trials[0]['success'],
                    attempts=len(trials),trajectory=str(trial/'trajectory.npz'),trials=trials))


if __name__=='__main__':
    main()
