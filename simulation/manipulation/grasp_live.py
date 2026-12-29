"""Continue a new RGB+mask approach snapshot with XR-1 A until verified lift."""
import argparse
import json
import os
import sys
import types
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import torch
from lift_level import LiftLevel
from ikea.pico_web_viewer import PreviewPose

runs=Path(__file__).resolve().parents[2]/'runs'
droot=runs/'k1_near_table_ab50_jointfix_20261209'/'eval_fetchman_A_step021750'
sys.path.insert(0,str(droot))
src=(droot/'evaluate_latest_xr1.py').read_text()
start=src.index('    handoff_folder=a.handoffs/folder.name')
end=src.index('    rng=2903+case["case"]')
src=src[:start]+'''    state_path=folder/'live_handoff.npz'
    fine=json.loads((folder/'report.json').read_text())
    assert fine["success"] and fine["ready_ticks"]>=15 and not fine["unexpected_contacts"]
    mask=json.loads((folder/'architecture_audit.json').read_text())
    assert mask["model_sha256"]=="7a5183b7aede56aa99e0fea505d37f750d20105ed8fa424c9107f28ebc233442"
    assert mask["geometric_goal_calls"]==0
    if fine["intervention_time_s"] is not None:
        assert mask["latched_time_s"]>fine["intervention_time_s"]
    info=dict(case=case["case"], initial_offset_cm=fine["initial_offset_cm"],
        offset_after_shift_cm=fine["intervention_offset_cm"],offset_shift_time_s=fine["intervention_time_s"],
        variant=a.variant, fetchman_rgb_mask_sha256=mask["model_sha256"],
        carry_policy="not executed in this grasp process",
        xr1_steps=skill.step,xr1_sha256=skill.checkpoint_sha,handoff_sha256=sha(state_path),scene_sha256=a.scene_sha256,
        approach_pass=True, approach_xy_cm=100*fine["endpoint_xy_error_m"],
        approach_yaw_deg=fine["endpoint_yaw_error_deg"],approach_sim_s=fine["elapsed_s"],
        exact_state_restore=True)
    with np.load(state_path,allow_pickle=False) as z:
        s.model.geom_solref[s.sole_geoms]=z['sole_solref']
        s.model.opt.impratio=z['impratio'].item()
        s.model.opt.disableflags=int(z['disableflags'])
        s.model.opt.enableflags=int(z['enableflags'])
        s.model.actuator_ctrllimited[:]=z['actuator_ctrllimited']
        s.no_slip=int(z['no_slip'])
        s.approach_noslip_iterations=int(z['approach_noslip_iterations'])
        d=restore(s,z)
'''+src[end:]
src=src.replace('            if tick%4==0:\n                trace.append','            if tick%2==0:\n                trace.append')
src=src.replace('    out=folder/a.variant','    out=(a.export_held_root/folder.name if a.export_held_root else folder)/a.variant')
assert src.count('    trace=[]')==1
src=src.replace('    trace=[]','    trace=[]\n    video_poses=[d.qpos.copy()]\n    video_times=[float(d.time)]\n    preview=PreviewPose.for_inference(DT)')
marker='        for tick in range(round(70/DT)):\n'
assert src.count(marker)==1
src=src.replace(marker, marker+'            if preview is not None:\n                preview.publish(d)\n')
marker='                    plan=skill(image,d.qpos[skill_qpos],int(phase in ("table_align","place")))\n'
assert src.count(marker)==1
src=src.replace(marker, marker+'                    if preview is not None:\n                        preview.policy_rgb()\n')
assert src.count('    reason=None\n')==1
src=src.replace('    reason=None\n','    reason=None\n    leveler=None\n    last_level=-10.\n    level_events=[]\n')
target='            if online_support:\n'
assert src.count(target)==1
src=src.replace(target,'''            if a.live_recovery and phase=="grasp":
                npalms,bz0,_,tilt0,_=box_metrics(s,d)
                if (leveler is None and len(level_events)<2 and age-last_level>=.60 and npalms==2
                        and .030<=bz0-z0<=.155 and 6.0<=tilt0<=25. and all(sole)):
                    leveler=LiftLevel(s,d,z0)
                    last_level=age
                    level_events.append(dict(sim_s=float(d.time),tilt_deg=tilt0,lift_m=bz0-z0))
                if leveler is not None:
                    arms=leveler.propose(d)
                    if leveler.missed>=7 or age-last_level>1.75:
                        leveler=None
                        last_level=age
                        plan=None
'''+target)
assert src.count('                trace.append((d.time,phase')==1
src=src.replace('                trace.append((d.time,phase',
    '                video_poses.append(d.qpos.copy())\n                video_times.append(float(d.time))\n                trace.append((d.time,phase')
assert src.count('    atomic_json(out/"report.json",ret)\n    return ret')==1
src=src.replace('    atomic_json(out/"report.json",ret)\n    return ret',
    '    video_poses.append(d.qpos.copy())\n    video_times.append(float(d.time))\n    np.savez_compressed(out/"grasp_execution.npz",qpos=np.asarray(video_poses),time_s=np.asarray(video_times))\n    ret["live_grasp_level_recovery"]=level_events\n    atomic_json(out/"report.json",ret)\n    return ret')
assert src.count('support=PlantedManipSupport(s,d)')==1
src=src.replace('support=PlantedManipSupport(s,d)',
                'support=PlantedManipSupport(s,d)\n                    support.problem.nv=m.nv-(6 if a.table_only else 12)')
marker='            image=None\n'
assert src.count(marker)==1
src=src.replace(marker,'''            entry_wait=settle_s if a.held_min_settle_s is None else a.held_min_settle_s
            if a.export_held_root and phase=="carry" and age>=entry_wait:
                palms,bz,margin,tilt,table=box_metrics(s,d)
                if (lifted and ready>=15 and all(sole) and speed<.07 and palms==2
                        and bz-z0>=.035 and tilt<=13.
                        and not any(x["arm"]+x["body"] for x in audit.counts.values())):
                    export_held(out,s,d,info,folder,z0,ready,tilt,marker_time=event[-1]["sim_s"])
                    reason="held_snapshot_exported"
                    break
                if age>=entry_wait+a.held_wait_s:
                    reason="lift_not_stable_at_carry_entry"
                    break
            image=None
''')
marker='stabilizing_egress=phase=="carry" and age<settle_s'
assert src.count(marker)==1
src=src.replace(marker,'stabilizing_egress=phase=="carry" and (age<settle_s or a.export_held_root is not None)')
code=types.ModuleType('xr1_suite')
code.LiftLevel=LiftLevel
code.PreviewPose=PreviewPose
exec(compile(src,str(droot/'evaluate_latest_xr1.py'),'exec'),code.__dict__)


def export_held(out,s,d,info,folder,z0,ready,tilt,marker_time):
    m=s.model
    flag=mujoco.mjtState.mjSTATE_INTEGRATION
    integration=np.empty(mujoco.mj_stateSize(m,flag))
    mujoco.mj_getState(m,d,integration,flag)
    path=out/'carry.npz'
    np.savez_compressed(path,integration=integration,qpos=d.qpos.copy(),qvel=d.qvel.copy(),
        time=d.time,eq_active=d.eq_active.copy(),actuator_gainprm=m.actuator_gainprm.copy(),
        actuator_biasprm=m.actuator_biasprm.copy(),actuator_ctrllimited=m.actuator_ctrllimited.copy(),
        niter=m.opt.noslip_iterations,sole_solref=m.geom_solref[s.sole_geoms].copy(),impratio=m.opt.impratio,
        disableflags=m.opt.disableflags,enableflags=m.opt.enableflags,no_slip=s.no_slip,
        approach_noslip_iterations=s.approach_noslip_iterations)
    code.atomic_json(out/'held.json',dict(info,case_name=folder.name,snapshot_sha256=code.sha(path),
        palm_contacts=2,feet_supported=[True,True],ready_ticks=ready,box_tilt_deg=tilt,
        box_before_lift_z_m=z0,box_lift_m=float(d.geom_xpos[s.box,2])-z0,
        sim_s=float(d.time),grasp_verified_sim_s=marker_time,exported_before_loaded_walk=True))


code.export_held=export_held


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('scene','encoder','xr1','base','fetchman'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--folders',type=Path,nargs='+',required=True)
    p.add_argument('--carry-assist',choices=('none','grip','settle-grip'),default='settle-grip')
    p.add_argument('--stance',choices=('stock','planted','planted-grasp'),default='planted')
    p.add_argument('--export-held-root',type=Path)
    p.add_argument('--held-wait-s',type=float,default=1.20)
    p.add_argument('--held-min-settle-s',type=float)
    a=p.parse_args()
    a.variant='A'
    a.scene_sha256=code.sha(a.scene)
    a.table_only='stack_scene' not in a.scene.parts
    a.live_recovery=os.environ.get('K1_E2E_LIVE_RECOVERY')=='1'
    torch.set_num_threads(2)
    a.fetchman_sha=code.sha(a.fetchman)
    assert a.fetchman_sha=='16200595b31dc5294817c5b894ad1a2d93a7ee42456eaa3d23634c54a9c669c5'
    skill=code.XR(a.xr1,a.base,a.variant)
    assert skill.checkpoint_sha=='cd2a4161f3e1cd5b5d8dad1715461efc38578b7f13f8f9dc6062d3229ebdc015'
    nav=code.FetchMan(a.fetchman,a.encoder)
    from ikea.sonic_box_capture import Pickup
    original=code.ort_small_session()
    try:
        s=Pickup(a.scene.parents[2]).sim
    finally:
        ort.InferenceSession=original
    m=s.model
    m.vis.global_.offwidth=320
    m.vis.global_.offheight=240
    for f in a.folders:
        if not (f/'report.json').is_file() or not json.loads((f/'report.json').read_text())['success']:
            print('No valid live handoff:',f,flush=True)
            continue
        result=(a.export_held_root/f.name if a.export_held_root else f)/'A'/'report.json'
        if result.is_file():
            continue
        print('Starting XR-1 from',f,flush=True)
        r=code.execute(a,{'case':int(f.name.split('_')[1])},f,s,skill,nav)
        print(json.dumps(r),flush=True)
if __name__=='__main__':
    main()
