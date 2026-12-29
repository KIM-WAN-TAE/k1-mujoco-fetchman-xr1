"""Extract the observation immediately before the first recorded grasp command."""
from pathlib import Path
import json
import numpy as np
import mujoco
from ikea.sonic_control import DT, SonicShowroom, heading_rotation
from ikea.sonic_waypoints import angle_error
from fine_handoff import physics_policy

def load_pairs(random_run,source,packed):
    cases=json.loads((random_run/"cases.json").read_text())["cases"]
    rows=json.loads((packed/"dataset.json").read_text())["episodes"]
    return [(case,min(rows,key=lambda row:abs(row["offset_cm"]-case["offset_cm"]))) for case in cases]

def load_demo(source,row):
    p=source/f"episode_{row['id']:03d}"/"independent_replay"
    cold=json.loads((p/"report.json").read_text())
    assert cold["accepted"] and all(cold["exact_handoff_and_placement"].values())
    r=cold["replayed_trial"]
    assert r["episode"]==row["source_episode"]
    with np.load(next(p.glob("handoff-*.npz")),allow_pickle=False) as z:
        z={k:z[k] for k in z.files}
    ix=np.flatnonzero(z["trace"][:,1]==1)
    k=int(ix[0])
    assert k>0 and np.all(np.diff(ix)==1)
    assert abs(r["handoff"]["grasp_start_s"]-z["trace"][k-1,0])<1.e-8
    assert np.isclose(z["trace"][k,0]-z["trace"][k-1,0],DT)
    z.update(k=k,end=int(ix[-1])+1,report=r,source=p)
    return z

def floor_setup(sim):
    sim.set_sole_contact_time(.009)
    sim.approach_noslip_iterations=12
    sim.model.opt.impratio=11.

def demo_data(sim,z):
    m,p=sim.model,sim.policy
    k=z["k"]-1
    d=mujoco.MjData(m)
    d.eq_active[sim.weld]=False
    d.qpos[:]=z["actual_state"][k,:m.nq]
    d.qvel[:]=z["actual_state"][k,m.nq:]
    d.time=float(z["trace"][k,0])
    p.kp[:]=z["stiffness"][k]
    p.kd[:]=z["damping"][k]
    m.actuator_biasprm[p.actuators,1]=-p.kp
    m.actuator_biasprm[p.actuators,2]=-p.kd
    d.ctrl[p.actuators]=p.kp*z["motor_targets"][k]
    m.opt.noslip_iterations=sim.approach_noslip_iterations
    mujoco.mj_forward(m,d)
    return d

def live_data(sim,z):
    m,p=sim.model,sim.policy
    d=mujoco.MjData(m)
    m.actuator_gainprm[:]=z["actuator_gainprm"]
    m.actuator_biasprm[:]=z["actuator_biasprm"]
    p.kp[:]=-m.actuator_biasprm[p.actuators,1]
    p.kd[:]=-m.actuator_biasprm[p.actuators,2]
    m.opt.noslip_iterations=int(z["niter"].item())
    flag=mujoco.mjtState.mjSTATE_INTEGRATION
    mujoco.mj_setState(m,d,z["integration"],flag)
    mujoco.mj_forward(m,d)
    mujoco.mj_setState(m,d,z["integration"],flag)
    v=np.empty_like(z["integration"])
    mujoco.mj_getState(m,d,v,flag)
    assert np.array_equal(v,z["integration"])
    return d

def live_snapshot(random_run,i):
    with np.load(random_run/f"case_{i:02d}"/"fine"/"handoff.npz",allow_pickle=False) as z:
        z={k:z[k] for k in z.files}
    assert not z["failed"] and z["ready"]>=15
    return z

def smoke_physics(scene,snapshot):
    s=SonicShowroom(scene,decoder_path="no-onnx-needed",policy_factory=physics_policy(snapshot))
    s.policy.waist_yaw=s.policy.names.index("waist_yaw_joint")
    floor_setup(s)
    s.model.vis.quality.offsamples=0
    return s

def yaw(d):
    return float(heading_rotation(d.qpos[3:7]).as_rotvec()[2])

def check_packing(sim,z,row,packed):
    m,p=sim.model,sim.policy
    meta=json.loads((packed/"dataset.json").read_text())
    nav=meta["navigation_joint_order"]
    legacy=meta["xr1_joint_order"]
    assert set(nav)==set(legacy)==set(p.names) and len(nav)==len(legacy)==len(p.names)==23
    assert all(m.actuator_trnid[i,0]==m.joint(n).id for i,n in enumerate(nav))
    old_indices=[p.names.index(n) for n in legacy]
    xml_indices=[nav.index(n) for n in legacy]
    adr=np.array([m.jnt_qposadr[m.joint(n).id] for n in legacy])
    with np.load(packed/f"episode_{row['id']:03d}"/"supervision.npz",allow_pickle=False) as packed_z, \
         np.load(next(z["source"].glob("replayed-predicted-approach-*.npz")),allow_pickle=False) as approach:
        ix=packed_z["source_tick"].astype(int)
        assert np.array_equal(ix,np.arange(0,len(approach["state"])+len(z["actual_state"]),2))
        shift=len(approach["state"])
        local=ix-shift
        sel=local>=z["k"]-1
        assert np.array_equal(packed_z["joints"][sel],z["actual_state"][local[sel]][:,adr].astype(np.float32))
        next_tick=np.minimum(local[sel]+1,len(z["actual_state"])-1)
        actual=packed_z["target"][sel]
        correct=z["motor_targets"][next_tick][:,old_indices].astype(np.float32)
        by_xml=z["motor_targets"][next_tick][:,xml_indices].astype(np.float32)
        correct_order=bool(np.array_equal(actual,correct))
        xml_order=bool(np.array_equal(actual,by_xml))
        assert np.allclose(np.diff(packed_z["time"]),2*DT,atol=1.e-7,rtol=0)
        in_grasp=(packed_z["phase"]==2)
        assert np.array_equal(in_grasp,(local>=z["k"])&(local<z["end"]))
        arm_indices=[i for i,n in enumerate(legacy) if n in [p.names[j] for j in p.arm_indices]]
        arm_delta=actual[in_grasp[sel]][:,arm_indices]-correct[in_grasp[sel]][:,arm_indices]
        return dict(qpos_joint_order_matches=True, target_uses_correct_sonic_order=correct_order,
                    target_exactly_matches_wrong_xml_order_next_tick=xml_order,packed_rate_hz=25,control_rate_hz=50,
                    packed_grasp_frames=int(in_grasp.sum()),joint_order=legacy,
                    grasp_arm_abs_error_rad=float(abs(arm_delta).mean()),
                    grasp_arm_peak_error_rad=float(abs(arm_delta).max()),
                    wrong_arms={legacy[i]:p.names[xml_indices[i]] for i in arm_indices if legacy[i]!=p.names[xml_indices[i]]})
