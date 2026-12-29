"""Move the live held crate with SONIC after proposed setdown motions are infeasible."""
import json
from types import SimpleNamespace

import numpy as np
from ikea.sonic_arm_clearance import FixtureContacts
from loaded_grip_teacher import LoadedGripTeacher
from precenter_sonic import pulse
from shifted_shelf_full_chain import Chain
from train_loaded_carry import quat_yaw


def realign(pick,d,carry,assets,stage_out):
    s=pick.sim;p=s.policy;m=s.model
    now=float(d.time);yaw=float(quat_yaw(d.qpos[3:7]));xy=d.qpos[:2].copy()
    start_payload=d.geom_xpos[s.box].copy()
    base_height=start_payload[2]-.01*carry['final_box_lift_cm']
    audit=FixtureContacts(s,0,0,now)
    task=json.loads((assets/'manifest.json').read_text())['episodes'][0]['drawer_transfer']
    p.last_target=d.ctrl[p.actuators].copy()/p.kp
    e=SimpleNamespace(sim=s,d=d,pol=p,audit=audit,reference={'qpos':d.qpos[None].copy()},
                      config=task,contacts=0,pick=pick,drawer=m.geom(task['source_support']).id,
                      args=SimpleNamespace(out=stage_out),last_target=p.last_target.copy())
    def observe(x):
        audit.sample(x)
        e.contacts=sum(sum(r.values()) for r in audit.counts.values())
    e.observe=observe
    opts=json.loads((assets/'reference_staged'/'best_continuous_grasp.json').read_text())
    opts.update(carry_balance_ticks=0,carry_gait_height_m=None,carry_arm_reference_mix=.65,
                smooth_loaded_wrists=True,loaded_arm_joint_step_rad=.019,loaded_arm_joint_accel_step_rad=.005,
                carry_wrist_clearance_m=.025,grasp_contact_pattern='symmetric_sides')
    chain=Chain(e,stage_out,profile=opts)
    chain.box_origin[2]=base_height
    chain.start('carry')
    grip=LoadedGripTeacher(e,SimpleNamespace(palms=chain.palms,arm_columns=chain.armsets),
            .016,lift_m=.011,lift_seconds=.48,chest_grip=True,tuck_m=.017,preserve_preload=.93)
    def grip_command(state):
        return chain.carry_self_clearance(chain.carry_clearance(grip.propose(state)[chain.arms]))
    table_frame=d.geom_xmat[s.table].reshape(3,3)
    table_local=table_frame.T@(start_payload-d.geom_xpos[s.table])
    rot=table_frame.T@d.geom_xmat[s.box].reshape(3,3)
    extents=(np.abs(rot)@m.geom_size[s.box])[:2]
    bounds=m.geom_size[s.table,:2]-extents
    margin=bounds-np.abs(table_local[:2])
    local_in=np.clip(table_local[:2],-bounds+.020,bounds-.020)-table_local[:2]
    if np.linalg.norm(local_in)>.044:
        offset=local_in*min(1.,.112/np.linalg.norm(local_in))
    else:
        # When already over the deck, add a small sideways adjustment away
        # from the closest lateral edge to give forearms room to release.
        offset=np.r_[np.clip(local_in[0],-.055,.055),-.070*np.sign(table_local[1])]
    correction=table_frame[:2,:2]@offset
    geometry=dict(initial_margin_m=margin.tolist(),target_world_xy_m=(xy+correction).tolist(),initial_time_s=now)
    result,tests=pulse(chain,grip,grip_command,xy+correction,yaw,now+4.65,last_velocity=np.zeros(2),
                       last_heading=yaw,boxes=base_height,payload_goal=start_payload[:2]+correction,min_progress_m=.016)
    geometry.update(executed=result is not None,choices=tests,end_time_s=float(d.time),
                    payload_delta_m=(d.geom_xpos[s.box]-start_payload).tolist(),fixture_contacts=audit.counts)
    if result is None:
        assert float(d.time)==now
        return geometry,None
    assert d.time>now and not e.contacts and len(s.contacts(d,s.box)&s.palms)==2
    marks=result['marks']
    traj=dict(time_s=np.asarray([frame[0] for frame in marks]),qpos=np.stack([frame[1] for frame in marks]),
              command=np.repeat(np.r_[xy+correction,yaw][None],len(marks),axis=0))
    return geometry,traj
