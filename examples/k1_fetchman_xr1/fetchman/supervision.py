"""Turn recorded waypoint/yaw commands into robot-relative FetchMan labels."""
from collections import Counter
import json

import numpy as np
from train_k1_native_waypoint import local, to_yaw, wrap
from train_k1_rolling_waypoints import DOCK_ENTER_M, DOCK_VIS_M, SAMPLE_METERS, horizon

FIELDS = ('phase', 'xy', 'angle', 'dock', 'dock_yaw', 'dock_valid', 'dock_enter')
NEW_VAL = {3, 17, 28, 42}
NEW_TEST = {7, 13, 22, 32, 38, 47}

def split_for(i):
    return 'test' if i in NEW_TEST else 'validation' if i in NEW_VAL else 'fit'

def labels_for(z, record, ix):
    phase = z['phase'][ix].astype(np.int64)
    segment = z['waypoint_index'][ix].astype(np.int64)
    q = z['reference_qpos'][ix]
    pose, facing = q[:, :2], to_yaw(q)
    world = np.array(record['waypoints_world_m'], dtype=np.float64)
    assert world.shape == (4,2) and np.array_equal(world[-1], record['goal_world_m'])
    commanded = z['waypoint_world'][ix]
    dock = local(world[-1], pose, facing)
    route = local(world[None,:,:],pose[:,None,:],facing[:,None])
    dock_yaw = wrap(np.deg2rad(record['supplied_dock_yaw_deg']) - facing)
    heading_now = wrap(commanded[:,2] - facing)
    approach = phase == 0
    align = phase == 1
    assert (segment[approach]>=0).all() and (segment[approach]<4).all()
    assert np.allclose(commanded[approach,:2],world[segment[approach]],atol=1.0e-5,rtol=0)
    assert np.array_equal(z['waypoint_valid'][ix],approach|align)
    xy = np.zeros((len(ix),3,2),np.float32)
    angle = np.zeros((len(ix),3),np.float32)
    for j in np.flatnonzero(approach):
        xy[j],angle[j] = horizon(route[j], segment[j], heading_now[j], dock_yaw[j])
    gap = np.linalg.norm(dock,axis=-1)
    xy[align] = dock[align,None,:]*np.minimum(1.,SAMPLE_METERS[None,:]/gap[align,None].clip(1e-8))[:,:,None]
    angle[align] = dock_yaw[align,None]
    near = (approach & (segment>=2) & (gap<DOCK_VIS_M)) | align
    enter = (approach & (segment==3) & (gap<DOCK_ENTER_M)) | align
    assert (np.linalg.norm(xy,axis=-1) <= SAMPLE_METERS[None,:]+1e-5).all()
    return dict(phase=phase,xy=xy,angle=angle,dock=dock.astype(np.float32),
                dock_yaw=dock_yaw.astype(np.float32),dock_valid=near,dock_enter=enter)

def preflight(a):
    src=json.loads((a.new_dataset/'dataset.json').read_text())
    assert src['fps']==25 and src['complete'] and src['verified_successes']==50
    assert Counter(ep['region'] for ep in src['episodes'])=={'center':25,'right':25}
    baseline=json.loads((a.dataset/'dataset.json').read_text())
    assert baseline['fps']==src['fps'] and baseline['camera']==src['camera']
    assert baseline['scene_sha256']==src['scene_sha256']
    assert baseline['navigation_joint_order']==src['navigation_joint_order']
    assert baseline['phase_names']==src['phase_names']
    assert len(baseline['episodes'])==50
    new=[]
    for ep in src['episodes']:
        i=ep['id']; f=a.new_dataset/f'episode_{i:03}'
        rec=json.loads((f/'verification.json').read_text())
        assert rec['passed'] and rec['cold_replay']['waypoint_yaw_commands_exact']
        assert rec['region']==ep['region']
        with np.load(f/'supervision.npz',allow_pickle=False) as z:
            n=len(z['phase'])
            assert n==ep['frames'] and np.allclose(np.diff(z['time']),.04,atol=1e-8,rtol=0)
            assert z['proprio'].shape==(n,28) and np.isfinite(z['proprio']).all()
            assert z['offsets'][0]==0 and z['offsets'][-1]==(f/'head.jpgpack').stat().st_size
            labs=labels_for(z,rec,np.arange(n))
        new.append(dict(source_episode=i,id=100+i,region=ep['region'],split=split_for(i),
                        box_xyz_m=ep['box_xyz_m'],frames=n,phase_counts=np.bincount(labs['phase'],minlength=7).tolist()))
    assert len(new)==50 and {ep['id'] for ep in new}==set(range(100,150))
    return baseline,new
