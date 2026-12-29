"""Recover exact mid-task integration states from independently replayed successes."""
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

from boundary_common import live_data, smoke_physics
from ikea.sonic_arm_clearance import FixtureContacts


HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OLD=ROOT/'fetchman_hardcase_collection_20261209'
NEW=ROOT/'fetchman_hardcase_plus17_20261209'
OUT=HERE/'downstream_inputs'
CURATED=[(OLD,29),(OLD,12),(NEW,10),(NEW,1),(OLD,21),(OLD,6)]
OUT.mkdir(exist_ok=True)


def load(x):
    with np.load(x,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def digest(p):
    return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()


def xmlsim(scene,snapshot):
    s=smoke_physics(scene,snapshot)
    return s,live_data(s,snapshot)


def capture(s,d,dest):
    m=s.model
    flag=mujoco.mjtState.mjSTATE_INTEGRATION
    integration=np.empty(mujoco.mj_stateSize(m,flag))
    mujoco.mj_getState(m,d,integration,flag)
    np.savez_compressed(dest,integration=integration,qpos=d.qpos.copy(),qvel=d.qvel.copy(),time=d.time,
        eq_active=d.eq_active.copy(),actuator_gainprm=m.actuator_gainprm.copy(),actuator_biasprm=m.actuator_biasprm.copy(),
        actuator_ctrllimited=m.actuator_ctrllimited.copy(),niter=m.opt.noslip_iterations,
        sole_solref=m.geom_solref[s.sole_geoms].copy(),impratio=m.opt.impratio,
        disableflags=m.opt.disableflags,enableflags=m.opt.enableflags,
        no_slip=s.no_slip,approach_noslip_iterations=s.approach_noslip_iterations)


def run():
    scene=Path(sys.argv[1])
    cases=[]
    for n,(campaign,case) in enumerate(CURATED):
        dest=OUT/f'case_{n:02d}'
        dest.mkdir(exist_ok=True)
        prov=campaign/'success_dataset'/f'episode_{case:03d}'/'provenance.json'
        j=json.loads(prov.read_text())
        assert j['verified'] and j['replay']['passed'] and j['replay']['exact_state_reproduction']
        assert j['teacher']['lift_passed'] and j['teacher']['placement_passed']
        assert j['replay']['last_edge_margin_m']>=.005 and j['replay']['release_streak_ticks_at_end']>=25
        raw=campaign/f'case_{case:02d}'/'collection'/j['attempt']
        snapshot=Path(j['initial_snapshot'])
        assert digest(snapshot)==j['initial_sha256']
        s,d=xmlsim(scene,load(snapshot))
        m=s.model
        p=s.policy
        sx=s.box
        initial_z=float(d.geom_xpos[sx,2])
        commands=load(raw/'physical_commands.npz')
        recorded=load(raw/'independent_replay.npz')['state']
        forward=load(raw/'solver_forward_calls.npz')
        assert np.array_equal(commands['recorded_state'],recorded)
        when={}
        for mode in ('carry','place'):
            target=j['teacher']['records'][mode]['start_s']
            at=np.flatnonzero(np.isclose(commands['sim_s'],target,rtol=0,atol=1e-8))
            assert len(at)==1,(mode,target,at)
            when[int(at[0])]=mode
        call_index={}
        for i,k in enumerate(forward['tick']):
            call_index.setdefault(int(k),[]).append(i)
        audit=FixtureContacts(s,1e6,1e6+1,1e6+2)
        details={}
        for k in range(max(when)+1):
            for i in call_index.get(k,()):
                assert abs(float(forward['sim_s'][i])-d.time)<1.e-9
                m.opt.noslip_iterations,m.opt.disableflags,m.opt.enableflags=map(int,forward['opt'][i])
                m.opt.impratio=float(forward['impratio'][i])
                m.geom_solref[s.sole_geoms]=forward['sole_solref'][i]
                m.actuator_gainprm[:]=forward['gain'][i]
                m.actuator_biasprm[:]=forward['bias'][i]
                m.actuator_ctrllimited[:]=forward['ctrl_limited'][i]
                d.ctrl[:]=forward['ctrl'][i]
                mujoco.mj_forward(m,d)
            m.opt.noslip_iterations,m.opt.disableflags,m.opt.enableflags=map(int,commands['solver_options'][k])
            m.geom_solref[s.sole_geoms]=commands['sole_solref'][k]
            s.no_slip,s.approach_noslip_iterations=map(int,commands['noslip'][k])
            m.opt.impratio=float(commands['impratio'][k])
            m.actuator_gainprm[:]=commands['gain'][k]
            m.actuator_biasprm[:]=commands['bias'][k]
            m.actuator_ctrllimited[:]=commands['ctrl_limited'][k]
            d.ctrl[:]=commands['ctrl'][k]
            s.advance(d)
            state=np.r_[d.qpos,d.qvel]
            if not np.array_equal(state,recorded[k]):
                assert np.max(np.abs(state[:m.nq]-recorded[k,:m.nq]))<=1.e-5
                assert np.max(np.abs(state[m.nq:]-recorded[k,m.nq:]))<=1.e-4
            if k in when:
                mode=when[k]
                assert not d.eq_active[s.weld] and not np.any(d.qfrc_applied) and not np.any(d.xfrc_applied)
                destfile=dest/f'{mode}.npz'
                capture(s,d,destfile)
                details[mode]={'snapshot_sha256':digest(destfile),'sim_s':float(d.time),'palm_contacts':len(s.contacts(d,sx)&s.palms),
                    'feet_supported':list(s.sole_support(d)),'box_lift_m':float(d.geom_xpos[sx,2])-initial_z,
                    'physical_base_xy_m':d.qpos[:2].tolist(),'base_velocity_m_s':d.qvel[:2].tolist(),
                    'box_xy_m':d.geom_xpos[sx,:2].tolist()}
        row=dict(case=n,episode_id_hint=(100 if campaign==OLD else 200)+case,offset_cm=j['offset_cm'],
            source=j['initial_snapshot'],provenance_path=str(prov),box_before_lift_z_m=initial_z,
            reference_full_release_edge_cm=100*j['replay']['last_edge_margin_m'],boundaries=details)
        cases.append(row)
        print(row['case'],row['offset_cm'],{k:(v['palm_contacts'],v['feet_supported'],round(v['box_lift_m'],3)) for k,v in details.items()},flush=True)
    (OUT/'cases.json').write_text(json.dumps(dict(cases=cases,description='known-good training replay boundaries; not end-to-end or held-out proof'),indent=2)+'\n')


if __name__=='__main__':
    run()
