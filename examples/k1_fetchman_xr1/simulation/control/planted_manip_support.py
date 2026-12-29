"""Online double-support control during arm-only XR-1 manipulation."""
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
from side_follow.balance import run as solve_support


class _OneTick(Exception):
    pass


class PlantedManipSupport:
    """Hold measured foot poses and COM, allowing the policy to command only the arms."""
    def __init__(self, s, d):
        m,p=s.model,s.policy
        self.sim=s
        self.arm=np.asarray(p.arm_indices)
        self.kp=p.kp.copy()
        self.kd=p.kd.copy()
        robot=m.body('pelvis').id
        feet=[m.body(side+'_ankle_roll_link').id for side in ('left','right')]
        plant=d.xpos[feet].copy()
        com=d.subtree_com[robot].copy()
        self.anchor=d.qpos[p.qpos_idx].copy()
        self.problem=SimpleNamespace(
            m=m, act=p.actuators, nv=m.nv-6, robot=robot, feet=feet,ep={},
            qad=p.qpos_idx, vad=p.qvel_idx, p=np.zeros((3,m.nv)),r=np.zeros((3,m.nv)),
            mass=np.zeros((m.nv,m.nv)),kp=self.kp,kd=self.kd,
            fr=Rotation.from_matrix(d.xmat[feet].reshape(2,3,3)),
            base_r=Rotation.from_matrix(d.xmat[robot].reshape(3,3)),
            path=lambda *_: (np.repeat(plant[None,...],3,axis=0),
                               np.repeat(com[None,...],3,axis=0),np.full(3,.5)))

    def step(self, d, arms, observer):
        s=self.sim
        m,p=s.model,s.policy
        assert len(arms)==len(self.arm) and not d.eq_active[s.weld]
        self.problem.joint0=self.anchor.copy()
        self.problem.joint0[self.arm]=arms
        def apply_once(state, target, kp, kd):
            assert state is d
            command=target.copy()
            command[self.arm]=arms
            if not np.isfinite(command).all():
                raise FloatingPointError('non-finite planted support')
            p.kp[:]=kp
            p.kd[:]=kd
            m.actuator_biasprm[p.actuators,1]=-kp
            m.actuator_biasprm[p.actuators,2]=-kd
            p.last_target=command.copy()
            d.ctrl[p.actuators]=kp*command
            s.advance(d,observe_substep=observer)
            raise _OneTick
        try:
            solve_support(self.problem,d,0.,apply_once)
        except _OneTick:
            return
        raise RuntimeError('planted support solver did not advance once')

    def close(self):
        m,p=self.sim.model,self.sim.policy
        p.kp[:]=self.kp
        p.kd[:]=self.kd
        m.actuator_biasprm[p.actuators,1]=-self.kp
        m.actuator_biasprm[p.actuators,2]=-self.kd
