"""Local feedback for the lower body while only the wrists are being retracted."""
import mujoco
import numpy as np
from scipy.linalg import solve


class StanceHold:
    def __init__(self, s, d, _target=None):
        m,p=s.model,s.policy
        self.model=m
        self.anchor=d.qpos.copy()
        self.leg=np.asarray([*p.leg_indices,p.waist_yaw])
        self.error=np.zeros(2*m.nv)
        # Linearize this measured double-support posture, not a held-out demonstration.
        probe=mujoco.MjData(m)
        state_flag=mujoco.mjtState.mjSTATE_INTEGRATION
        state=np.empty(mujoco.mj_stateSize(m,state_flag))
        mujoco.mj_getState(m,d,state,state_flag)
        mujoco.mj_setState(m,probe,state,state_flag)
        mujoco.mj_forward(m,probe)
        ns=2*m.nv
        A=np.empty((ns,ns))
        B=np.empty((ns,m.nu))
        mujoco.mjd_transitionFD(m,probe,1.e-6,False,A,B,None,None)
        feedback_cols=p.actuators[self.leg]
        kp=-m.actuator_biasprm[feedback_cols,1]
        local=B[:,feedback_cols]*kp
        Ad=np.eye(ns)
        Bd=np.zeros_like(local)
        for _ in range(s.steps):
            Bd=A@Bd+local
            Ad=A@Ad
        units=np.r_[np.ones(m.nv),np.full(m.nv,.06)]
        def capped(v, limit):
            u,sig,w=np.linalg.svd(v,full_matrices=False)
            return (u*np.minimum(sig,limit))@w
        Ad=capped((Ad*units[:,None])/units[None,:],3.0)*units[None,:]/units[:,None]
        Bd=capped(Bd*units[:,None],4.5)/units[:,None]
        qpos=np.r_[[420,460,500,280,280,100],np.full(m.nv-6,9.)]
        qpos[p.qvel_idx[p.arm_indices]]=0
        qpos[-6:]=0
        Q=np.diag(np.r_[qpos,qpos*.018])
        R=1.15*np.eye(len(feedback_cols))
        P=Q.copy()
        for _ in range(55):
            K=solve(R+Bd.T@P@Bd,Bd.T@P@Ad,assume_a="pos")
            P=Q+Ad.T@P@(Ad-Bd@K)
            P=(P+P.T)*.5
        self.K=K

    def correction(self, data):
        mujoco.mj_differentiatePos(self.model,self.error[:self.model.nv],1.,data.qpos,self.anchor)
        self.error[self.model.nv:]=-data.qvel
        return np.clip(self.K@self.error,-.15,.15)
