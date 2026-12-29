"""Level a measured two-palm XR-1 grasp without jumping the plant state."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def smooth(x):
    x=float(np.clip(x,0,1))
    return x*x*(3-2*x)


def cap(v, bound):
    return v*min(1.,bound/max(float(np.linalg.norm(v)),1.e-9))


class LiftLevel:
    def __init__(self,s,d,z0):
        self.s=s; self.m=s.model; self.p=s.policy
        p=self.p;m=self.m
        self.started=float(d.time)
        self.palms=[next(g for g in s.palms if m.geom(g).name.startswith(side+'_')) for side in ('left','right')]
        self.arm=np.asarray(p.arm_indices)
        self.cols=[np.array([i for i in self.arm if p.names[i].startswith(side+'_')]) for side in ('left','right')]
        self.center=d.geom_xpos[s.box].copy()
        self.z_goal=max(z0+.10,self.center[2]+.028)
        self.rot=Rotation.from_matrix(d.geom_xmat[s.box].reshape(3,3))
        forward=self.rot.as_matrix()[:,0]
        upright=Rotation.from_rotvec([0.,0.,np.arctan2(forward[1],forward[0])])
        self.turn=(upright*self.rot.inv()).as_rotvec()
        self.local=self.rot.inv().apply(d.geom_xpos[self.palms]-self.center)
        self.local_R=[self.rot.inv()*Rotation.from_matrix(d.geom_xmat[g].reshape(3,3)) for g in self.palms]
        self.squeeze=self.local[1]-self.local[0];self.squeeze/=max(np.linalg.norm(self.squeeze),.02)
        self.preload=.72*np.clip(p.last_target-d.qpos[p.qpos_idx],-.10,.10)
        self.last=p.last_target.copy()
        self.j=np.zeros((3,m.nv));self.r=self.j.copy();self.missed=0

    def propose(self,d):
        m,p,s=self.m,self.p,self.s
        t=float(d.time)-self.started
        pos=self.center.copy(); pos[2]+=(self.z_goal-pos[2])*smooth(t/.74)
        rot=Rotation.from_rotvec(self.turn*smooth(t/.54))*self.rot
        held=d.geom_xpos[s.box]
        pos+=.24*cap(held-pos,.037)
        delta=.009*smooth(t/.19)*self.squeeze
        desired=pos+rot.apply(self.local+np.stack([delta,-delta]))
        for j,(g,cols) in enumerate(zip(self.palms,self.cols,strict=True)):
            mujoco.mj_jacGeom(m,d,self.j,self.r,g)
            actual=Rotation.from_matrix(d.geom_xmat[g].reshape(3,3))
            err=np.r_[cap(desired[j]-d.geom_xpos[g],.039),.069*cap((rot*self.local_R[j]*actual.inv()).as_rotvec(),.24)]
            indices=p.qvel_idx[cols]
            J=np.vstack([self.j[:,indices],.069*self.r[:,indices]])
            update=J.T@np.linalg.solve(J@J.T+.00083*np.eye(6),err)
            q=d.qpos[p.qpos_idx[cols]]+np.clip(1.44*update,-.080,.080)+self.preload[cols]
            limits=m.jnt_range[m.actuator_trnid[p.actuators[cols],0]]
            self.last[cols]=np.clip(self.last[cols]+np.clip(q-self.last[cols],-.026,.026),limits[:,0]+.006,limits[:,1]-.006)
        self.missed=0 if len(s.contacts(d,s.box)&s.palms)==2 else self.missed+1
        return self.last[self.arm].copy()
