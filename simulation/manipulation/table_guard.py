"""Geometry-based residual for XR-1 placement; only copies are used as lookahead."""
import mujoco
import numpy as np
from arm_fixture_projection import ArmFixtureProjection


class TableGuard:
    def __init__(self,s,support,audit,limits):
        self.s=s;self.m=s.model;self.p=s.policy;self.support=support;self.audit=audit
        self.arm=np.asarray(self.p.arm_indices);self.limits=limits
        self.proj=ArmFixtureProjection(self.m,self.p,audit,.010)
        self.work=mujoco.MjData(self.m)
        self.j=np.zeros((3,self.m.nv));self.backoff_ticks=self.inset_ticks=self.unload_ticks=0
        self.held_release=False;self.inset_enabled=None;self.last_unsafe=None
        self.palms=[next(g for g in s.palms if self.m.geom(g).name.startswith(side+'_')) for side in ('left','right')]
        self.cols=[np.asarray([k for k in self.arm if self.p.names[k].startswith(side+'_')]) for side in ('left','right')]

    def residual(self,d,shift):
        result=np.zeros(len(self.p.names))
        for geom,cols in zip(self.palms,self.cols,strict=True):
            mujoco.mj_jacGeom(self.m,d,self.j,None,geom)
            j=self.j[:,self.p.qvel_idx[cols]]
            result[cols]=np.clip(j.T@np.linalg.solve(j@j.T+.0018*np.eye(3),shift),-.095,.095)
        return result[self.arm]

    def inset(self,d):
        # Align the measured footprint with the tabletop, accounting for tilt.
        box=self.s.box; table=self.s.table;m=self.m
        frame=d.geom_xmat[table].reshape(3,3)
        rot=frame.T@d.geom_xmat[box].reshape(3,3)
        ext=np.abs(rot)@m.geom_size[box]
        off=frame.T@(d.geom_xpos[box]-d.geom_xpos[table])
        bounds=np.maximum(m.geom_size[table,:2]-ext[:2]-.016,.015)
        shift=np.clip(off[:2],-bounds,bounds)-off[:2]
        above=off[2]-ext[2]-m.geom_size[table,2]
        return frame@np.r_[np.clip(shift,-.060,.060),0.],float(above)

    def allows(self,d,target,depth=4,avoid_box=False):
        p=self.p;m=self.m;s=self.s;work=self.work
        mujoco.mj_copyData(work,m,d)
        saved=(p.kp.copy(),p.kd.copy(),p.last_target.copy(),m.actuator_biasprm.copy(),int(m.opt.noslip_iterations))
        class Contact(Exception):pass
        def check(x):
            for c in x.contact:
                if c.dist>0:continue
                g,h=int(c.geom1),int(c.geom2)
                if ((g in self.audit.robot and h in self.audit.fixtures) or
                    (h in self.audit.robot and g in self.audit.fixtures) or {g,h}=={s.box,s.floor} or
                    (avoid_box and ((g==s.box and h in self.audit.robot) or (h==s.box and g in self.audit.robot)))):
                    self.last_unsafe=[m.geom(g).name,m.geom(h).name]
                    raise Contact
        try:
            for _ in range(depth):self.support.step(work,target,check)
            return bool(work.qpos[2]>=.633 and not work.warning.number.any())
        except (Contact,RuntimeError,ValueError,FloatingPointError,np.linalg.LinAlgError):
            return False
        finally:
            p.kp[:],p.kd[:],p.last_target,m.actuator_biasprm[:],m.opt.noslip_iterations=saved

    def shape(self,d,arms,raw,previous_measure):
        p=self.p;m=self.m;s=self.s
        measured=d.qpos[p.qpos_idx[self.arm]].copy()
        contacts=s.contacts(d,s.box)
        near_release=previous_measure['table_supported'] and previous_measure['robot_box_contacts']==0
        self.held_release=near_release and previous_measure['table_margin_m']>=.005 and previous_measure['tilt_deg']<=12.
        delta,above=self.inset(d)
        if self.inset_enabled is None:
            self.inset_enabled=np.linalg.norm(delta)>.066
        if len(contacts&s.palms)==2:
            # Small initial overhang outside the edge is normal for XR-1.
            if self.inset_enabled and -.015<above<.215 and np.linalg.norm(delta)>.022:
                self.inset_ticks+=1
                raw=raw+self.residual(d,.69*delta)
        def clip(q,step=.052):
            return np.clip(arms+np.clip(q-arms,-step,step),self.limits[:,0]+.005,self.limits[:,1]-.005)
        full=p.last_target.copy();full[self.arm]=clip(raw)
        projected=self.proj.apply(d,full)[self.arm]
        candidate=clip(projected)
        current_clearance=self.proj.nearest(sorted(self.audit.arms))[0]
        at_risk=(self.held_release or current_clearance<.034 or np.max(np.abs(candidate-full[self.arm]))>1.e-6 or any(
            mujoco.mj_geomDistance(m,d,g,s.table,.046,None)<.046 for g in self.palms))
        # Match the original physical hold gate. A transient touch while the
        # carton is settling is not a post-release recontact before audit release.
        forbid_box=self.audit.released
        if not at_risk or self.allows(d,candidate,avoid_box=forbid_box):return candidate
        self.backoff_ticks+=1
        damping=np.clip(.069*d.qvel[p.qvel_idx[self.arm]],-.112,.112)
        inward=d.geom_xpos[s.table,:2]-d.qpos[:2];inward/=max(np.linalg.norm(inward),.02)
        escape=[]
        if self.held_release:
            self.unload_ticks+=1
            # Move palms up and away from the tabletop while preserving separation.
            for back,up in ((.04,.045),(.024,.078),(.072,.025),(.065,.069),(.0,.10)):
                escape.append(measured-damping+self.residual(d,np.r_[-back*inward,up]))
        escape+= [candidate+self.residual(d,np.array([0.,0.,.043])),measured-damping,
                   measured+self.residual(d,np.array([0.,0.,.060])),measured,arms]
        for horizon in (4,1):
            for raw_alt in escape:
                adjusted=clip(raw_alt,.090 if self.held_release else .066)
                if self.allows(d,adjusted,depth=horizon,avoid_box=forbid_box):return adjusted
        return None

    def metrics(self):
        return dict(projection=self.proj.metrics(),backoff_ticks=self.backoff_ticks,
                    inset_ticks=self.inset_ticks,unload_hold_ticks=self.unload_ticks,
                    last_prevented_geom_pair=self.last_unsafe)
