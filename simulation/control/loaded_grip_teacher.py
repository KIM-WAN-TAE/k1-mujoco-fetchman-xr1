"""Offline synthesis of continuous arm targets while carrying in MuJoCo."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


class LoadedGripTeacher:
    def __init__(self, trial, tracker, squeeze, lift_m=0., lift_seconds=.6, chest_grip=False,
                 tuck_m=0.,preserve_preload=0.,follow_after=None,late_tuck=None):
        self.e=trial
        self.m=trial.sim.model
        self.pol=trial.pol
        self.box=trial.sim.box
        self.palms=np.asarray(tracker.palms)
        self.cols=tracker.arm_columns
        self.squeeze=float(squeeze)
        self.lift_m=float(lift_m)
        self.lift_seconds=float(lift_seconds)
        self.chest_grip=chest_grip
        self.tuck_m=float(tuck_m)
        self.follow_after=follow_after
        self.late_tuck=late_tuck
        d=trial.d
        box_R=d.geom_xmat[self.box].reshape(3,3)
        self.rel=(d.geom_xpos[self.palms]-d.geom_xpos[self.box])@box_R
        self.started=float(d.time)
        self.base_palm_z=d.geom_xpos[self.palms,2].copy()
        self.initial_base_height=float(d.qpos[2])
        self.rel_R=np.asarray([box_R.T@d.geom_xmat[g].reshape(3,3) for g in self.palms])
        body=Rotation.from_quat(d.qpos[[4,5,6,3]])
        self.nominal_body_box=body.inv().apply(d.geom_xpos[self.box]-d.qpos[:3])
        self.chest_palm=body.inv().apply(d.geom_xpos[self.palms]-d.qpos[:3])
        self.tuck_direction=-self.chest_palm.mean(axis=0)
        self.tuck_direction[2]=0.
        self.tuck_direction/=max(np.linalg.norm(self.tuck_direction),.01)
        self.chest_rot=np.asarray([body.as_matrix().T@d.geom_xmat[g].reshape(3,3) for g in self.palms])
        self.grip_line=self.chest_palm[1]-self.chest_palm[0]
        self.grip_line/=np.linalg.norm(self.grip_line)
        self.prior=trial.last_target.copy()
        self.preload=preserve_preload*np.clip(self.prior-d.qpos[self.pol.qpos_idx],-.13,.13)
        self.j_pos=np.empty((3,self.m.nv))
        self.j_rot=np.empty((3,self.m.nv))

    def propose(self,d):
        p=self.pol
        m=self.m
        box_R=d.geom_xmat[self.box].reshape(3,3)
        desired=self.rel.copy()
        # Maintain the measured two-hand grasp, with a small inward preload
        # and compensating lift. None of this feedback is used during replay.
        desired[:,1]-=np.sign(desired[:,1])*self.squeeze
        if not self.lift_m:
            desired[:,2]+=.004
        body=Rotation.from_quat(d.qpos[[4,5,6,3]])
        likely_box=d.qpos[:3]+body.apply(self.nominal_body_box)
        position_residual=np.clip(likely_box-d.geom_xpos[self.box],-.065,.065)
        goals=d.geom_xpos[self.box]+desired@box_R.T+.16*position_residual
        chest_weight=float(self.chest_grip)
        if self.chest_grip:
            # Use the stable two-hand shape actually observed after lifting.
            # A falling box must not drag the palm targets down with it.
            shift=self.squeeze*self.grip_line
            pull=np.clip((d.time-self.started-.34)/1.05,0.,1.)
            tuck=self.tuck_direction*self.tuck_m*pull*pull*(3.-2.*pull)
            if self.late_tuck is not None:
                start,length=self.late_tuck
                w=np.clip((d.time-self.started-start)/1.05,0.,1.)
                tuck+=self.tuck_direction*length*w*w*(3.-2.*w)
            fixed=d.qpos[:3]+body.apply(self.chest_palm+np.stack((shift,-shift))+tuck)
            if self.follow_after is not None:
                progress=np.clip((d.time-self.started-self.follow_after)/.80,0.,1.)
                chest_weight=1.-.78*progress*progress*(3.-2.*progress)
            goals+=chest_weight*(fixed-goals)
        if self.lift_m:
            phase=np.clip((d.time-self.started)/self.lift_seconds,0,1)
            raise_m=self.lift_m*phase*phase*(3.-2.*phase)
            target_z=self.base_palm_z+raise_m
            if self.tuck_m:
                # Follow mild stance flex instead of overextending the wrists.
                target_z+=.55*np.clip(d.qpos[2]-self.initial_base_height,-.09,.018)
            # Keep a bounded level target rather than following an upward
            # box displacement and adding another upward correction each tick.
            goals[:,2]=np.clip(goals[:,2],target_z-.004,target_z+.004)

        target=d.qpos[p.qpos_idx].copy()
        for side,(geom,cols) in enumerate(zip(self.palms,self.cols,strict=True)):
            mujoco.mj_jacGeom(m,d,self.j_pos,self.j_rot,int(geom))
            cur_R=d.geom_xmat[geom].reshape(3,3)
            box_aim=box_R@self.rel_R[side]
            chest_aim=body.as_matrix()@self.chest_rot[side]
            rot=(1.-chest_weight)*Rotation.from_matrix(box_aim@cur_R.T).as_rotvec()+(
                chest_weight*Rotation.from_matrix(chest_aim@cur_R.T).as_rotvec())
            j=np.vstack((self.j_pos[:,p.qvel_idx[cols]],.085*self.j_rot[:,p.qvel_idx[cols]]))
            error=np.r_[np.clip(goals[side]-d.geom_xpos[geom],-.045,.045),.085*np.clip(rot,-.24,.24)]
            dq=j.T@np.linalg.solve(j@j.T+.00068*np.eye(6),error)
            desired_q=target[cols]+self.preload[cols]+np.clip(1.55*dq,-.095,.095)
            lo,hi=m.jnt_range[m.actuator_trnid[p.actuators[cols],0]].T
            q=np.clip(self.prior[cols]+np.clip(desired_q-self.prior[cols],-.034,.034),lo+.006,hi-.006)
            target[cols]=q
            self.prior[cols]=q
        return target
