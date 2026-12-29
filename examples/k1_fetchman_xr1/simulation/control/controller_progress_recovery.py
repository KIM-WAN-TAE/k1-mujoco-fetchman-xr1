"""Bounded re-approach when the live target is stable but the gait makes no progress."""
from collections import deque

import numpy as np

from evaluate_k1_rolling_progress_handoff import ProgressHandoffFollower
from ikea.sonic_control import DT
from ikea.sonic_waypoints import angle_error


class RecoveryFollower(ProgressHandoffFollower):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.recovery_history=deque(maxlen=78)
        self.recovery_start=None
        self.recovery_goal=None
        self.recovery_count=0
        self.recovery_cooldown=0.

    def finish(self,t):
        self.recovery_start=None; self.recovery_cooldown=t+1.7; self.recovery_history.clear()
        self.close_history.clear(); self.align_history.clear(); self.tail.clear(); self.local_recovery=False

    def command(self,t,xy,current):
        if self.goal is None or self.brake is not None:
            self.recovery_history.clear();self.recovery_start=None
            return super().command(t,xy,current)
        delta=self.goal-xy; gap=float(np.linalg.norm(delta)); angle=abs(angle_error(self.dock_yaw,current))
        if not .267<gap<.48 or angle>.58:self.recovery_history.clear()
        else:self.recovery_history.append((xy.copy(),self.goal.copy()))
        if self.recovery_start is None and len(self.recovery_history)==self.recovery_history.maxlen:
            xy0,goal0=map(np.array,zip(*self.recovery_history))
            gaps=np.linalg.norm(xy0-self.goal,axis=1)
            gain=gaps[:20].mean()-gaps[-20:].mean(); jitter=np.linalg.norm(goal0-self.goal,axis=1).max()
            sight=getattr(self,'confirmed',None)
            if (t<32.0 and t>=self.recovery_cooldown and self.recovery_count<2 and gain<.022 and jitter<.078
                and sight is not None and t-sight[0]<.34 and np.linalg.norm(sight[1]-self.goal)<.048):
                self.recovery_start=t;self.recovery_goal=self.goal.copy();self.recovery_count+=1
                self.align_history.clear();self.close_history.clear();self.tail.clear();self.local_recovery=False
        if self.recovery_start is None:return super().command(t,xy,current)
        if t-self.recovery_start>3.4 or gap>.52 or np.linalg.norm(self.goal-self.recovery_goal)>.087:
            self.finish(t);return super().command(t,xy,current)
        if gap<.198 and angle<.26:
            self.brake=t;self.staged=True;self.finish(t)
            return super().command(t,xy,current)
        direction=float(np.arctan2(delta[1],delta[0])); steer=self.dock_yaw+np.clip(angle_error(direction,self.dock_yaw),-.54,.54)
        if gap<.22:steer=self.dock_yaw
        self.heading+=np.clip(angle_error(steer,self.heading),-1.55*DT,1.55*DT)
        self.active_target=self.goal.copy()
        velocity=(.245 if gap>.27 else .17) * max(0.,np.cos(angle_error(steer,current)))**3
        if angle>.56:velocity=min(velocity,.07)
        self.velocity+=np.clip(np.array([velocity,0.])-self.velocity,-.016,.016)
        return self.velocity.copy()
