"""Avoid spending the remaining docking budget oscillating just outside the stop."""
from collections import deque
import numpy as np

from controller_progress_recovery import RecoveryFollower
from ikea.sonic_waypoints import angle_error


class ReserveFollower(RecoveryFollower):
    def __init__(self,*a,**k):
        super().__init__(*a,**k)
        self.near_history=deque(maxlen=83)
        self.near_retry=False

    def command(self,t,xy,current):
        if self.goal is None or self.brake is not None or self.recovery_start is not None:
            self.near_history.clear()
            return super().command(t,xy,current)
        gap=np.linalg.norm(self.goal-xy); error=abs(angle_error(self.dock_yaw,current))
        if 26.5<=t<34.0 and .203<gap<.288 and error<.36:
            self.near_history.append((xy.copy(),self.goal.copy()))
        else:self.near_history.clear()
        if not self.near_retry and len(self.near_history)==self.near_history.maxlen:
            positions, goals=map(np.array,zip(*self.near_history))
            progress=np.linalg.norm(positions[:20]-self.goal,axis=1).mean()-np.linalg.norm(positions[-20:]-self.goal,axis=1).mean()
            sight=getattr(self,'confirmed',None)
            if (progress<.026 and np.linalg.norm(goals-self.goal,axis=1).max()<.061 and sight is not None
                and t-sight[0]<.32 and np.linalg.norm(sight[1]-self.goal)<.043):
                self.near_retry=True;self.recovery_start=t;self.recovery_goal=self.goal.copy()
                self.recovery_count+=1;self.align_history.clear();self.close_history.clear();self.tail.clear();self.local_recovery=False
        return super().command(t,xy,current)
