"""Expand the terminal action search without changing V3 scoring or target semantics."""
from functools import partial

import numpy as np

from evaluate_k1_rolling_fast_feasibility import timed_align
from ikea.sonic_control import heading_rotation
from ikea.sonic_waypoints import angle_error
from k1_dock_micro_steps import align as micro
from k1_dock_single_pair import align as pair
from k1_fine_dock_pose import align as wider
from k1_safe_dock_retreat import align as planted


class SettledEarly(Exception):
    pass


def stop_after_ready(sim,d,goal,want,*,deadline,audit,box_xy,contacts,on_tick,stable_yaw_max,control=planted,extra=None,inset=0.):
    if inset:
        delta=goal-d.qpos[:2]; distance=np.linalg.norm(delta)
        aim=goal-delta*min(inset,max(0.,distance-.018))/max(distance,1.e-9)
    else:aim=goal
    own=0; ticks=0
    def record(streak):
        nonlocal own,ticks
        ticks+=1
        own=own+1 if streak>0 and np.linalg.norm(d.qpos[:2]-goal)<=.035 else 0
        on_tick(own)
        if own>=15:raise SettledEarly(own)
    try:
        r=control(sim,d,aim,want,deadline=deadline,audit=audit,box_xy=box_xy,contacts=contacts,
                  on_tick=record,stable_yaw_max=stable_yaw_max,**(extra or {}))
        if inset and not r['error'] and ((ticks and own<15) or np.linalg.norm(d.qpos[:2]-goal)>.035):
            r.update(ready_ticks=0,error='original_target_not_settled')
        return r
    except SettledEarly as ready:
        # planted increments the streak only after its actual pose, contacts,
        # speed and foot support checks. Outer preview audits independently.
        return dict(ready_ticks=ready.args[0],attempts=[dict(stopped_after_original_15_ticks=True)],error=None)


def linked(sim,d,goal,want,*,fraction,profile,deadline,audit,box_xy,contacts,on_tick,stable_yaw_max):
    start=d.qpos[:2].copy(); gap=np.linalg.norm(goal-start)
    yaw=float(heading_rotation(d.qpos[3:7]).as_rotvec()[2]); rot=angle_error(want,yaw)
    if not .105<gap<=.245 or abs(rot)>.30:
        return dict(ready_ticks=0,error='outside_linked_footstep_envelope',attempts=[])
    mid=start+(goal-start)*np.clip(fraction,.30,.73)
    intermediate=yaw+np.clip(rot*fraction,-.14,.14)
    attempts=[]
    for target,angle in ((mid,intermediate),(goal,want)):
        options=dict(deadline=deadline,audit=audit,box_xy=box_xy,contacts=contacts,on_tick=on_tick,stable_yaw_max=stable_yaw_max)
        if profile=='pair':r=pair(sim,d,target,angle,**options)
        else:r=micro(sim,d,target,angle,**options,motion_profile=profile,max_pairs=4,capture_gap=.175)
        attempts.extend(r['attempts'])
        if r['error'] or r['ready_ticks']<15:return dict(ready_ticks=0,attempts=attempts,error=r['error'] or 'intermediate_not_settled')
    return dict(ready_ticks=r['ready_ticks'],attempts=attempts,error=None)


def portfolio(sim,d,goal,desired_yaw,*,deadline,audit,box_xy,contacts,on_tick,template,stable_yaw_max=.075):
    original=(('single_pair',pair,{}),)
    alternatives=tuple((f'micro_{p}',micro,dict(motion_profile=p,max_pairs=5,capture_gap=.245))
                       for p in ('efficient','balanced','supported','quick'))
    alternatives=(('planted_stop_at_verified_settle',stop_after_ready,{'extra':{'template':template}}),
                  ('wider_stop_at_verified_settle',stop_after_ready,{'control':wider}),
                  ('micro_stop_at_verified_settle',stop_after_ready,{'control':micro,'extra':dict(motion_profile='balanced',max_pairs=5,capture_gap=.245)}),
                  *alternatives)
    alternatives += tuple((f'inset_{label}_{int(shrink*1000)}',stop_after_ready,dict(control=ctrl,extra=params,inset=shrink))
                          for label,ctrl,params,shrink in (('pair',pair,{},.017),('pair',pair,{},.024),
                              ('balanced',micro,dict(motion_profile='balanced',max_pairs=5,capture_gap=.245),.018),
                              ('efficient',micro,dict(motion_profile='efficient',max_pairs=5,capture_gap=.245),.021),
                              ('planted',planted,{'template':template},.013)))
    alternatives+=tuple((f'linked_{p}_{f}',linked,dict(profile=p,fraction=f))
                        for p,f in (('pair',.54),('pair',.43),('efficient',.52),('balanced',.62)))
    # Keep a passing plan selected by the previous controller. Only if its
    # full preview found no safe option, evaluate micro-footstep alternatives.
    passed=timed_align(sim,d,goal,desired_yaw,deadline=deadline,audit=audit,box_xy=box_xy,contacts=contacts,
                       on_tick=on_tick,template=template,stable_yaw_max=stable_yaw_max,additional=original,preserve_margin=8.5)
    if not passed['error'] or passed['selected_plan'] is not None or contacts:
        return passed
    alt=timed_align(sim,d,goal,desired_yaw,deadline=deadline,audit=audit,box_xy=box_xy,contacts=contacts,
                    on_tick=on_tick,template=template,stable_yaw_max=stable_yaw_max,additional=alternatives)
    alt['fallback_from_original']=passed['preview_candidates']
    return alt
