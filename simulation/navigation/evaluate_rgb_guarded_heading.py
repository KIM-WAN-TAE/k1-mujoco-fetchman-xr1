"""Evaluate a fresh mask-first rolling model with fixed-GOAL precision control."""
import argparse
from collections import deque
import hashlib
import io
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
from PIL import Image
import torch

import evaluate_k1_rolling_refinement as evaluator
import k1_dock_feasibility
from controller_micro_portfolio import portfolio
from controller_progress_recovery import RecoveryFollower
from controller_reserve_recovery import ReserveFollower
from ikea.sonic_control import DT
from ikea.sonic_waypoints import angle_error,planar_rotation
from mask_rolling_model import ARCH,FreshRolling,bound_plan,pack_observation
from train_box_segmenter import Segmenter


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def jpeg(rgb):
    out=io.BytesIO();Image.fromarray(rgb).save(out,format='JPEG',quality=91,subsampling=0);out.seek(0)
    with Image.open(out) as im:return np.asarray(im.convert('RGB')).copy()


def main():
    global evaluator
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--fresh-detector',type=Path,required=True)
    p.add_argument('--collect-fit-manifest',type=Path)
    p.add_argument('--approach-reserve',action='store_true')
    p.add_argument('--early-capture',action='store_true');p.add_argument('--goal-consensus',action='store_true')
    p.add_argument('--heading-consensus',action='store_true');p.add_argument('--log-goal-predictions',action='store_true')
    a,argv=p.parse_known_args()
    if a.early_capture:import evaluate_rgb_capture_runtime as evaluator
    assert not {'--optical-dock','--optical-fusion','--calibrated-terminal-yaw','--dataset','--capture-fit'}.intersection(argv)
    get=lambda key:Path(argv[argv.index('--'+key)+1])
    model=get('checkpoint');out=get('out');ck=torch.load(model,map_location='cpu',weights_only=True)
    assert ck['architecture']==ARCH and ck['detector_sha256']==sha(a.fresh_detector) and ck['encoder_sha256']==sha(get('encoder')/'model.safetensors')
    det=torch.load(a.fresh_detector,map_location='cpu',weights_only=True);seg=Segmenter().cuda().eval();seg.load_state_dict(det['state'])
    threshold=float(det['threshold']); frames=[None]; history=deque(maxlen=5); latched=[None]; counts={'frames':0,'mask_frames':0,'ignored_goal_updates':0}
    labels=[]; teacher=[None]; last=[None,None,None]; capture=None
    goal_log=[]
    if a.collect_fit_manifest is not None:
        from k1_rolling_refinement import CommandTeacher,read_teacher_route
        ep=get('episode');eid=int(ep.parent.name.split('_')[-1]);meta=json.loads(a.collect_fit_manifest.read_text());
        assert meta['split'][str(eid)]=='fit' and '--change-episode' not in argv
        record=json.loads((ep/'report.json').read_text())['replayed_trial']['handoff']
        route=read_teacher_route(ep); target_yaw=np.deg2rad(record['predicted_dock_heading_deg'])
        capture=(CommandTeacher,route,target_yaw,eid)
    base_render=mujoco.Renderer.render

    def render(renderer,*args,**kwargs):
        frame=base_render(renderer,*args,**kwargs)
        if frame.shape==(240,320,3) and frame.dtype==np.uint8:frames[0]=frame.copy()
        return frame

    mujoco.Renderer.render=render

    class Head(FreshRolling):
        def forward(self,vision,prop):
            if latched[0] is None:
                assert frames[0] is not None
                x=torch.from_numpy(jpeg(frames[0])).cuda().permute(2,0,1)[None]
                mask=seg(x.float()/255.).float().sigmoid()>=threshold
                n=mask.sum((1,2));keep=(n>=4)&(n<8000);mask &= keep[:,None,None]
                obs=pack_observation(x,mask);history.append(obs)
                counts['frames']+=1;counts['mask_frames']+=int(keep.item())
            else:
                obs=history[-1];counts['ignored_goal_updates']+=1
            img=torch.stack((obs,history[0]),1)
            if capture is not None:last[:]=[img[0].cpu().numpy(),prop[0].cpu().numpy(),vision[0].cpu().half().numpy()]
            ans,q,c=super().forward(vision,prop,img)
            return bound_plan(ans.float()),q,c

    Tracker=ReserveFollower if a.approach_reserve else RecoveryFollower
    class LearnedFollower(Tracker):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);self.fresh_views=deque(maxlen=5);self.confirmed=None
            self.goal_history=deque(maxlen=29);self.recent_poses=deque(maxlen=79)
            self.headings=deque(maxlen=21)
            self.wide_capture=False;self.brake_facing=None;self.brake_facing_used=False

        def observe(self,t,xy,yaw,pts,angles,shelf,shelf_yaw,p,optical=None):
            assert optical is None and not self.optical_only
            if capture is not None and latched[0] is None:
                if teacher[0] is None:teacher[0]=capture[0](capture[1],xy.copy(),yaw,capture[2])
                teacher[0].step(t,xy,yaw)
                desired,angles_label,dock,yaw_label,valid,enter=teacher[0].target(xy,yaw)
                if round(t/.08)%2==0 and teacher[0].active_distance<.42 and last[0] is not None:
                    labels.append(dict(image=last[0],prop=last[1],vision=last[2],phase=np.int64(0),xy=desired.astype(np.float32),angle=angles_label.astype(np.float32),
                                       dock=dock.astype(np.float32),dock_yaw=np.float32(yaw_label),dock_valid=valid,dock_enter=enter,episode=capture[3],
                                       active_distance=teacher[0].active_distance,time=t))
            if latched[0] is not None:
                super().observe(t,xy,yaw,pts,angles,shelf,shelf_yaw,0.,None)
                assert np.array_equal(self.goal,latched[0][0]) and self.dock_yaw==latched[0][1]
                return
            if p>=.60 and np.linalg.norm(shelf)<.55:
                # Transform the model's already-predicted vector using odometry
                # so repeated predictions can agree in the common frame.
                self.fresh_views.append(xy+planar_rotation(yaw)@shelf)
                if p>=.83:self.goal_history.append((t,self.fresh_views[-1].copy(),yaw+shelf_yaw))
                if p>=.78 and np.linalg.norm(shelf)<.46:
                    self.headings.append((t,yaw+shelf_yaw,yaw+angles[-1]))
                    if a.log_goal_predictions:
                        goal_log.append([t,*self.fresh_views[-1],yaw+shelf_yaw,*list(yaw+angles),p,float(np.linalg.norm(shelf))])
                if len(self.fresh_views)==self.fresh_views.maxlen:
                    v=np.stack(self.fresh_views);mid=np.median(v,axis=0)
                    if np.linalg.norm(v-mid,axis=1).max()<.055:self.confirmed=(t,mid)
            else:self.fresh_views.clear()
            super().observe(t,xy,yaw,pts,angles,shelf,shelf_yaw,p,None)

        def command(self,t,xy,yaw):
            if a.early_capture and self.goal is not None and self.brake is None:
                gap=float(np.linalg.norm(self.goal-xy));err=abs(angle_error(self.dock_yaw,yaw))
                if .175<gap<.41 and 17.<t<34.2:self.recent_poses.append((xy.copy(),self.goal.copy(),err))
                else:self.recent_poses.clear()
                if len(self.recent_poses)==self.recent_poses.maxlen:
                    xx,targets,ang=zip(*self.recent_poses); distances=np.linalg.norm(np.stack(xx)-self.goal,axis=1)
                    delta=distances[:20].mean()-distances[-20:].mean();jitter=np.linalg.norm(np.stack(targets)-self.goal,axis=1).max()
                    seen=self.confirmed is not None and t-self.confirmed[0]<.40 and np.linalg.norm(self.confirmed[1]-self.goal)<.067
                    if seen and jitter<.071 and delta<.027:
                        if err<.215 and gap<.302 and t>=24.2:
                            self.brake=t;self.staged=True;self.wide_capture=True;self.brake_facing=None
                        elif not self.brake_facing_used and np.median(ang)>.64 and t<=30.2:
                            self.brake_facing=t;self.brake_facing_used=True
                if self.brake_facing is not None:
                    if err<.24 or t-self.brake_facing>2.55 or gap>.41:
                        turned_for=t-self.brake_facing
                        self.brake_facing=None
                        # A short pass through the yaw band is usually a normal
                        # walking turn in progress, not stalled rotation. Let
                        # the ordinary rolling follower retain that approach.
                        if turned_for>=.34 and err<.25 and gap<.309:
                            self.brake=t;self.staged=True;self.wide_capture=True
                    else:
                        self.heading+=np.clip(angle_error(self.dock_yaw,self.heading),-1.55*DT,1.55*DT)
                        self.active_target=self.goal.copy()
                        self.velocity+=np.clip(np.array([.056,0.])-self.velocity,-.016,.016)
                        return self.velocity.copy()
            v=super().command(t,xy,yaw)
            if self.brake is not None and self.goal is not None and latched[0] is None:
                if a.goal_consensus:
                    recent=[(g,a0) for ts,g,a0 in self.goal_history if t-ts<2.35]
                    if len(recent)>=15:
                        points,angles=zip(*recent);points=np.stack(points);center=np.median(points,axis=0)
                        circ=np.exp(1j*np.array(angles));mean_angle=float(np.angle(circ.mean()))
                        delta=center-self.goal;theta=angle_error(mean_angle,self.dock_yaw)
                        # Consolidate the upper-model predictions before latching.
                        # No camera geometric projection or lower-level goal rewrite.
                        if np.quantile(np.linalg.norm(points-center,axis=1),.8)<.066 and abs(circ.mean())>.978:
                            self.goal+=.85*np.clip(delta,-.035,.035)
                            if not a.heading_consensus:self.dock_yaw+=.85*float(np.clip(theta,-.16,.16))
                if a.heading_consensus:
                    # Use the short stable consensus to avoid latching a stale
                    # heading after a turn. Both headings are model outputs.
                    headings=np.asarray([(goal_heading,last_path) for ts,goal_heading,last_path in self.headings if t-ts<.26])
                    if len(headings)>=4:
                        goal_circ,path_circ=np.exp(1j*headings).mean(0)
                        want=float(np.angle(goal_circ)); path=float(np.angle(path_circ))
                        innovation=angle_error(want,self.dock_yaw)
                        if (abs(goal_circ)>.998 and abs(path_circ)>.997
                                and abs(angle_error(want,path))<.055 and abs(innovation)<.17):
                            self.dock_yaw+=.85*float(np.clip(innovation,-.095,.095))
                latched[0]=(self.goal.copy(),float(self.dock_yaw),float(t))
            return v

    evaluator.ARCH=ARCH;evaluator.RollingWaypointHead=Head
    evaluator.GuardedRollingFollower=LearnedFollower;k1_dock_feasibility.align=portfolio
    sys.argv=[sys.argv[0],*argv]
    evaluator.main()
    r=json.loads((out/'report.json').read_text());assert not r['optical_dock_calibrated'] and r['optical_observations']==0
    if latched[0] is not None:assert np.array_equal(latched[0][0],r['dock_target_world'])
    (out/'architecture_audit.json').write_text(json.dumps(dict(model_sha256=sha(model),detector_sha256=sha(a.fresh_detector),
        geometric_goal_calls=0,vision_channels=['red','green','blue','pixel mask'],color_rule_for_box=False,v3_weights_loaded=False,
        generic_vision_encoder_loaded=True,encoder_sha256=ck['encoder_sha256'],approach_reserve=a.approach_reserve,
        early_capture=a.early_capture,goal_consensus=a.goal_consensus,
        heading_consensus=a.heading_consensus,heading_consensus_window_s=.26,forced_turn_min_dwell_s=.34,
        latched_goal_m=latched[0][0].tolist() if latched[0] else None,latched_yaw_rad=latched[0][1] if latched[0] else None,
        latched_time_s=latched[0][2] if latched[0] else None,**counts),indent=2)+'\n')
    if labels:np.savez_compressed(out/'self_rollout_training.npz',**{k:np.stack([r[k] for r in labels]) for k in labels[0]})
    if goal_log:np.savetxt(out/'goal_predictions.csv',goal_log,delimiter=',',comments='',header='t,x,y,shelf_yaw,short1_yaw,short2_yaw,short3_yaw,confidence,goal_gap')


if __name__=='__main__':main()
