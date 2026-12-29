"""Render a synchronized mosaic from the linked measured MuJoCo trajectories."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image,ImageDraw

import os
from eval_closed_loop import JOB
ROOT=Path(os.environ.get('K1_FINAL_E2E', JOB/'end_to_end10')).resolve()
from render_mosaic import get_scene,cv_i420,planes,paste,band,font,TW,TH,W,H,FPS,LABEL,BG,CARD,INK,MUTED,CYAN,GOLD,RED

def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def raw(path):
    with np.load(path,allow_pickle=False) as z:
        key=next(k for k in ('time_s','t_s','time') if k in z)
        t=z[key];q=z['qpos']
    assert t.ndim==1 and q.shape==(len(t),37) and len(t)>0 and np.all(np.diff(t)>-1e-7),path
    return t,q

def near_equal(t,actual,label):
    assert abs(t-actual)<1e-6,(label,t,actual)

def trajectory(case):
    i=case['case']
    app=ROOT/'approach'/f'ep_{i:03d}'
    gr=ROOT/'held'/f'ep_{i:03d}'/'A'
    carry=ROOT/'carry'/f'case{i:03d}'/f'ep{i:03d}'
    put=ROOT/'xr1_table'/f'case{i:03d}'/f'case{i:03d}'
    verify=read(app/'replay_verification.json')
    assert verify['exact_motion_replay'] and verify['handoff_sha256']==sha(app/'live_handoff.npz')
    with np.load(app/'motion.npz',allow_pickle=False) as z:
        cutoff=float(z['coarse_end_time'])
    t,q=raw(app/'motion.npz')
    blocks=[(t,q)]
    events=[(0.,0),(cutoff,1)]
    final_id=6
    final_detail='정렬 단계'
    if (gr/'grasp_execution.npz').exists():
        info=read(gr/'report.json')
        assert info['handoff_sha256']==verify['handoff_sha256']
        tg,qg=raw(gr/'grasp_execution.npz')
        near_equal(t[-1],tg[0],('grasp time',i))
        assert np.array_equal(q[-1],qg[0]),('grasp pose',i)
        events.append((tg[0],2));blocks.append((tg,qg))
        final_detail='파지 단계'
    if (carry/'execution.npz').exists():
        held=read(gr/'held.json')
        carry_report=read(carry/'report.json')
        assert held['snapshot_sha256']==carry_report['initial_state_sha256']==sha(gr/'carry.npz')
        t0=float(held['sim_s'])
        near_equal(tg[-1],t0,('carry time',i))
        with np.load(gr/'carry.npz',allow_pickle=False) as z:
            assert np.array_equal(qg[-1],z['qpos'])
        tc,qc=raw(carry/'execution.npz')
        events.append((t0,3));blocks.append((t0+tc,qc))
        final_detail='운반 단계'
    if (put/'report.json').exists():
        pr=read(put/'report.json')
        assert pr['carry_exit_sha256']==carry_report['final_stage_snapshot']['snapshot_sha256']==sha(carry/'place.npz')
        start=float(carry_report['final_stage_snapshot']['sim_s'])
        with np.load(carry/'place.npz',allow_pickle=False) as z:
            assert abs(float(z['time'])-start)<1e-6
            blocks.append((np.array([start]),z['qpos'][None,:]))
        if pr.get('sonic_trajectory'):
            tr,qr=raw(Path(pr['sonic_trajectory']))
            events.append((tr[0],4));blocks.append((tr,qr))
        if pr.get('trajectory'):
            tp,qp=raw(Path(pr['trajectory']))
            events.append((tp[0],5));blocks.append((tp,qp))
        final_detail='내려놓기 단계'
        if pr['success']:
            assert pr['stable_release_s']>=.5 and pr['final']['table_supported'] and pr['final']['robot_box_contacts']==0
            final_id=7
            final_detail=f"손 해제 후 {pr['stable_release_s']:.2f}초"
    tt=np.concatenate([e[0] for e in blocks])
    qq=np.concatenate([e[1] for e in blocks])
    if np.min(np.diff(tt))< -1e-6:
        raise RuntimeError((i,'trajectory stages overlap',float(np.min(np.diff(tt)))))
    tt=np.maximum.accumulate(tt)
    n=int(np.ceil(tt[-1]*FPS-1e-7))+1
    ideal=np.minimum(np.arange(n)/FPS,tt[-1])
    ix=np.searchsorted(tt,ideal+1e-8,side='right')-1
    ix=np.maximum(ix,0)
    poses=qq[ix]
    stages=np.zeros(n,np.uint8)
    for a,b in events:stages[ideal>=a-1e-8]=b
    if case['process_error']:final_detail='실행 오류';final_id=6
    stages[-1]=final_id
    assert bool(final_id==7)==bool(case['xr1_table'])
    return poses,stages,ideal,final_detail,events

def render_tile(scene,case):
    cv2.setNumThreads(1)
    poses,stages,t,label,events=trajectory(case)
    n=len(poses)
    directory=ROOT/'tiles';directory.mkdir(exist_ok=True)
    out=directory/f"case_{case['case']:02d}.yuv"
    cut=np.flatnonzero((poses[:,0]<-1.22)&(poses[:,1]<.67)&(poses[:,1]>-.84)&(t>=7))
    k=int(cut[0]) if len(cut) else n+1
    view_modes=np.zeros(n,np.uint8)
    view_modes[k:]=1
    # Keep the shelf close-up during lift and use the room view during transit,
    # then switch to the common table view for the actual set-down.
    for start,st in events:
        if st==3:view_modes[t>=start+.45]=0
        elif st>=4:view_modes[t>=start]=2
    if not out.is_file() or out.stat().st_size!=n*TW*TH*3//2:
        view=get_scene(scene)
        part=out.with_suffix('.part')
        with part.open('wb') as f:
            for pose,cam in zip(poses,view_modes,strict=True):
                f.write(memoryview(cv_i420(view.frame(pose,int(cam)))))
        part.replace(out)
    return case['case'],dict(file=str(out),frames=n,stages=stages,final_detail=label)

def canvas():
    im=Image.new('RGB',(W,H),BG); d=ImageDraw.Draw(im)
    d.rectangle((18,19,63,24),fill=CYAN)
    d.text((75,12),'ROBOTIS  /  K1  /  MuJoCo',fill=CYAN,font=font(18,1))
    d.text((18,39),'K1 시각 기반 접근부터 내려놓기까지',fill=INK,font=font(37,1))
    d.text((19,93),'FetchMan 접근·정렬   →   XR-1 양손 파지   →   GEAR-SONIC 운반   →   XR-1 내려놓기',fill=MUTED,font=font(19))
    d.rounded_rectangle((1590,22,1898,98),radius=12,outline='#3D5162',fill=CARD)
    d.text((1605,60),'시뮬레이션 시간  ·  1×',fill=MUTED,font=font(17))
    d.text((18,123),'중앙 배치  /  5개',fill=CYAN,font=font(19,1))
    d.text((18,478),'오른쪽 배치  /  5개',fill=GOLD,font=font(19,1))
    d.text((18,834),'직전 정렬 실험의 10개 시나리오 재실행   ·   단계마다 같은 MuJoCo 물리 상태를 다음 제어기에 전달',fill=MUTED,font=font(17))
    return im

def mosaic(cases,tiles,dst):
    arr=cv_i420(canvas()); dst_planes=planes(arr,W,H)
    panels=[]
    labels=((('시각 기반 접근','FetchMan',CYAN)),(('선반 앞 정렬','Footstep',CYAN)),(('양손 파지','XR-1',GOLD)),
            (('상자 운반','GEAR-SONIC',CYAN)),(('테이블 앞 보정','GEAR-SONIC',CYAN)),(('내려놓기','XR-1',GOLD)))
    for c in cases:
        slot=c['case']-1; x=18+378*(slot%5); y=150+356*(slot//5)
        tile=tiles[c['case']]
        n=tile['frames'];st=tile['stages'];detail=tile['final_detail']
        status=[band(*q) for q in labels]+[band('검증 기준 미달',detail,RED,True),band('전체 과정 통과',detail,CYAN,True)]
        mm=np.memmap(tile['file'],dtype=np.uint8,mode='r',shape=(n,TH*3//2,TW))
        paste(dst_planes,band(f"Case {c['case']:02}",f"상자 Y {100*c['box_world_y_m']:+.1f} cm"),x,y,TW,LABEL)
        panels.append((x,y,mm,n,st,status))
    end=max(x[3] for x in panels)
    partial=dst.with_suffix('.part.mp4')
    cmd=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','yuv420p',
         '-video_size',f'{W}x{H}','-framerate',str(FPS),'-i','pipe:0','-an','-c:v','h264_nvenc','-preset','p5','-tune','hq',
         '-rc','vbr','-cq','21','-b:v','0','-pix_fmt','yuv420p','-movflags','+faststart',str(partial)]
    state=[None]*len(panels);prev=-1
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for j in range(end+2*FPS):
            for k,(x,y,mm,n,st,status) in enumerate(panels):
                if j<n:paste(dst_planes,planes(mm[j],TW,TH),x,y+LABEL,TW,TH)
                s=int(st[min(j,n-1)])
                if s!=state[k]:paste(dst_planes,status[s],x,y+LABEL+TH,TW,LABEL);state[k]=s
            duration=min(j,end-1)/FPS
            if prev!=int(duration) or j==end-1:
                im=Image.new('RGB',(286,38),CARD)
                ImageDraw.Draw(im).text((0,2),f'{duration:04.1f} s',font=font(29,1),fill=INK)
                paste(dst_planes,planes(cv_i420(im),286,38),1604,22,286,38);prev=int(duration)
            if j==end-1:
                im=Image.new('RGB',(408,32),BG)
                passed=sum(bool(c['xr1_table']) for c in cases)
                ImageDraw.Draw(im).text((404,2),f'10개 중 {passed}개 전체 과정 통과',font=font(19,1),fill=CYAN,anchor='rt')
                paste(dst_planes,planes(cv_i420(im),408,32),1490,830,408,32)
            proc.stdin.write(memoryview(arr).cast('B'))
            if j%250==0:print(f'mosaic {j}/{end+2*FPS}',flush=True)
        proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError('MP4 encode failed')
    partial.replace(dst)

def main():
    cv2.setNumThreads(1)
    s=read(ROOT/'summary.json');m=read(ROOT/'scenario_manifest.json')
    assert s['complete'] and s['planned']==10
    boxes={i['case']:i for i in m['cases']}
    rows=[{**boxes[r['case']],**r} for r in s['cases']]
    assert [r['case'] for r in rows]==list(range(1,11))
    tiles={}
    with ProcessPoolExecutor(4) as pool:
        for f in as_completed([pool.submit(render_tile,m['scene'],c) for c in rows]):
            i,t=f.result();tiles[i]=t;print('rendered',i,t['frames'],flush=True)
    mosaic(rows,tiles,ROOT/'k1-fetchman-xr1-end-to-end-10.mp4')

if __name__=='__main__':main()
