"""Render the exact measured trajectories in a synchronized 5x2 external-camera mosaic."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

import os
from eval_closed_loop import BASE,JOB
ROOT=Path(os.environ.get('K1_FINAL_ALIGNMENT', JOB/'random_alignment10')).resolve()
EXIST=BASE/'runs/k1_center_right_grasp50_20261210/full_motion/render_delivery_mosaic.py'
TW,TH=372,248
W,H=1920,868
FPS=25
LABEL=36
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
BOLD='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
BG='#101925'; CARD='#1C2A38'; INK='#F3F8FC'; MUTED='#B1BFCC'; CYAN='#78E1CF'; GOLD='#F4C183'; RED='#FFA8A1'

def load_json(p):return json.loads(p.read_text())

@lru_cache(maxsize=18)
def font(n,bold=False):return ImageFont.truetype(BOLD if bold else FONT,n,index=1)

@lru_cache(maxsize=1)
def get_scene(scene):
    spec=importlib.util.spec_from_file_location('fast_scenes',EXIST)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    mod.TW,mod.TH=TW,TH
    view=mod.View(scene)
    return view

def cv_i420(im):
    return cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2YUV_I420)

def planes(buf,w,h):
    b=buf.reshape(-1);n=w*h;k=n//4
    return b[:n].reshape(h,w),b[n:n+k].reshape(h//2,w//2),b[n+k:n+2*k].reshape(h//2,w//2)

def paste(dst,src,x,y,w,h):
    dy,du,dv=dst;sy,su,sv=src
    dy[y:y+h,x:x+w]=sy
    du[y//2:(y+h)//2,x//2:(x+w)//2]=su
    dv[y//2:(y+h)//2,x//2:(x+w)//2]=sv

def render_tile(scene,case):
    cv2.setNumThreads(1)
    directory=ROOT/f"case_{case['case']:02d}"
    with np.load(directory/'motion.npz',allow_pickle=False) as p:
        t=p['time'];q=p['qpos'];end=float(p['final_sim_time'])
        align=float(p['coarse_end_time']) if p['precision_started'] else None
    assert len(t)==len(q) and q.shape[1]==37 and np.all(np.diff(t)>0)
    assert abs(end-case['end_time_s'])<1e-6 and abs(t[-1]-end)<.0021
    n=int(np.ceil(end*FPS-1e-7))+1
    ideal=np.minimum(np.arange(n)/FPS,t[-1])
    hi=np.searchsorted(t,ideal).clip(1,len(t)-1)
    nearest=np.where(abs(t[hi]-ideal)<abs(t[hi-1]-ideal),hi,hi-1)
    assert np.max(abs(t[nearest]-ideal))<.045, (case['case'],np.max(abs(t[nearest]-ideal)))
    poses=q[nearest]
    switch=np.flatnonzero((poses[:,0]<-1.22)&(poses[:,1]<.67)&(poses[:,1]>-.84)&(ideal>=7))
    cam_cut=int(switch[0]) if len(switch) else n+1
    if align is not None:cam_cut=min(cam_cut,round(align*FPS))
    out=directory/'camera.yuv'
    if not out.exists() or out.stat().st_size!=TW*TH*3//2*n:
        view=get_scene(scene)
        temp=out.with_suffix('.part')
        with temp.open('wb') as f:
            for j,pose in enumerate(poses):
                frame=view.frame(pose,int(j>=cam_cut));f.write(memoryview(cv_i420(frame)))
        temp.replace(out)
    return case['case'],dict(file=str(out),frames=n,align_frame=None if align is None else int(np.ceil(align*FPS)))

def title_bar():
    canvas=Image.new('RGB',(W,H),BG)
    d=ImageDraw.Draw(canvas)
    d.rectangle((18,19,63,24),fill=CYAN)
    d.text((75,12),'ROBOTIS  /  K1  /  MuJoCo',fill=CYAN,font=font(18,1))
    d.text((18,39),'FetchMan 시각 기반 접근·정렬',fill=INK,font=font(37,1))
    d.text((19,93),'새 모델 3,400 step   ·   상자 고정 위치 무작위 샘플 10개   ·   waypoint와 yaw는 카메라 입력으로 예측',fill=MUTED,font=font(19))
    d.rounded_rectangle((1590,22,1898,98),radius=12,outline='#3D5162',fill=CARD)
    d.text((1605,60),'시뮬레이션 시간  ·  1×',fill=MUTED,font=font(17))
    d.text((18,123),'중앙 배치  /  5개',fill=CYAN,font=font(19,1))
    d.text((18,478),'오른쪽 배치  /  5개',fill=GOLD,font=font(19,1))
    d.text((18,834),'정렬 통과 기준   ·   위치 오차 ≤ 5 cm   ·   방향 오차 < 5°   ·   안정 지지 15틱   ·   예상 밖 접촉 없음',fill=MUTED,font=font(17))
    return canvas

@lru_cache(maxsize=128)
def band(text,sub='',color=INK,bottom=False):
    im=Image.new('RGB',(TW,LABEL),CARD)
    d=ImageDraw.Draw(im)
    d.text((9,6),text,font=font(18,1),fill=color)
    if sub:d.text((TW-9,6),sub,font=font(17),fill=MUTED,anchor='rt')
    if bottom:d.rectangle((0,LABEL-2,TW,LABEL-1),fill=color)
    return planes(cv_i420(im),TW,LABEL)

def mosaic(cases,tiles,out):
    canvas=cv_i420(title_bar())
    base=planes(canvas,W,H)
    panels=[]
    for c in cases:
        i=c['case']-1
        col=i%5;row=i//5;x=18+378*col;y=150+356*row
        item=tiles[c['case']]
        n=item['frames'];align=item['align_frame']
        frames=np.memmap(item['file'],dtype=np.uint8,mode='r',shape=(n,TH*3//2,TW))
        idx_status=[band('접근 중','Approach',CYAN if row==0 else GOLD),
                    band('정밀 정렬 중','Shelf align',CYAN if row==0 else GOLD),
                    band('정렬 통과' if c['pass_alignment'] else '기준 미달',
                         f"{c['endpoint_xy_cm']:.1f} cm  ·  {c['endpoint_yaw_deg']:.1f}°",
                         CYAN if c['pass_alignment'] else RED,True)]
        paste(base,band(f"Case {i+1:02}",f"상자 Y {100*c['box_world_y_m']:+.1f} cm"),x,y,TW,LABEL)
        panels.append((x,y,frames,n,align,idx_status))
    end=max(item[3] for item in panels)
    n=end+FPS*2
    partial=out.with_suffix('.part.mp4')
    args=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','yuv420p',
          '-video_size',f'{W}x{H}','-framerate',str(FPS),'-i','pipe:0','-an','-c:v','h264_nvenc','-preset','p5',
          '-tune','hq','-rc','vbr','-cq','21','-b:v','0','-pix_fmt','yuv420p','-movflags','+faststart',str(partial)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
        state=[None]*len(panels)
        previous_sec=None
        for j in range(n):
            for k,(x,y,frames,npics,align,status) in enumerate(panels):
                if j<npics:paste(base,planes(frames[j],TW,TH),x,y+LABEL,TW,TH)
                stage=2 if j>=npics-1 else 1 if align is not None and j>=align else 0
                if stage!=state[k]:
                    paste(base,status[stage],x,y+LABEL+TH,TW,LABEL)
                    state[k]=stage
            nsec=min(end-1,j)/FPS
            if previous_sec!=int(nsec) or j==end-1:
                tick=Image.new('RGB',(286,38),CARD)
                ImageDraw.Draw(tick).text((0,2),f'{nsec:04.1f} s',font=font(29,1),fill=INK)
                paste(base,planes(cv_i420(tick),286,38),1604,22,286,38)
                previous_sec=int(nsec)
            if j==end-1:
                s=sum(c['pass_alignment'] for c in cases)
                f=Image.new('RGB',(408,32),BG)
                ImageDraw.Draw(f).text((404,2),f'10개 중 {s}개 정렬 기준 통과',font=font(19,1),fill=CYAN,anchor='rt')
                paste(base,planes(cv_i420(f),408,32),1490,830,408,32)
            proc.stdin.write(memoryview(canvas).cast('B'))
            if j%250==0:print(f'mosaic {j}/{n}',flush=True)
        proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError('MP4 encode failed')
    partial.replace(out)

def main():
    cv2.setNumThreads(1)
    cases=load_json(ROOT/'summary.json')['cases']
    manifest=load_json(ROOT/'scenario_manifest.json')
    assert len(cases)==10 and [c['case'] for c in cases]==list(range(1,11))
    tiles={}
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(render_tile,manifest['scene'],c) for c in cases]
        for j in as_completed(futures):
            i,r=j.result();tiles[i]=r;print(f'tile {i:02d}: {r["frames"]} frames',flush=True)
    mosaic(cases,tiles,ROOT/'k1-fetchman-random-10-alignment.mp4')
if __name__=='__main__':main()
