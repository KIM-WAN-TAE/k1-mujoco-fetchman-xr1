"""Export a large-view review video for one verified continuous case."""
import argparse
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image,ImageDraw

from render_chain import ROOT,read,get_scene,trajectory,font,cv_i420,FPS,BG,CARD,INK,MUTED,CYAN,GOLD

def run(case_id):
    manifest=read(ROOT/'scenario_manifest.json')
    s=read(ROOT/'summary.json')
    box=next(r for r in manifest['cases'] if r['case']==case_id)
    case={**box,**next(r for r in s['cases'] if r['case']==case_id)}
    assert case['xr1_table']
    poses,stages,t,detail,events=trajectory(case)
    cv2.setNumThreads(1)
    w,h=1280,720
    vw,vh=934,616
    # The camera module caches static scenery per camera but all dynamic poses
    # below are exact states measured by the controllers during this test.
    get_scene.__wrapped__.__globals__.update(TW=vw,TH=vh)
    cam=get_scene(manifest['scene'])
    scene_rect=(18,84)
    n=len(t)
    cutoff=np.flatnonzero((poses[:,0]<-1.22)&(poses[:,1]<.67)&(poses[:,1]>-.84)&(t>=7))
    cut=int(cutoff[0]) if len(cutoff) else n+1
    modes=np.zeros(n,np.uint8);modes[cut:]=1
    for tm,j in events:
        if j==3:modes[t>=tm+.45]=0
        elif j>=4:modes[t>=tm]=2
    start_pos=ROOT/f'case-{case_id:02d}-full-chain.mp4'
    pid=start_pos.with_suffix('.part.mp4')
    args=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','yuv420p',
          '-video_size',f'{w}x{h}','-framerate',str(FPS),'-i','pipe:0','-an','-c:v','h264_nvenc','-preset','p5',
          '-tune','hq','-rc','vbr','-cq','21','-b:v','0','-pix_fmt','yuv420p','-movflags','+faststart',str(pid)]
    steps=[('접근·정렬','FetchMan + GEAR-SONIC'),('양손 파지','XR-1'),('상자 운반','FetchMan + GEAR-SONIC'),('테이블 배치','XR-1')]
    stage_names=['시각 기반 접근','선반 앞 정밀 정렬','XR-1 양손 파지','상자를 들고 이동','테이블 앞 보정','XR-1 내려놓기','','전체 과정 통과']
    with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
        for j in range(n+2*FPS):
            idx=min(j,n-1)
            frame=cam.frame(poses[idx],int(modes[idx]))
            im=Image.new('RGB',(w,h),BG)
            im.paste(Image.fromarray(frame),scene_rect)
            d=ImageDraw.Draw(im)
            stage=int(stages[idx])
            current=[0,0,1,2,2,3,3,4][stage]
            d.rectangle((18,15,61,19),fill=CYAN)
            d.text((72,6),'ROBOTIS  /  K1  /  MuJoCo',font=font(14,1),fill=CYAN)
            d.text((18,30),stage_names[stage],font=font(33,1),fill=INK)
            d.text((1258,43),f'Case {case_id:02d}   ·   {t[idx]:05.1f} s   ·   1×',font=font(20,1),fill=MUTED,anchor='rs')
            for k,(title,sub) in enumerate(steps):
                y=84+k*92
                color=CYAN if k<=current else MUTED
                d.rounded_rectangle((972,y,1260,y+79),radius=9,fill=CARD,
                                    outline=CYAN if k==current else '#314556',width=2 if k==current else 1)
                d.text((985,y+8),f'0{k+1}  {title}',font=font(21,1),fill=color)
                d.text((990,y+45),sub,font=font(15),fill=MUTED)
            t0=452
            d.text((977,t0),'동일 물리 상태 인계',font=font(20,1),fill=CYAN)
            d.text((977,t0+34),'정렬 → 파지 → 운반 → 배치',font=font(16),fill=MUTED)
            if stage==7:
                d.text((977,613),'검증 완료',font=font(22,1),fill=CYAN)
                d.text((977,650),detail,font=font(18),fill=INK)
            proc.stdin.write(memoryview(cv_i420(im)).cast('B'))
            if j%500==0:print('frame',j,'/',n+2*FPS,flush=True)
        proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError('encoder failed')
    pid.replace(start_pos)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',type=int,required=True)
    run(p.parse_args().case)
