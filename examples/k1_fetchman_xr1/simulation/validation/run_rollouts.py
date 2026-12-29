"""Capture ten seeded static-box closed-loop runs from the trained FetchMan model."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess

from eval_closed_loop import BASE, CONTROLLER, INITIAL, JOB, OLD, REFERENCE, RUNTIME, SOURCE, STACK, TEMPLATE, write
ROOT=Path(os.environ.get('K1_FINAL_ALIGNMENT', JOB/'random_alignment10')).resolve()

SEED=2026121010
CAPTURE=ROOT/'capture_runtime'
MODEL=JOB/'policy/model.pt'

def instrument():
    source=(RUNTIME/'evaluate_rgb_capture_runtime.py').read_text()
    replacements=[
        ('    def audit(state):\n',
'''    samples_t, samples_q = [float(d.time)], [d.qpos.copy()]
    def record(state):
        if state is d and float(state.time)>samples_t[-1]+1e-9:
            samples_t.append(float(state.time));samples_q.append(state.qpos.copy())
    def audit(state):
        record(state)
'''),
        ('            stage_range=rolling and follower.staged',
         '            record(d)\n            stage_range=rolling and follower.staged'),
        ('    coarse_pos=d.qpos[:2].copy()',
         '    coarse_end_time=float(d.time)\n    coarse_pos=d.qpos[:2].copy()'),
        ('on_tick=lambda _:None,template=a.stance_template',
         'on_tick=lambda _:record(d),template=a.stance_template'),
        ('    xy_err=float(np.linalg.norm(d.qpos[:2]-true_goal));',
'''    record(d)
    np.savez_compressed(a.out/'motion.npz',time=np.asarray(samples_t),qpos=np.stack(samples_q),
                        coarse_end_time=coarse_end_time,precision_started=coarse_ready>=15 and a.stance_template is not None,
                        final_sim_time=float(d.time))
    xy_err=float(np.linalg.norm(d.qpos[:2]-true_goal));''')]
    for a,b in replacements:
        assert source.count(a)==1,a
        source=source.replace(a,b)
    CAPTURE.mkdir(exist_ok=True)
    (CAPTURE/'evaluate_rgb_capture_runtime.py').write_text(source)
    (CAPTURE/'evaluate_rgb_guarded_heading.py').write_bytes((RUNTIME/'evaluate_rgb_guarded_heading.py').read_bytes())
    (CAPTURE/'mask_rolling_model.py').write_bytes((RUNTIME/'mask_rolling_model.py').read_bytes())

def plan():
    meta=json.loads((SOURCE/'dataset.json').read_text())
    rng=random.Random(SEED);s=[]
    for reg in ('center','right'):
        ref=[]
        for e in meta['episodes']:
            if e['region']!=reg:continue
            a=json.loads((SOURCE/f"episode_{e['id']:03d}"/'verification.json').read_text())
            ref.append((e['box_xyz_m'][1],a['goal_world_m'],a['supplied_dock_yaw_deg'],e['id']))
        ref.sort()
        lo,hi=ref[0][0],ref[-1][0]
        w=(hi-lo)/5
        for idx in range(5):
            for _ in range(100):
                y=lo+(idx+rng.uniform(.19,.81))*w
                if min(abs(y-r[0]) for r in ref)>=.001:break
            else:raise RuntimeError('Could not sample distinct continuous position')
            left,right=next((a,b) for a,b in zip(ref,ref[1:]) if a[0]<y<b[0])
            f=(y-left[0])/(right[0]-left[0])
            xyr=[a+f*(b-a) for a,b in zip(left[1],right[1])]
            yaw=left[2]+f*((right[2]-left[2]+180)%360-180)
            yaw=(yaw+180)%360-180
            s.append(dict(case=len(s)+1,region=reg,box_world_y_m=y,score_goal_world_m=xyr,score_yaw_deg=yaw,
                          scoring_ref_episodes=[left[3],right[3]]))
    return s

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    instrument()
    scene=json.loads((REFERENCE/'data_v7/dataset.json').read_text())['scene']
    cases=plan()
    if selected:=os.environ.get("K1_FINAL_CASE"):
        cases=[c for c in cases if c["case"]==int(selected)]
    h=hashlib.sha256(MODEL.read_bytes()).hexdigest()
    write(ROOT/'scenario_manifest.json',dict(seed=SEED,model_sha256=h,model_step=3400,scene=scene,cases=cases,
        scope='Five center and five right static box positions freshly sampled within observed spans, held fixed during each trial. Targets are interpolated for scoring only. No waypoint/yaw is supplied to the controller.'))
    def one(c):
        fol=ROOT/f"case_{c['case']:02d}";fol.mkdir(exist_ok=True)
        ref=fol/'scoring_reference';ref.mkdir(exist_ok=True)
        write(ref/'report.json',{'replayed_trial':{'offset_cm':100*(c['box_world_y_m']+.24),'handoff':{
                      'predicted_dock_xy_m':c['score_goal_world_m'],'predicted_dock_heading_deg':c['score_yaw_deg']}}})
        cmd=['bash',str(CONTROLLER/'run.sh'),'recovery','--mode','rolling','--stack',str(STACK),'--scene',scene,
             '--initial',str(INITIAL),'--encoder',str(OLD/'encoder'),'--checkpoint',str(MODEL),
             '--fresh-detector',str(OLD/'segmentation/segmenter.pt'),'--seconds','42','--stance-template',str(TEMPLATE),
             '--adaptive-handoff','--direct-staged-plan','--input','vision','--tracker','guarded','--early-capture',
             '--goal-consensus','--heading-consensus','--log-goal-predictions','--episode',str(ref),'--out',str(fol)]
        env={**os.environ,'K1_RECOVERY_ENTRYPOINT':str(CAPTURE/'evaluate_rgb_guarded_heading.py'),
             'K1_V3_FROZEN':str(CONTROLLER/'recovery_v2')}
        if not all((fol/i).is_file() for i in ('motion.npz','report.json','architecture_audit.json')):
            with (fol/'run.log').open('w') as log:
                subprocess.run(cmd,cwd=BASE,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=390,check=True)
        a=json.loads((fol/'architecture_audit.json').read_text())
        r=json.loads((fol/'report.json').read_text())
        assert a['model_sha256']==h and r['checkpoint_step']==3400 and a['frames']>0 and a['geometric_goal_calls']==0
        assert r['input_source']=='vision' and r['initial_route_locked'] is None and r['intervention_offset_cm'] is None
        assert (fol/'motion.npz').stat().st_size>1000
        return dict(**c,pass_alignment=r['success'],failure=r['failure'],endpoint_xy_cm=r['endpoint_xy_error_m']*100,
                    endpoint_yaw_deg=r['endpoint_yaw_error_deg'],end_time_s=r['elapsed_s'],frames=a['frames'],
                    unexpected_contacts=r['unexpected_contacts'])
    report=[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures=[pool.submit(one,c) for c in cases]
        for f in as_completed(futures):
            try:
                r=f.result()
            except Exception as e:
                print(repr(e),flush=True);continue
            report.append(r); print(json.dumps(r),flush=True)
            write(ROOT/'summary.json',dict(planned=len(cases),recorded=len(report),model_sha256=h,
                passes=sum(r['pass_alignment'] for r in report),cases=sorted(report,key=lambda r:r['case'])))
    assert len(report)==len(cases)
if __name__=='__main__':
    main()
