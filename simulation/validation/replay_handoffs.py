"""Capture ten seeded static-box closed-loop runs from the trained FetchMan model."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess

from eval_closed_loop import BASE, CONTROLLER, INITIAL, JOB, OLD, REFERENCE, RUNTIME, STACK, TEMPLATE, write
ROOT=Path(os.environ.get('K1_FINAL_E2E', JOB/'end_to_end10')).resolve()

ALIGNMENT=Path(os.environ.get('K1_FINAL_ALIGNMENT', JOB/'random_alignment10')).resolve()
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
    capture(sim,d,a.out/'live_handoff.npz')
    xy_err=float(np.linalg.norm(d.qpos[:2]-true_goal));''')]
    capture=(RUNTIME/'capture_handoff.py').read_text().rstrip()+'\n\n'
    source=source.replace('def yaw(d):',capture+'def yaw(d):',1)
    for a,b in replacements:
        assert source.count(a)==1,a
        source=source.replace(a,b)
    CAPTURE.mkdir(exist_ok=True)
    (CAPTURE/'evaluate_rgb_capture_runtime.py').write_text(source)
    (CAPTURE/'evaluate_rgb_guarded_heading.py').write_bytes((RUNTIME/'evaluate_rgb_guarded_heading.py').read_bytes())
    link=CAPTURE/'mask_rolling_model.py'
    if not link.exists():link.symlink_to(RUNTIME/'mask_rolling_model.py')

def plan():
    parent=ALIGNMENT/'scenario_manifest.json'
    return json.loads(parent.read_text())['cases']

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
        fol=ROOT/"approach"/f"ep_{c['case']:03d}";fol.mkdir(parents=True,exist_ok=True)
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
        if not all((fol/i).is_file() for i in ('motion.npz','report.json','architecture_audit.json','live_handoff.npz')):
            with (fol/'run.log').open('w') as log:
                subprocess.run(cmd,cwd=BASE,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=390,check=True)
        a=json.loads((fol/'architecture_audit.json').read_text())
        r=json.loads((fol/'report.json').read_text())
        assert a['model_sha256']==h and r['checkpoint_step']==3400 and a['frames']>0 and a['geometric_goal_calls']==0
        assert r['input_source']=='vision' and r['initial_route_locked'] is None and r['intervention_offset_cm'] is None
        import numpy as np
        previous=ALIGNMENT/f"case_{c['case']:02d}"/'motion.npz'
        with np.load(previous,allow_pickle=False) as orig, np.load(fol/'motion.npz',allow_pickle=False) as current, np.load(fol/'live_handoff.npz',allow_pickle=False) as hand:
            assert np.array_equal(orig['time'],current['time']) and np.array_equal(orig['qpos'],current['qpos'])
            assert np.array_equal(current['qpos'][-1],hand['qpos']) and float(current['final_sim_time'])==float(hand['time'])
        write(fol/'replay_verification.json',dict(original_motion_sha256=hashlib.sha256(previous.read_bytes()).hexdigest(),
                     exact_motion_replay=True,handoff_sha256=hashlib.sha256((fol/'live_handoff.npz').read_bytes()).hexdigest()))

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
            write(ROOT/'approach_replay_summary.json',dict(planned=len(cases),recorded=len(report),model_sha256=h,
                passes=sum(r['pass_alignment'] for r in report),cases=sorted(report,key=lambda r:r['case'])))
    assert len(report)==len(cases)
if __name__=='__main__':
    main()
