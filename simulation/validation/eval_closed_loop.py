"""Compare two checkpoints on withheld static center/right placements, with RGB-only goals."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
from collections import Counter

BASE=Path(__file__).resolve().parents[2]
JOB=BASE/'runs/k1_fetchman_100_center_right_20261210'
STACK=BASE.parent/'k1/ai_sapiens_mujoco_sonic_vr'
REFERENCE=BASE/'runs/k1_near_table_native_waypoint_20261208'
RUNTIME=Path(__file__).resolve().parents[1]/'navigation'
CONTROLLER=REFERENCE/'fetchman_mask_precision_20261209'
OLD=BASE/'tech_report/weights/fetchman_rgb_mask_step2800'
INITIAL=BASE/'runs/k1_near_table_ab10_20261208/fetchman_refinement/diagnosis/initial_state_23420.json'
TEMPLATE=REFERENCE/'remote_reports/50_alignment/final/fit_stance_template.json'
PYTHON=BASE.parent/'miniconda3/envs/lerobot/bin/python'
SOURCE=BASE/'runs/k1_center_right_grasp50_20261210/dataset'

def write(p,v):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    a.out.mkdir(exist_ok=False,parents=True)
    m=json.loads((JOB/'dataset_100.json').read_text())
    manifest=json.loads((REFERENCE/'data_v7/dataset.json').read_text())
    rows=[r for r in m['episodes'] if r['region']!='original' and r['split']=='test']
    assert len(rows)==6 and Counter(r['region'] for r in rows)=={'center':3,'right':3}
    def template(row):
        episode=Path(manifest['source'])/f"episode_{row['id']:03}"/'independent_replay'
        return episode
    def one(row):
        case=row['source_episode']; fol=a.out/f'episode_{case:03}';fol.mkdir()
        record=json.loads((SOURCE/f'episode_{case:03}'/'verification.json').read_text())
        assert record['passed'] and record['region']==row['region']
        ref=fol/'scoring_reference'; ref.mkdir()
        offset=100*(float(row['box_xyz_m'][1])+.24)
        # This fixture is consumed only to set the simulator carton pose and score
        # against the reference at the end; --input vision never creates a teacher.
        write(ref/'report.json',{'replayed_trial':{'offset_cm':offset,'handoff':{
            'predicted_dock_xy_m':record['goal_world_m'],'predicted_dock_heading_deg':record['supplied_dock_yaw_deg']}}})
        cmd=['bash',str(CONTROLLER/'run.sh'),'recovery',
             '--mode','rolling','--stack',str(STACK),'--scene',manifest['scene'],'--initial',str(INITIAL),
             '--encoder',str(OLD/'encoder'),'--checkpoint',str(a.model),'--fresh-detector',str(OLD/'segmentation/segmenter.pt'),
             '--seconds','42','--stance-template',str(TEMPLATE),'--adaptive-handoff','--direct-staged-plan',
             '--input','vision','--tracker','guarded','--early-capture','--goal-consensus','--heading-consensus',
             '--log-goal-predictions','--episode',str(ref),'--out',str(fol)]
        env={**os.environ,'K1_RECOVERY_ENTRYPOINT':str(RUNTIME/'evaluate_rgb_guarded_heading.py'),
             'K1_V3_FROZEN':str(CONTROLLER/'recovery_v2')}
        brief=dict(case=case,region=row['region'],box_world_y_m=row['box_xyz_m'][1])
        with (fol/'run.log').open('w') as log:
            try:
                rc=subprocess.run(cmd, cwd=BASE,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=390).returncode
            except subprocess.TimeoutExpired:
                return dict(**brief,status='process_error',failure='wall_clock_timeout')
        if rc!=0:
            return dict(**brief,status='process_error',failure=str(rc))
        result=json.loads((fol/'report.json').read_text())
        audit=json.loads((fol/'architecture_audit.json').read_text())
        assert audit['model_sha256']==model_sha and audit['geometric_goal_calls']==0
        assert result['input_source']=='vision' and result['initial_route_locked'] is None
        return dict(**brief,status='pass' if result['success'] else 'fail', failure=result['failure'],
                    goal_error_m=result['dock_target_error_m'], endpoint_xy_error_m=result['endpoint_xy_error_m'],
                    endpoint_yaw_error_deg=result['endpoint_yaw_error_deg'],elapsed_s=result['elapsed_s'],
                    inference_frames=audit['frames'],unexpected_contacts=result['unexpected_contacts'])
    model_sha=hashlib.sha256(a.model.read_bytes()).hexdigest()
    seen=[]
    with ThreadPoolExecutor(a.workers) as pool:
        for row in pool.map(one,rows):
            seen.append(row)
            write(a.out/'summary.json',dict(
                evaluated=len(seen),planned=len(rows),model_sha256=model_sha,
                protocol='static held-out center/right boxes; closed-loop RGB + predicted mask + robot state; no supplied waypoint/yaw; approach and precision alignment only',
                counts=dict(Counter(r['status'] for r in seen)),episodes=seen))
            print(row,flush=True)

if __name__=='__main__':
    main()
