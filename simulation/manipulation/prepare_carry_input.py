"""Build one carry input exclusively from a verified live XR-1 lift."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

p=argparse.ArgumentParser()
p.add_argument('approach',type=Path)
p.add_argument('held',type=Path)
p.add_argument('out',type=Path)
a=p.parse_args()
reference=json.loads((a.approach/'report.json').read_text())
grasp=json.loads((a.held/'report.json').read_text())
meta=json.loads((a.held/'held.json').read_text())
assert reference['success'] and reference['ready_ticks']>=15 and not reference['unexpected_contacts']
assert grasp['grasp_lift'] and not any(sum(x.values()) for x in grasp['fixture_contacts'].values())
assert sha(a.approach/'live_handoff.npz')==meta['handoff_sha256']
assert sha(a.held/'carry.npz')==meta['snapshot_sha256']
assert meta['palm_contacts']==2 and all(meta['feet_supported']) and meta['box_lift_m']>=.035
case=meta['case']
assert a.approach.name==meta['case_name']==f'ep_{case:03d}'
out=a.out.resolve()
slot=out/f'case_{case:02d}'
slot.mkdir(parents=True,exist_ok=True)
shutil.copyfile(a.held/'carry.npz',slot/'carry.npz')
path=slot/'held_source.json'
shutil.copyfile(a.held/'held.json',path)
row=dict(case=case,case_name=meta['case_name'],kind='live_xr1_grasp',
         provenance_path=str(path),box_before_lift_z_m=meta['box_before_lift_z_m'],
         boundaries={'carry':{'snapshot_sha256':meta['snapshot_sha256'],'sim_s':meta['sim_s']}})
(out/'cases.json').write_text(json.dumps({'cases':[row]},indent=2)+'\n')
