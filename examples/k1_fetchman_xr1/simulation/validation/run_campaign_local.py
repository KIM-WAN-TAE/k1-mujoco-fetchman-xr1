"""Pipeline live FetchMan + XR-1 evaluations and render the first verified success."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time


HERE=Path(__file__).resolve().parents[1]/'manipulation'
RUNNER=HERE/'run_xr_local.sh'


def read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def save(path,data):
    t=path.with_suffix('.partial')
    t.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    t.replace(path)


def launch(cmd,log,timeout=800):
    log.parent.mkdir(parents=True,exist_ok=True)
    try:
        with log.open('w') as f:
            rc=subprocess.run(cmd,cwd=HERE,stdout=f,stderr=subprocess.STDOUT,timeout=timeout).returncode
        return None if rc==0 else f'exit_{rc}'
    except subprocess.TimeoutExpired:
        return 'timeout'


def main(a):
    root=a.results.resolve()
    ids=sorted(set(a.cases))
    terminal='xr1_table' if a.table else 'xr1_stack'
    if a.table:
        os.environ['K1_E2E_TASK']='table'
    if a.forward_table_placement:
        assert a.table and a.placement_seeds==[0]
        os.environ['K1_E2E_LIVE_RECOVERY']='1'
        os.environ['K1_E2E_ROBUST_CARRY_PROFILE']='1'
    roots={k:root/k for k in ('approach','held','carry_inputs','carry',terminal,'videos')}
    for p in roots.values():
        p.mkdir(parents=True,exist_ok=True)
    errs=read(root/'process_errors.json') or {}
    carr={}
    xr=None
    shared_carry=set(a.external_carry)
    def app(i): return roots['approach']/f'ep_{i:03d}'
    def held(i): return roots['held']/f'ep_{i:03d}'/'A'
    def cp(i): return roots['carry']/f'case{i:03d}'/f'ep{i:03d}'
    def xp(i): return roots[terminal]/f'case{i:03d}'/f'case{i:03d}'
    def record_errors(stage,cases,error):
        for i in cases:
            errs[f'{stage}:{i}']=error
        save(root/'process_errors.json',errs)
    def run_carry(i):
        prep=launch([sys.executable,str(HERE/'prepare_carry_input.py'),str(app(i)),str(held(i)),
                    str(roots['carry_inputs']/f'case{i:03d}')],root/'logs'/f'prepare{i:03d}.log')
        if prep:
            return prep
        return launch(['bash',str(HERE/'run_carry.sh'),str(roots['carry_inputs']/f'case{i:03d}'),
                      str(cp(i).parent)],root/'logs'/f'carry{i:03d}.log')
    def read_progress():
        stage0=(read(roots['approach']/'suite.json') or {}).get('cases',[])
        app_errors={x['case']:x['process_error'] for x in stage0 if x.get('process_error')}
        rows=[]
        pending={'grasp':[],'carry':[],terminal:[]}
        for i in ids:
            r=dict(case=i,approach=None,xr1_grasp=None,carry=None,first_failure=None,process_error=None)
            r[terminal]=None
            if not a.table:
                r['contact_stack']=None
            ar=read(app(i)/'report.json') if (app(i)/'replay_verification.json').exists() else None
            if ar is None:
                r['process_error']=app_errors.get(i)
                rows.append(r)
                continue
            r['approach']=ar['success']
            r['approach_error_cm']=100*ar['endpoint_xy_error_m']
            if not r['approach']:
                r['first_failure']=ar['failure']
                rows.append(r)
                continue
            gr=read(held(i)/'report.json')
            if gr is None:
                r['process_error']=errs.get(f'grasp:{i}')
                if not r['process_error']:
                    pending['grasp'].append(i)
                rows.append(r)
                continue
            h=read(held(i)/'held.json')
            r['xr1_grasp']=bool(h and gr['grasp_lift'])
            if not r['xr1_grasp']:
                r['first_failure']=gr['failure']
                rows.append(r)
                continue
            assert h['handoff_sha256']==sha(app(i)/'live_handoff.npz')
            cr=read(cp(i)/'report.json')
            if cr is None:
                r['process_error']=errs.get(f'carry:{i}')
                if not r['process_error']:
                    pending['carry'].append(i)
                rows.append(r)
                continue
            assert cr['initial_state_sha256']==h['snapshot_sha256']
            r['carry']=cr['carry_pass']
            if not r['carry']:
                r['first_failure']=cr['failure']
                rows.append(r)
                continue
            if not a.table:
                r['contact_stack']=cr['stack_pass']
                r['contact_stack_failure']=cr.get('stack_reason')
            if r.get('contact_stack'):
                s=cr['stack_results'];f=s['final']
                assert s['stable_ticks']>=50 and s['physical_replay_match']
                assert f['upper_on_lower'] and f['lower_on_table'] and f['palm_contacts']==0
                assert cr['fixture_contact_substeps']==0
            xr=read(xp(i)/'report.json')
            if xr is not None:
                assert xr['carry_exit_sha256']==cr['final_stage_snapshot']['snapshot_sha256']
                r[terminal]=xr['success']
                if a.table:
                    if a.forward_table_placement:
                        assert xr['no_live_reset'] and xr['attempts']==1
                        r['forward_candidate_count']=len(xr['forecast_candidates'])
                        r['sonic_realign_executed']=bool((xr.get('sonic_realignment') or {}).get('executed'))
                    r.update(xr1_table_first_pass=xr['first_pass'],xr1_table_attempts=xr['attempts'],
                             stable_release_s=xr['stable_release_s'])
                    if xr['success']:
                        assert xr['stable_release_s']>=.5 and xr['final']['table_supported']
                        assert xr['final']['robot_box_contacts']==0
                if not r[terminal]:
                    r['first_failure']=xr['failure']
            else:
                r['process_error']=errs.get(f'{terminal}:{i}')
                if not r['process_error']:
                    pending[terminal].append(i)
            rows.append(r)
        return rows,pending
    def publish(rows,done):
        keys=('approach','xr1_grasp','carry',terminal)+(('xr1_table_first_pass',) if a.table else ('contact_stack',))
        count={k:sum(x.get(k) is True for x in rows) for k in keys}
        summary=dict(complete=done,planned=len(ids),evaluated=sum(x['approach'] is not None or
                     x['process_error'] is not None for x in rows),passed=count,
                     process_errors=sum(bool(x.get('process_error')) for x in rows),cases=rows)
        save(root/'summary.json',summary)
        keys=sorted({key for x in rows for key in x},key=lambda k:(k!='case',k))
        tmp=root/'cases.partial'
        with tmp.open('w',newline='') as f:
            w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
        tmp.replace(root/'cases.csv')
        return count
    last_progress=None
    with ThreadPoolExecutor(max_workers=a.carry_workers+3) as pool:
        while True:
            for i,f in list(carr.items()):
                if f.done():
                    err=f.result()
                    if err or not (cp(i)/'report.json').exists():
                        record_errors('carry',[i],err or 'report_missing')
                    del carr[i]
            if xr is not None and xr[2].done():
                stage,batch,f=xr
                err=f.result()
                for i in batch:
                    report=(held(i) if stage=='grasp' else xp(i))/'report.json'
                    if not report.exists():
                        record_errors(stage,[i],err or 'report_missing')
                xr=None
            rows,pending=read_progress()
            shared_carry={i for i in shared_carry if not (cp(i)/'report.json').exists()}
            for i in pending['carry']:
                if len(carr)+len(shared_carry)>=a.carry_workers:
                    break
                if i not in carr and i not in shared_carry:
                    carr[i]=pool.submit(run_carry,i)
            if xr is None:
                accelerate_grasp=(a.forward_table_placement and bool(pending['grasp']) and
                                  len(pending[terminal])<5 and len(pending['carry'])<5)
                if pending[terminal] and not accelerate_grasp:
                    batch=pending[terminal][:a.placement_batch] if a.table else pending[terminal][:1]
                    i=batch[0]
                    # Table batches can share one model load. Their per-case outputs
                    # still use the same stable layout as single-case runs.
                    output=roots[terminal] if a.table and len(batch)>1 else xp(i).parent
                    cmd=['bash',str(RUNNER),'table' if a.table else 'stack','--out',str(output),
                         '--carry-reports',*[str(cp(j)/'report.json') for j in batch]]
                    if a.table:
                        cmd+=['--seed-offsets',*map(str,a.placement_seeds)]
                        if a.forward_table_placement:
                            cmd+=['--forward-check','--sonic-realign','--forecast-seeds',str(a.forecast_seeds)]
                        if len(batch)>1:
                            cmd+=['--campaign-layout']
                    xr=(terminal,batch,pool.submit(launch,cmd,root/'logs'/f'{terminal}{i:03d}.log'))
                elif pending['grasp']:
                    batch=pending['grasp'][:(6 if a.forward_table_placement else 4)]
                    cmd=['bash',str(RUNNER),'grasp','--export-held-root',str(roots['held']),
                         '--held-min-settle-s','0','--folders',*[str(app(i)) for i in batch]]
                    xr=('grasp',batch,pool.submit(launch,cmd,root/'logs'/f'grasp{batch[0]:03d}.log'))
            complete=(all(x['approach'] is not None or x['process_error'] for x in rows)
                 and not any(pending.values()) and not carr and xr is None )
            progress=publish(rows,complete)
            key=(tuple(progress.items()),sum(bool(x['process_error']) for x in rows),complete)
            if key!=last_progress:
                print(json.dumps(dict(passed=progress,errors=key[1],complete=complete)),flush=True)
                last_progress=key
            if complete:
                return
            time.sleep(3)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('--cases',type=int,nargs='+',default=list(range(50)))
    p.add_argument('--carry-workers',type=int,default=3)
    p.add_argument('--external-carry',type=int,nargs='*',default=[])
    p.add_argument('--table',action='store_true')
    p.add_argument('--placement-seeds',type=int,nargs='+',default=[0])
    p.add_argument('--placement-batch',type=int,choices=(1,2,3,4),default=1)
    p.add_argument('--forward-table-placement',action='store_true')
    p.add_argument('--forecast-seeds',type=int,choices=range(1,13),default=5)
    main(p.parse_args())
