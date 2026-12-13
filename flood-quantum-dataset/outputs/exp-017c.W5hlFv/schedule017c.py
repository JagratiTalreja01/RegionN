"""Sealed compilation tasks with independent worker-process safety limits."""
from compile017c import *
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import fcntl,subprocess,signal
from uuid import uuid4

CLOCK=OUT/'active_runtime.json'
start=time.monotonic()
prior=load(CLOCK)['active_seconds'] if CLOCK.exists() else 0.

def active():
    return prior+time.monotonic()-start

def ledger():
    dump(CLOCK,dict(active_seconds=active(),wall_seconds=time.time()-int((OUT/'start_epoch').read_text())))

def guard():
    if active()>CFG['budget_s']-180:
        raise TimeoutError('Report reserve reached')
    if (OUT/'PAUSE').exists():
        raise InterruptedError('Paused at sealed task boundary')
    if not free():
        raise RuntimeError('RAM reserve reached')

def free():
    m=mem()
    return m['MemAvailable']>=CFG['ram_headroom']*m['MemTotal']

def proc_rss(pid):
    try:
        return int(next(l.split()[1] for l in Path(f'/proc/{pid}/status').read_text().splitlines() if l.startswith('VmRSS:')))
    except (StopIteration,OSError):
        return 0

def key(job):
    return '_'.join(str(job[k]) for k in ('backend','N','branch','optimization','seed','layout','case'))

def subprocess_task(command,job,p,name,args,limit):
    result=p/f'{name}_record.json'
    if result.exists():
        s=load(result)
        if s['status']=='success' and command=='compile':
            assert sha(p/'transpiled.qpy')==s['qpy_sha256']
        return s
    guard()
    attempt=uuid4().hex[:10]
    log=p/f'{name}-{attempt}.log'
    begin=time.monotonic()
    peak=0
    status='success'
    with log.open('x') as f:
        child=subprocess.Popen([sys.executable,'-B',str(OUT/'compile017c.py'),command,json.dumps(job),str(p),*args],
                               stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while child.poll() is None:
                peak=max(peak,proc_rss(child.pid))
                if time.monotonic()-begin>=limit:
                    status='timeout'
                    break
                if not free() or peak>CFG['rss_worker_limit_kib']:
                    status='memory_gate'
                    break
                time.sleep(.10)
        finally:
            if child.poll() is None:
                try:
                    os.killpg(child.pid,signal.SIGTERM)
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL)
                    child.wait()
                except ProcessLookupError:
                    child.wait()
    path=p/('worker.json' if command=='compile' else 'numerical_worker.json')
    if status=='success' and (child.returncode!=0 or not path.exists()):
        status='worker_error'
    val=dict(**job,status=status,elapsed_s=time.monotonic()-begin,polled_peak_rss_kib=peak,log=log.name,task=key(job))
    if status=='success':
        val.update(load(path))
    dump(result,val)
    return val

def dispatch(job):
    p=OUT/'tasks'/key(job)
    p.mkdir(exist_ok=True)
    if job['N']>job['qubits']:
        r=dict(**job,status='unsupported_capacity',task=key(job))
        if not (p/'compile_record.json').exists():
            dump(p/'compile_record.json',r)
        return r
    return subprocess_task('compile',job,p,'compile',[],CFG['compile_timeout_s'])

def numerical(job):
    p=OUT/'tasks'/key(job)
    cases=['fold2','fold3','fold4'] if job['branch']=='parameterized' else [job['case']]
    return subprocess_task('numeric',job,p,'numerical',[json.dumps(cases)],CFG['verification_timeout_s'])

def batch(fn,jobs):
    result=[]
    with ThreadPoolExecutor(max_workers=CFG['workers']) as pool:
        pending={pool.submit(fn,j) for j in jobs}
        while pending:
            done,pending=wait(pending,timeout=2,return_when=FIRST_COMPLETED)
            for future in done:
                item=future.result()
                print(item['task'],item['status'],flush=True)
                result.append(item)
            ledger()
    return result

def make_plan(targets):
    jobs=[]
    for file in targets:
        data=load(file)
        for n in CFG['widths']:
            d=dict(backend=data['name'],N=n,snapshot=str(file.relative_to(OUT)),qubits=data['qubits'],origin=data['origin'])
            if n>data['qubits']:
                jobs.append(dict(**d,branch='parameterized',optimization=1,seed=7,layout='default',case='shared'))
                continue
            for opt in CFG['optimization_levels']:
                for seed in CFG['seeds']:
                    jobs.append(dict(**d,branch='parameterized',optimization=opt,seed=seed,layout='default',case='shared'))
                jobs.append(dict(**d,branch='parameterized',optimization=opt,seed=7,layout='connected_rcm',case='shared'))
                for case in (['fold2','fold3','fold4'] if n<=16 else ['initial','stress']):
                    jobs.append(dict(**d,branch='bound',optimization=opt,seed=7,layout='default',case=case))
    return jobs

def rank(r):
    return (r['native_two'],r['two_qubit_depth'],
            -(r['combined_error_product'] if r['combined_error_product'] is not None else -1),
            r['duration_s'] if r['duration_s'] is not None else math.inf,r['task'])

def small_verification(allrows,jobs):
    logical={key(j):j for j in jobs}
    plan=[];winners=[];bounded=[]
    for backend in sorted({j['backend'] for j in jobs}):
        for n in [8,16]:
            choices=[r for r in allrows if r['backend']==backend and r['N']==n and r['status']=='success']
            for branch in ['parameterized','bound']:
                sub=sorted((r for r in choices if r['branch']==branch),key=rank)
                if not sub:
                    continue
                x=sub[0]
                winners.append(dict(backend=backend,N=n,branch=branch,task=x['task'],native_two=x['native_two'],two_qubit_depth=x['two_qubit_depth']))
                # Always attempt the lowest-overhead candidate, and for binding retain a seed-7 diagnostic per optimizer.
                plan.append(logical[x['task']])
                if branch=='parameterized':
                    guard_candidates=[r for r in sub if r['physical_used']<=CFG['max_compact_statevector_wires']]
                    if guard_candidates and x['task']!=guard_candidates[0]['task']:
                        bounded.append(logical[guard_candidates[0]['task']])
                    for opt in CFG['optimization_levels']:
                        pick=[r for r in sub if r['layout']=='default' and r['seed']==7 and r['optimization']==opt]
                        if pick:
                            plan.append(logical[pick[0]['task']])
    chosen={key(x):x for x in [*plan,*bounded]}
    dump(OUT/'small_verification_plan.json',list(chosen.values()))
    output=batch(numerical,list(chosen.values()))
    dump(OUT/'numerical_results.json',output)
    dump(OUT/'small_ranked_winners.json',winners)
    if not all(any(x['N']==n and x['status']=='verified' for x in output) for n in (8,16)):
        raise RuntimeError('At least one required width lacks a compact numerical verification')

def deterministic(jobs,rows):
    pair=next((r for r in rows if r['status']=='success' and r['N']==8 and r['branch']=='parameterized'
               and r['seed']==7 and r['layout']=='default'),None)
    assert pair is not None
    path=OUT/'deterministic_recovery'
    path.mkdir(exist_ok=True)
    base=OUT/'tasks'/pair['task']
    j=next(v for v in jobs if key(v)==pair['task'])
    record=subprocess_task('compile',j,path,'compile',[],CFG['compile_timeout_s'])
    assert record['status']=='success'
    for k in ['native_two','native_one','two_qubit_depth','duration_s','instruction_count_by_type','initial_layout','final_layout','measurement_map']:
        assert pair[k]==record[k],k
    dump(path/'verification.json',dict(task=pair['task'],measured_fields_match=True,original_qpy_sha256=sha(base/'transpiled.qpy'),
                                       recovered_qpy_sha256=sha(path/'transpiled.qpy'),parameter_identity_note='Independent parameter UUIDs can change QPY bytes.'))

def main():
    with (OUT/'production.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'frozen_inputs.json').exists():
            prep_inputs()
        targets=sorted((OUT/'live_targets').glob('*.json'))
        if not targets:
            targets=sorted((OUT/'targets').glob('*.json'))
        assert targets
        sources={str(p.relative_to(OUT)):sha(p) for p in [*targets,OUT/'frozen_inputs.json',OUT/'config.json',OUT/'compile017c.py',OUT/'schedule017c.py']}
        seal=OUT/'configuration_seal.json'
        if seal.exists():
            assert load(seal)==sources
        else:
            dump(seal,sources)
        jobs=make_plan(targets)
        dump(OUT/'compile_plan.json',jobs)
        rows=[]
        for n in CFG['widths']:
            subset=[j for j in jobs if j['N']==n]
            rows+=batch(dispatch,subset)
            if n==16:
                small_verification(rows,jobs)
                deterministic(jobs,rows)
            ledger()
        dump(OUT/'compile_results.json',rows)
        ledger()

if __name__=='__main__': main()
