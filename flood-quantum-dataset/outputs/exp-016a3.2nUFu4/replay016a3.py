"""Replay archived EXP-015C inputs with EXP-016A2 direct MPS extraction."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from uuid import uuid4

OUT = Path(__file__).resolve().parent
A2 = OUT.parent / 'exp-016a2.NiRu0e'
sys.path.insert(0, str(A2))

from production016a2 import ProfileSimulator, train_inputs
from direct016a2 import JOBS, EVENTS, NS, src, old, ref, theta, sha, mem, np, pd, rss, perf_counter
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, f1_score, log_loss, brier_score_loss
from scipy.stats import rankdata
import direct016a2

CFG = json.loads((OUT/'config.json').read_text())
# The imported implementation's old two-hour timer belongs to EXP-016A2.
# Route its unchanged simulation calls through this experiment's deadline and memory guard.
KEY = CFG['ordering']
ROLES = CFG['roles']
ARCHIVE = ref.REF
ARCHIVE_JOBS = [(f,n,r) for f,n in JOBS for r in ROLES]
STAT = ('roc_auc','pr_auc','f1','log_loss','brier')
DISCARDED = re.compile(r'discarded_value=([0-9.eE+-]+)')


def remaining():
    return CFG['budget_seconds'] - (time.time()-int((OUT/'start_epoch').read_text()))


def safety():
    if remaining()<=0:
        raise TimeoutError('EXP-016A3 production budget exhausted')
    m=mem()
    if m['MemAvailable']<m['MemTotal']*CFG['ram_reserve_fraction']:
        raise RuntimeError('25% physical RAM reserve breached')


direct016a2.safety = safety


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def atomic(path, write):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(f'{path.name}.{uuid4().hex}.partial')
    with temp.open('wb') as handle:
        write(handle)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)
    with directory_sync(path.parent):
        pass


from contextlib import contextmanager
@contextmanager
def directory_sync(path):
    fd=os.open(path,os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
        yield
    finally:
        os.close(fd)


def save_json(path, data):
    atomic(path,lambda h:h.write((json.dumps(data,indent=2,allow_nan=False)+'\n').encode()))


def save_csv(path, rows):
    table=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    atomic(path,lambda h:h.write(table.to_csv(index=False,float_format='%.17g').encode()))


def fingerprint(path):
    return sha(path)


def save_batch(path, arrays):
    atomic(path,lambda h:np.savez_compressed(h,**arrays))
    atomic(path.with_suffix('.sha256'),lambda h:h.write((sha(path)+'\n').encode()))


def checked_batch(path, signature, ids):
    checksum=path.with_suffix('.sha256')
    if not path.exists() and not checksum.exists():
        return None
    if not path.exists() or not checksum.exists() or checksum.read_text().strip()!=sha(path):
        audit=path.parent/'quarantine'/uuid4().hex
        audit.mkdir(parents=True)
        for source in (path,checksum):
            if source.exists():
                source.rename(audit/source.name)
        print(f'Quarantined unsealed or corrupt checkpoint {path.name}',flush=True)
        return None
    with np.load(path,allow_pickle=False) as data:
        contents={k:data[k] for k in data.files}
    assert contents['signature'].item()==signature,path
    np.testing.assert_array_equal(contents['ids'],ids)
    return contents


def values(x, obs, cached, start, stop, n):
    z,j=obs[:,1:n+1],obs[:,n+1:]
    l,r=np.asarray(src.edge_list(n)).T
    p=z[:,l]*z[:,r]
    return dict(X=x,Z=z,J=j,P=p,C=j-p,mean=obs[:,:1],
                **{k:cached[k][start:stop] for k in ('A','S','K') if k in cached})


def scores(feat, models):
    specs=ref.prod.designs(feat)
    return {k:(src.sigmoid(2*v[:,0].astype(np.float32)) if clf is None
               else clf.predict_proba(v if scaler is None else scaler.transform(v))[:,1])
            for k,(clf,scaler) in models.items() for v in [specs[k]]}


def load_cohort(f,n,role):
    data=old.load(f,n,role)
    d=ref.prod.root(f,n)
    x=data['X']; md=data['manifest']
    with np.load(d/f'{role}_observables.npz',allow_pickle=False) as file:
        cached={k:file[k] for k in file.files}
    np.testing.assert_array_equal(cached['X'],x)
    assert len(x)==2000 and md.patch_id.is_unique
    cuts=json.loads((d/'thresholds.json').read_text())
    models={k:ref.joblib.load(d/f'{k}.joblib') for k in cuts}
    archive=pd.read_csv(d/f'{role}.csv',float_precision='round_trip')
    assert set(archive.model)==set(cuts)
    targets={}
    for tag,cut in cuts.items():
        a=archive.loc[archive.model==tag].reset_index(drop=True)
        for attr in ('patch_id','scene_id','event_id','order'):
            np.testing.assert_array_equal(a[attr],md[attr])
        np.testing.assert_array_equal(a.y,data['y'])
        assert np.all(a.cutoff==cut)
        targets[tag]=(a.probability.to_numpy(),a.predicted.to_numpy(dtype=bool))
    paths=[d/f'{role}.csv',d/f'{role}_observables.npz',d/'thresholds.json',d/'step_1000.npz',
           old.source(f)/role/f'R{n}.npz',old.source(f)/role/'sample_manifest.csv',
           *[d/f'{tag}.joblib' for tag in cuts], A2/'direct016a2.py',A2/'production016a2.py',OUT/'config.json']
    sig=digest({str(p):sha(p) for p in paths})
    return data,cached,cuts,models,targets,sig


def simulator(n,method,logs=False):
    return ProfileSimulator(n,KEY,cap=None,cutoff=CFG['cutoffs'][method],logs=logs)


def simulate(sim,x,t):
    tick=perf_counter()
    q=[src.circuit(sim.n,xi,t) for xi in x]
    build=perf_counter()-tick
    obs,_,norm,spectrum,timing,_=sim.run(q,'direct')
    timing.update(logical_build_s=build,simulation_wall_s=perf_counter()-tick)
    assert np.isfinite(obs).all() and np.isfinite(norm).all()
    bonds=np.array([[len(b) for b in row] for row in spectrum])
    diagnostic=[]
    previous=''
    for item in sim.engine.last_metadata:
        text=str(item.get('MPS_log_data',''))
        prior=previous.removesuffix('}')
        delta=text[len(prior):] if prior and text.startswith(prior) else text
        discard=[float(v) for v in DISCARDED.findall(delta)]
        diagnostic.append([len(discard),max(discard,default=0.),sum(discard)])
        previous=text
    return obs,norm,bonds,timing,np.asarray(diagnostic)


def stats(error):
    error=np.abs(error)
    return dict(max=float(error.max()),mean=float(error.mean()),p95=float(np.quantile(error,.95)))


def metric(y,p,d):
    pr,rec,_=precision_recall_curve(y,p)
    return dict(roc_auc=float(roc_auc_score(y,p)),pr_auc=float(auc(rec,pr)),
                f1=float(f1_score(y,d,zero_division=0)),log_loss=float(log_loss(y,np.clip(p,1e-6,1-1e-6),labels=[0,1])),
                brier=float(brier_score_loss(y,p)))


def changed_pairs(y,p,q):
    # Examine the exact weak-order relation for rows whose midranks changed.
    delta=rankdata(p)-rankdata(q)
    if not np.any(delta) and np.array_equal(np.argsort(p,kind='stable'),np.argsort(q,kind='stable')):
        return 0,0,0,0
    changed,created,broken,mixed=0,0,0,0
    for start in range(0,len(p),128):
        i=np.arange(start,min(start+128,len(p)))
        mask=i[:,None]<np.arange(len(p))[None,:]
        a=np.sign(p[i,None]-p[None,:]); b=np.sign(q[i,None]-q[None,:])
        different=(a!=b)&mask
        changed+=int(different.sum())
        created+=int(((a==0)&different).sum())
        broken+=int(((b==0)&different).sum())
        mixed+=int((different&(y[i,None]!=y[None,:])).sum())
    return changed,created,broken,mixed


def compare(f,n,role,method,which,y,ids,cutoffs,obs,probs,reference,targets):
    group=dict(event=EVENTS[f],N=n,role=role,method=method,reference=which)
    numerical=[]
    for key in ('Z','J','P','C','mean'):
        numerical.append(dict(**group,quantity=key,**stats(obs[key]-reference[key])))
    metrics,decisions,ranks=[],[],[]
    for tag,p in probs.items():
        q,orig=targets[tag]; cut=cutoffs[tag]
        pred=p>=cut
        # NumPy's original float32 scalar comparison is intentional for M1.
        now,then=metric(y,p.astype(float),pred),metric(y,q,orig)
        delta={k:now[k]-then[k] for k in STAT}
        flip=np.flatnonzero(pred!=orig)
        numerical.append(dict(**group,quantity=tag,**stats(p.astype(float)-q)))
        metrics.append(dict(**group,model=tag,threshold=cut,rows=len(y),disagreements=len(flip),
                            disagreement_rate=len(flip)/len(y),**now,
                            **{f'{k}_reference':then[k] for k in STAT},**{f'{k}_delta':delta[k] for k in STAT}))
        for i in flip:
            decisions.append(dict(**group,model=tag,patch_id=str(ids[i]),y=int(y[i]),
                                  reference_probability=float(q[i]),probability=float(p[i]),threshold=cut,
                                  reference_margin=float(abs(q[i]-cut)),prediction=int(pred[i]),archived_decision=int(orig[i])))
        change,create,broken,mixed=changed_pairs(y,p.astype(float),q)
        if change:
            ranks.append(dict(**group,model=tag,changed_pairs=change,created_ties=create,broken_ties=broken,
                              cross_class_changed=mixed,rank_reversals=change-create-broken,**{f'{k}_delta':delta[k] for k in STAT}))
    return numerical,metrics,decisions,ranks


def cohort(task):
    f,n,role,mode=task
    d=OUT/mode/f'outer-{f:02d}'/f'R{n}'/role
    data,cached,cuts,models,targets,signature=load_cohort(f,n,role)
    signature=digest(dict(inputs=signature,method=mode))
    x=data['X']; ids=data['manifest'].patch_id.to_numpy(dtype=str); y=data['y']
    sim=simulator(n,mode,logs=mode=='adaptive')
    t=theta(f,n)
    observations,probabilities,norms,bonds,diagnostics,batch_times=[],[],[],[],[],[]
    restarted=0
    for start in range(0,len(x),CFG['batch_size']):
        safety()
        stop=min(len(x),start+CFG['batch_size'])
        path=d/'batches'/f'{start:04d}.npz'
        saved=checked_batch(path,signature,ids[start:stop])
        if saved is None:
            tick=perf_counter()
            matrix,norm,bond,timing,diag=simulate(sim,x[start:stop],t)
            pred=scores(values(x[start:stop],matrix,cached,start,stop,n),models)
            timing['end_to_end_s']=perf_counter()-tick
            saved=dict(signature=np.asarray(signature),ids=ids[start:stop],obs=matrix,
                       norms=norm,bonds=bond,diagnostics=diag,timing=np.asarray(json.dumps(timing)),**pred)
            save_batch(path,saved)
        else:
            restarted+=1
        observations.append(saved['obs'])
        probabilities.append({key:saved[key] for key in cuts})
        norms.append(saved['norms'])
        bonds.append(saved['bonds'])
        diagnostics.append(saved['diagnostics'])
        batch_times.append(dict(start=start,rows=stop-start,**json.loads(saved['timing'].item())))
        if stop%200==0:
            print(f'{mode} {EVENTS[f]} R{n} {role} {stop}/{len(x)}',flush=True)
    matrix=np.concatenate(observations)
    norm=np.concatenate(norms)
    pred={key:np.concatenate([r[key] for r in probabilities]) for key in cuts}
    assert all(np.isfinite(p).all() for p in pred.values())
    observable=values(x,matrix,cached,0,len(x),n)
    predictions={k:pred[k]>=cut for k,cut in cuts.items()}
    result=dict(ids=ids,y=y,obs=matrix,norms=norm,bonds=np.concatenate(bonds),
                diagnostics=np.concatenate(diagnostics),signature=np.asarray(signature),**pred,
                **{f'decision_{k}':v for k,v in predictions.items()})
    save_batch(d/'predictions.npz',result)
    save_csv(d/'batch_resources.csv',batch_times)
    output=compare(f,n,role,mode,'dense',y,ids,cuts,observable,pred,cached,targets)
    if mode=='adaptive':
        exact_path=OUT/'exact'/f'outer-{f:02d}'/f'R{n}'/role/'predictions.npz'
        baseline=checked_batch(exact_path,digest(dict(inputs=load_cohort(f,n,role)[-1],method='exact')),ids)
        assert baseline is not None
        exact_vals=values(x,baseline['obs'],cached,0,len(x),n)
        extra=compare(f,n,role,mode,'exact',y,ids,cuts,observable,pred,exact_vals,
                      {k:(baseline[k],baseline[f'decision_{k}']) for k in cuts})
        for a,b in zip(output,extra):
            a.extend(b)
    meta=dict(event=EVENTS[f],N=n,role=role,method=mode,count=len(x),norm_error=float(np.max(np.abs(norm-1))),
              resumed_batches=restarted,peak_worker_rss_kib=max(t['rss_kib'] for t in batch_times),
              bond_max=int(result['bonds'].max()),bond_median=float(np.median(result['bonds'])),
              bond_p95=float(np.quantile(result['bonds'],.95)),discard_count=int(result['diagnostics'][:,0].sum()),
              discard_max=float(result['diagnostics'][:,1].max()),batch_count=len(batch_times),
              **{k:sum(t[k] for t in batch_times) for k in
                 ('end_to_end_s','simulation_wall_s','controller_s','extract_s','compile_s','logical_build_s')})
    save_json(d/'audit.json',dict(numerical=output[0],metrics=output[1],decisions=output[2],ranks=output[3],resources=meta))
    print(f'{mode} {EVENTS[f]} R{n} {role} audit sealed',flush=True)
    return d/'audit.json'


def integrity():
    assert Path(sys.prefix).name=='region_quantum'
    assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='region-n-revision'
    inventory={}
    for root in (ARCHIVE, A2, ref.OUT):
        for line in (root/'SHA256SUMS').read_text().splitlines():
            h,name=line.split(maxsplit=1)
            p=root/name.lstrip('*')
            assert sha(p)==h,p
            inventory[str(p)]=h
    for p,h in json.loads((ARCHIVE/'input_sha256.json').read_text()).items():
        path=Path(p)
        if path.name in ('R8.npz','R16.npz','sample_manifest.csv','R8_scaler.npz','R16_scaler.npz') and 'K64' in path.parts:
            assert sha(path)==h,path
            inventory[p]=h
    save_json(OUT/'frozen_reference_hashes.json',inventory)


def probe(job):
    f,n,mode,repeats=job
    x,ids=train_inputs(f,n,CFG['batch_size'])
    # Use archived independent classical features so every frozen readout is timed.
    d=ref.prod.root(f,n)
    with np.load(d/'train_observables.npz',allow_pickle=False) as dat:
        cached={k:dat[k][ids] for k in ('A','S','K')}
    models={key:ref.joblib.load(d/f'{key}.joblib') for key in json.loads((d/'thresholds.json').read_text())}
    sim=simulator(n,mode,logs=mode=='adaptive')
    t=theta(f,n)
    simulate(sim,x[:1],t)
    out=[]
    for trial in range(repeats):
        start=perf_counter()
        m,_,b,info,disc=simulate(sim,x,t)
        scores(values(x,m,cached,0,len(x),n),models)
        end=perf_counter()-start
        out.append(dict(event=EVENTS[f],N=n,method=mode,rows=len(x),trial=trial,
                        e2e_s=end,median_bond=float(np.median(b)),max_bond=int(b.max()),
                        discards=int(disc[:,0].sum()),**info))
    return out


def recovery():
    rows=[]
    for n in NS:
        x,ids=train_inputs(2,n,1); t=theta(2,n)
        for mode in CFG['cutoffs']:
            a=simulate(simulator(n,mode),x,t)
            p=OUT/'recovery'/f'R{n}-{mode}.npz'
            d=dict(signature=np.asarray('training-only'),ids=ids.astype(str),obs=a[0],norm=a[1],bonds=a[2])
            save_batch(p,d)
            b=checked_batch(p,'training-only',ids.astype(str))
            c=simulate(simulator(n,mode),x,t)
            for key,v in zip(('obs','norm','bonds'),c):
                np.testing.assert_array_equal(b[key],v)
            rows.append(dict(N=n,method=mode,bitwise_equal=True,sha256=sha(p)))
    save_json(OUT/'recovery.json',rows)


def bench(label, modes, single=True):
    table=[]
    for mode in modes:
        for n in NS:
            if single:
                with ProcessPoolExecutor(max_workers=1) as pool:
                    table.extend(dict(workers=1,**r) for r in pool.submit(probe,(2,n,mode,3)).result())
            with ProcessPoolExecutor(max_workers=2) as pool:
                jobs=[(f,n,mode,2) for f in (2,3)]
                for rr in pool.map(probe,jobs):
                    table.extend(dict(workers=2,**r) for r in rr)
    save_csv(OUT/f'{label}_probes.csv',table)
    return pd.DataFrame(table)


def gate(mode, table):
    measured=table[(table.method==mode)&(table.workers==2)]
    estimates={str(n):float((measured.loc[measured.N==n,'e2e_s']/CFG['batch_size']).max()*12000/2) for n in NS}
    estimate=sum(estimates.values())
    margin=estimate*CFG['margin']+CFG['audit_reserve_seconds']
    available=mem()
    peak=int(measured.rss_kib.max())
    eligible=margin<remaining() and available['MemAvailable']-2*peak>=available['MemTotal']*.25
    result=dict(mode=mode,estimates_seconds=estimates,estimated_seconds=estimate,guarded_seconds=margin,
                remaining_seconds=remaining(),mem_kib=available,worker_probe_peak_kib=peak,eligible=bool(eligible))
    save_json(OUT/f'{mode}_gate.json',result)
    print(json.dumps(result),flush=True)
    return result


def phase(mode):
    tasks=[(*r,mode) for r in ARCHIVE_JOBS]
    complete=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        pending={pool.submit(cohort,job):job for job in tasks}
        try:
            for future in as_completed(pending):
                complete.append(future.result())
        except Exception:
            for p in pending:
                p.cancel()
            raise
    merged={k:[] for k in ('numerical','metrics','decisions','ranks','resources')}
    for p in sorted(complete):
        x=json.loads(p.read_text())
        for k,items in merged.items():
            items.extend(x[k] if isinstance(x[k],list) else [x[k]])
    for k,items in merged.items():
        if items:
            save_csv(OUT/f'{mode}_{k}.csv',items)
        else:
            save_csv(OUT/f'{mode}_{k}.csv',pd.DataFrame(columns=['event','N','role','method','reference','model','status']))
    return merged


def acceptance(r):
    obs={'Z','J','P','C','mean'}
    fails=[a for a in r['numerical'] if a['max']>CFG['observable_tolerance' if a['quantity'] in obs else 'probability_tolerance']]
    mf=[a for a in r['metrics'] if max(abs(a[f'{k}_delta']) for k in STAT)>CFG['metric_tolerance']]
    norm=[a for a in r['resources'] if a['norm_error']>CFG['observable_tolerance']]
    return dict(passed=not(fails or mf or norm), numerical_failures=fails,metric_failures=mf,
                norm_failures=norm,threshold_flips=len(r['decisions']),changed_ranking_groups=len(r['ranks']))


def screen(r):
    m=pd.DataFrame(r['metrics'])
    num=pd.DataFrame(r['numerical'])
    results=[]
    for refname in ('dense','exact'):
        for role in ROLES:
            for n in NS:
                for tag in ('M4','std-H8'):
                    s=m[(m.reference==refname)&(m.role==role)&(m.N==n)&(m.model==tag)]
                    assert len(s)==3
                    ds={k:float(s[f'{k}_delta'].mean()) for k in STAT}
                    worst=float(s.roc_auc_delta.min())
                    flip=float(s.disagreement_rate.max())
                    passes=(all(abs(ds[k])<=CFG['practical_macro_limits'][k] for k in STAT)
                            and worst>=-CFG['practical_worst_auc_loss'] and flip<=CFG['practical_decision_disagreement_rate'])
                    results.append(dict(reference=refname,role=role,N=n,model=tag,**ds,worst_event_roc_auc_delta=worst,
                                        worst_event_disagreement_rate=flip,passed=passes))
    save_csv(OUT/'adaptive_practical_screen.csv',results)
    num=num.loc[~num.quantity.isin(['Z','J','P','C','mean'])].copy()
    num['passed']=(num['mean']<=CFG['approximate_probability_mean'])&(num['max']<=CFG['approximate_probability_max'])
    save_csv(OUT/'adaptive_probability_screen.csv',num)


def run():
    integrity()
    if not (OUT/'recovery.json').exists():
        recovery()
    path=OUT/'preflight_probes.csv'
    pre=pd.read_csv(path) if path.exists() else bench('preflight',('exact','adaptive'))
    check=gate('exact',pre)
    if not check['eligible'] and not (OUT/'exact_acceptance.json').exists():
        return
    if (OUT/'exact_acceptance.json').exists():
        result=json.loads((OUT/'exact_acceptance.json').read_text())
    else:
        result=acceptance(phase('exact'))
        save_json(OUT/'exact_acceptance.json',result)
    if not result['passed']:
        print('Exact strict acceptance failed; adaptive replay stopped.',flush=True)
        return
    recheck_path=OUT/'adaptive_recheck_probes.csv'
    recheck=pd.read_csv(recheck_path) if recheck_path.exists() else bench('adaptive_recheck',('adaptive',),single=False)
    if gate('adaptive',recheck)['eligible']:
        screen(phase('adaptive'))


if __name__=='__main__':
    with (OUT/'production.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
