"""Controlled timing, frozen prediction replay, and bounded cap diagnostics."""
from study016 import *
from time import sleep
from zipfile import ZipFile
from datetime import datetime

def commit(path,**items):
    temp=path.with_suffix('.partial.npz')
    np.savez_compressed(temp,**items);temp.replace(path)

def row_ids(f,n,b):
    return np.random.default_rng(CFG['benchmark']['row_seed']+f).choice(4000,b,replace=False)
def bench_unit(job):
    n,key,b,worker,part=job
    h=heads(2,n);t=theta(2,n);x=old.load(2,n,'train')['X'][row_ids(2,n,b)]
    if key!='dense':m=MPS(n,key)
    rows=[]
    for j in range(4 if not part else 2):
        st=perf_counter()
        _,_,d=dense(2,n,x,t,h) if key=='dense' else m.run(x,t,h)
        elapsed=perf_counter()-st
        bonds=d.pop('bonds');d.pop('mps_logs',None)
        rows.append(dict(N=n,ordering=key,batch=b,worker=worker,trial=j,warmup=j==0,elapsed_s=elapsed,
                         max_bond=max([max(y) for y in bonds],default=None),bond_values=json.dumps(bonds),**d))
    return rows

def benches():
    safe()
    rows=[];jobs=[(n,o,b,1,False) for n in NS for o in ('dense',*ORDERS) for b in CFG['benchmark']['batches']]
    for i,j in enumerate(jobs):
        path=OUT/'tasks'/f'bench_{i:03d}.json'
        if path.exists():results=json.loads(path.read_text())
        else:
            # A fresh worker yields a separate peak RSS reading for each batch/backend.
            with ProcessPoolExecutor(max_workers=1) as pool:results=pool.submit(bench_unit,j).result()
            save(path,results)
        rows.extend(results)
        print(f'Benchmark {i+1}/{len(jobs)}: R{j[0]} {j[1]} batch {j[2]}',flush=True)
    csv('benchmarks',rows)

def forecast():
    rows=[]
    for n in NS:
        for key in ('dense','row-major'):
            for nworker in (1,2):
                time0=perf_counter()
                with ProcessPoolExecutor(max_workers=nworker) as pool:
                    result=list(pool.map(bench_unit,[(n,key,16,w,True) for w in range(nworker)]))
                for r in result:rows.extend(dict(paired_workers=nworker,group_s=perf_counter()-time0,**item) for item in r)
    csv('parallel_preflight',rows)
    a=pd.DataFrame(rows);tw=a.query("ordering=='row-major' and paired_workers==2 and not warmup")
    # Use max concurrent throughput times and count 12k rows at each width.
    estimate=float(tw.groupby('N').elapsed_s.max().sum() * 12000/32*1.3)
    # Bound benchmark time by the largest observed R16/R8 per-sample rate.
    t1=a.query("ordering=='row-major' and paired_workers==1 and not warmup").groupby('N').elapsed_s.max()
    benchmark=float(sum(t1)*sum(CFG['benchmark']['batches'])*4*5/16*1.3)
    peak=int(a.rss_kib.max());m=mem();reserve=m['MemTotal']*.25
    gate=dict(replay_forecast_s=estimate,benchmark_forecast_s=benchmark,peak_probe_kib=peak,available_kib=m['MemAvailable'],
              ram_reserve_kib=reserve,allowed=estimate+benchmark<7200 and m['MemAvailable']-max(2048*1024,2*peak)>=reserve)
    save(OUT/'runtime_gate.json',gate)
    print(gate,flush=True)

def replay_role(job):
    f,n,role=job;safe()
    td=OUT/'tasks'/f'{f:02d}_R{n}_{role}';td.mkdir(exist_ok=True)
    d=old.load(f,n,role);x=d['X'];md=d['manifest']
    source=prod.root(f,n)
    with np.load(source/f'{role}_observables.npz') as w:
        ref=np.column_stack([w['mean'],w['Z'],w['J']])
        np.testing.assert_array_equal(w['X'],x)
    saved=old.e.read(source/f'{role}.csv')
    th=theta(f,n);heads0=heads(f,n);model=MPS(n,'row-major')
    fingerprints={str(q):sha(q) for q in [OUT/'config.json',source/'step_1000.npz',source/f'{role}_observables.npz',
                                            source/f'{role}.csv',source/'thresholds.json',old.source(f)/role/f'R{n}.npz',
                                            *[source/f'{k}.joblib' for k in HEADS]]}
    expected=hashlib.sha256(json.dumps(fingerprints,sort_keys=True).encode()).hexdigest()
    chunk=CFG['replay']['chunk']
    out=[];probs={k:[] for k in HEADS};resources=[]
    for i in range(0,len(x),chunk):
        pth=td/f'{i:04d}.npz';safe()
        part=x[i:i+chunk];ids=md.patch_id.iloc[i:i+chunk].to_numpy(dtype=str)
        if pth.exists():
            with ZipFile(pth) as z:assert z.testzip() is None,pth
            with np.load(pth,allow_pickle=False) as z:
                assert z['inputs'].item()==expected
                np.testing.assert_array_equal(z['patch_id'],ids)
                obs=z['obs'];pred={k:z[k] for k in HEADS};times=json.loads(z['timing'].item())
                direct=probability(f,n,part,obs,heads0)
                for k in HEADS:np.testing.assert_array_equal(direct[k],pred[k])
        else:
            obs,pred,raw=model.run(part,th,heads0,f);raw.pop('mps_logs')
            times=raw
            assert np.max(abs(obs-ref[i:i+chunk]))<=TOL['observable'],(f,n,role,i)
            commit(pth,inputs=expected,patch_id=ids,obs=obs,timing=json.dumps(times),**pred)
        assert np.max(abs(obs-ref[i:i+chunk]))<=TOL['observable']
        out.append(obs);resources.append(times)
        for k in HEADS:probs[k].append(pred[k])
        if i%320==0:print(f'{EVENTS[f]} R{n} {role}: {min(i+chunk,len(x))}/{len(x)} verified',flush=True)
    out=np.concatenate(out)
    report=[];dec=[];errs=[];predictions={}
    for k,o in grouping(out,n).items():
        diff=abs(o-grouping(ref,n)[k])
        assert diff.max()<=TOL['observable']
        errs.append(dict(event=EVENTS[f],N=n,role=role,quantity=k,maximum=float(diff.max()),mean=float(diff.mean())))
    for tag,v in probs.items():
        p=np.concatenate(v);q=saved[saved.model==tag];base=q.probability.to_numpy()
        np.testing.assert_array_equal(q.patch_id,md.patch_id);np.testing.assert_array_equal(q.y,d['y'])
        diff=abs(p-base);assert diff.max()<=TOL['probability']
        t=q.cutoff.iloc[0];assert t==json.loads((source/'thresholds.json').read_text())[tag]
        binary=p>=t;old_binary=q.predicted.to_numpy(bool)
        for i in np.flatnonzero(binary!=old_binary):dec.append(dict(event=EVENTS[f],N=n,role=role,model=tag,patch_id=md.patch_id.iloc[i],
                                    old_probability=base[i],mps_probability=p[i],cutoff=t,margin=abs(base[i]-t)))
        for variant,cutoff,ref_bin in [('frozen',t,old_binary),('fixed',.5,q.fixed.to_numpy(bool))]:
            proposed=p>=cutoff
            mps={**metrics(d['y'],p,p),**decisions(d['y'],proposed)}
            orig={**metrics(d['y'],base,base),**decisions(d['y'],ref_bin)}
            delta={j:float(mps[j]-orig[j]) for j in ('roc_auc','pr_auc','f1','log_loss','brier')}
            assert max(map(abs,delta.values()))<=TOL['metric'],(f,n,role,tag,variant,delta)
            report.append(dict(event=EVENTS[f],N=n,role=role,model=tag,variant=variant,
                               decision_disagreements=int((proposed!=ref_bin).sum()),
                               max_probability_error=float(diff.max()),mean_probability_error=float(diff.mean()),
                               **{f'{j}_mps':mps[j] for j in delta},**{f'{j}_archive':orig[j] for j in delta},
                               **{f'{j}_delta':v for j,v in delta.items()}))
        predictions[tag]=p;predictions[tag+'_archived_decisions']=old_binary
    dst=OUT/f'replay_{f:02d}_R{n}_{role}.npz'
    if not dst.exists():commit(dst,obs=out,patch_id=md.patch_id.to_numpy(dtype=str),**predictions)
    return report,errs,dec,dict(event=EVENTS[f],N=n,role=role,max_bond=max(max(max(x['bonds'])) for x in resources),
                               simulator_seconds=sum(x['evolution_snapshot_s'] for x in resources))
def replay():
    assert (OUT/'numerical.csv').exists() and json.loads((OUT/'runtime_gate.json').read_text())['allowed']
    groups=[(f,n,r) for f,n in JOBS for r in CFG['replay']['roles']]
    with ProcessPoolExecutor(max_workers=2) as pool:results=list(pool.map(replay_role,groups))
    for i,key in enumerate(('replay_metrics','replay_observables','threshold_disagreements','replay_resources')):
        rows=[z for r in results for z in (r[i] if i<3 else [r[i]])]
        if not rows and i==2:rows=pd.DataFrame(columns=['event','N','role','model','patch_id','old_probability','mps_probability','cutoff','margin'])
        csv(key,rows)
    save(OUT/'exact_acceptance.json',dict(passed=True,roles=len(groups),samples=len(groups)*2000))
def cap_task(job):
    f,n,cap=job
    h=heads(f,n);t=theta(f,n);x=old.load(f,n,'train')['X'][row_ids(f,n,4)]
    ref,pr,_=dense(f,n,x,t,h)
    m=MPS(n,'row-major',cap)
    m.run(x[:1],t,h,f)
    a,prob,run=m.run(x,t,h,f)
    out=dict(event=EVENTS[f],N=n,cap=cap if cap is not None else 'unrestricted',max_bond=max(map(max,run['bonds'])),
             max_probability_error=max(abs(prob[k]-pr[k]).max() for k in HEADS),**{k:v for k,v in run.items() if k not in ('bonds','mps_logs')})
    for k,v in grouping(a,n).items():
        err=abs(v-grouping(ref,n)[k]);out[k+'_max']=err.max();out[k+'_mean']=err.mean()
    return out,run['mps_logs']

def approximation():
    assert json.loads((OUT/'exact_acceptance.json').read_text())['passed']
    out=[]
    for f,n in JOBS:
        for cap in CFG['approximation']['caps']:
            path=OUT/'tasks'/f'cap_{f}_{n}_{cap}.json'
            if path.exists():row=json.loads(path.read_text())['result']
            else:
                with ProcessPoolExecutor(max_workers=1) as pool:row,logs=pool.submit(cap_task,(f,n,cap)).result()
                save(path,dict(result=row,logs=logs))
            out.append(row)
    csv('approximation',out)

if __name__=='__main__':
    (OUT/'tasks').mkdir(exist_ok=True)
    {'bench':benches,'forecast':forecast,'replay':replay,'approx':approximation}[sys.argv[1]]()
