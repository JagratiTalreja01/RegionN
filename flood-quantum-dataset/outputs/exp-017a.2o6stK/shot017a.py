"""Frozen dense distributions, nested measurement prefixes, and atomic replay."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from uuid import uuid4

OUT=Path(__file__).resolve().parent
A3=OUT.parent/'exp-016a3.2nUFu4'
sys.path.insert(0,str(A3))
import replay016a3 as archive
from replay016a3 import np,pd,src,old,ref,theta,sha,mem,rss,perf_counter,atomic,save_json,save_csv
from sklearn.metrics import confusion_matrix

C=json.loads((OUT/'config.json').read_text())
SHOTS=np.array(C['shots'])
SEEDS=C['measurement_seeds']
HEADS=C['heads']
WIDTHS=C['widths']
FOLDS=[int(f) for f in C['folds']]
ROLES=C['roles']
CLOCK=OUT/'active_runtime.json'
METRICS=('roc_auc','pr_auc','f1','log_loss','brier','sensitivity','specificity')
start=time.monotonic()
prior=json.loads(CLOCK.read_text())['active_seconds'] if CLOCK.exists() else 0.


def active():
    return prior+time.monotonic()-start


def guard():
    if active()>=C['cumulative_budget_seconds']:
        raise TimeoutError('Two-hour active budget exceeded')
    m=mem()
    if m['MemAvailable']<C['ram_reserve']*m['MemTotal']:
        raise RuntimeError('Physical RAM reserve reached')
    return m


def ledger():
    save_json(CLOCK,dict(active_seconds=active(),wall_seconds=time.time()-int((OUT/'start_epoch').read_text())))


def np_file(path,**data):
    atomic(path,lambda h:np.savez(h,**data))
    atomic(path.with_suffix('.sha256'),lambda h:h.write((sha(path)+'\n').encode()))


def checked(path):
    s=path.with_suffix('.sha256')
    if not path.exists() and not s.exists():
        return False
    if not path.exists() or not s.exists() or s.read_text().strip()!=sha(path):
        audit=path.parent/'quarantine'/uuid4().hex
        audit.mkdir(parents=True)
        for p in (path,s):
            if p.exists():
                p.rename(audit/p.name)
        print(f'Preserved unsealed checkpoint {path}',flush=True)
        return False
    return True


def read_batch(path):
    assert checked(path),path
    with np.load(path,allow_pickle=False) as p:
        return {k:p[k] for k in p.files}


def signs_and_masks(n):
    masks=np.array([1<<q for q in range(n)]+[(1<<a)|(1<<b) for a,b in src.edge_list(n)])
    indices=np.arange(1<<n,dtype=np.int64)
    bit=np.column_stack([1-2*((indices>>q)&1) for q in range(n)]).astype(np.int8)
    joints=np.column_stack([bit[:,a]*bit[:,b] for a,b in src.edge_list(n)])
    return np.column_stack((bit,joints)),masks


def distribution(engine,x,params):
    s,_,_=engine.encode(x)
    state,_=engine.evolve(s,params)
    p=state.real**2+state.imag**2
    assert np.isfinite(p).all() and p.min()>=0
    err=float(np.abs(p.sum(axis=1)-1).max())
    assert err<=1e-10,err
    return p,err


def nested(p,sign,f,n,role,row):
    tick=perf_counter()
    cumulative=np.cumsum(p,dtype=np.float64)
    cumulative/=cumulative[-1]
    cumulative[-1]=1.
    draws=[]
    for seed in SEEDS:
        rng=np.random.default_rng(np.random.SeedSequence([17017,seed,f,n,C['role_codes'][role],row]))
        draws.append(np.searchsorted(cumulative,rng.random(int(SHOTS[-1])),side='right'))
    secs=perf_counter()-tick
    tick=perf_counter()
    totals=np.add.reduceat(sign[np.stack(draws)],np.r_[0,SHOTS[:-1]],axis=1,dtype=np.int32)
    return (totals.cumsum(axis=1)/SHOTS[None,:,None],secs,perf_counter()-tick,np.asarray(draws))


def walsh(p):
    v=p.copy()
    h=1
    while h<v.shape[1]:
        a=v.reshape(len(v),-1,h*2)
        l=a[:,:,:h].copy()
        r=a[:,:,h:].copy()
        a[:,:,:h]=l+r
        a[:,:,h:]=l-r
        h*=2
    return v


def grouped(x,n):
    z=x[...,:n]
    joint=x[...,n:]
    l,r=np.asarray(src.edge_list(n)).T
    product=z[...,l]*z[...,r]
    return {'Z':z,'ZZ':joint,'product':product,'connected':joint-product}


def frozen_predict(x,measured,models):
    n=x.shape[-1]
    a=grouped(measured,n)
    z,j,p,c=a.values()
    mean=z.mean(axis=-1,keepdims=True)
    designs=dict(M1=mean,M2=mean,M3=z,M4=np.concatenate((z,j),-1),M5=np.concatenate((z,p),-1),
                 M6=np.concatenate((z,c),-1))
    for label,g in [('H7',p),('H8',j)]:
        v=np.concatenate((np.broadcast_to(x[:,None,None,:],z.shape),z,g),-1)
        designs['std-'+label]=designs['raw-'+label]=v
    shape=mean.shape[:-1]
    result={}
    for tag in HEADS:
        clf,scaler=models[tag]
        v=designs[tag].reshape(-1,designs[tag].shape[-1])
        if clf is None:
            probability=src.sigmoid(2*v[:,0].astype(np.float32))
        else:
            probability=clf.predict_proba(v if scaler is None else scaler.transform(v))[:,1]
        result[tag]=probability.reshape(shape)
    return result


def freeze():
    assert Path(sys.prefix).name=='region_quantum'
    import subprocess
    assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='region-n-revision'
    records={}
    for manifest in (ref.REF/'SHA256SUMS',A3/'SHA256SUMS'):
        for line in manifest.read_text().splitlines():
            dg,name=line.split(maxsplit=1)
            path=manifest.parent/name.lstrip('*')
            if manifest.parent==A3 and not any(x in str(path) for x in ('exact_acceptance.json','config.json')):
                continue
            assert sha(path)==dg,path
            records[str(path)]=dg
    for f in FOLDS:
        for role in ['train',*ROLES]:
            base=old.source(f)/role
            for p in (base/'sample_manifest.csv',*[base/f'R{n}.npz' for n in WIDTHS]):
                expected=json.loads((ref.REF/'input_sha256.json').read_text())[str(p)]
                assert sha(p)==expected,p
                records[str(p)]=expected
        for n in WIDTHS:
            p=old.source(f)/f'R{n}_scaler.npz'
            expected=json.loads((ref.REF/'input_sha256.json').read_text())[str(p)]
            assert sha(p)==expected,p
            records[str(p)]=expected
    save_json(OUT/'frozen_sha256.json',records)
    save_json(OUT/'configuration_seal.json',{p:sha(OUT/p) for p in ['config.json','shot017a.py']})


def seal_check():
    for p,dg in json.loads((OUT/'configuration_seal.json').read_text()).items():
        assert sha(OUT/p)==dg,(p,'configuration changed')


def probe_train(job):
    f,n=job
    data=old.load(f,n,'train')
    eligible=np.flatnonzero(data['manifest'].historical_split=='train')
    idx=np.random.default_rng(17017+f).choice(eligible,C['batch'],replace=False)
    engine=src.Dense(n)
    sign,masks=signs_and_masks(n)
    models={tag:ref.joblib.load(ref.prod.root(f,n)/f'{tag}.joblib') for tag in HEADS}
    rows=[]
    analytic=[]
    for trial in range(2):
        begin=perf_counter()
        x=data['X'][idx]
        p,norm=distribution(engine,x,theta(f,n))
        observations=p@sign
        state_means=walsh(p)[:,masks]
        np.testing.assert_allclose(state_means,observations,atol=1e-10,rtol=0)
        expected=engine.infer(x,theta(f,n))[:,1:]
        np.testing.assert_allclose(observations,expected,atol=1e-8,rtol=0)
        results=[]
        for i,offset in enumerate(idx):
            sampled,_,_,draws=nested(p[i],sign,f,n,'train',int(offset))
            if i==0:
                for k,S in enumerate(SHOTS):
                    histogram=np.bincount(draws[0,:S],minlength=len(sign))
                    np.testing.assert_array_equal(histogram@sign/S,sampled[0,k])
                second=nested(p[i],sign,f,n,'train',int(offset))
                np.testing.assert_array_equal(draws,second[3])
                test=OUT/'tasks'/f'preflight_{f}_{n}_bits.npz'
                np_file(test,bits=draws,measurement=sampled)
                stored=read_batch(test)
                np.testing.assert_array_equal(stored['bits'],second[3])
                np.testing.assert_array_equal(stored['measurement'],second[0])
            results.append(sampled)
        a=np.asarray(results)
        frozen_predict(x,a,models)
        t=(1-observations**2).mean(axis=0)[None,:]/SHOTS[:,None]
        v=a.var(axis=1,ddof=1).mean(axis=0)
        ratio=float(v.sum()/t.sum())
        assert .65<=ratio<=1.35,ratio
        rows.append(dict(event=C['folds'][str(f)],N=n,trial=trial,rows=len(x),seconds=perf_counter()-begin,
                         norm_error=norm,max_observable_error=float(np.max(abs(observations-expected))),
                         aggregate_variance_ratio=ratio,peak_rss_kib=rss(),patch_ids=data['manifest'].patch_id.iloc[idx].tolist()))
        if trial==0:
            for k,S in enumerate(SHOTS):
                for name,sl in [('Z',slice(0,n)),('ZZ',slice(n,None))]:
                    analytic.append(dict(event=C['folds'][str(f)],N=n,shots=int(S),quantity=name,
                                         empirical=float(v[k,sl].mean()),theoretical=float(t[k,sl].mean())))
    return rows,analytic


def qiskit_checks():
    from qiskit import QuantumCircuit,transpile
    from qiskit.quantum_info import Statevector
    from qiskit_aer import AerSimulator
    results=[]
    for case in ('asymmetric_product','nonadjacent_bell','three_qubit_ghz'):
        q=QuantumCircuit(3)
        if case=='asymmetric_product':
            q.x(2)
            exp=np.array([1,1,-1,1,-1])
        elif case=='nonadjacent_bell':
            q.h(0);q.cx(0,2)
            exp=np.array([0,1,0,0,1])
        else:
            q.h(0);q.cx(0,1);q.cx(0,2)
            exp=np.array([0,0,0,1,1])
        ix=np.arange(8)
        z=np.column_stack([1-2*((ix>>i)&1) for i in range(3)])
        sign=np.column_stack((z,z[:,0]*z[:,1],z[:,0]*z[:,2]))
        q_exact=Statevector.from_instruction(q).probabilities()
        np.testing.assert_allclose(q_exact@sign,exp,atol=1e-12)
        q.measure_all()
        sim=AerSimulator(method='statevector',device='CPU',max_parallel_threads=1)
        res=sim.run(transpile(q,sim),shots=8192,seed_simulator=7,memory=True).result()
        counts=np.zeros(8,dtype=np.int64)
        for bits,number in res.get_counts().items():
            counts[int(bits,2)]=number
        decoded=np.asarray([int(bits,2) for bits in res.get_memory()])
        np.testing.assert_array_equal(sign[decoded].mean(0),counts@sign/8192)
        err=float(max(abs(counts@sign/8192-exp)))
        assert err<.05
        results.append(dict(case=case,shots=8192,max_measurement_difference=err,bitstring_histogram_equal=True))
    for n in WIDTHS:
        engine=src.Dense(n)
        x=old.load(2,n,'train')['X'][0:1]
        t=theta(2,n)
        p,_=distribution(engine,x,t)
        expected=Statevector.from_instruction(src.circuit(n,x[0],t)).probabilities()
        np.testing.assert_allclose(p[0],expected,atol=1e-10,rtol=0)
        results.append(dict(case=f'archived_E0_R{n}',max_distribution_difference=float(abs(p[0]-expected).max())))
    return results


def preflight():
    memory=guard()
    checks=qiskit_checks()
    rows,var=[],[]
    for n in WIDTHS:
        with ProcessPoolExecutor(max_workers=C['workers']) as pool:
            for r,v in pool.map(probe_train,[(f,n) for f in FOLDS[:2]]):
                rows.extend(r);var.extend(v)
    save_csv(OUT/'training_verification.csv',rows)
    save_csv(OUT/'training_variance.csv',var)
    save_json(OUT/'qiskit_verification.json',checks)
    t={str(n):max(r['seconds']/r['rows'] for r in rows if r['N']==n)*12000/C['workers'] for n in WIDTHS}
    projection=sum(t.values())
    guarded=projection*C['forecast_margin']+C['audit_reserve_s']
    eligibility=guarded<C['cumulative_budget_seconds']-active() and memory['MemAvailable']-2*max(r['peak_rss_kib'] for r in rows)>=memory['MemTotal']*.25
    g=dict(width_seconds=t,forecast_seconds=projection,guarded_seconds=guarded,eligible=eligibility,active_seconds=active(),ram=memory)
    save_json(OUT/'runtime_gate.json',g)
    print(g,flush=True)
    return g


def observation_audit(sampled,exact,n,cov):
    output=[]
    theor_diag=np.diag(cov)
    empirical=[]
    center=sampled-sampled.mean(axis=1,keepdims=True)
    for j,S in enumerate(SHOTS):
        block=center[:,:,j,:].reshape(-1,center.shape[-1])
        empirical.append(block.T@block/(len(exact)*(len(SEEDS)-1)))
    empirical=np.asarray(empirical)
    g=grouped(sampled,n)
    reference=grouped(exact,n)
    l,r=np.asarray(src.edge_list(n)).T
    for seed_index,seed in enumerate(SEEDS):
        for j,S in enumerate(SHOTS):
            for quantity in g:
                diff=g[quantity][:,seed_index,j]-reference[quantity]
                slice_=slice(0,n) if quantity=='Z' else slice(n,None)
                bias=float(cov[l,r].mean()/S) if quantity=='product' else float(-cov[l,r].mean()/S) if quantity=='connected' else 0.
                v_exp=float(theor_diag[slice_].mean()/S) if quantity in ('Z','ZZ') else None
                v_emp=float(np.diag(empirical[j])[slice_].mean()) if quantity in ('Z','ZZ') else None
                output.append(dict(seed=seed,shots=int(S),quantity=quantity,mae=float(abs(diff).mean()),
                                   max=float(abs(diff).max()),rmse=float(np.sqrt(np.mean(diff**2))),
                                   signed_bias=float(diff.mean()),theoretical_bias=bias,
                                   measurement_variance_theory=v_exp,measurement_variance_empirical=v_emp))
    return output,empirical


def details(y,p,decision):
    results=archive.metric(y,p.astype(float),decision)
    positives=y==1
    results['sensitivity']=float(np.mean(decision[positives]))
    results['specificity']=float(np.mean(~decision[~positives]))
    return results


def audit_predictions(y,p,targets,cuts):
    rows=[]
    for tag in HEADS:
        ref_p,ref_d=targets[tag]
        cut=cuts[tag]
        base=details(y,ref_p,ref_d)
        boundary=abs(ref_p-cut)<=C['probability_boundary']
        for j,seed in enumerate(SEEDS):
            for k,S in enumerate(SHOTS):
                a=p[tag][:,j,k]
                d=a>=cut
                flip=d!=ref_d
                err=abs(a.astype(float)-ref_p)
                new=details(y,a,d)
                quantiles=np.quantile(err,[.5,.9,.95,.99])
                rows.append(dict(model=tag,seed=seed,shots=int(S),threshold=cut,samples=len(y),
                                 disagreement_rate=float(flip.mean()),disagreements=int(flip.sum()),
                                 boundary_reference_count=int(boundary.sum()),boundary_disagreements=int((flip&boundary).sum()),
                                 outside_boundary_disagreements=int((flip&~boundary).sum()),
                                 near_float_only=int((flip&boundary&(err<=C['probability_boundary'])).sum()),
                                 probability_mae=float(err.mean()),probability_max=float(err.max()),
                                 **dict(zip(('probability_p50','probability_p90','probability_p95','probability_p99'),map(float,quantiles))),
                                 **new,**{x+'_exact':base[x] for x in METRICS},
                                 **{x+'_delta':new[x]-base[x] for x in METRICS}))
    return rows


def cohort(job):
    f,n,role=job
    if role=='evaluation':
        seal=json.loads((OUT/'calibration_seal.json').read_text())
        for p,dg in seal['hashes'].items():
            assert sha(OUT/p)==dg
    d=OUT/'tasks'/f'outer-{f:02d}'/f'R{n}'/role
    d.mkdir(parents=True,exist_ok=True)
    data,saved_exact,cuts,models,targets,old_sig=archive.load_cohort(f,n,role)
    sig=archive.digest(dict(source=old_sig,config=sha(OUT/'config.json'),code=sha(OUT/'shot017a.py')))
    ids=data['manifest'].patch_id.to_numpy(dtype=str)
    x=data['X']
    model=src.Dense(n)
    sign,masks=signs_and_masks(n)
    mix=np.bitwise_xor(masks[:,None],masks[None,:])
    exact=np.column_stack((saved_exact['Z'],saved_exact['J']))
    all_parts=[]
    for i in range(0,len(x),C['batch']):
        if (OUT/'PAUSE').exists():
            return None
        m=guard()
        j=min(len(x),i+C['batch'])
        pfile=d/f'{i:04d}_dist.npz'
        path=d/f'{i:04d}_measure.npz'
        if checked(path):
            assert checked(pfile)
            part=read_batch(path)
            assert part['signature'].item()==sig and part['distribution_sha256'].item()==pfile.with_suffix('.sha256').read_text().strip()
            np.testing.assert_array_equal(part['ids'],ids[i:j])
        else:
            disk0=perf_counter()
            generated=False
            if checked(pfile):
                stored=read_batch(pfile)
                assert stored['signature'].item()==sig
                np.testing.assert_array_equal(stored['ids'],ids[i:j])
                probs,norm=stored['probabilities'],float(stored['norm_error'])
                exact_s=float(stored['exact_seconds'])
            else:
                t=perf_counter()
                probs,norm=distribution(model,x[i:j],theta(f,n))
                exact_s=perf_counter()-t
                np_file(pfile,probabilities=probs,ids=ids[i:j],signature=np.asarray(sig),
                        norm_error=np.asarray(norm),exact_seconds=np.asarray(exact_s))
                generated=True
            cache_s=perf_counter()-disk0-(exact_s if generated else 0.)
            t=perf_counter()
            moments=walsh(probs)
            recovered=moments[:,masks]
            maxobs=float(abs(recovered-exact[i:j]).max())
            assert maxobs<=C['exact_observable_tolerance'],(job,i,maxobs)
            sums=moments[:,mix].sum(0)-recovered.T@recovered
            numerical_s=perf_counter()-t
            measured=[]
            sample_s=extract_s=0.
            for k,p in enumerate(probs):
                values,a,b,_=nested(p,sign,f,n,role,i+k)
                measured.append(values)
                sample_s+=a
                extract_s+=b
            measured=np.asarray(measured)
            tick=perf_counter()
            p=frozen_predict(x[i:j],measured,models)
            inference=perf_counter()-tick
            timing=dict(exact_generation_s=exact_s,sampling_s=sample_s,extraction_s=extract_s,
                        head_inference_s=inference,probability_cache_io_s=cache_s,moment_analysis_s=numerical_s,
                        norm_error=norm,observable_error=maxobs,rss_kib=rss(),available_ram_kib=m['MemAvailable'])
            part=dict(ids=ids[i:j],signature=np.asarray(sig),observables=measured,covariance_sum=sums,
                      distribution_sha256=np.asarray(pfile.with_suffix('.sha256').read_text().strip()),
                      timing=np.asarray(json.dumps(timing)),**p)
            np_file(path,**part)
        all_parts.append(part)
        if len(all_parts)%16==0:
            print(f'{role} {C["folds"][str(f)]} R{n}: {j}/{len(x)} sealed',flush=True)
    merged=np.concatenate([p['observables'] for p in all_parts])
    cov=sum(p['covariance_sum'] for p in all_parts)/len(x)
    p={tag:np.concatenate([a[tag] for a in all_parts]) for tag in HEADS}
    assert all(np.isfinite(v).all() for v in p.values())
    np_file(d/'predictions.npz',ids=ids,labels=data['y'],signature=np.asarray(sig),**p)
    obs,emp=observation_audit(merged,exact,n,cov)
    np_file(d/'shared_covariance.npz',theory=cov[None,:,:]/SHOTS[:,None,None],empirical=emp,
            shots=SHOTS,masks=masks,ordering=np.asarray([f'Z{q}' for q in range(n)]+[f'ZZ{a}-{b}' for a,b in src.edge_list(n)]))
    timing=[json.loads(p['timing'].item()) for p in all_parts]
    sum_keys=['exact_generation_s','sampling_s','extraction_s','head_inference_s','probability_cache_io_s','moment_analysis_s']
    resources=dict(rows=len(x),**{k:sum(z[k] for z in timing) for k in sum_keys},
                   peak_rss_kib=max(z['rss_kib'] for z in timing),
                   min_available_ram_kib=min(z['available_ram_kib'] for z in timing),
                   max_distribution_norm_error=max(z['norm_error'] for z in timing),
                   max_distribution_observable_error=max(z['observable_error'] for z in timing),
                   exact_cache_bytes=sum(p.stat().st_size for p in d.glob('*_dist.npz')))
    audit=dict(event=C['folds'][str(f)],N=n,role=role,
               metrics=audit_predictions(data['y'],p,targets,cuts),uncertainty=obs,resources=resources)
    save_json(d/'audit.json',audit)
    print(f'{role} {audit["event"]} R{n}: sealed audit',flush=True)
    return str(d/'audit.json')


def run_role(role):
    from concurrent.futures import wait,FIRST_COMPLETED
    tasks=[(f,n,role) for n in WIDTHS for f in FOLDS]
    files=[]
    with ProcessPoolExecutor(max_workers=C['workers']) as pool:
        remaining={pool.submit(cohort,j) for j in tasks}
        while remaining:
            done,remaining=wait(remaining,timeout=2,return_when=FIRST_COMPLETED)
            guard()
            for result in done:
                files.append(result.result())
            ledger()
    if any(p is None for p in files):
        return False
    rows={k:[] for k in ('metrics','uncertainty','resources')}
    for f in sorted(files):
        a=json.loads(Path(f).read_text())
        for k,collector in rows.items():
            for row in [a[k]] if k=='resources' else a[k]:
                collector.append(dict(event=a['event'],N=a['N'],role=role,**row))
    for k,data in rows.items():
        save_csv(OUT/f'{role}_{k}.csv',data)
    return True


def screen(role):
    df=pd.read_csv(OUT/f'{role}_metrics.csv')
    limits=C['limits']
    delta=[x+'_delta' for x in METRICS]
    primary=df.loc[df.model.isin(C['primary'])]
    rows=[]
    for (n,model,shot),s in primary.groupby(['N','model','shots']):
        assert len(s)==15
        event=s.groupby('event')[['roc_auc_delta','disagreement_rate']].mean()
        d=s[delta+['disagreement_rate']].mean().to_dict()
        worst=float(event.roc_auc_delta.min())
        checks={x:bool(d[x+'_delta']>=-limits[x] if x in ('roc_auc','pr_auc','f1') else d[x+'_delta']<=limits[x])
                for x in ('roc_auc','pr_auc','f1','log_loss','brier')}
        checks.update(worst_event_auc=worst>=-limits['worst_event_auc'],disagreement=d['disagreement_rate']<=limits['disagreement'])
        rows.append(dict(role=role,N=n,model=model,shots=shot,**d,worst_event_auc_delta=worst,
                         **{f'pass_{k}':v for k,v in checks.items()},passed=all(checks.values())))
    save_csv(OUT/f'{role}_screen.csv',rows)
    if role=='calibration':
        frame=pd.DataFrame(rows)
        selected={}
        for n in WIDTHS:
            group=frame.loc[frame.N==n].groupby('shots').passed.all()
            passing=group[group].index
            selected[str(n)]=int(min(passing)) if len(passing) else None
        return selected


def main():
    with (OUT/'production.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'configuration_seal.json').exists():
            freeze()
        seal_check()
        old_gate=OUT/'runtime_gate.json'
        result=json.loads(old_gate.read_text()) if old_gate.exists() else preflight()
        if not result['eligible']:
            ledger()
            print('Budget gate closed. No frozen replay started.',flush=True)
            return
        ledger()
        calibration_seal=OUT/'calibration_seal.json'
        if not calibration_seal.exists():
            if not run_role('calibration'):
                return
            selected=screen('calibration')
            files=['configuration_seal.json','config.json','calibration_metrics.csv','calibration_screen.csv']
            save_json(calibration_seal,dict(selection=selected,hashes={p:sha(OUT/p) for p in files},sealed_epoch=time.time()))
            print(f'Calibration selection sealed before evaluation: {selected}',flush=True)
        if not (OUT/'evaluation_screen.csv').exists():
            if not run_role('evaluation'):
                return
            screen('evaluation')
        ledger()


if __name__=='__main__':
    main()
