"""Profile verified simulators and screen truncation on frozen training rows."""
from direct016a2 import *
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from contextlib import nullcontext
from statistics import median

BATCHES = (1,4,8,16,32,64,128,256)
PRINCIPAL_ORDERS = ('row-major','reverse-cuthill-mckee')
MODES = ('reconstruct','native','direct')
CAPS = {8:(2,4,8,16),16:(2,4,8,16,32,64,128,256)}
CUTOFFS = (1e-10,1e-8,1e-6,1e-4)
FOLD = 2


class TimedAer(AerSimulator):
    """Measure Python method boundaries of installed Aer 0.18.4."""
    def _compile(self, *args, **kwargs):
        start=perf_counter()
        result=super()._compile(*args,**kwargs)
        self.compile_s=perf_counter()-start
        return result

    def _execute_circuits(self, *args, **kwargs):
        start=perf_counter()
        result=super()._execute_circuits(*args,**kwargs)
        self.controller_s=perf_counter()-start
        self.experiment_s=sum(item.get('time_taken',0.) for item in result['results'])
        self.last_metadata=[item.get('metadata',{}) for item in result['results']]
        return result

    def _format_results(self, *args, **kwargs):
        start=perf_counter()
        result=super()._format_results(*args,**kwargs)
        self.format_s=perf_counter()-start
        return result

    def stats(self):
        return {k:getattr(self,k) for k in ('compile_s','controller_s','experiment_s','format_s')}


class ProfileSimulator(Simulator):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.engine=TimedAer(**self.options)

    def circuit(self,q,mode):
        mapped=super().circuit(q,mode)
        if mode=='identity':
            mapped.append(SaveExpectationValue(Pauli('I'),label='identity'),[self.sites[0]])
        return mapped

    def run(self,*args,**kwargs):
        y,p,norm,spectra,meta,aux=super().run(*args,**kwargs)
        meta.update(self.engine.stats())
        meta['assembly_setup_residual_s']=max(0.,meta['aer_reported_s']-meta['compile_s']-meta['controller_s'])
        return y,p,norm,spectra,meta,aux


def train_inputs(f,n,b):
    indexes=row_ids(f,n,b)
    return old.load(f,n,'train')['X'][indexes],indexes


def write_csv(name,rows):
    dest=OUT/f'{name}.csv'
    tmp=dest.with_suffix('.partial')
    pd.DataFrame(rows).to_csv(tmp,index=False)
    tmp.replace(dest)


def profile(job):
    f,n,key,mode,b,repeats=job
    h,t=heads(f,n),theta(f,n)
    x,_=train_inputs(f,n,b)
    rows=[]
    for trial in range(repeats+1):
        begin=perf_counter()
        if mode=='dense':
            _,_,d=dense(f,n,x,t,h)
            info={k:d[k] for k in ('init_s','predict_s','rss_kib')}
            info.update(extract_s=d['extract_s'],evolution_encoding_s=d['evolution_snapshot_s'])
        else:
            s=perf_counter()
            sim=ProfileSimulator(n,key)
            signs=src.Dense(n).signs if mode=='reconstruct' else None
            init=perf_counter()-s
            s=perf_counter()
            q=[src.circuit(n,xi,t) for xi in x]
            logic=perf_counter()-s
            _,_,norm,_,info,_=sim.run(q,mode,x,h,f,signs)
            assert max(np.abs(norm-1)) <= TOL
            info.update(logical_build_s=logic,init_s=init)
        rows.append(dict(event=EVENTS[f],N=n,ordering=key,mode=mode,batch=b,trial=trial,
                         warmup=not trial,total_s=perf_counter()-begin,**info))
    return rows


def subset_reference(f,n):
    x,ix=train_inputs(f,n,2)
    t,h=theta(f,n),heads(f,n)
    q=[src.circuit(n,xi,t) for xi in x]
    return x,ix,h,q


def screen(job):
    f,n,cap,cutoff=job
    x,indices,h,q=subset_reference(f,n)
    ref,probs,_=dense(f,n,x,theta(f,n),h)
    sim=ProfileSimulator(n,PRINCIPAL_ORDERS[1],cap,cutoff,logs=True)
    start=perf_counter()
    y,p,norm,spectra,data,_=sim.run(q,'direct',x,h,f)
    data['total_s']=perf_counter()-start
    errors={k:np.abs(v-grouping(ref,n)[k]).ravel() for k,v in grouping(y,n).items()}
    errors['probability']=np.concatenate([np.abs(p[k]-probs[k]) for k in HEADS])
    stats={f'{key}_{name}':float(fn(values)) for key,values in errors.items()
           for name,fn in (('max',np.max),('mean',np.mean),('p95',lambda a:np.quantile(a,.95)))}
    maximum=max(stats[k] for k in ('Z_max','ZZ_max','product_max','connected_max','probability_max'))
    logs=[str(item.get('MPS_log_data','')) for item in sim.engine.last_metadata]
    return dict(event=EVENTS[f],N=n,cap=cap,cutoff=cutoff,indices=indices.tolist(),**data,**stats,
                max_norm_error=float(np.abs(norm-1).max()),
                max_bond=max(len(s) for spectrum in spectra for s in spectrum),
                median_bond=float(median(len(s) for spectrum in spectra for s in spectrum)),
                exact_reference_ok=maximum<=TOL if cap is None and cutoff==0 else None,
                high_fidelity=maximum<=1e-6,
                practical=stats['probability_mean']<=1e-4 and stats['probability_max']<=1e-3,
                spectra=[[np.asarray(b).tolist() for b in sample] for sample in spectra] if cap is None and cutoff==0 else [],
                log=logs)


def schmidt(rows):
    summaries, coefficients = [], []
    for r in rows:
        for idx,spectrum in zip(r['indices'],r['spectra']):
            for i,bond in enumerate(spectrum):
                singular=np.sort(np.asarray(bond))[::-1]
                mass=singular**2
                total=mass.sum()
                mass/=total
                cumulative=mass.cumsum()
                nonzero=mass[mass>0]
                entropy=-float(np.sum(nonzero*np.log2(nonzero)))
                base=dict(event=r['event'],N=r['N'],row=idx,ordering=PRINCIPAL_ORDERS[1],bond=i+1)
                summaries.append(dict(**base,stored=len(mass),nonzero_float=int(np.count_nonzero(singular)),
                                      rank_rel_1e_12=int(sum(singular>singular[0]*1e-12)),
                                      effective_rank=2**entropy,entropy_bits=entropy,raw_mass=float(total),
                                      **{f'mass_rank_{pct}':int(np.searchsorted(cumulative,pct/100000)+1)
                                         for pct in (99000,99900,99990,99999)}))
                coefficients.extend(dict(**base,rank=j+1,coefficient=float(s),mass=float(m),cumulative=float(c))
                                    for j,(s,m,c) in enumerate(zip(singular,mass,cumulative)))
    return summaries,coefficients


def collect_benchmark():
    return [r for p in sorted((OUT/'tasks').glob('bench_*.json')) for r in json.loads(p.read_text())]


def preflight_job(job):
    f,n,key,mode,b=job
    x,_=train_inputs(f,n,b)
    h,t=heads(f,n),theta(f,n)
    sim=ProfileSimulator(n,key)
    q=[src.circuit(n,xi,t) for xi in x]
    sim.run(q[:1],mode)
    start=perf_counter()
    _,_,norm,_,_,_=sim.run([src.circuit(n,xi,t) for xi in x],mode,x,h,f)
    assert np.max(np.abs(norm-1))<=TOL
    return dict(event=EVENTS[f],N=n,mode=mode,ordering=key,rows=b,seconds=perf_counter()-start,rss_kib=rss())


def forecast(rows):
    table=pd.DataFrame([r for r in rows if not r['warmup'] and r['batch']==4 and r['mode'] in ('native','direct')])
    winners=table.groupby(['N','mode','ordering']).total_s.median().reset_index()
    best=winners.loc[winners.groupby('N').total_s.idxmin()]
    selected={int(r.N):(r['ordering'],r['mode']) for _,r in best.iterrows()}
    def parallel():
        results=[]
        for n,(key,mode) in selected.items():
            with ProcessPoolExecutor(max_workers=2) as pool:
                results.extend(pool.map(preflight_job,[(f,n,key,mode,4) for f in (2,3)]))
        return results
    measured=task('parallel_forecast',parallel)
    write_csv('parallel_forecast',measured)
    estimates={n:12000*max(r['seconds']/r['rows'] for r in measured if r['N']==n)/2 for n in NS}
    bound=sum(estimates.values())*1.3
    save(OUT/'replay_gate.json',dict(method={n:list(v) for n,v in selected.items()},
         estimates_s=estimates,guarded_s=bound,remaining_s=remaining(),headroom=mem(),eligible=bound<remaining(),
         row_count_per_width=12000,workers=2,margin=1.3,scope='Runtime forecast; no held-out data used'))
    print('Replay forecast',bound,'remaining',remaining(),flush=True)


def suite():
    assert json.loads((OUT/'verification.json').read_text())['checks']==72
    with ProcessPoolExecutor(max_workers=1) as worker:
        def run_bench(n,key,mode,b):
            task(f'bench_{n}_{key}_{mode}_{b}',lambda:worker.submit(profile,(FOLD,n,key,mode,b,3)).result())
        for n,b in itertools.product(NS,(1,4)):
            run_bench(n,'row-major','dense',b)
            for key,mode in itertools.product(PRINCIPAL_ORDERS,(*MODES,'identity')):
                run_bench(n,key,mode,b)
        forecast(collect_benchmark())
    jobs=[(f,n,cap,cutoff) for f,n in JOBS
          for cap,cutoff in [(None,0), *[(cap,0) for cap in CAPS[n]], *[(None,c) for c in CUTOFFS]]]
    with ProcessPoolExecutor(max_workers=3,max_tasks_per_child=1) as pool:
        names={j:f'approx_{j[0]}_{j[1]}_{j[2]}_{j[3]}' for j in jobs}
        pending={j:pool.submit(screen,j) for j in jobs if not (OUT/'tasks'/f'{names[j]}.json').exists()}
        values=[task(names[j],lambda:pending[j].result()) for j in jobs]
    assert all(r['exact_reference_ok'] for r in values if r['cap'] is None and r['cutoff']==0)
    write_csv('approximation',[{k:v for k,v in r.items() if k not in ('spectra','log')} for r in values])
    a,b=schmidt(values)
    write_csv('schmidt_summary',a)
    write_csv('schmidt_coefficients',b)
    with ProcessPoolExecutor(max_workers=1) as worker:
        for n in NS:
            for b in BATCHES[2:]:
                run_bench(n,'row-major','dense',b)
                if n==8 or b<=16:
                    for key,mode in itertools.product(PRINCIPAL_ORDERS,MODES):
                        if n==16 and remaining()<1800:break
                        run_bench(n,key,mode,b)
    write_csv('timing',collect_benchmark())
    forecast(collect_benchmark())


if __name__=='__main__':
    with (OUT/'production.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        suite()
