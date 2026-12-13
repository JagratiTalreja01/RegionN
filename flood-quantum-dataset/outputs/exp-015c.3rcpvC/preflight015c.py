"""Verify the two dense circuits and gate production on measured runtime and memory."""
from dense015c import *
from qiskit.quantum_info import Statevector
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import rankdata
import subprocess
import os

def save(key,rows):pd.DataFrame(rows).to_csv(OUT/f'{key}.csv',index=False)

def archive():
    assert Path(sys.prefix).name=='region_quantum'
    assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='region-n-revision'
    hashes={}
    for src in (old.DATA,B,OUT.parent/'exp-015b2.AwtSDk',OUT.parent/'exp-012b.KjAdip'):
        for line in (src/'SHA256SUMS').read_text().splitlines():
            h,path=line.split(maxsplit=1)
            if src==old.DATA and not any(k in path for k in ('K64','config.json','edges.csv','analytical_resources.csv')):continue
            if src.name.startswith('exp-015b2') and not ('consolidated' in path or 'config.json' in path or 'input_sha' in path):continue
            q=src/path.lstrip('*');assert sha(q)==h,q
            hashes[str(q)]=h
    for q in ('config.json','run.sh','dense015c.py','preflight015c.py'):hashes[str(OUT/q)]=sha(OUT/q)
    rows=[]
    hist=old.e.read(B/'consolidated.csv')
    for f in events:
        for n in (8,16):
            d=old.root(f,n)
            for role in ('train','calibration','evaluation'):
                v=old.load(f,n,role);target=old.load(f,8,role)
                for k in ('patch_id','scene_id','event_id','order'):
                    np.testing.assert_array_equal(v['manifest'][k],target['manifest'][k])
                np.testing.assert_array_equal(v['y'],target['y'])
                tr=old.load(f,n,'train')
                mu=tr['raw'].mean(0,dtype=float);sd=tr['raw'].std(0,dtype=float)
                np.testing.assert_array_equal(v['X'],((v['raw']-mu)/np.where(sd<1e-8,1.,sd)).astype(np.float32))
            for tag in ('C4','C6','A-M2','A-M3','A-M4','T1','T2'):
                from audit015 import independent_threshold,metrics,decisions
                clf=joblib.load(d/f'{tag}.joblib');co=np.load(d/'coefficients.npy')
                for role in ('calibration','evaluation'):
                    v=old.load(f,n,role)
                    stored=old.e.read(d/f'{role}.csv').query('model==@tag')
                    x=old.model_input(tag,v['X'],old.m.basis(v['X']),n,co)
                    pr,sc,_=old.predict(clf,x)
                    np.testing.assert_allclose(pr,stored.probability,atol=2e-12,rtol=0)
                    np.testing.assert_allclose(sc,stored.rank_score,atol=2e-12,rtol=0)
                    np.testing.assert_array_equal(stored.patch_id,v['manifest'].patch_id)
                    if role=='calibration':assert independent_threshold(v['y'],stored.probability.to_numpy())==stored.cutoff.iloc[0]
                    else:
                        m0=metrics(v['y'],stored.probability.to_numpy(),stored.rank_score.to_numpy())
                        for mode,cut in [('frozen',stored.cutoff.iloc[0]),('fixed',.5)]:
                            q=hist.query('fold==@f and N==@n and model==@tag and mode==@mode').iloc[0]
                            met={**m0,**decisions(v['y'],stored.probability.to_numpy()>=cut)}
                            for k,mv in met.items():
                                if k!='undefined':np.testing.assert_allclose(q[k],mv,atol=2e-12,rtol=0,equal_nan=True)
                rows.append(dict(event=events[f],N=n,model=tag,reused=True,archive=str(d), MLP_cap=tag=='C6' and clf.n_iter_==1000))
    (OUT/'input_sha256.json').write_text(json.dumps(hashes,indent=2))
    save('classical_verification',rows)
    print('Verified benchmark and all 42 classical reference checkpoints, thresholds and metric sets.',flush=True)

def numerical():
    tol=cfg['tolerance'];rng=np.random.default_rng(115)
    numerical=[];arch=[];eq=[]
    for n in (8,16):
        d=Dense(n);t0=init(n)
        actual=pd.read_csv(old.DATA/'edges.csv').query('N==@n').sort_values('order')
        np.testing.assert_array_equal(actual[['source','target']],d.edges)
        focal=old.load(2,n,'train')
        x=np.vstack([np.zeros(n),rng.normal(size=n),focal['X'][:3]]).astype(np.float32)
        t1=rng.uniform(-1,1,(3,n,3)).astype(np.float32)
        spec=circuit(n,x[0],t1);cnt=spec.count_ops()
        assert cnt.get('cx',0)==3*len(d.edges) and spec.size()==11*n+3*len(d.edges)
        arch.append(dict(N=n,edges=len(d.edges),gates=spec.size(),depth=spec.depth(),cx=cnt['cx'],single=11*n,
                         params=t0.size,Z=n,ZZ=len(d.edges),basis=1,state_bytes=16*2**n,batch256_bytes=256*16*2**n))
        (OUT/f'circuit_R{n}.txt').write_text(str(spec.draw(output='text',fold=-1)))
        save(f'edges_R{n}',[dict(order=i,control=p,target=q) for i,(p,q) in enumerate(d.edges)])
        for label,theta in [('init',t0),('nontrivial',t1)]:
            states=d.evolve(d.encode(x)[0],theta)[0]
            observ=d.observe(states)[0]
            for i,(row,sv) in enumerate(zip(x,states)):
                ref=Statevector.from_instruction(circuit(n,row,theta)).data
                probs=abs(ref)**2;ii=np.arange(len(probs))
                Z=np.array([np.sum(probs*(1-2*((ii>>j)&1))) for j in range(n)])
                J=np.array([np.sum(probs*(1-2*(((ii>>p)&1)^((ii>>q)&1)))) for p,q in d.edges])
                res=np.r_[Z.mean(),Z,J]
                p=np.array([Z[i]*Z[j] for i,j in d.edges])
                op=np.array([observ[i,1+l]*observ[i,1+r] for l,r in d.edges])
                errC=float(abs((J-p)-(observ[i,n+1:]-op)).max())
                aerr=float(abs(ref-sv).max());oerr=float(abs(res-observ[i]).max());norm=float(abs(np.vdot(sv,sv).real-1))
                assert aerr<=tol['state'] and oerr<=tol['observable'] and norm<=tol['normalization'] and errC<=tol['observable']
                numerical.append(dict(N=n,angles=label,row=i,state_error=aerr,observable_error=oerr,norm_error=norm,
                                      products_error=float(abs(p-op).max()),connected_error=errC))
            if n==8:
                original=old.p.model('E0');original.theta=theta
                np.testing.assert_array_equal(original.states(x),states)
        batches,draws=stream(n)
        np.testing.assert_array_equal(batches,np.load(B/'outer-02/R8/batches.npy'))
        np.savez(OUT/f'stream_R{n}.npz',batches=batches,deltas=draws,initial=t0)
        idx=batches[0];xr=focal['X'][idx];yr=focal['y'][idx]
        microstep=d.update(xr,yr,t0,draws[0],1,block=micro)
        whole=d.update(xr,yr,t0,draws[0],1,block=256)
        np.testing.assert_allclose(microstep[0],whole[0],atol=tol['probability'],rtol=0)
        assert abs(microstep[1]-whole[1])<=tol['objective']
        restart=OUT/f'restart_R{n}.npz';np.savez(restart,theta=microstep[0],step=1,next_draw=draws[1])
        idx=batches[1]
        with np.load(restart) as ck:q=d.update(focal['X'][idx],focal['y'][idx],ck['theta'],ck['next_draw'],2)
        direct=d.update(focal['X'][idx],focal['y'][idx],microstep[0],draws[1],2)
        np.testing.assert_array_equal(q[0],direct[0]);assert q[1:]==direct[1:]
        eq.append(dict(N=n,microbatch=micro,theta_error=float(abs(whole[0]-microstep[0]).max()),
                       objective_error=abs(whole[1]-microstep[1]),restart_exact=True))
    save('architecture',arch);save('numerical',numerical);save('microbatch_equivalence',eq)
    print('Numerical circuit, archived R8 bitwise state comparison, and restart checks passed.',flush=True)

def benchmark(spec):
    f,n,b,block,repeat=spec
    model=Dense(n);tr=old.load(f,n,'train')
    q=tr['X'][:b];y=tr['y'][:b];t=init(n);delta=np.ones_like(t)
    rows=[]
    for j in range(repeat+1):
        cpu=process_time();start=perf_counter()
        _,(a,e,v,ob)=model.batch(q,t)
        state_time=perf_counter()-start
        start=perf_counter()
        model.update(q,y,t,delta,1,block=block)
        step=perf_counter()-start
        clock=perf_counter()-start+state_time
        rows.append(dict(N=n,batch=b,block=block,trial=j,warmup=j==0,init_s=a,encoding_s=e,evolution_s=v,
                         observe_s=ob,full_evolution_observe_s=state_time,update_s=step,
                         rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                         raw_state_bytes=b*16*2**n,
                         threads=1,cpu_fraction=(process_time()-cpu)/clock))
    return rows

def runtime():
    options=cfg['execution'];trials=options['preflight_trials']
    rows=[]
    for n in (8,16):
        # Fresh workers give width- and batch-specific high water readings.
        for size in (1,8,16,32,64,128,256):
            with ProcessPoolExecutor(max_workers=1) as pool:
                q=pool.submit(benchmark,(2,n,size,size,trials)).result()
            rows+=q
            print(f'Benchmarked R{n}, batch {size}.',flush=True)
    parallel=[]
    for n in (8,16):
        for count in cfg['execution']['candidate_workers']:
            t=perf_counter()
            with ProcessPoolExecutor(max_workers=count) as pool:
                xs=list(pool.map(benchmark,[(f,n,256,micro,trials) for f in list(events)[:count]]))
            wall=perf_counter()-t
            for idx,tests in enumerate(xs):
                parallel.extend(dict(workers=count,worker_idx=idx,complete_probe_seconds=wall,**x) for x in tests)
    save('preflight_runtime',rows);save('preflight_parallel',parallel)
    with open('/proc/meminfo') as file:
        mem={k:int(x.split()[0]) for k,x in [l.split(':') for l in file if l.startswith(('MemTotal:','MemAvailable:'))]}
    proj=[]
    table=pd.DataFrame(parallel).query('not warmup')
    for count in cfg['execution']['candidate_workers']:
        g=table.query('workers==@count')
        # Parallel fit bottleneck, including train/cal/eval and bounded
        # training-only diagnostic inference, with an additional 25% guard.
        worst=g.groupby(['N','worker_idx']).update_s.median().groupby('N').max()
        forward=g.groupby(['N','worker_idx']).full_evolution_observe_s.median().groupby('N').max()
        batches=(8000+6*256+64)/256
        waves=int(np.ceil(3/count))
        estimated=float((1000*worst.sum()+batches*forward.sum())*waves*options['estimate_safety_multiplier'])
        rss=int(g.rss_kib.max())*count
        safe=estimated<=options['runtime_limit_seconds'] and mem['MemAvailable']-rss>=options['minimum_ram_headroom_fraction']*mem['MemTotal']
        proj.append(dict(workers=count,planned_phases=waves,estimated_total_s=estimated,projected_peak_rss_kib=rss,
                         available_kib=mem['MemAvailable'],total_kib=mem['MemTotal'],acceptable=safe,
                         R8_update_s=float(worst.loc[8]),R16_update_s=float(worst.loc[16])))
    save('runtime_gate',proj)
    eligible=[z for z in proj if z['acceptable']]
    result=dict(authorized=bool(eligible),options=proj,selected=min(eligible,key=lambda v:v['estimated_total_s']) if eligible else None)
    (OUT/'runtime_decision.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    assert all(q['num_threads']==1 for q in threadpool_info())
    {'archive':archive,'numerical':numerical,'runtime':runtime}[sys.argv[1]]()
