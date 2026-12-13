"""Controlled channel analysis with frozen classifiers and bounded simulator kernels."""
from pathlib import Path
import os,sys,time,json,fcntl,subprocess
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED

OUT=Path(__file__).resolve().parent
A2=OUT.parent/'exp-017a2.5lE7gv'
A3=OUT.parent/'exp-017a3.uY3vLy'
sys.path.insert(0,str(A2))
import audit017a2 as frozen
from audit017a2 import a,np,pd,mem,rss,sha,save_csv,save_json,src,old,theta,ref
from scipy.special import expit
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix,Statevector,average_gate_fidelity
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel,depolarizing_error

CFG=json.loads((OUT/'config.json').read_text())
LEVELS=CFG['levels']
SHOTS=np.asarray(CFG['shots'])
SI=[int(np.flatnonzero(a.SHOTS==s)[0]) for s in SHOTS]
NMAX=int(SHOTS[-1])
WIDTHS=a.WIDTHS
FOLDS=a.FOLDS
ROLES=a.ROLES
EVENT=a.C['folds']
CLOCK=OUT/'active_runtime.json'
start=time.monotonic()
prior=json.loads(CLOCK.read_text())['active_seconds'] if CLOCK.exists() else 0
METRIC=('roc_auc','pr_auc','f1','log_loss','brier','sensitivity','specificity')
A3HASH={p.removeprefix('./'):h for h,p in (l.split(maxsplit=1) for l in (A3/'SHA256SUMS').read_text().splitlines())}


def active():
    return prior+time.monotonic()-start


def guard():
    if active()>=CFG['budget_s']-CFG['report_reserve_s']:
        raise TimeoutError('Report reserve reached.')
    if (OUT/'PAUSE').exists():
        raise InterruptedError('Paused at a sealed task boundary.')
    m=mem()
    if m['MemAvailable']<m['MemTotal']*CFG['ram_reserve']:
        raise RuntimeError('RAM reserve reached.')
    return m


def ledger():
    save_json(CLOCK,dict(active_seconds=active(),wall_seconds=time.time()-int((OUT/'start_epoch').read_text())))


def a3check(p):
    frozen.verify(p,A3,A3HASH)
    return p


def noiseflag(condition,level):
    p1,p2,e=LEVELS[level]
    return (p1 if condition in ('N2','N4') else 0.,p2 if condition in ('N3','N4') else 0.,
            e if condition in ('N1','N4') else 0.)


def gate_sim(method,p1,p2):
    noise=NoiseModel()
    if p1:
        noise.add_all_qubit_quantum_error(depolarizing_error(p1,1),CFG['gate_attachments']['one'])
    if p2:
        noise.add_all_qubit_quantum_error(depolarizing_error(p2,2),CFG['gate_attachments']['two'])
    return AerSimulator(method=method,device='CPU',noise_model=noise,max_parallel_threads=1,max_parallel_shots=1,
                        max_parallel_experiments=1,fusion_enable=False)


def circuit(n,x,t,pershot=False):
    q=src.circuit(n,x,t)
    q.save_probabilities(pershot=pershot)
    return q


def density(n,sim,x,t):
    assert n==8,'Region16 density matrices are prohibited'
    t0=time.perf_counter()
    circs=[circuit(n,xi,t) for xi in x]
    result=sim.run(circs,shots=1,seed_simulator=7).result()
    assert result.success,result.status
    p=np.stack([result.data(i)['probabilities'] for i in range(len(x))])
    assert float(np.min(p))>=-1e-12 and np.max(abs(p.sum(1)-1))<1e-10
    return np.maximum(p,0),time.perf_counter()-t0


def conditional_moments(p,masks,probability_flip,n):
    moments=a.walsh(p)
    xor=masks[:,None]^masks[None,:]
    decay=(1-2*probability_flip)
    pow0=np.array([int(v).bit_count() for v in masks])
    powx=np.array([[int(v).bit_count() for v in row] for row in xor])
    mu=moments[:,masks]*decay**pow0
    sig=moments[:,xor]*decay**powx-mu[:,:,None]*mu[:,None,:]
    return mu,sig


def mask_cdf(n,e):
    # Fixed Hamming-weight ordering gives a common uniform coupling across levels.
    ids=np.arange(1<<n,dtype=np.uint32)
    weight=np.array([int(i).bit_count() for i in ids])
    order=np.argsort(weight,kind='stable')
    p=e**weight[order]*(1-e)**(n-weight[order])
    cdf=np.cumsum(p)
    cdf/=cdf[-1]
    cdf[-1]=1
    return cdf,ids[order]


def uniforms(f,n,role,row):
    ideal=[]; flip=[]
    for seed in CFG['seeds']:
        rng=np.random.default_rng(np.random.SeedSequence([17017,seed,f,n,a.C['role_codes'][role],int(row)]))
        ideal.append(rng.random(NMAX))
        irng=np.random.default_rng(np.random.SeedSequence([CFG['noise_rng_namespace'],seed,f,n,a.C['role_codes'][role],int(row)]))
        flip.append(irng.random(NMAX))
    return np.array(ideal),np.array(flip)


def draw(p,u):
    cdf=np.cumsum(p)
    cdf/=cdf[-1]
    cdf[-1]=1.
    return np.searchsorted(cdf,u,side='right')


def flipped(bits,v,prepared):
    cdf, order=prepared
    return np.bitwise_xor(bits,order[np.searchsorted(cdf,v,side='right')])


def observables(bit,sign):
    totals=np.add.reduceat(sign[bit],np.r_[0,SHOTS[:-1]],axis=1,dtype=np.int32)
    return totals.cumsum(axis=1)/SHOTS[None,:,None]


def verify_channels():
    rows=[]
    for level,(p1,p2,e) in LEVELS.items():
        for k,p in [(1,p1),(2,p2)]:
            error=depolarizing_error(p,k)
            q=4**k
            np.testing.assert_allclose(sorted(error.probabilities),[p/q]*(q-1)+[1-p*(q-1)/q],atol=1e-15)
            inf=1-average_gate_fidelity(error.to_quantumchannel())
            assert abs(inf-p*(1-1/(2**k)))<1e-12
            dm=DensityMatrix.from_int(0,2**k).evolve(error.to_quantumchannel())
            expected=np.eye(2**k)*p/2**k
            expected[0,0]+=1-p
            np.testing.assert_allclose(dm.data,expected,atol=1e-12)
            rows.append(dict(level=level,qubits=k,channel_parameter=p,average_gate_infidelity=inf,
                             nonidentity_probability=p*(1-1/q),readout_flip=e))
    save_csv(OUT/'channel_semantics.csv',rows)
    state=QuantumCircuit(3)
    state.ry(.47,0); state.h(2); state.cx(2,1)
    p=Statevector.from_instruction(state).probabilities()
    xor=np.arange(8)[:,None]^np.arange(8)[None,:]
    z=np.column_stack([1-2*((np.arange(8)>>q)&1) for q in range(3)])
    sign=np.column_stack((z,z[:,0]*z[:,2],z[:,1]*z[:,2]))
    masks=np.array([1,2,4,5,6])
    test=[]
    for level,(_,_,e) in LEVELS.items():
        w=np.vectorize(int.bit_count,otypes=[int])(xor.astype(object))
        moved=(e**w*(1-e)**(3-w))@p
        direct=moved@sign
        theory,sigma=conditional_moments(p[None,:],masks,e,3)
        cov=(sign.T*moved)@sign-direct[:,None]*direct[None,:]
        err=max(float(abs(theory[0]-direct).max()),float(abs(cov-sigma[0]).max()))
        assert err<1e-12
        test.append(dict(level=level,max_attenuation_and_covariance_error=err))
    save_csv(OUT/'analytical_readout_verification.csv',test)
    sim=AerSimulator()
    save_json(OUT/'simulator_methods.json',dict(methods=list(sim.available_methods()),devices=list(sim.available_devices()),
                  chosen_region8='density_matrix',bounded_trajectory='statevector',region16_density_bytes=16*2**32))


def training_positions(f,n,count):
    d=old.load(f,n,'train')
    candidate=np.flatnonzero(d['manifest'].historical_split=='train')
    idx=np.random.default_rng(17161+f).choice(candidate,count,replace=False)
    return d,idx


def traj_pass(n,x,t,condition,level,recovery=False):
    sign,masks=a.signs_and_masks(n)
    gate1,gate2,e=noiseflag(condition,level)
    state=gate_sim('statevector',gate1,gate2)
    circ=circuit(n,x,t,pershot=True)
    seed_group=np.random.SeedSequence([17171,n,list(LEVELS).index(level),int(condition[1])])
    seeds=seed_group.generate_state(64)
    pref=[]; times=[]; forms=[]
    refmu=None
    if n==8:
        p,_=density(n,gate_sim('density_matrix',gate1,gate2),x[None,:],t)
        refmu=conditional_moments(p,masks,e,n)[0][0]
    limits=CFG['stochastic_convergence']
    scale=(1-2*e)**np.array([int(k).bit_count() for k in masks])
    def native(i,K):
        result=state.run(circ,shots=K,seed_simulator=int(seeds[i])).result()
        assert result.success
        probs=np.asarray(result.data()['probabilities'])
        assert probs.shape==(K,len(sign)),probs.shape
        assert np.max(abs(probs.sum(1)-1))<1e-10
        return (probs@sign)*scale
    tick=time.perf_counter()
    for k in range(0,max(limits['counts']),limits['chunk']):
        guard()
        before=time.perf_counter()
        x0=native(k//limits['chunk'],limits['chunk'])
        times.append(time.perf_counter()-before)
        pref.extend(x0)
        if k==0 and recovery:
            np.testing.assert_array_equal(x0,native(0,limits['chunk']))
        if len(pref) not in limits['counts']:
            continue
        drawn=np.asarray(pref)
        mu=drawn.mean(0)
        se=drawn.std(0,ddof=1)/np.sqrt(len(mu)*0+len(drawn))
        alpha,omega=np.array_split(drawn,2)
        se_split=np.sqrt(alpha.var(0,ddof=1)/len(alpha)+omega.var(0,ddof=1)/len(omega))
        diff=abs(alpha.mean(0)-omega.mean(0))
        close_ref=True if refmu is None else bool(np.all(abs(mu-refmu)<=limits['absolute_slack']+limits['standard_error_multiplier']*se))
        stable=bool(se.max()<=limits['max_standard_error'] and np.all(diff<=limits['absolute_slack']+limits['standard_error_multiplier']*se_split) and close_ref)
        forms.append(dict(trajectories=len(drawn),maximum_mc_se=float(se.max()),maximum_half_difference=float(diff.max()),
                          independent_density_max_error=float(abs(mu-refmu).max()) if refmu is not None else None,passed=stable))
        if stable:
            break
    return dict(status='complete',N=n,condition=condition,level=level,trajectories=len(pref),measurement_shots=0,
                verification=formats_safe(forms),converged=forms[-1]['passed'],
                mean_time_per_trajectory=sum(times)/len(pref),elapsed_s=time.perf_counter()-tick,peak_rss_kib=rss(),
                deterministic_check=recovery)


def formats_safe(value):
    return value


def trajectory_cli(n,condition,level,path):
    f=2
    d,ids=training_positions(f,n,1)
    x=d['X'][ids[0]]
    item=traj_pass(n,x,theta(f,n),condition,level,recovery=(condition=='N4' and level=='moderate'))
    item['patch_id']=d['manifest'].patch_id.iloc[int(ids[0])]
    save_json(path,item)


def preflight():
    verify_channels()
    probes=[]
    for condition in ('N2','N3','N4'):
        for n in WIDTHS:
            for level in LEVELS:
                p=OUT/'tasks'/f'preflight_{condition}_{n}_{level}.json'
                if p.exists():
                    r=json.loads(p.read_text())
                else:
                    before=time.perf_counter()
                    guard()
                    try:
                        with p.with_suffix('.log').open('a') as h:
                            status=subprocess.run([sys.executable,'-B',__file__,'trajectory',str(n),condition,level,str(p)],
                                                   stdout=h,stderr=subprocess.STDOUT,timeout=CFG['stochastic_convergence']['timeout_s'])
                        if status.returncode:
                            r=dict(status='worker_error',N=n,condition=condition,level=level,elapsed_s=time.perf_counter()-before)
                        else:
                            r=json.loads(p.read_text())
                    except subprocess.TimeoutExpired:
                        r=dict(status='timeout',N=n,condition=condition,level=level,elapsed_s=time.perf_counter()-before)
                    if not p.exists():
                        save_json(p,r)
                probes.append(r)
                ledger()
                print(f'Preflight R{n} {condition} {level}: {r["status"]}, {r.get("trajectories",0)} trajectories',flush=True)
    timing=[]; ro=[]
    for n in WIDTHS:
        d,idx=training_positions(2,n,CFG['batch'])
        x=d['X'][idx]
        t=theta(2,n)
        p,_=a.distribution(src.Dense(n),x,t)
        sign,masks=a.signs_and_masks(n)
        ideal_sim=gate_sim('statevector',0,0)
        res=ideal_sim.run(circuit(n,x[0],t),shots=1,seed_simulator=7).result()
        zero=np.asarray(res.data()['probabilities'])
        zero_err=float(abs(zero-p[0]).max())
        assert zero_err<1e-10
        cd={k:mask_cdf(n,v[2]) for k,v in LEVELS.items()}
        begin=time.perf_counter()
        r=[]
        for i,offset in enumerate(idx):
            u,v=uniforms(2,n,'train',offset)
            bits=draw(p[i],u)
            for k in LEVELS:
                r.append(observables(flipped(bits,v,cd[k]),sign))
        again=observables(flipped(draw(p[0],uniforms(2,n,'train',idx[0])[0]),uniforms(2,n,'train',idx[0])[1],cd['low']),sign)
        np.testing.assert_array_equal(r[0],again)
        ro.append(dict(N=n,readout_batch_s=time.perf_counter()-begin,rows=len(x),zero_noise_probability_error=zero_err,
                       deterministic_readout=True,peak_rss_kib=rss(),training_patch_ids=d['manifest'].patch_id.iloc[idx].tolist()))
        if n==8:
            zero2,sec=density(n,gate_sim('density_matrix',0,0),x,t)
            assert np.max(abs(zero2-p))<1e-10
            for condition in ('N2','N3','N4'):
                for level in LEVELS:
                    g1,g2,e=noiseflag(condition,level)
                    _,sec=density(n,gate_sim('density_matrix',g1,g2),x,t)
                    timing.append(dict(condition=condition,level=level,seconds=sec,rows=len(x),peak_rss_kib=rss()))
    # Estimate both workload tiers from training-only probes with two worker slots.
    readout_forecast=sum(r['readout_batch_s']/r['rows']*12000/CFG['workers'] for r in ro)
    density_rate=sum(r['seconds']/r['rows'] for r in timing)
    # Include sampling and checkpoint overhead conservatively for all nine gate conditions.
    gate_rate=density_rate+3*ro[0]['readout_batch_s']/ro[0]['rows']
    r16=[p['mean_time_per_trajectory'] for p in probes if p['N']==16 and p['status']=='complete']
    r16_floor=min(r16)*8192*256*6*9/CFG['workers'] if r16 else None
    estimate_full=(readout_forecast+gate_rate*12000/CFG['workers'])*CFG['forecast_multiplier']+CFG['report_reserve_s']
    estimate_subset=(readout_forecast+gate_rate*1536/CFG['workers'])*CFG['forecast_multiplier']+CFG['report_reserve_s']
    available=CFG['budget_s']-active()
    gate_size=2000 if estimate_full<available else 256 if estimate_subset<available else 0
    readout_ok=readout_forecast*CFG['forecast_multiplier']+CFG['report_reserve_s']<available
    checks=any(p['N']==8 and p.get('converged',False) and p['condition']=='N4' for p in probes)
    if not checks:
        # Analytic channel checks and noiseless density agreement are independent of the stochastic convergence.
        print('Region8 combined trajectory checks did not converge. Exact density is the predictive method.',flush=True)
    save_csv(OUT/'density_preflight.csv',timing)
    save_json(OUT/'training_preflight.json',dict(trajectories=probes,readout=ro,forecast_readout_seconds=readout_forecast,
                 guarded_full_r8_seconds=estimate_full,guarded_subset_r8_seconds=estimate_subset,r8_gate_rows_per_role=gate_size,
                 readout_allowed=readout_ok,r16_8192_gate_subset_optimistic_seconds=r16_floor,
                 r16_gate_predictive_allowed=False,decision_time_active_seconds=active()))
    print(f'Frozen preflight gate: R8 gate rows per fold/role {gate_size}, R16 predictive gate deferred.',flush=True)

if __name__=='__main__' and len(sys.argv)>1:
    if sys.argv[1]=='trajectory':
        trajectory_cli(int(sys.argv[2]),sys.argv[3],sys.argv[4],Path(sys.argv[5]))
    elif sys.argv[1]=='preflight':
        with (OUT/'production.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            preflight()
            ledger()
