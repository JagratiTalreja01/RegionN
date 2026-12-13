"""Sequential E0 fit and global threshold seal."""
from dense015c import *
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from sklearn.preprocessing import StandardScaler
import os
import warnings
from datetime import datetime

TOL=cfg['tolerance']
H=cfg['hybrid']
MQ=cfg['readouts']
ARCHIVE=old.ref.e.readout
FIT_SETTINGS=ARCHIVE.SETTINGS
JOBS=[(f,n) for n in (8,16) for f in events]

def root(f,n):return OUT/f'outer-{f:02d}'/f'R{n}'

def jsonout(path,payload):
    if path.exists():raise FileExistsError(path)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)

def npz(path,**kw):
    if path.exists():raise FileExistsError(path)
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,**kw);tmp.replace(path)

def save_state(path,theta,step,hist,clock,stream_hash):
    npz(path,theta=theta,step=step,history=json.dumps(hist,allow_nan=False),elapsed=clock,
        stream_position=step,stream_hash=stream_hash,optimizer_states=512*step)

def mechanism(model,x,theta):
    # Use a fixed small training set, not the held-out data.
    from scipy.linalg import svdvals
    states=model.evolve(model.encode(x)[0],theta)[0]
    values=model.observe(states)[0];n=model.n;a,b=cfg['region_grids'][str(n)]
    subsets=[(f'q{i}',[i]) for i in range(n)]
    subsets.extend([('row_half',list(range(n//2))),('column_half',[r*b+c for r in range(a) for c in range(b//2)])])
    ent=[]
    for name,indices in subsets:
        bits=[n-1-i for i in sorted(indices,reverse=True)]
        rest=[i for i in range(n) if i not in bits]
        resh=states.reshape(len(states),*([2]*n)).transpose(0,*[i+1 for i in bits+rest]).reshape(len(states),2**len(bits),-1)
        for i,w in enumerate(resh):
            vals=svdvals(w)**2
            vals=vals[vals>1e-12]
            result=float(-np.sum(vals*np.log2(vals)))
            ent.append(dict(partition=name,row=i,qubits=len(bits),entropy_bits=result,max_bits=min(len(bits),n-len(bits)),
                            entropy_normalized=result/min(len(bits),n-len(bits))))
    return values,pd.DataFrame(ent)

def columns(v,d,obs,f,n):
    x=v['X'];z=obs[:,1:n+1];j=obs[:,n+1:];l,r=np.asarray(d.edges).T;p=z[:,l]*z[:,r];c=j-p
    np.testing.assert_allclose(j,p+c,atol=TOL['observable'],rtol=0)
    classical=old.root(f,n);axis=np.load(classical/'coefficients.npy')
    ar=old.zvalues(old.m.basis(x),axis,n)
    clf=joblib.load(classical/'C6.joblib')
    tanh=np.tanh(x@clf.coefs_[0]+clf.intercepts_[0])
    pairs=list(combinations(range(tanh.shape[1]),2))[:len(l)]
    assert len(pairs)==len(l)
    products=np.column_stack([tanh[:,i]*tanh[:,j] for i,j in pairs])
    return dict(X=x,Z=z,J=j,P=p,C=c,A=ar[:,1:n+1],S=ar[:,n+1:],K=products,mean=obs[:,:1])

def designs(c):
    f={k:c['mean'] for k in ('M1','M2')}
    f.update(M3=c['Z'],M4=np.column_stack((c['Z'],c['J'])),M5=np.column_stack((c['Z'],c['P'])),M6=np.column_stack((c['Z'],c['C'])))
    for key,l in H.items():
        v=np.column_stack([c[q] for q in l])
        f['std-'+key]=v;f['raw-'+key]=v
    return f

def output(path,d,scores,cuts):
    old.output(path,d,{k:(v,v,np.full(len(v),np.nan)) for k,v in scores.items()},cuts)

def fit(job):
    f,n=job;d=root(f,n);d.mkdir(parents=True,exist_ok=True)
    if (d/'thresholds.json').exists():return
    model=Dense(n);source=OUT/f'stream_R{n}.npz';fingerprint=sha(source)
    with np.load(source) as file:batches,deltas,theta=(file[x] for x in ('batches','deltas','initial'))
    tr=old.load(f,n,'train');cal=old.load(f,n,'calibration')
    xx,yy=tr['X'],tr['y']
    monitor=np.random.default_rng(633).choice(len(yy),256,replace=False)
    def monitor_loss(t):
        probs=sigmoid(2*model.infer(xx[monitor],t,False).astype(np.float32))
        return float(log_loss(yy[monitor],probs,labels=[0,1]))
    ck=sorted(d.glob('step_*.npz'));start=0;elapsed=0.
    if ck:
        with np.load(ck[-1]) as z:
            assert str(z['stream_hash'])==fingerprint
            theta=z['theta'];start=int(z['step']);elapsed=float(z['elapsed']);hist=json.loads(str(z['history']))
    else:
        hist=[dict(step=0,monitor_loss=monitor_loss(theta))]
        save_state(d/'step_0000.npz',theta,0,hist,elapsed,fingerprint)
    for j in range(start+1,1001):
        idx=batches[j-1];delta=deltas[j-1]
        tick=perf_counter()
        next_theta,loss,grad=model.update(xx[idx],yy[idx],theta,delta,j)
        elapsed+=perf_counter()-tick;at,ct=schedule(j)
        assert np.isfinite(loss) and np.isfinite(next_theta).all()
        row=dict(step=j,loss=loss,gradient_norm=grad,update_norm=float(np.linalg.norm(next_theta-theta)),a_t=at,c_t=ct)
        theta=next_theta
        if j in (120,250,500,750,1000):row['monitor_loss']=monitor_loss(theta)
        hist.append(row)
        if j%25==0 or j==120:
            save_state(d/f'step_{j:04d}.npz',theta,j,hist,elapsed,fingerprint)
            print(f'{events[f]} Region{n} step {j} · {elapsed:.1f} optimizer s',flush=True)
        if datetime.now().timestamp()>read(OUT/'deadline.json')['deadline'] and j!=1000:
            raise TimeoutError('Frozen eight-hour production ceiling reached; retained available checkpoints.')
    pd.DataFrame(hist).to_csv(d/'history.csv',index=False)
    extraction={}
    feats={}
    for role,data in [('train',tr),('calibration',cal)]:
        tick=perf_counter();vals=model.infer(data['X'],theta);extraction[role]=perf_counter()-tick
        feat=columns(data,model,vals,f,n)
        npz(d/f'{role}_observables.npz',**feat);feats[role]=designs(feat)
    for tag,params in [('initial',init(n)),('final',theta)]:
        v,z=mechanism(model,xx[monitor[:32]],params)
        npz(d/f'diagnostic_{tag}.npz',obs=v,patch_positions=monitor[:32]);z.to_csv(d/f'entropy_{tag}.csv',index=False)
    prob=sigmoid(2*feats['train']['M1'][:,0].astype(np.float32))
    full_final=float(log_loss(yy,prob,labels=[0,1]))
    scores={};cost=[]
    for tag,x in feats['train'].items():
        tick=perf_counter()
        sc=StandardScaler().fit(x) if tag.startswith('std-') else None
        train=x if sc is None else sc.transform(x)
        val=feats['calibration'][tag]
        with warnings.catch_warnings(record=True) as warn:
            warnings.simplefilter('always')
            clf=None if tag=='M1' else old.e.LogisticRegression(**FIT_SETTINGS).fit(train,yy)
        took=perf_counter()-tick
        path=d/f'{tag}.joblib';joblib.dump((clf,sc),path)
        scores[tag]=sigmoid(2*val[:,0].astype(np.float32)) if clf is None else clf.predict_proba(val if sc is None else sc.transform(val))[:,1]
        cost.append(dict(model=tag,inputs=x.shape[1],readout_params=x.shape[1]+1 if clf is not None else 0,
                         fit_s=took,model_bytes=path.stat().st_size,warnings=[str(w.message) for w in warn]))
    cuts={k:old.p.B.threshold_for(cal['y'],v) for k,v in scores.items()}
    output(d/'calibration.csv',cal,scores,cuts)
    jsonout(d/'fit.json',dict(optimizer_seconds=elapsed,optimizer_statevectors=512000,monitor_statevectors=1536,
                            extraction_seconds=extraction,diagnostic_statevectors=64,readouts=cost,full_final_objective=full_final,
                            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    jsonout(d/'thresholds.json',cuts)

def evaluate(job):
    f,n=job;d=root(f,n)
    if (d/'evaluation.json').exists():return
    model=Dense(n);v=old.load(f,n,'evaluation')
    with np.load(d/'step_1000.npz') as ck:theta=ck['theta']
    tick=perf_counter();obs=model.infer(v['X'],theta);ext=perf_counter()-tick
    feat=columns(v,model,obs,f,n);npz(d/'evaluation_observables.npz',**feat)
    x=designs(feat)
    scores={};times={}
    for tag,z in x.items():
        c,sc=joblib.load(d/f'{tag}.joblib');tick=perf_counter()
        scores[tag]=sigmoid(2*z[:,0].astype(np.float32)) if c is None else c.predict_proba(z if sc is None else sc.transform(z))[:,1]
        times[tag]=perf_counter()-tick
    cut=read(d/'thresholds.json');output(d/'evaluation.csv',v,scores,cut)
    jsonout(d/'evaluation.json',dict(extraction_seconds=ext,readout_seconds=times,states=len(v['y'])))

def run():
    decision=read(OUT/'runtime_decision.json');assert decision['authorized']
    for name,hashvalue in read(OUT/'input_sha256.json').items():assert sha(name)==hashvalue,name
    workers=decision['selected']['workers']
    if not (OUT/'deadline.json').exists():jsonout(OUT/'deadline.json',{'deadline':datetime.now().timestamp()+cfg['execution']['runtime_limit_seconds']})
    for job in JOBS:root(*job).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:list(pool.map(fit,JOBS))
    new=sum(len(read(root(*job)/'thresholds.json')) for job in JOBS);assert new==108
    files=[p for job in JOBS for p in root(*job).iterdir() if p.suffix=='.joblib' or p.name in ('thresholds.json','calibration.csv','step_1000.npz')]
    seal={str(p):sha(p) for p in [OUT/'config.json',*files]}
    if not (OUT/'evaluation_seal.json').exists():jsonout(OUT/'evaluation_seal.json',seal)
    assert seal==read(OUT/'evaluation_seal.json')
    print('Sealed 108 novel cutoffs before held-out extraction or scoring.',flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:list(pool.map(evaluate,JOBS))
if __name__=='__main__':run()
