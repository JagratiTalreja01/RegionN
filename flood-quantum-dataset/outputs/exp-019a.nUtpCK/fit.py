"""EXP-019A production. No outer evaluation imports or reads."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import json,time,hashlib,sys,os,fcntl,warnings,copy,resource,signal
import numpy as np
import pandas as pd
import joblib
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import precision_recall_curve

O=Path(__file__).resolve().parent
B=O.parent/'exp-009f.udq3Z3'
D=json.loads((O/'design.json').read_text())
RECORD=dict(s.split()[::-1] for s in (B/'SHA256SUMS').read_text().splitlines())

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def verified(p):
    assert sha(p)==RECORD['./'+str(p.relative_to(B))]
    return p

def put(p,v,binary=False):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+f'.{os.getpid()}.partial')
    assert not p.exists()
    if binary:
        joblib.dump(v,tmp,compress=3)
    else:
        with tmp.open('x') as f:
            json.dump(v,f,indent=2,allow_nan=False)
    with tmp.open('rb') as f: os.fsync(f.fileno())
    tmp.replace(p)

def check_ram():
    d={k:int(v.split()[0]) for k,v in (ln.split(':',1) for ln in Path('/proc/meminfo').read_text().splitlines())}
    ratio=d['MemAvailable']/d['MemTotal']
    if ratio<.25: raise RuntimeError('Physical RAM headroom below 25%')
    return ratio

def data(fold,role):
    p=B/'folds'/f'outer-{fold:02}'/role
    x,y=[np.load(verified(p/f'{k}.npy'),allow_pickle=False) for k in ('X','y')]
    m=pd.read_csv(verified(p/'sample_manifest.csv'))
    np.testing.assert_array_equal(y,m.corrected_label)
    assert list(m.order)==list(range(len(m))) and len(m.patch_id.unique())==len(m)
    return x,y,m

def threshold(y,p):
    precision,recall,cutoffs=precision_recall_curve(y,p)
    f1=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],np.finfo(float).tiny)
    return float(cutoffs[np.flatnonzero(f1==f1.max())[-1]])

def arrays(model):
    return np.r_[tuple(a.ravel() for a in model.coefs_+model.intercepts_)]

def logits(v,x):
    return np.tanh(x@v[:72].reshape(8,9)+v[81:90])@v[72:81]+v[90]

def objective(v,x,y,alpha):
    h=np.tanh(x@v[:72].reshape(8,9)+v[81:90])
    logit=h@v[72:81]+v[90]
    e=(expit(logit)-y)/len(y)
    d=e[:,None]*v[72:81]*(1-h*h)
    w=alpha*v[:81]/len(y)
    grad=np.r_[(x.T@d).ravel()+w[:72],h.T@e+w[72:],d.sum(0),e.sum()]
    loss=np.mean(np.logaddexp(0,logit)-y*logit)+alpha*np.dot(v[:81],v[:81])/(2*len(y))
    return float(loss),grad

def fit(task):
    fold,seed,cap=task
    start=time.perf_counter()
    ram=check_ram()
    dest=O/'fits'/f'{fold:02}-{seed}'
    final=dest/f'complete-{cap}.json'
    if final.exists():
        return json.loads(final.read_text())
    x,y,m=data(fold,'train')
    xc,yc,mc=data(fold,'calibration')
    assert set(m.scene_id).isdisjoint(mc.scene_id)
    assert fold not in set(m.event_id) and fold not in set(mc.event_id)
    assert set(m.event_id).isdisjoint(mc.event_id)
    src=B/f'seed-{seed}'/f'outer-{fold:02}'
    old=joblib.load(verified(src/'C6.joblib'))
    opts=old.get_params()
    assert tuple(opts['hidden_layer_sizes'])==(9,) and old.n_iter_==1000 and old._optimizer.t==16000
    assert (opts['solver'],opts['activation'],opts['alpha'],opts['batch_size'],opts['learning_rate_init'],opts['tol'],opts['shuffle'],opts['early_stopping'])==('adam','tanh',.0001,256,.001,0,True,False)
    p0=old.predict_proba(xc)[:,1]
    prior=pd.read_csv(verified(src/'calibration_predictions.csv'),float_precision='round_trip').query("model == 'C6'")
    assert np.array_equal(prior.patch_id,mc.patch_id)
    np.testing.assert_array_equal(prior.probability.astype(p0.dtype),p0)
    saved_fit=json.loads(verified(src/'fit_costs.json').read_text())['fit']['C6']
    assert saved_fit['epochs']==1000 and saved_fit['convergence_warning'] and len(arrays(old))==91
    old_cut=json.loads(verified(src/'thresholds.json').read_text())['C6']
    assert old_cut==threshold(yc,p0)
    xx=x.astype('float64')
    alpha=opts['alpha']
    model=MLPClassifier(**(opts|dict(max_iter=cap,n_iter_no_change=cap)))
    adam=[]
    checkpoints={}
    initial=[]
    base_initialize=model._initialize
    def initialize(*args,**kw):
        base_initialize(*args,**kw)
        initial.append(arrays(model).astype(float))
    model._initialize=initialize
    original=model._update_no_improvement_count
    def monitor(*args,**kw):
        original(*args,**kw)
        nonlocal ram
        k=model.n_iter_
        if k%250==0: ram=min(ram,check_ram())
        if k==1 or k%D['diagnostics_every']==0:
            f,g=objective(arrays(model).astype(float),xx,y,alpha)
            adam.append([k,f,float(np.linalg.norm(g,np.inf)),float(model.loss_)])
        if k in D['adam_epochs'] and k<=cap:
            if k==1000:
                np.testing.assert_array_equal(model.loss_curve_,old.loss_curve_)
                np.testing.assert_array_equal(arrays(model),arrays(old))
                assert model._optimizer.t==old._optimizer.t
                for key in ('ms','vs'):
                    for u,v in zip(getattr(model._optimizer,key),getattr(old._optimizer,key),strict=True):
                        np.testing.assert_array_equal(u,v)
                np.testing.assert_array_equal(model.predict_proba(xc)[:,1],p0)
            snapshot=copy.copy(model)
            snapshot.__dict__.pop('_update_no_improvement_count')
            snapshot.__dict__.pop('_initialize')
            checkpoint=dest/f'Adam-{k}.joblib'
            payload=dict(model=snapshot,threshold=threshold(yc,snapshot.predict_proba(xc)[:,1]),epoch=k)
            if checkpoint.exists():
                saved=joblib.load(checkpoint)
                np.testing.assert_array_equal(arrays(saved['model']),arrays(snapshot))
                assert saved['threshold']==payload['threshold']
            else:
                put(checkpoint,payload,True)
            checkpoints[str(k)]=dict(seconds=time.perf_counter()-start,updates=model._optimizer.t,threshold=payload['threshold'])
    model._update_no_improvement_count=monitor
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.fit(x,y)
    assert model.n_iter_==cap and np.isfinite(arrays(model)).all()
    v0=initial[0]
    idx=np.arange(91,dtype=float)
    check=np.sin(idx+1); check/=np.linalg.norm(check)
    f,g=objective(v0,xx,y,alpha)
    eps=1e-5
    slope=(objective(v0+eps*check,xx,y,alpha)[0]-objective(v0-eps*check,xx,y,alpha)[0])/(2*eps)
    assert abs(slope-g@check)<1e-8
    lbpath=dest/'LBFGS.joblib'
    if lbpath.exists():
        info=joblib.load(lbpath)['optimizer']
    else:
        calls=[]
        def fun(v):
            f,g=objective(v,xx,y,alpha)
            calls.append([f,float(np.linalg.norm(g,np.inf))])
            return f,g
        t=time.perf_counter()
        r=minimize(fun,v0,method='L-BFGS-B',jac=True,options=D['lbfgs'])
        assert np.isfinite(r.x).all() and np.isfinite(r.fun)
        info=dict(status=int(r.status),success=bool(r.success),message=str(r.message),iterations=int(r.nit),
                  evaluations=int(r.nfev),loss=float(r.fun),gradient_inf=float(np.linalg.norm(r.jac,np.inf)),
                  seconds=time.perf_counter()-t,evaluation_history=calls)
        put(lbpath,dict(weights=r.x,initial=v0,threshold=threshold(yc,expit(logits(r.x,xc))),optimizer=info),True)
    out=dict(fold=fold,seed=seed,cap=cap,exact_archived_trajectory=True,archived_termination=saved_fit,
        archived_calibration_threshold=old_cut,checkpoints=checkpoints,adam_training_trace=adam,
        adam_epoch_loss=[float(v) for v in model.loss_curve_],
        adam_termination=[str(w.message) for w in caught],lbfgs={k:v for k,v in info.items() if k!='evaluation_history'},
        ram_available_fraction=ram,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        total_seconds=time.perf_counter()-start)
    put(final,out)
    return out

def main():
    cap=int(sys.argv[1])
    with (O/'production.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tasks=iter((f,s,cap) for f in D['folds'] for s in D['seeds'])
        active={}
        start=time.monotonic()
        stop=False
        def pause(*_):
            nonlocal stop
            stop=True
        signal.signal(signal.SIGUSR1,pause)
        with ProcessPoolExecutor(D['workers']) as pool:
            while True:
                while len(active)<D['workers'] and not stop and not (O/'PAUSE').exists() and time.monotonic()-start<4500:
                    task=next(tasks,None)
                    if task is None: break
                    check_ram()
                    active[pool.submit(fit,task)]=task
                if not active: break
                done,_=wait(active,return_when=FIRST_COMPLETED)
                for fut in done:
                    task=active.pop(fut)
                    result=fut.result()
                    print(task,round(result['total_seconds'],2),result['lbfgs']['message'],flush=True)
        put(O/f'production-{cap}-{os.getpid()}.json',dict(elapsed_s=time.monotonic()-start,paused=stop or (O/'PAUSE').exists()))

if __name__=='__main__':
    main()
