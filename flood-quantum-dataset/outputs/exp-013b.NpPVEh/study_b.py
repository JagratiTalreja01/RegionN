"""Reuse EXP-013A numerical primitives with a nine-event orchestration."""
from pathlib import Path
import hashlib
import sys
import subprocess
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import resource

OUT=Path(__file__).resolve().parent
PILOT_OUT=OUT.parent/'exp-013a.Us5QKi'
sys.path.insert(0,str(PILOT_OUT))
import study as a
import metrics012b as archived
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import log_loss,roc_auc_score

m,p,e=a.m,a.p,a.e
r=m.r
CFG=a.jsonread(OUT/'config.json')
EVENTS={int(k):v for k,v in CFG['folds'].items()}
SEEDS=CFG['seeds']
PAIRS=[(f,s) for f in EVENTS for s in SEEDS]
PILOT={tuple(x) for x in CFG['pilot']}
NEW=[x for x in PAIRS if x not in PILOT]
HEADS=a.HEADS
MODELS=['A-'+q for q in HEADS]+['T1','T2']
ROLES=('train','calibration','evaluation')
TOL=2e-12

def root(f,s):
    return OUT/f'seed-{s}'/f'outer-{f:02d}'

def source(f,s):
    return a.root(f) if (f,s) in PILOT else root(f,s)

def control(f):
    return source(f,7)

def batch_plan(f,s):
    rng=np.random.RandomState(s)
    init=rng.uniform(-.05,.05,(3,8,3)).astype(np.float32)
    result=[]
    for i in range(1001):
        if i:
            result.append(rng.choice(4000,256,replace=False))
            rng.choice([-1.,1.],size=init.shape)
        if i%25==0 or i==120:
            with np.load(r.artifact(f,s,'E1',i),allow_pickle=False) as ck:
                if i==0:np.testing.assert_array_equal(ck['theta'],init)
                for key,value in zip(('rng_algorithm','rng_keys','rng_pos','rng_gauss','rng_cached'),rng.get_state()):
                    np.testing.assert_array_equal(ck[key],value)
    return np.array(result)

def segment(theta,phi,y,batch,first,second,start,end):
    for j in range(start,end+1):
        ids=batch[j-1]
        theta,first,second,*_=m.step_adam(phi[ids],y[ids],theta,first,second,j)
    return theta,first,second

def inspect(pair):
    f,s=pair
    d=root(f,s);d.mkdir(parents=True,exist_ok=True)
    v=a.data(f,'train')
    phi=m.basis(v['X']);y=v['y']
    with np.load(r.artifact(f,s,'E1',0),allow_pickle=False) as ck:
        co=m.archived.coefficients(ck['theta'])
    t=m.to_angles(co);axes=m.axes(t)
    z=m.obs(phi,axes)
    reference=m.archived.observables(v['X'],co,m.L,m.R)
    np.testing.assert_allclose(axes,co,atol=TOL,rtol=0)
    np.testing.assert_allclose(np.linalg.norm(axes,axis=1),1,atol=TOL,rtol=0)
    np.testing.assert_allclose(z,reference,atol=TOL,rtol=0)
    dz=float(abs(z-reference).max())
    dp=float(abs(e.readout.probs(z[:,0])-e.readout.probs(reference[:,0])).max())
    assert dp<=2e-7
    batch=batch_plan(f,s)
    np.save(d/'initial_coefficients.npy',co)
    np.save(d/'initial_angles.npy',t)
    np.save(d/'archived_batches.npy',batch)
    if pair in PILOT:
        for name in ('initial_coefficients','initial_angles','archived_batches'):
            np.testing.assert_array_equal(np.load(d/f'{name}.npy'),np.load(source(f,s)/f'{name}.npy'))
        q,first,second,_,step,hist,_=a.read_checkpoint(source(f,s)/'A/step_1000.npz')
        assert step==1000 and len(hist)==1001
        np.testing.assert_array_equal(m.axes(q),np.load(source(f,s)/'A/coefficients.npy'))
    rg=np.random.default_rng(710)
    grad=[]
    for k,vv in enumerate([t,t+rg.normal(0,.8,t.shape)]):
        _,g=m.objective(phi[:64],y[:64],vv,True)
        finite=np.array([(m.objective(phi[:64],y[:64],vv+u)-m.objective(phi[:64],y[:64],vv-u))/2e-5
                         for u in np.eye(16).reshape(16,8,2)*1e-5]).reshape(8,2)
        err=float(abs(g-finite).max());rel=float(np.linalg.norm(g-finite)/np.linalg.norm(g))
        assert err<2e-9 and rel<2e-6
        grad.append(dict(fold=f,seed=s,case=k,absolute=err,relative=rel))
    zero=np.zeros_like(t)
    q,first,second=segment(t,phi,y,batch,zero,zero,1,3)
    if not (d/'restart_step3.npz').exists():a.save(d/'restart_step3.npz',q,first,second,np.random.default_rng(7),3,[],0.)
    v,fm,sv,rng,step,*_=a.read_checkpoint(d/'restart_step3.npz')
    assert step==3 and rng.bit_generator.state==np.random.default_rng(7).bit_generator.state
    direct=segment(t,phi,y,batch,zero,zero,1,6)
    for x,y2 in zip(direct,segment(v,phi,y,batch,fm,sv,4,6)):
        np.testing.assert_array_equal(x,y2)
    return dict(fold=f,seed=s,initial_observable_error=dz,initial_probability_error=dp,
                initial_norm_error=float(abs(np.linalg.norm(axes,axis=1)-1).max()),reused=pair in PILOT,
                restart_exact=True,short_end=direct,grad=grad)

def verify():
    assert Path(sys.prefix).name=='region_quantum'
    assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='region-n-revision'
    checked={}
    for q in (r.F,r.OUT,r.A,r.R4,r.b.D,PILOT_OUT):
        r.b.checked_inventory(q,checked)
    for path,digest in a.jsonread(PILOT_OUT/'input_sha256.json').items():
        assert a.SHA(path)==digest,path
        checked[path]=digest
    for q in (OUT/'config.json',OUT/'study_b.py',OUT/'run.sh'):
        checked[str(q)]=a.SHA(q)
    e.write(OUT/'input_sha256.json',checked)
    for f in EVENTS:
        manifests=[]
        for role,count in zip(ROLES,(4000,2000,2000)):
            q=r.F/f'folds/outer-{f:02d}'/role/'sample_manifest.csv'
            df=pd.read_csv(q)
            assert len(df)==df.patch_id.nunique()==count
            manifests.append(df)
        for key in ('patch_id','scene_id','event_id','geography','catalog_s1_datetime'):
            sets=[set(v[key]) for v in manifests]
            assert len(set.union(*sets))==sum(map(len,sets))
    serial=inspect(PAIRS[0])
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(inspect,PAIRS))
    for x,y in zip(serial['short_end'],rows[0]['short_end']):np.testing.assert_array_equal(x,y)
    pd.DataFrame([g for row in rows for g in row.pop('grad')]).to_csv(OUT/'gradient_verification.csv',index=False)
    for row in rows:del row['short_end']
    pd.DataFrame(rows).to_csv(OUT/'preflight.csv',index=False)
    e.write(OUT/'preflight_pass.json',dict(pairs=len(rows),serial_parallel_exact=True,config_sha=a.SHA(OUT/'config.json')))
    print('Verified 45 full RNG streams, initial equivalence, restart and 90 gradient checks.',flush=True)

def fit(pair):
    f,s=pair;d=root(f,s)
    if (d/'thresholds.json').exists():return
    train=a.data(f,'train');cal=a.data(f,'calibration')
    tr=m.basis(train['X']);ca=m.basis(cal['X'])
    # The exact EXP-013A fit implementation writes under the per-pair directory.
    original=a.root
    a.root=lambda _:d
    try:co,cost=a.reduced_fit(f,'A',tr,train['y'])
    finally:a.root=original
    dest=d/'A'
    np.save(dest/'coefficients.npy',co)
    tick=perf_counter();z=m.obs(tr,co);k=m.obs(ca,co)
    cost['fit_feature_extraction_seconds']=perf_counter()-tick
    if not (dest/'fit_observables.npz').exists():e.npz(dest/'fit_observables.npz',train=z,calibration=k)
    costs={'A':cost};scores={'A-M1':e.readout.probs(k[:,0])}
    for head in HEADS[1:]:
        tick=perf_counter()
        clf=e.LogisticRegression(**e.readout.SETTINGS).fit(p.features(z,head),train['y'])
        costs['A-'+head]=dict(fit_seconds=perf_counter()-tick,iterations=clf.n_iter_.tolist())
        joblib.dump(clf,dest/f'{head}.joblib')
        scores['A-'+head]=clf.predict_proba(p.features(k,head))[:,1]
    if s==7 and f not in {2,3,4}:
        for space,tag in enumerate(('T1','T2'),1):
            tick=perf_counter();x=m.expanded(tr,space);y=m.expanded(ca,space);ex=perf_counter()-tick
            tick=perf_counter();clf=e.LogisticRegression(**e.readout.SETTINGS).fit(x,train['y'])
            costs[tag]=dict(fit_seconds=perf_counter()-tick,fit_feature_extraction_seconds=ex,iterations=clf.n_iter_.tolist())
            joblib.dump(clf,d/f'{tag}.joblib')
            scores[tag]=clf.predict_proba(y)[:,1]
    cut={key:p.B.threshold_for(cal['y'],val) for key,val in scores.items()}
    e.write(d/'fit_costs.json',costs)
    a.output(d/'calibration_predictions.csv',cal,scores,cut)
    e.write(d/'thresholds.json',cut)
    print(f'Fitted {EVENTS[f]}, seed {s}',flush=True)

def evaluate(pair):
    f,s=pair;d=root(f,s)
    if (d/'evaluation_costs.json').exists():return
    hold=a.data(f,'evaluation')
    tick=perf_counter();phi=m.basis(hold['X']);basis=perf_counter()-tick
    tick=perf_counter();z=m.obs(phi,np.load(d/'A/coefficients.npy'));extract=basis+perf_counter()-tick
    np.save(d/'A/evaluation_observables.npy',z)
    costs={'A_extract':extract};scores={}
    cut=a.jsonread(d/'thresholds.json')
    for tag in cut:
        if tag.startswith('A-'):
            head=tag[2:];clf=None if head=='M1' else joblib.load(d/'A'/f'{head}.joblib')
            tick=perf_counter();scores[tag]=e.readout.probs(z[:,0]) if clf is None else clf.predict_proba(p.features(z,head))[:,1]
            costs[tag]=extract+perf_counter()-tick
        else:
            clf=joblib.load(d/f'{tag}.joblib')
            tick=perf_counter();x=m.expanded(phi,int(tag[1]));costs[tag+'_extract']=basis+perf_counter()-tick
            scores[tag]=clf.predict_proba(x)[:,1];costs[tag]=basis+perf_counter()-tick
    a.output(d/'evaluation_predictions.csv',hold,scores,cut)
    e.write(d/'evaluation_costs.json',costs)

def run():
    assert a.jsonread(OUT/'preflight_pass.json')['config_sha']==a.SHA(OUT/'config.json')
    for q,h in a.jsonread(OUT/'input_sha256.json').items():assert a.SHA(q)==h,q
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(fit,NEW))
    files=[q for pair in PAIRS for q in source(*pair).glob('*') if q.name in ('thresholds.json','calibration_predictions.csv') or q.name in ('T1.joblib','T2.joblib')]
    files.extend(q for pair in PAIRS for q in (source(*pair)/'A').glob('*') if q.name in ('step_1000.npz','coefficients.npy') or q.suffix=='.joblib')
    seal={str(q):a.SHA(q) for q in [OUT/'config.json',*files]}
    cuts=0
    for pair in NEW:cuts+=len(a.jsonread(root(*pair)/'thresholds.json'))
    assert cuts==180
    if not (OUT/'evaluation_seal.json').exists():e.write(OUT/'evaluation_seal.json',seal)
    assert seal==a.jsonread(OUT/'evaluation_seal.json')
    print('Sealed 180 newly calibrated cutoffs before evaluation inference.',flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(evaluate,NEW))

if __name__=='__main__':
    {'verify':verify,'run':run}[sys.argv[1]]()
