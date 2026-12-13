"""Frozen observable comparison and grouped reconstruction."""
import sys
from pathlib import Path
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import warnings,resource,subprocess
import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import log_loss,brier_score_loss

OUT=Path(__file__).resolve().parent
PILOT=OUT.parent/'exp-013a.Us5QKi'
sys.path.insert(0,str(PILOT))
import study as p0
import metrics012b as arch
import heads012b as heads

m,p,e=p0.m,p0.p,p0.e
r=m.r
cfg=p0.jsonread(OUT/'config.json')
FOLDS={int(k):v for k,v in cfg['folds'].items()}
H=cfg['features']
PAIRS=list(combinations(range(9),2))[:10]
TO=2e-12
NAMES=['Z','J','C']
REF=p0.REF[:-2]+['A-M1','A-M2','A-M3','A-M4','T1','T2','R4-M4']
SEED=7

def root(f):return OUT/f'outer-{f:02d}'

def frozen(f):
    return joblib.load(r.b.ref(f,SEED)/'C6.joblib'),np.load(p0.root(f)/'A/coefficients.npy')

def features(x,z,clf,co):
    z=z.astype(float)
    Z=z[:,1:9];J=z[:,9:];P=Z[:,m.L]*Z[:,m.R];C=J-P
    np.testing.assert_allclose(J,P+C,rtol=0,atol=TO)
    phi=m.basis(x)
    a=m.obs(phi,co);A=a[:,1:9];S=a[:,9:]
    np.testing.assert_allclose(S,A[:,m.L]*A[:,m.R],rtol=0,atol=TO)
    hidden=np.tanh(x@clf.coefs_[0]+clf.intercepts_[0])
    assert hidden.shape[1]==9
    K=np.column_stack([hidden[:,i]*hidden[:,j] for i,j in PAIRS])
    return dict(X=x,Z=Z,J=J,P=P,C=C,A=A,S=S,B=x[:,m.L]*x[:,m.R],K=K,
                D1=x,D2=m.expanded(phi,1),D3=m.expanded(phi,2),N=x)

def groups(f,role,clf,co):
    data=p0.data(f,role)
    z=arch.d.stored(f,SEED,'E0',role)
    out=features(data['X'],z,clf,co)
    np.testing.assert_allclose(m.obs(m.basis(data['X']),co)[:,1:9],out['A'],rtol=0,atol=TO)
    return data,out

def refs(f,role):
    a=arch.predictions(f,SEED,role)
    b=e.read(p0.root(f)/f'{role}_predictions.csv')
    df=pd.concat([a,b],ignore_index=True)
    return df[df.model.isin(REF)]

def group_splits(data):
    scene=data['manifest'].scene_id.to_numpy()
    assert len(np.unique(scene))>=5,'Scene cross-fitting requires five unique scene groups'
    splits=list(GroupKFold(5).split(data['X'],groups=scene))
    cover=np.zeros(len(scene),int)
    for tr,va in splits:
        assert set(scene[tr]).isdisjoint(scene[va])
        cover[va]+=1
    np.testing.assert_array_equal(cover,1)
    return splits

def prespecified_cut(y,pr):
    ix=np.argsort(-pr,kind='stable');q=pr[ix];labels=y[ix]
    end=np.r_[np.flatnonzero(q[:-1]!=q[1:]),len(q)-1]
    return float(q[end[np.argmax(2*labels.cumsum()[end]/(end+1+y.sum()))]])

def verify():
    assert Path(sys.prefix).name=='region_quantum'
    assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='region-n-revision'
    hashes={}
    for path in (r.F,r.OUT,r.R4,r.A,r.b.D,PILOT,OUT.parent/'exp-013b.NpPVEh'):
        r.b.checked_inventory(path,hashes)
    for path,digest in p0.jsonread(PILOT/'input_sha256.json').items():
        assert p0.SHA(path)==digest
        hashes[path]=digest
    for q in ('config.json','run.sh','study014.py'):
        hashes[str(OUT/q)]=p0.SHA(OUT/q)
    rows=[]
    for f,event in FOLDS.items():
        cl,co=frozen(f);sets=[]
        for role,n in zip(('train','calibration','evaluation'),(4000,2000,2000)):
            df=pd.read_csv(r.F/f'folds/outer-{f:02d}'/role/'sample_manifest.csv')
            assert len(df)==df.patch_id.nunique()==n
            sets.append(df)
        for k in ('patch_id','scene_id','event_id','geography'):
            groupset=[set(v[k]) for v in sets]
            assert len(set.union(*groupset))==sum(map(len,groupset))
        d,g=groups(f,'train',cl,co)
        s=group_splits(d)
        for tr,va in s:
            for family in ('D3','N'):
                # Exercise saved preprocessing, deterministic training and predictions on a fixed
                # scene-grouped training partition without using calibration/evaluation rows.
                opts=cfg['nonlinear'] if family=='N' else None
                x,y=g[family][tr[:256]],g['J'][tr[:256]]
                pred=[]
                for _ in range(2):
                    model,scale,_=recon_fit(family,x,y,opts)
                    pred.append(recon_pred(model,scale,g[family][va[:32]]))
                np.testing.assert_array_equal(*pred)
            break
        cal,calg=groups(f,'calibration',cl,co)
        pred=refs(f,'calibration')
        assert set(pred.model)==set(REF)
        for name,v in pred.groupby('model'):
            np.testing.assert_array_equal(v.patch_id,cal['manifest'].patch_id)
            np.testing.assert_array_equal(v.y,cal['y'])
            assert abs(prespecified_cut(cal['y'],v.probability.to_numpy())-v.cutoff.iloc[0])<TO
        np.testing.assert_allclose(cl.predict_proba(calg['X'])[:,1],pred[pred.model=='C6'].probability,atol=TO,rtol=0)
        z=arch.d.stored(f,SEED,'E0','calibration')
        for head in ['M2','M3','M4','M5']:
            clf=joblib.load(heads.source(f,SEED,'E0',head))
            np.testing.assert_allclose(clf.predict_proba(p.features(z,head))[:,1],pred[pred.model=='E0-'+head].probability,atol=TO,rtol=0)
        rows.append(dict(event=event,scenes=d['manifest'].scene_id.nunique(),archive_models=len(REF),
                         oof_rows=sum(len(v) for _,v in s),identity=float(np.max(abs(g['J']-g['P']-g['C']))),
                         deterministic=True))
    e.write(OUT/'input_sha256.json',hashes)
    pd.DataFrame(rows).to_csv(OUT/'preflight.csv',index=False)
    print('Preflight passed: archive hashes, calibration replay, scene isolation, grouped OOF coverage and deterministic fits.',flush=True)

def recon_fit(family,x,y,opts=None):
    start=perf_counter()
    scaler=None if family=='N' else StandardScaler().fit(x)
    model=MLPRegressor(**(opts or cfg['nonlinear'])) if family=='N' else Ridge(**cfg['ridge'])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.fit(x if scaler is None else scaler.transform(x),y)
    count=sum(v.size for v in model.coefs_+model.intercepts_) if family=='N' else model.coef_.size+model.intercept_.size
    return model,scaler,dict(seconds=perf_counter()-start,parameters=count,iterations=getattr(model,'n_iter_',None),
                             cap=family=='N' and model.n_iter_==1000,warnings=[str(v.message) for v in caught])

def recon_pred(model,scaler,x):
    return model.predict(x if scaler is None else scaler.transform(x))

def qmat(g,reconstructed,blocks):
    tmp={'X':g['X']}
    for k in ('J','C'):
        tmp['hat'+k]=reconstructed[k]
        tmp['r'+k]=g[k]-reconstructed[k]
        np.testing.assert_allclose(tmp['hat'+k]+tmp['r'+k],g[k],atol=TO,rtol=0)
    return matrix(tmp,['X',*blocks])

def matrix(groups,blocks):return np.column_stack([groups[k] for k in blocks])

def fit(f):
    d=root(f);d.mkdir()
    cl,co=frozen(f)
    tick=perf_counter();tr,g=groups(f,'train',cl,co);cal,k=groups(f,'calibration',cl,co)
    extract=perf_counter()-tick
    splits=group_splits(tr)
    fold_id=np.zeros(len(tr['y']),int)
    for j,(_,v) in enumerate(splits):fold_id[v]=j
    tr['manifest'][['patch_id','scene_id','order']].assign(crossfit_fold=fold_id).to_csv(d/'crossfit_manifest.csv',index=False)
    decks={};reconstruct_log=[]
    for family in ('D1','D2','D3','N'):
        oof={};calp={};in_sample={}
        for target in NAMES:
            oof[target]=np.full_like(g[target],np.nan)
            for i,(t,v) in enumerate(splits):
                model,scale,cost=recon_fit(family,g[family][t],g[target][t])
                joblib.dump((model,scale),d/f'{family}_{target}_cv{i}.joblib')
                oof[target][v]=recon_pred(model,scale,g[family][v])
                reconstruct_log.append(dict(family=family,target=target,fold=i,rows=len(t),**cost))
            assert np.isfinite(oof[target]).all()
            model,scale,cost=recon_fit(family,g[family],g[target])
            joblib.dump((model,scale),d/f'{family}_{target}_full.joblib')
            calp[target]=recon_pred(model,scale,k[family])
            in_sample[target]=recon_pred(model,scale,g[family])
            reconstruct_log.append(dict(family=family,target=target,fold='full',rows=len(tr['y']),**cost))
            print(f'{FOLDS[f]} {family} {target} grouped fits complete',flush=True)
        for label,pred in [('oof',oof),('calibration',calp),('train_full',in_sample)]:
            e.npz(d/f'{family}_{label}.npz',**pred)
        decks[family]=(oof,calp)
    train={};calib={}
    for name,parts in H.items():
        for mode in ('std','raw'):
            tag=f'{mode}-{name}'
            train[tag]=matrix(g,parts);calib[tag]=matrix(k,parts)
    for family in ('D3','N'):
        for i,part in enumerate(cfg['Q'],1):
            tag=f'{family}-Q{i}'
            train[tag]=qmat(g,decks[family][0],part);calib[tag]=qmat(k,decks[family][1],part)
    e.npz(d/'train_features.npz',**g,**train)
    e.npz(d/'calibration_features.npz',**k,**calib)
    scores={};costs=[]
    for name,x in train.items():
        tick=perf_counter()
        scaler=None if name.startswith('raw-') else StandardScaler().fit(x)
        clf=LogisticRegression(**cfg['classifier'])
        design=x if scaler is None else scaler.transform(x)
        with warnings.catch_warnings(record=True) as c:
            warnings.simplefilter('always')
            clf.fit(design,tr['y'])
        fit_seconds=perf_counter()-tick
        y=calib[name]
        scores[name]=clf.predict_proba(y if scaler is None else scaler.transform(y))[:,1]
        joblib.dump((clf,scaler),d/f'{name}.joblib')
        costs.append(dict(model=name,fit_seconds=fit_seconds,dimension=x.shape[1],
                          iterations=int(clf.n_iter_[0]),warnings=[str(v.message) for v in c],
                          scale_min=float(np.std(x,axis=0).min()),scale_max=float(np.std(x,axis=0).max()),
                          scale_below_1e_10=int((np.std(x,axis=0)<1e-10).sum())))
    cut={name:p.B.threshold_for(cal['y'],v) for name,v in scores.items()}
    p0.output(d/'calibration_predictions.csv',cal,scores,cut)
    e.write(d/'thresholds.json',cut)
    e.write(d/'fit_resources.json',dict(feature_seconds=extract,readouts=costs,reconstruction=reconstruct_log,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

def evaluate(f):
    d=root(f);cl,co=frozen(f)
    tick=perf_counter();data,g=groups(f,'evaluation',cl,co);extract=perf_counter()-tick
    scores={};cost=[];reconstructed={};inputs={}
    for family in ('D1','D2','D3','N'):
        pred={};seconds={}
        for target in NAMES:
            model,scale=joblib.load(d/f'{family}_{target}_full.joblib')
            tick=perf_counter();pred[target]=recon_pred(model,scale,g[family]);seconds[target]=perf_counter()-tick
        reconstructed[family]=(pred,seconds)
        e.npz(d/f'{family}_evaluation.npz',**pred)
    cut=p0.jsonread(d/'thresholds.json')
    for name in cut:
        variant,key=name.split('-')
        clf,scale=joblib.load(d/f'{name}.joblib')
        tick=perf_counter()
        if key.startswith('H'):
            x=matrix(g,H[key]);extra=0.
        else:
            part=cfg['Q'][int(key[1:])-1]
            pr,seconds=reconstructed[variant]
            x=qmat(g,pr,part);extra=seconds[part[0][-1]]
        scores[name]=clf.predict_proba(x if scale is None else scale.transform(x))[:,1]
        cost.append(dict(model=name,seconds=perf_counter()-tick+extra,shared_features_seconds=extract,reconstruction_seconds=extra))
        inputs[name]=x
    e.npz(d/'evaluation_features.npz',**g,**inputs)
    p0.output(d/'evaluation_predictions.csv',data,scores,cut)
    e.write(d/'evaluation_resources.json',cost)

def run():
    for q,h in p0.jsonread(OUT/'input_sha256.json').items():assert p0.SHA(q)==h,q
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(fit,FOLDS))
    files=[q for f in FOLDS for q in root(f).iterdir() if q.suffix=='.joblib' or q.name in ('calibration_predictions.csv','thresholds.json')]
    assert sum(len(p0.jsonread(root(f)/'thresholds.json')) for f in FOLDS)==102
    seal={str(q):p0.SHA(q) for q in [OUT/'config.json',*files]}
    e.write(OUT/'evaluation_seal.json',seal)
    assert seal==p0.jsonread(OUT/'evaluation_seal.json')
    print('Sealed 102 thresholds before held-out inference.',flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(evaluate,FOLDS))

if __name__=='__main__':{'verify':verify,'run':run}[sys.argv[1]]()
