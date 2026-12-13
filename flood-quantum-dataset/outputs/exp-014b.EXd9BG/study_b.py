"""Frozen replication using EXP-014A feature and estimator implementations."""
from pathlib import Path
import sys
OUT=Path(__file__).resolve().parent
A=OUT.parent/'exp-014a.19zHgL'
B=OUT.parent/'exp-013b.NpPVEh'
sys.path.insert(0,str(A))
import study014 as a
from study014 import np,pd,joblib,e,p,p0,m,r,arch,perf_counter,ProcessPoolExecutor,resource,subprocess
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_info
import warnings
EVENTS=r.EV
SEEDS=[7,0,42,21,123]
PAIRS=[(f,s) for f in EVENTS for s in SEEDS]
PILOT={(2,7),(3,7),(4,7)}
NEW=[q for q in PAIRS if q not in PILOT]
H={k:a.H[k] for k in ('H1','H7','H8','H10','H11')}
NAMES=[f'{v}-{h}' for v in ('std','raw') for h in H]
REF=[f'C{i}' for i in range(1,7)]+[f'E{j}-M{i}' for j in (0,1) for i in (3,4,5)]+['A-M2','A-M3','A-M4','T1','T2','R4-M4']
ROLES=('train','calibration','evaluation')
TOL=2e-12
CFG=p0.jsonread(OUT/'config.json')
def root(f,s):return OUT/f'seed-{s}'/f'outer-{f:02d}'
def source(f,s):return a.root(f) if (f,s) in PILOT else root(f,s)
def adam(f,s):return p0.root(f) if (f,s) in PILOT else B/f'seed-{s}'/f'outer-{f:02d}'
def c6(f,s):return joblib.load(r.b.ref(f,s)/'C6.joblib')
def groups(f,s,role,clf,co):
    data=p0.data(f,role);obs=arch.d.stored(f,s,'E0',role)
    groups=a.features(data['X'],obs,clf,co)
    return data,{k:groups[k] for k in ('X','Z','J','P','C','A','S','K','D3')}
def pair_models(f,s):return NAMES if s==7 else [k for k in NAMES if not k.endswith('-H1')]
def estimator(f,s,tag):
    d=source(f,7 if tag.endswith('-H1') else s)
    return joblib.load(d/f'{tag}.joblib')
def verify():
    assert Path(sys.prefix).name=='region_quantum'
    assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='region-n-revision'
    hashes={}
    for q in (r.F,r.OUT,r.R4,r.A,r.b.D,a.PILOT,A,B):r.b.checked_inventory(q,hashes)
    for q,h in p0.jsonread(A/'input_sha256.json').items():
        assert p0.SHA(q)==h,q
        hashes[q]=h
    for q in ('study_b.py','config.json','run.sh'):hashes[str(OUT/q)]=p0.SHA(OUT/q)
    records=[]
    for f in EVENTS:
        manifests=[pd.read_csv(r.F/f'folds/outer-{f:02d}'/role/'sample_manifest.csv') for role in ROLES]
        for z,n in zip(manifests,(4000,2000,2000)):assert len(z)==z.patch_id.nunique()==n
        for key in ('patch_id','scene_id','event_id','geography'):
            ids=[set(z[key]) for z in manifests];assert len(set.union(*ids))==sum(map(len,ids))
        data=p0.data(f,'train');splits=a.group_splits(data)
        t,v=splits[0]
        for s in SEEDS:
            cl=c6(f,s);co=np.load(adam(f,s)/'A/coefficients.npy')
            _,g=groups(f,s,'train',cl,co)
            predicted=[]
            for _ in range(2):
                model,sc,_=a.recon_fit('D3',g['D3'][t],g['J'][t])
                predicted.append(a.recon_pred(model,sc,g['D3'][v]))
            np.testing.assert_array_equal(*predicted)
            gd,cal=groups(f,s,'calibration',cl,co)
            saved=arch.predictions(f,s,'calibration')
            np.testing.assert_allclose(cl.predict_proba(cal['X'])[:,1],saved.query("model=='C6'").probability,atol=TOL,rtol=0)
            if (f,s) in PILOT:
                d=source(f,s)
                for role,feat in [('train',g),('calibration',cal)]:
                    with np.load(d/f'{role}_features.npz') as z:
                        for key,x in feat.items():np.testing.assert_array_equal(x,z[key])
                cut=p0.jsonread(d/'thresholds.json')
                old=e.read(d/'calibration_predictions.csv')
                for tag in NAMES:
                    _,head=tag.split('-')
                    clf,sc=estimator(f,s,tag);x=a.matrix(cal,H[head])
                    if sc is not None:
                        scaled=StandardScaler().fit(a.matrix(g,H[head]))
                        np.testing.assert_array_equal(sc.mean_,scaled.mean_)
                        np.testing.assert_array_equal(sc.scale_,scaled.scale_)
                    prob=clf.predict_proba(x if sc is None else sc.transform(x))[:,1]
                    np.testing.assert_allclose(prob,old[old.model==tag].probability,atol=TOL,rtol=0)
                    assert a.prespecified_cut(gd['y'],prob)==cut[tag]
                for key in a.NAMES:
                    with np.load(d/'D3_oof.npz') as z:
                        assert np.isfinite(z[key]).all() and len(z[key])==4000
            records.append(dict(event=EVENTS[f],fold=f,seed=s,scenes=manifests[0].scene_id.nunique(),
                                oof_rows=sum(len(v) for _,v in splits),pilot=(f,s) in PILOT,deterministic=True))
    e.write(OUT/'input_sha256.json',hashes)
    pd.DataFrame(records).to_csv(OUT/'preflight.csv',index=False)
    print('All 45 input and deterministic D3 checks passed; verified three pilot fits before production.',flush=True)

def fit(pair):
    f,s=pair;d=root(f,s);d.mkdir(parents=True,exist_ok=True)
    if (d/'thresholds.json').exists():return
    cl=c6(f,s);co=np.load(adam(f,s)/'A/coefficients.npy')
    tick=perf_counter();tr,g=groups(f,s,'train',cl,co);cal,k=groups(f,s,'calibration',cl,co);extract=perf_counter()-tick
    e.npz(d/'train_features.npz',**g);e.npz(d/'calibration_features.npz',**k)
    splits=a.group_splits(tr)
    group=np.zeros(len(tr['y']),int)
    for j,(_,val) in enumerate(splits):group[val]=j
    tr['manifest'][['patch_id','scene_id','order']].assign(crossfit_fold=group).to_csv(d/'crossfit_manifest.csv',index=False)
    oof={};cals={};fits=[]
    for name in a.NAMES:
        oof[name]=np.full_like(g[name],np.nan)
        for j,(t,v) in enumerate(splits):
            model,sc,cost=a.recon_fit('D3',g['D3'][t],g[name][t])
            joblib.dump((model,sc),d/f'D3_{name}_cv{j}.joblib')
            oof[name][v]=a.recon_pred(model,sc,g['D3'][v])
            fits.append(dict(target=name,fold=j,**cost))
        assert np.isfinite(oof[name]).all()
        model,sc,cost=a.recon_fit('D3',g['D3'],g[name])
        joblib.dump((model,sc),d/f'D3_{name}_full.joblib')
        cals[name]=a.recon_pred(model,sc,k['D3']);fits.append(dict(target=name,fold='full',**cost))
    e.npz(d/'D3_oof.npz',**oof);e.npz(d/'D3_calibration.npz',**cals)
    scores={};costs=[]
    for tag in pair_models(f,s):
        mode,key=tag.split('-');x=a.matrix(g,H[key]);y=a.matrix(k,H[key])
        tick=perf_counter()
        sc=StandardScaler().fit(x) if mode=='std' else None
        with warnings.catch_warnings(record=True) as warn:
            warnings.simplefilter('always')
            cl=LogisticRegression(**a.cfg['classifier']).fit(x if sc is None else sc.transform(x),tr['y'])
        elapsed=perf_counter()-tick
        joblib.dump((cl,sc),d/f'{tag}.joblib')
        scores[tag]=cl.predict_proba(y if sc is None else sc.transform(y))[:,1]
        costs.append(dict(model=tag,fit_s=elapsed,parameters=x.shape[1]+1,iterations=int(cl.n_iter_[0]),warnings=[str(w.message) for w in warn]))
    cuts={key:p.B.threshold_for(cal['y'],val) for key,val in scores.items()}
    p0.output(d/'calibration_predictions.csv',cal,scores,cuts)
    e.write(d/'fit_resources.json',dict(feature_seconds=extract,readouts=costs,reconstruction=fits,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    e.write(d/'thresholds.json',cuts)
    print(f'Fit {EVENTS[f]} {s}',flush=True)

def evaluate(pair):
    f,s=pair;d=root(f,s)
    if (d/'evaluation_resources.json').exists():return
    tick=perf_counter();data,g=groups(f,s,'evaluation',c6(f,s),np.load(adam(f,s)/'A/coefficients.npy'));extract=perf_counter()-tick
    e.npz(d/'evaluation_features.npz',**g)
    pred={}
    for name in a.NAMES:
        model,sc=joblib.load(d/f'D3_{name}_full.joblib')
        pred[name]=a.recon_pred(model,sc,g['D3'])
    e.npz(d/'D3_evaluation.npz',**pred)
    scores={};cost=[];cuts=p0.jsonread(d/'thresholds.json')
    for tag in cuts:
        cl,sc=estimator(f,s,tag)
        tick=perf_counter();x=a.matrix(g,H[tag.split('-')[1]])
        scores[tag]=cl.predict_proba(x if sc is None else sc.transform(x))[:,1]
        cost.append(dict(model=tag,inference_s=perf_counter()-tick,shared_feature_s=extract))
    p0.output(d/'evaluation_predictions.csv',data,scores,cuts)
    e.write(d/'evaluation_resources.json',cost)

def run():
    for q,h in p0.jsonread(OUT/'input_sha256.json').items():assert p0.SHA(q)==h,q
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(fit,NEW))
    assert sum(len(p0.jsonread(root(*q)/'thresholds.json')) for q in NEW)==348
    paths=[q for f,s in PAIRS for q in source(f,s).iterdir() if q.name in ('thresholds.json','calibration_predictions.csv') or q.suffix=='.joblib']
    seal={str(q):p0.SHA(q) for q in [OUT/'config.json',*paths]}
    e.write(OUT/'evaluation_seal.json',seal)
    assert seal==p0.jsonread(OUT/'evaluation_seal.json')
    print('Sealed all 348 new thresholds before held-out inference.',flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(evaluate,NEW))
if __name__=='__main__':{'verify':verify,'run':run}[sys.argv[1]]()
