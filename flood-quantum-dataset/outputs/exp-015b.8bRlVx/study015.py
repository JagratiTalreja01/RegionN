"""Matched K64 model fitting with a global calibration seal."""
from pathlib import Path
import sys,json,hashlib,subprocess,resource,warnings
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
OUT=Path(__file__).resolve().parent
DATA=OUT.parent/'exp-015a.H39rYi'
PILOT=OUT.parent/'exp-013a.Us5QKi'
sys.path.insert(0,str(PILOT))
import study as ref
import metrics012b as archived
from threadpoolctl import threadpool_info
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, log_loss
from scipy.special import expit
import numpy as np
import pandas as pd
import joblib
p,e,m=ref.p,ref.e,ref.m
CFG=json.loads((OUT/'config.json').read_text())
GRIDS={int(k):v for k,v in CFG['grids'].items()}
FOLDS={int(k):v for k,v in CFG['folds'].items()}
PAIRS=[(f,n) for f in FOLDS for n in GRIDS]
ROLE=('train','calibration','evaluation')
seed=CFG['seed']
TOL=2e-12

def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(key,data):pd.DataFrame(data).to_csv(OUT/f'{key}.csv',index=False)
def read(path):return json.loads(path.read_text())
def root(f,n):return OUT/f'outer-{f:02d}'/f'R{n}'
def source(f):return DATA/f'cohorts/K64/outer-{f:02d}'
def load(f,n,role):
    path=source(f)/role
    md=pd.read_csv(path/'sample_manifest.csv')
    with np.load(path/f'R{n}.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['patch_id'],md.patch_id)
        np.testing.assert_array_equal(z['y'],md.corrected_label)
        return dict(X=z['X'],y=z['y'],raw=z['raw'],manifest=md)
def edges(n):
    a,b=GRIDS[n]
    ed=[(i*b+j,i*b+j+1) for i in range(a) for j in range(b-1)]+[(i*b+j,(i+1)*b+j) for i in range(a-1) for j in range(b)]
    assert len(ed)==2*n-a-b
    return np.asarray(ed).T
def aliases(n):
    E=edges(n).shape[1]
    w=lambda q:min(range(1,92),key=lambda h:(abs((n+2)*h+1-q),h))
    return {'C6':9,'B1':w(91),'B2':w(3*n+E+1),'B3':w(10*n+E+1)}
def canonical(n):
    al=aliases(n);unique={}
    for tag,h in al.items():unique.setdefault(h,tag)
    return {tag:unique[h] for tag,h in al.items()}
def init(n):
    arr=np.random.RandomState(seed).uniform(-.05,.05,(3,n,3)).astype(np.float32)
    if n==8:return m.archived.coefficients(arr)
    rows=[]
    for k in range(0,n,8):
        rows.append(m.archived.coefficients(arr[:,k:k+8]))
    return np.concatenate(rows)
def zvalues(phi,co,n):
    z=np.einsum('nik,ik->ni',phi,co);l,r=edges(n)
    return np.column_stack((z.mean(1),z,z[:,l]*z[:,r]))
def design(phi,n,tag,co=None):
    if tag in ('T1','T2'):
        raw=phi.reshape(len(phi),3*n)
        if tag=='T1':return raw
        l,r=edges(n);v=(phi[:,l,:,None]*phi[:,r,None,:]).reshape(len(phi),9*len(l))
        return np.column_stack((raw,v))
    z=zvalues(phi,co,n)
    return {'A-M1':z[:,:1],'A-M2':z[:,:1],'A-M3':z[:,1:n+1],'A-M4':z[:,1:]}[tag]
def objective(phi,y,theta,gradient=False):
    if theta.shape[0]==8:return m.objective(phi,y,theta,gradient)
    n=theta.shape[0];co=m.axes(theta)
    logit=(2/n)*np.einsum('nik,ik->n',phi,co)
    loss=float(np.mean(np.logaddexp(0.,logit)-y*logit))
    if not gradient:return loss
    a,b=theta.T
    da=np.stack((np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),-np.sin(a)),axis=1)
    db=np.stack((-np.sin(a)*np.sin(b),np.sin(a)*np.cos(b),np.zeros(n)),axis=1)
    raw=(2/n)*np.einsum('n,nik->ik',(expit(logit)-y)/len(y),phi)
    return loss,np.column_stack(((raw*da).sum(1),(raw*db).sum(1)))

def step(phi,y,t,first,second,j):
    if len(t)==8:return m.step_adam(phi,y,t,first,second,j)
    loss,grad=objective(phi,y,t,True)
    first=.9*first+.1*grad;second=.999*second+.001*grad*grad
    t=t-.01*(first/(1-.9**j))/(np.sqrt(second/(1-.999**j))+1e-8)
    return t,first,second,loss,grad

def verify():
    assert Path(sys.prefix).name=='region_quantum'
    assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='region-n-revision'
    assert all(x['num_threads']==1 for x in threadpool_info())
    hashes={}
    for base in (DATA,PILOT,OUT.parent/'exp-009f.udq3Z3',OUT.parent/'exp-013b.NpPVEh'):
        for line in (base/'SHA256SUMS').read_text().splitlines():
            h,path=line.split(maxsplit=1);q=base/path.lstrip('*')
            if base==DATA and not any(k in path for k in ('K64','native_summary','config.json','reference_hashes','region8_replay','nested_verification','edges.csv')):continue
            assert sha(q)==h,q
            hashes[str(q)]=h
    for key in ('config.json','freeze.py','study015.py','run.sh'):hashes[str(OUT/key)]=sha(OUT/key)
    assert [int(x) for x in pd.read_csv(DATA/'native_summary.csv').eligible]==[56178,56167,56162,56154,56036,56031]
    policy=read(DATA/'config.json')
    assert policy['label']=={'nodata':-1,'negative_code':0,'positive_code':1,'minimum_valid':.9,'positive':.1,'negative':.01}
    assert '50%' in policy['eligibility']
    rows=[];rng=np.random.default_rng(1507)
    for f,n in PAIRS:
        tr=load(f,n,'train');d=root(f,n);d.mkdir(parents=True,exist_ok=True)
        bs=np.load(ref.root(f)/'archived_batches.npy')
        np.testing.assert_array_equal(bs,ref.batch_plan(f))
        np.save(d/'batches.npy',bs)
        mu=tr['raw'].mean(0,dtype=float);scale=tr['raw'].std(0,dtype=float);scale=np.where(scale<1e-8,1.,scale)
        with np.load(source(f)/f'R{n}_scaler.npz') as z:
            np.testing.assert_array_equal(z['mean'],mu);np.testing.assert_array_equal(z['scale'],scale)
        overlaps=[];roles=[]
        for k,count in zip(ROLE,(4000,2000,2000)):
            v=load(f,n,k);raw=v['raw'];md=v['manifest'];roles.append(md)
            np.testing.assert_array_equal(v['X'],((raw-mu)/scale).astype(np.float32))
            assert len(md)==md.patch_id.nunique()==count and v['X'].shape==(count,n)
            np.testing.assert_array_equal(md.order,np.arange(count))
            history=ref.data(f,k)
            overlaps.append(int(md.patch_id.isin(history['manifest'].patch_id).sum()))
        for key in ('patch_id','scene_id','event_id','geography'):
            sets=[set(t[key]) for t in roles];assert len(set.union(*sets))==sum(map(len,sets))
        ed=pd.read_csv(DATA/'edges.csv').query('N==@n').sort_values('order')
        np.testing.assert_array_equal(edges(n).T,ed[['source','target']])
        co=init(n);theta=m.to_angles(co)
        np.testing.assert_allclose(m.axes(theta),co,atol=TOL,rtol=0)
        if n==8:
            np.testing.assert_array_equal(co,ref.initial(f))
            np.testing.assert_array_equal(zvalues(m.basis(tr['X'][:64]),co,n),m.obs(m.basis(tr['X'][:64]),co))
        phi=m.basis(tr['X'][:64]);y=tr['y'][:64]
        t1=design(phi,n,'T1');t2=design(phi,n,'T2')
        assert t1.shape[1]==3*n and t2.shape[1]==3*n+9*edges(n).shape[1]
        if n==8:np.testing.assert_array_equal(t2,m.expanded(phi,2))
        _,g=objective(phi,y,theta,True)
        v=rng.normal(size=theta.shape);v/=np.linalg.norm(v);h=1e-5
        error=abs((objective(phi,y,theta+h*v)-objective(phi,y,theta-h*v))/(2*h)-np.sum(g*v))
        assert error<2e-9
        z=np.zeros_like(theta)
        candidates=[step(phi,y,theta,z,z,1) for _ in range(2)]
        for x,y1 in zip(*candidates):np.testing.assert_array_equal(x,y1)
        q=d/'preflight_checkpoint.npz';np.savez(q,theta=candidates[0][0],first=candidates[0][1],second=candidates[0][2])
        with np.load(q) as ck:
            after=step(phi,y,ck['theta'],ck['first'],ck['second'],2)
        direct=step(phi,y,*candidates[0][:3],2)
        for x,y1 in zip(after,direct):np.testing.assert_array_equal(x,y1)
        np.save(d/'initial_coefficients.npy',co)
        np.save(d/'initial_angles.npy',theta)
        rows.append(dict(event=FOLDS[f],fold=f,N=n,train=4000,calibration=2000,evaluation=2000,
                         train_overlap_EXP009F=overlaps[0],cal_overlap_EXP009F=overlaps[1],eval_overlap_EXP009F=overlaps[2],
                         gradient_direction_error=error,checkpoint_exact=True,scaler_exact=True))
    save('verification',rows)
    (OUT/'input_sha256.json').write_text(json.dumps(hashes,indent=2))
    print('Preflight passed for all 12 fold/grid cells.',flush=True)

def train_adam(tr,phi,n,d):
    start=perf_counter();theta=np.load(d/'initial_angles.npy');first=np.zeros_like(theta);second=first.copy()
    batches=np.load(d/'batches.npy');y=tr['y'];history=[]
    mon=np.random.default_rng(633).choice(len(y),256,replace=False)
    def monitor(i):
        prob=e.readout.probs(zvalues(phi[mon],m.axes(theta),n)[:,0])
        return dict(monitor_auc=roc_auc_score(y[mon],prob),monitor_bce=log_loss(y[mon],prob,labels=[0,1]))
    history.append(dict(step=0,**monitor(0)))
    for j,idx in enumerate(batches,1):
        before=theta.copy()
        theta,first,second,loss,g=step(phi[idx],y[idx],theta,first,second,j)
        err=float(abs(np.linalg.norm(m.axes(theta),axis=1)-1).max())
        assert err<TOL and np.isfinite(loss)
        row=dict(step=j,loss=loss,gradient_norm=np.linalg.norm(g),update_norm=np.linalg.norm(theta-before),unit_norm_error=err)
        if j in (120,250,500,750,1000):row.update(monitor(j))
        history.append(row)
        if j%25==0 or j==120:np.savez(d/f'Adam_{j:04d}.npz',theta=theta,first=first,second=second,step=j)
    pd.DataFrame(history).to_csv(d/'adam_history.csv',index=False)
    return m.axes(theta),perf_counter()-start

def models(n):
    K=CFG['archive_classical']
    for tag,ctor,opt,wt in [('C1',LogisticRegression,'lr',None),('C2',LogisticRegression,'lr','balanced'),
                            ('C3',SVC,'svm',None),('C4',SVC,'svm','balanced')]:
        yield tag,ctor(**K[opt],class_weight=wt)
    can=canonical(n)
    for tag,h in aliases(n).items():
        if can[tag]==tag:yield tag,MLPClassifier(**{**K['mlp'],'hidden_layer_sizes':(h,)})
    for tag in ('A-M1','A-M2','A-M3','A-M4','T1','T2'):
        yield tag,None if tag=='A-M1' else e.LogisticRegression(**e.readout.SETTINGS)
def model_input(tag,x,phi,n,co):
    return design(phi,n,tag,co) if tag.startswith(('A-','T')) else x

def predict(model,design):
    if model is None:
        prob=e.readout.probs(design[:,0]);return prob,prob,np.full(len(prob),np.nan)
    prob=model.predict_proba(design)[:,1]
    if isinstance(model,SVC):return prob,model.decision_function(design),model.predict(design)
    return prob,prob,np.full(len(prob),np.nan)

def output(path,data,preds,cut):
    md=data['manifest'][['patch_id','scene_id','event_id','order']]
    out=[]
    for tag,(pr,score,native) in preds.items():
        assert np.isfinite(pr).all() and np.isfinite(score).all()
        out.append(md.assign(y=data['y'],model=tag,probability=pr,rank_score=score,cutoff=cut[tag],
                             predicted=(pr>=cut[tag]).astype(int),fixed=(pr>=.5).astype(int),native=native))
    pd.concat(out).to_csv(path,index=False,float_format='%.17g')

def fit(pair):
    f,n=pair;d=root(f,n)
    if (d/'thresholds.json').exists():return
    tr=load(f,n,'train');cal=load(f,n,'calibration')
    tick=perf_counter();trphi=m.basis(tr['X']);caphi=m.basis(cal['X']);basis=perf_counter()-tick
    co,secs=train_adam(tr,trphi,n,d);np.save(d/'coefficients.npy',co)
    preds={};cost=[];desc={}
    for tag,model in models(n):
        tick=perf_counter();x=model_input(tag,tr['X'],trphi,n,co);v=model_input(tag,cal['X'],caphi,n,co);features=perf_counter()-tick
        tick=perf_counter()
        with warnings.catch_warnings(record=True) as noted:
            warnings.simplefilter('always')
            if model is not None:model.fit(x,tr['y'])
        took=perf_counter()-tick
        dst=d/f'{tag}.joblib';joblib.dump(model,dst)
        reloaded=joblib.load(dst)
        preds[tag]=predict(reloaded,v)
        if isinstance(model,MLPClassifier):
            size=sum(y.size for y in model.coefs_+model.intercepts_);width=aliases(n)[tag]
            assert size==(n+2)*width+1 and model.n_iter_==1000 and model._optimizer.t==16000
            pd.DataFrame({'epoch':np.arange(1,model.n_iter_+1),'loss':model.loss_curve_}).to_csv(d/f'{tag}_history.csv',index=False)
            extra=dict(updates=model._optimizer.t,epochs=model.n_iter_,sample_evaluations=int(model.t_),
                       first_epoch_loss=float(model.loss_curve_[0]),final_loss=float(model.loss_),cap=model.n_iter_==1000)
        elif isinstance(model,SVC):
            size=model.support_.size+3
            extra=dict(support_vectors=int(model.support_.size),support_bytes=model.support_vectors_.nbytes,
                       iterations=model.n_iter_.tolist(),fit_status=int(model.fit_status_),gamma=float(model._gamma))
        elif model is None:size=0;extra={}
        else:size=model.coef_.size+1;extra=dict(iterations=model.n_iter_.tolist(),cap=bool(model.n_iter_[0]>=2000))
        upstream=2*n if tag.startswith('A-') else 0
        desc[tag]=dict(readout_scalars=int(size),params=int(size+upstream),coordinates=int(size+upstream) if upstream else None,
                       width=aliases(n).get(tag),dimension=x.shape[1])
        cost.append(dict(model=tag,fit_s=took,feature_s=features+basis if tag.startswith(('A-','T')) else features,
                         storage_bytes=dst.stat().st_size,feature_bytes=x.nbytes,scaling_s=0.,
                         encoder_s=secs if upstream else 0,warnings=[str(w.message) for w in noted],**desc[tag],**extra))
    for tag,original in canonical(n).items():
        if tag!=original:preds[tag]=preds[original];desc[tag]=desc[original]
    cuts={tag:p.B.threshold_for(cal['y'],arr[0]) for tag,arr in preds.items()}
    output(d/'calibration.csv',cal,preds,cuts)
    e.write(d/'fit.json',dict(models=cost,aliases=canonical(n),basis_fit_s=basis,encoder_s=secs,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    e.write(d/'thresholds.json',cuts)
    print(f'Fitted {FOLDS[f]} Region{n}: {len(cost)} unique and {len(cuts)} named arms.',flush=True)

def evaluate(pair):
    f,n=pair;d=root(f,n);v=load(f,n,'evaluation')
    co=np.load(d/'coefficients.npy');tick=perf_counter();phi=m.basis(v['X']);basis=perf_counter()-tick
    cuts=read(d/'thresholds.json');preds={};cost=[]
    for tag in cuts:
        canonical_tag=canonical(n).get(tag,tag)
        if canonical_tag!=tag:continue
        clf=joblib.load(d/f'{tag}.joblib')
        tick=perf_counter();features=model_input(tag,v['X'],phi,n,co);elapsed=perf_counter()-tick
        preds[tag]=predict(clf,features)
        cost.append(dict(model=tag,inference_s=perf_counter()-tick+(basis if tag.startswith(('A-','T')) else 0),eval_feature_s=elapsed))
    for tag,orig in canonical(n).items():
        if tag!=orig:preds[tag]=preds[orig]
    output(d/'evaluation.csv',v,preds,cuts)
    e.write(d/'evaluation_cost.json',cost)
def run():
    for q,h in read(OUT/'input_sha256.json').items():assert sha(q)==h,q
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(fit,PAIRS))
    jobs=[root(f,n) for f,n in PAIRS]
    assert sum(len(read(d/'thresholds.json')) for d in jobs)==168
    assert sum(len(read(d/'fit.json')['models']) for d in jobs)==162
    files=[q for d in jobs for q in d.iterdir() if q.suffix=='.joblib' or q.name in ('thresholds.json','calibration.csv','coefficients.npy','Adam_1000.npz')]
    seal={str(q):sha(q) for q in [OUT/'config.json',*files]}
    e.write(OUT/'evaluation_seal.json',seal)
    assert seal==read(OUT/'evaluation_seal.json')
    print('Sealed 168 named thresholds for 162 unique fit/readout configurations before evaluation.',flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(evaluate,PAIRS))
if __name__=='__main__':{'verify':verify,'run':run}[sys.argv[1]]()
