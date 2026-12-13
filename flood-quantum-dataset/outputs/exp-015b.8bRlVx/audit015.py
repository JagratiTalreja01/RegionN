"""Independent metric replay and training-only diagnostics."""
from study015 import *
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score,auc,precision_recall_curve,brier_score_loss
FIELDS=['roc_auc','pr_auc','average_precision','f1','balanced_accuracy','accuracy','precision','recall','specificity','predicted_positive_fraction','log_loss','brier']

def independent_threshold(y,pr):
    i=np.argsort(-pr,kind='stable');q=pr[i];l=y[i]
    last=np.r_[np.flatnonzero(q[:-1]!=q[1:]),len(q)-1]
    return q[last[np.argmax(2*l.cumsum()[last]/(last+1+y.sum()))]]

def metrics(y,prob,score):
    n=y.sum();rank=(rankdata(score)[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n))
    pr,rec,_=precision_recall_curve(y,score)
    np.testing.assert_allclose(rank,roc_auc_score(y,score),atol=TOL,rtol=0)
    return dict(roc_auc=rank,pr_auc=auc(rec,pr),average_precision=average_precision_score(y,score),
                log_loss=log_loss(y,np.clip(prob,1e-6,1-1e-6),labels=[0,1]),
                brier=brier_score_loss(y,prob))

def decisions(y,d):
    tp=np.sum((y==1)&d);tn=np.sum((y==0)&~d);fp=np.sum((y==0)&d);fn=np.sum((y==1)&~d)
    define=lambda n,p:n/p if p else np.nan
    rec=define(tp,tp+fn);sp=define(tn,tn+fp)
    return dict(f1=define(2*tp,2*tp+fp+fn),balanced_accuracy=(rec+sp)/2,accuracy=(tn+tp)/len(y),
                precision=define(tp,tp+fp),recall=rec,specificity=sp,predicted_positive_fraction=d.mean(),
                tn=tn,tp=tp,fn=fn,fp=fp,undefined='precision' if tp+fp==0 else '')

def analyze_train(f,n):
    d=root(f,n);tr=load(f,n,'train');x=tr['X'];phi=m.basis(x);co=np.load(d/'coefficients.npy')
    geo=[];coef=[];mlp=[]
    arrays=dict(X=x,A_Z=design(phi,n,'A-M3',co),A_ZP=design(phi,n,'A-M4',co),T1=design(phi,n,'T1'),T2=design(phi,n,'T2'))
    for tag,matrix in arrays.items():
        xc=matrix.astype(float)-matrix.mean(0,dtype=float)
        cov=xc.T@xc/(len(xc)-1)
        singular=np.linalg.svd(xc,compute_uv=False)
        power=singular[singular>0]**2;power/=power.sum()
        row=len(xc)*max(xc.shape)*np.finfo(float).eps
        rank=int((singular>singular[0]*max(xc.shape)*np.finfo(float).eps).sum())
        corr=np.corrcoef(xc,rowvar=False)
        geo.append(dict(event=FOLDS[f],N=n,matrix=tag,dimension=matrix.shape[1],rank=rank,
                        effective_rank=np.exp(-sum(power*np.log(power))),condition=singular[0]/singular[-1],
                        constant=int((matrix.std(0)==0).sum()),near_constant=int(((matrix.std(0)>0)&(matrix.std(0)<1e-8)).sum()),
                        corr_abs_ge_095=int(np.triu(abs(corr)>=.95,1).sum())))
        np.savez(d/f'geometry_{tag}.npz',covariance=cov,singular_values=singular,correlation=corr)
    for tag,_ in models(n):
        cl=joblib.load(d/f'{tag}.joblib')
        if hasattr(cl,'coef_'):
            coef.append(dict(event=FOLDS[f],N=n,model=tag,coefficient_norm=np.linalg.norm(cl.coef_),intercept=float(cl.intercept_[0])))
        if isinstance(cl,MLPClassifier):
            hidden=np.tanh(x@cl.coefs_[0]+cl.intercepts_[0])
            per=np.mean(abs(hidden)>=.99,axis=0)
            np.savez(d/f'{tag}_activations.npz',activations=hidden,saturation_fraction=per)
            mlp.append(dict(event=FOLDS[f],N=n,model=tag,width=hidden.shape[1],abs_activation_mean=np.mean(abs(hidden)),
                            saturated_activations=(abs(hidden)>=.99).mean(),units_at_least_half_saturated=int((per>=.5).sum())))
    return geo,coef,mlp

def run():
    for q,h in read(OUT/'evaluation_seal.json').items():assert sha(q)==h,q
    h=OUT.parent/'exp-013b.NpPVEh/consolidated.csv'
    historical=e.read(h).query("seed==7 and variant=='frozen' and model in ['C1','C2','C3','C4','C6','A-M1','A-M2','A-M3','A-M4','T1','T2']")
    historical=historical[historical.event_id.isin(FOLDS)]
    rows=[];resources=[];geom=[];coef=[];mlp=[];history=[];out=[]
    for f,n in PAIRS:
        d=root(f,n);cal=e.read(d/'calibration.csv');ev=e.read(d/'evaluation.csv')
        cost=read(d/'fit.json');inf={z['model']:z for z in read(d/'evaluation_cost.json')}
        for z in cost['models']:
            tag=z['model']
            resources.append(dict(event=FOLDS[f],fold=f,N=n,unique=True,input_dimension=n,**z,**{k:v for k,v in inf[tag].items() if k!='model'}))
        for tag,canon in cost['aliases'].items():
            if tag!=canon:
                z=next(z for z in cost['models'] if z['model']==canon).copy()
                z['model']=tag
                resources.append(dict(event=FOLDS[f],fold=f,N=n,unique=False,input_dimension=n,**z,**{k:v for k,v in inf[canon].items() if k!='model'}))
        roles={k:load(f,n,k) for k in ROLE[1:]}
        for k,df in [('calibration',cal),('evaluation',ev)]:
            dd=roles[k];phi=m.basis(dd['X']);co=np.load(d/'coefficients.npy')
            for tag,z in df.groupby('model'):
                np.testing.assert_array_equal(z.patch_id,dd['manifest'].patch_id)
                np.testing.assert_array_equal(z.scene_id,dd['manifest'].scene_id)
                np.testing.assert_array_equal(z.y,dd['y'])
                cl=joblib.load(d/f'{canonical(n).get(tag,tag)}.joblib')
                pr,score,native=predict(cl,model_input(tag,dd['X'],phi,n,co))
                np.testing.assert_allclose(pr,z.probability,atol=TOL,rtol=0)
                np.testing.assert_allclose(score,z.rank_score,atol=TOL,rtol=0)
                if isinstance(cl,SVC):np.testing.assert_array_equal(native,z.native)
        for tag,z in ev.groupby('model'):
            c=cal[cal.model==tag]
            cutoff=independent_threshold(c.y.to_numpy(),c.probability.to_numpy())
            assert cutoff==z.cutoff.iloc[0]
            y,pr,score=(z[k].to_numpy() for k in ('y','probability','rank_score'))
            base=metrics(y,pr,score)
            for mode,t,key in [('frozen',cutoff,'predicted'),('fixed',.5,'fixed')]:
                flag=pr>=t;np.testing.assert_array_equal(flag,z[key])
                ds=decisions(y,flag)
                legacy=archived.old.decision(y,flag)
                for k in ('f1','accuracy','precision','recall','balanced_accuracy','specificity','tn','tp','fn','fp'):
                    np.testing.assert_allclose(ds[k],legacy[k],atol=TOL,rtol=0,equal_nan=True)
                rows.append(dict(event=FOLDS[f],fold=f,N=n,model=tag,mode=mode,threshold=t,**base,**ds))
        g,c,h=analyze_train(f,n);geom.extend(g);coef.extend(c);mlp.extend(h)
        hist=pd.read_csv(d/'adam_history.csv').assign(event=FOLDS[f],N=n,model='A',epoch=np.nan)
        history.append(hist)
        for hp in d.glob('*_history.csv'):
            if hp.name=='adam_history.csv':continue
            history.append(pd.read_csv(hp).assign(event=FOLDS[f],N=n,model=hp.name.split('_')[0]))
        out.append(ev.assign(event=FOLDS[f],N=n))
        print(f'Audited {FOLDS[f]} R{n}',flush=True)
    assert len(rows)==336 and len(resources)==168 and sum(x['unique'] for x in resources)==162
    for name,v in dict(consolidated=rows,resources=resources,geometry=geom,coefficients=coef,hidden=mlp,historical=historical).items():save(name,v)
    pd.concat(history).to_csv(OUT/'histories.csv.gz',index=False,compression='gzip')
    pd.concat(out).to_csv(OUT/'evaluation_predictions.csv.gz',index=False,compression='gzip',float_format='%.17g')
if __name__=='__main__':run()
