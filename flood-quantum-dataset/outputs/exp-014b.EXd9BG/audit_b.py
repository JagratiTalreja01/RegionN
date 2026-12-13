"""Replay saved outputs, including deterministic H1 references, and quantify geometry."""
from study_b import *
import gzip
from itertools import product
from scipy.stats import spearmanr,rankdata
from sklearn.metrics import r2_score,explained_variance_score,log_loss,brier_score_loss

OUTREF=B/'consolidated.csv'
FI=['roc_auc','pr_auc','average_precision','log_loss','brier','f1','balanced_accuracy','accuracy','precision','recall','specificity','predicted_positive_fraction']
def save(key,v):pd.DataFrame(v).to_csv(OUT/f'{key}.csv',index=False)
def former(f,s,role):
    q=arch.predictions(f,s,role)
    own=e.read(adam(f,s)/f'{role}_predictions.csv')
    controls=e.read(adam(f,7)/f'{role}_predictions.csv')
    return pd.concat([q[q.model.isin(REF)],own[own.model.isin(['A-M2','A-M3','A-M4'])],controls[controls.model.isin(['T1','T2'])]],ignore_index=True)
def localscore(f,s,role):
    q=e.read(source(f,s)/f'{role}_predictions.csv')
    q=q[q.model.isin(NAMES)]
    if s!=7:
        x=e.read(source(f,7)/f'{role}_predictions.csv')
        q=pd.concat([q,x[x.model.str.endswith('-H1')]])
    return q

def loads(f,s,role):
    with np.load(source(f,s)/f'{role}_features.npz') as z:return {k:z[k] for k in ['X','Z','J','P','C','A','S','K','D3']}

def geometry(f,s,g):
    d=root(f,s);d.mkdir(parents=True,exist_ok=True)
    rows=[];coeffs=[]
    for label,h in product(['std','raw'],['H7','H8','H10']):
        tag=label+'-'+h
        x=a.matrix(g,H[h]);cl,sc=estimator(f,s,tag)
        design=x if sc is None else sc.transform(x)
        if sc is not None:
            check=StandardScaler().fit(x)
            np.testing.assert_array_equal(sc.mean_,check.mean_)
            np.testing.assert_array_equal(sc.scale_,check.scale_)
        mu=x.mean(0);sd=x.std(0)
        weight=cl.coef_[0];orig=weight if sc is None else weight/sc.scale_
        bias=float(cl.intercept_[0] if sc is None else cl.intercept_[0]-orig@sc.mean_)
        original=x@orig+bias
        np.testing.assert_allclose(original,cl.decision_function(design),rtol=0,atol=TOL)
        xx=design-design.mean(0)
        sv=np.linalg.svd(xx,compute_uv=False)
        prob=sv[sv>0]**2;prob/=sum(prob)
        groups={};first=0
        for name in H[h]:
            last=first+g[name].shape[1]
            groups[name]=design[:,first:last]@weight[first:last]
            first=last
        e.npz(d/f'{tag}_geometry.npz',means=mu,sd=sd,coefficients_fitted=weight,coefficients_original=orig,
              bias_original=bias,covariance=np.cov(design,rowvar=False),singular_values=sv,**groups)
        rows.append(dict(event=EVENTS[f],seed=s,model=tag,min_sd=sd.min(),max_sd=sd.max(),constant=(sd==0).sum(),
                         near_constant=((sd>0)&(sd<1e-10)).sum(),rank=np.linalg.matrix_rank(xx),
                         effective_rank=np.exp(-sum(prob*np.log(prob))),condition=sv[0]/sv[-1],
                         squared_weight_norm=weight@weight,half_l2_at_C1=weight@weight/2,original_weight_norm=np.linalg.norm(orig),
                         **{f'{k}_logit_sd':v.std() for k,v in groups.items()}))
    return rows

def reconstruction(f,s,role,g):
    d=source(f,s);dest=root(f,s)
    tag={'train':'oof','calibration':'calibration','evaluation':'evaluation'}[role]
    rows=[];cov=[]
    with np.load(d/f'D3_{tag}.npz') as z:
        for target in a.NAMES:
            y=g[target];v=z[target]
            if role=='train':
                data=p0.data(f,'train');splits=a.group_splits(data)
                manifest=pd.read_csv(d/'crossfit_manifest.csv')
                np.testing.assert_array_equal(manifest.patch_id,data['manifest'].patch_id)
                for k,(tr,val) in enumerate(splits):
                    model,sc=joblib.load(d/f'D3_{target}_cv{k}.joblib')
                    np.testing.assert_array_equal(sc.mean_,StandardScaler().fit(g['D3'][tr]).mean_)
                    np.testing.assert_array_equal(manifest.crossfit_fold.to_numpy()[val],k)
                    np.testing.assert_allclose(a.recon_pred(model,sc,g['D3'][val]),v[val],atol=TOL,rtol=0)
            else:
                model,sc=joblib.load(d/f'D3_{target}_full.joblib')
                np.testing.assert_array_equal(sc.mean_,StandardScaler().fit(loads(f,s,'train')['D3']).mean_)
                np.testing.assert_allclose(a.recon_pred(model,sc,g['D3']),v,atol=TOL,rtol=0)
            err=y-v;sv=np.linalg.svd(err-err.mean(0),compute_uv=False)
            energy=sv**2/sum(sv**2)
            cov.append(dict(event=EVENTS[f],seed=s,target=target,role=role,effective_rank=np.exp(-sum(energy*np.log(energy))),
                            rank=np.linalg.matrix_rank(err-err.mean(0)),rmse=np.sqrt(np.mean(err**2))))
            e.npz(dest/f'D3_{target}_{role}_residual.npz',covariance=np.cov(err,rowvar=False),singular_values=sv,residual=err)
            for k,(actual,pred) in enumerate(zip(y.T,v.T)):
                rows.append(dict(event=EVENTS[f],seed=s,target=target,role=role,observable=k,
                                 r2=r2_score(actual,pred),rmse=np.sqrt(np.mean((actual-pred)**2)),mae=np.mean(abs(actual-pred)),
                                 explained_variance=explained_variance_score(actual,pred),pearson=np.corrcoef(actual,pred)[0,1],
                                 spearman=spearmanr(actual,pred).statistic))
    return rows,cov

def met(f,s,ev,cal,prev,pilot):
    result=[]
    for tag,z in ev.groupby('model'):
        c=cal[cal.model==tag]
        y,prob,rank=(z[k].to_numpy() for k in ('y','probability','rank_score'))
        cutoff=a.prespecified_cut(c.y.to_numpy(),c.probability.to_numpy())
        assert abs(cutoff-z.cutoff.iloc[0])<TOL
        n=y.sum();rankmet=arch.old.ranking(y,rank)
        assert abs(rankmet['roc_auc']-(rankdata(rank)[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n)))<TOL
        for mode,thr,key in [('frozen',z.cutoff.iloc[0],'predicted'),('fixed',.5,'fixed')]:
            np.testing.assert_array_equal(prob>=thr,z[key])
            row=dict(event_id=f,event=EVENTS[f],seed=s,model=tag,variant=mode,threshold=thr,**rankmet,
                     log_loss=log_loss(y,np.clip(prob,1e-6,1-1e-6),labels=[0,1]),brier=brier_score_loss(y,prob),**arch.old.decision(y,z[key]))
            cols=[*FI,'threshold','tn','fp','fn','tp']
            if tag in REF:ref=prev.loc[(f,s,tag,mode)]
            elif (f,s) in PILOT:ref=pilot.loc[(f,tag,mode)]
            else:ref=None
            if ref is not None:np.testing.assert_allclose([row[k] for k in cols],ref[cols].to_numpy(float),atol=TOL,rtol=0,equal_nan=True)
            result.append(row)
    return result

def run():
    for q,h in p0.jsonread(OUT/'evaluation_seal.json').items():assert p0.SHA(q)==h,q
    previous=e.read(OUTREF).set_index(['event_id','seed','model','variant'])
    pilot=e.read(A/'consolidated.csv').set_index(['event_id','model','variant'])
    metrics=[];geom=[];recons=[];residual=[];resources=[];reconstruction_resources=[]
    with gzip.open(OUT/'heldout_predictions.csv.gz','wt') as stream:
        for f,s in PAIRS:
            roles={};train=loads(f,s,'train')
            np.testing.assert_array_equal(train['X'],loads(f,7,'train')['X'])
            geom.extend(geometry(f,s,train))
            for role in ROLES:
                g=train if role=='train' else loads(f,s,role)
                np.testing.assert_allclose(g['J'],g['P']+g['C'],rtol=0,atol=TOL)
                rows,shift=reconstruction(f,s,role,g);recons.extend(rows);residual.extend(shift)
                if role=='train':continue
                v=pd.concat([former(f,s,role),localscore(f,s,role)],ignore_index=True)
                assert len(v)==28*2000
                d=p0.data(f,role)
                np.testing.assert_array_equal(g['X'],loads(f,7,role)['X'])
                for name,z in v.groupby('model'):
                    np.testing.assert_array_equal(z.patch_id,d['manifest'].patch_id)
                    np.testing.assert_array_equal(z.y,d['y'])
                    if name in NAMES:
                        clf,sc=estimator(f,s,name);x=a.matrix(g,H[name.split('-')[1]])
                        np.testing.assert_allclose(clf.predict_proba(x if sc is None else sc.transform(x))[:,1],z.probability,atol=TOL,rtol=0)
                roles[role]=v
            metrics.extend(met(f,s,roles['evaluation'],roles['calibration'],previous,pilot))
            roles['evaluation'].assign(event=EVENTS[f],seed=s).to_csv(stream,index=False,header=(f,s)==PAIRS[0],float_format='%.17g')
            d=source(f,s);rf=p0.jsonread(d/'fit_resources.json')
            costs=rf['readouts']
            ev=p0.jsonread(d/'evaluation_resources.json')
            for x in costs:
                name=x['model']
                if name not in NAMES:continue
                inf=next(z for z in ev if z['model']==name)
                resources.append(dict(event=EVENTS[f],seed=s,model=name,pilot=(f,s) in PILOT,
                                      fit_s=x.get('fit_s',x.get('fit_seconds')),feature_seconds=rf['feature_seconds'],
                                      inference_s=inf.get('inference_s',inf.get('seconds')),
                                      eval_shared_features_s=inf.get('shared_feature_s',inf.get('shared_features_seconds')),
                                      peak_rss_kib=rf['peak_rss_kib'],iterations=x['iterations'],warnings=x.get('warnings',[])))
            for x in rf['reconstruction']:
                if x.get('family','D3')=='D3':reconstruction_resources.append(dict(event=EVENTS[f],seed=s,pilot=(f,s) in PILOT,**x))
            print(f'Audited {EVENTS[f]} seed {s}',flush=True)
    assert len(metrics)==2520 and len(resources)==378 and len(reconstruction_resources)==810
    for k,v in dict(consolidated=metrics,regularization=geom,reconstruction_scores=recons,residual_geometry=residual,
                    classification_resources=resources,reconstruction_resources=reconstruction_resources).items():save(k,v)

if __name__=='__main__':run()
