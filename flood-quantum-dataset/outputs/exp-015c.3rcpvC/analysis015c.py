"""Independently score available sealed predictions and summarize the entangled pilot."""
from production015c import *
from audit015 import independent_threshold,metrics,decisions
from preflight015c import save
refs=['C4','C6','A-M2','A-M3','A-M4','T1','T2']
fields=['roc_auc','pr_auc','average_precision','f1','balanced_accuracy','accuracy','precision','recall','specificity',
        'log_loss','brier','predicted_positive_fraction']

def linked_predictions(f,n,role):
    root0=root(f,n)
    q=old.e.read(root0/f'{role}.csv')
    cc=old.e.read(old.root(f,n)/f'{role}.csv')
    return pd.concat([q,cc[cc.model.isin(refs)]],ignore_index=True)

def trained_mechanism(f,n):
    d=root(f,n);out=[]
    for stage in ('initial','final'):
        path=d/f'diagnostic_{stage}.npz'
        with np.load(path) as r:obs=r['obs']
        z=obs[:,1:n+1];j=obs[:,n+1:]
        a,b=np.asarray(edge_list(n)).T;p=z[:,a]*z[:,b];c=j-p
        for k,v in [('Z',z),('J',j),('P',p),('C',c)]:
            sv=np.linalg.svd(v-v.mean(0),compute_uv=False)
            pp=sv**2/sum(sv**2)
            np.savez(d/f'geometry_{stage}_{k}.npz',covariance=np.cov(v,rowvar=False),singular_values=sv)
            out.append(dict(event=events[f],N=n,stage=stage,group=k,mean=v.mean(),sd=v.std(),abs_mean=abs(v).mean(),
                            abs_max=abs(v).max(),effective_rank=np.exp(-sum(pp[pp>0]*np.log(pp[pp>0]))),
                            mean_within_patch_var=v.var(1).mean(),mean_Z_saturation=(abs(obs[:,0])>=.99).mean()))
    return out

def pairs():
    work=[('primary',*q) for q in cfg['principal']]
    for n in (8,16):
        for a,b in [('M2','M1'),('M3','M2'),('M4','M3'),('M4','M5'),('M6','M3')]:
            work.append(('readout',n,a,n,b))
        for pfx in ('std-','raw-'):
            for b in ('H7','H10','H11','H11-A'):
                work.append(('hybrid',n,pfx+'H8',n,pfx+b))
            for k in ('C4','C6','A-M2','A-M4','T2'):
                work.append(('reference',n,pfx+'H8',n,k))
        for k in ('C4','C6','A-M2','A-M4','T2'):
            work.append(('reference',n,'M4',n,k))
    work.append(('raw_resolution',16,'raw-H8',8,'raw-H8'))
    for n in (8,16):
        for key in H:work.append(('standardized_raw',n,'std-'+key,n,'raw-'+key))
    return work

def main():
    seal=read(OUT/'evaluation_seal.json')
    for q,h in seal.items():assert sha(q)==h
    rows=[];geo=[];cost=[];ent=[];loss=[]
    for f,n in JOBS:
        site=root(f,n)
        ev=linked_predictions(f,n,'evaluation');cal=linked_predictions(f,n,'calibration')
        for role,rows0 in [('evaluation',ev),('calibration',cal)]:
            v=old.load(f,n,role)
            with np.load(site/f'{role}_observables.npz') as stored:
                x=designs({k:stored[k] for k in stored.files})
            for tag,r in rows0.groupby('model'):
                np.testing.assert_array_equal(r.patch_id,v['manifest'].patch_id)
                np.testing.assert_array_equal(r.y,v['y'])
                if tag not in refs:
                    clf,sc=joblib.load(site/f'{tag}.joblib')
                    z=x[tag]
                    p0=sigmoid(2*z[:,0].astype(np.float32)) if clf is None else clf.predict_proba(z if sc is None else sc.transform(z))[:,1]
                    np.testing.assert_allclose(p0,r.probability,atol=2e-12,rtol=0)
        for tag,d in ev.groupby('model'):
            v=cal[cal.model==tag]
            thr=independent_threshold(v.y.to_numpy(),v.probability.to_numpy());assert thr==d.cutoff.iloc[0]
            y,pr,sc=(d[k].to_numpy() for k in ('y','probability','rank_score'))
            z=metrics(y,pr,sc)
            for label,cut,decision in [('frozen',thr,'predicted'),('fixed',.5,'fixed')]:
                v=pr>=cut;np.testing.assert_array_equal(v,d[decision])
                rows.append(dict(event=events[f],N=n,model=tag,variant=label,threshold=cut,**z,**decisions(y,v)))
        geo.extend(trained_mechanism(f,n))
        for name in ('initial','final'):
            ent.append(pd.read_csv(site/f'entropy_{name}.csv').assign(event=events[f],N=n,stage=name))
        m=read(site/'fit.json');t=read(site/'evaluation.json')
        for r in m['readouts']:
            active=next(q['upstream_active'] for q in pd.read_csv(OUT/'readout_design.csv').query("N==@n and model==@model",local_dict={'n':n,'model':r['model']}).to_dict('records'))
            quantum=r['model'].startswith('M') or r['model'].split('-')[-1] in ('H7','H8')
            cost.append(dict(N=n,event=events[f],**r,optimizer_s=m['optimizer_seconds'] if quantum else 0.,active_scalars=active+r['readout_params'],
                             evaluation_s=t['readout_seconds'][r['model']]+(t['extraction_seconds'] if quantum else 0.),
                             evaluation_readout_s=t['readout_seconds'][r['model']],
                             peak_rss_kib=m['peak_rss_kib']))
        h=pd.read_csv(site/'history.csv');loss.append(h.assign(event=events[f],N=n))
    assert len(rows)==300
    save('consolidated',rows);save('training_geometry',geo);save('costs',cost)
    pd.concat(ent).to_csv(OUT/'entropy.csv',index=False);pd.concat(loss).to_csv(OUT/'training_history.csv',index=False)
    m=pd.DataFrame(rows).query("variant=='frozen'")
    save('macro',m.groupby(['N','model'])[fields].mean().reset_index())
    base=m.set_index(['N','model','event']).sort_index()
    c=pd.DataFrame(cost).set_index(['N','model','event']).sort_index()
    effects=[];screens=[]
    for kind,n,a,k,b in pairs():
        delta=base.loc[n,a][fields]-base.loc[k,b][fields];rank=delta.roc_auc
        row=dict(kind=kind,N=n,model=a,baseline_N=k,baseline=b,**delta.mean(),**rank.to_dict(),
                 wins=(rank>0).sum(),worst=rank.min())
        if (n,a) in c.index and (k,b) in c.index:
            row.update({j:(c.loc[n,a][j]-c.loc[k,b][j]).mean() for j in ('optimizer_s','active_scalars','evaluation_s')})
        effects.append(row)
        if kind=='primary':
            t=cfg['screen']
            flags=dict(auc=row['roc_auc']>=t['auc'],wins=row['wins']>=t['wins'],worst=row['worst']>=t['worst'],
                        pr=row['pr_auc']>=t['pr'],f1=row['f1']>=t['f1'],log_loss=row['log_loss']<=t['log_loss'],
                        brier=row['brier']<=t['brier'],numerical=True)
            screens.append(dict(N=n,model=a,baseline_N=k,baseline=b,**flags,passed=all(flags.values())))
    for label,h,k in [('joint uptake','M4','M5'),('standardized joint uptake','std-H8','std-H7'),('raw joint uptake','raw-H8','raw-H7')]:
        delta=(base.loc[16,h][fields]-base.loc[16,k][fields])-(base.loc[8,h][fields]-base.loc[8,k][fields])
        effects.append(dict(kind=label,model=h,baseline=k,**delta.mean(),**delta.roc_auc.to_dict(),
                            wins=(delta.roc_auc>0).sum(),worst=delta.roc_auc.min()))
    save('contrasts',effects);save('screen',screens)
if __name__=='__main__':main()
