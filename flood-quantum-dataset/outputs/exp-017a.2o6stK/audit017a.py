"""Independently reproduce every predictive metric from sealed shot predictions."""
import shot017a as s
from shot017a import np,pd
from scipy.stats import rankdata


def metrics(y,prob,decision):
    p=prob.astype(float)
    pos=y==1
    count=pos.sum()
    neg=len(y)-count
    ranks=rankdata(p,method='average')
    roc=(ranks[pos].sum()-count*(count+1)/2)/(count*neg)
    order=np.argsort(-p,kind='stable')
    grouped=np.r_[np.flatnonzero(p[order][:-1]!=p[order][1:]),len(p)-1]
    tp=np.cumsum(pos[order])[grouped]
    precision=np.r_[1,tp/(grouped+1)]
    recall=np.r_[0,tp/count]
    q=p.clip(1e-6,1-1e-6)
    hits=np.count_nonzero(pos&decision)
    return dict(roc_auc=roc,pr_auc=np.trapezoid(precision,recall),f1=2*hits/(count+decision.sum()),
                log_loss=-np.mean(np.where(pos,np.log(q),np.log1p(-q))),brier=np.mean((p-y)**2),
                sensitivity=hits/count,specificity=np.count_nonzero(~pos&~decision)/neg)


def audit():
    results=[]
    exact_recovered=[]
    for role in s.ROLES:
        table=pd.read_csv(s.OUT/f'{role}_metrics.csv',float_precision='round_trip')
        assert len(table)==2100
        for n in s.WIDTHS:
            for f in s.FOLDS:
                s.guard()
                event=s.C['folds'][str(f)]
                data,dense,cuts,heads,reference,old_sig=s.archive.load_cohort(f,n,role)
                exact_signals=np.column_stack((dense['Z'],dense['J']))
                control=s.frozen_predict(data['X'],exact_signals[:,None,None,:],heads)
                for tag in s.HEADS:
                    error=float(abs(control[tag][:,0,0].astype(float)-reference[tag][0]).max())
                    assert error<=1e-8,(role,n,event,tag,error)
                    exact_recovered.append(dict(role=role,event=event,N=n,model=tag,exact_head_error=error))
                sig=s.archive.digest(dict(source=old_sig,config=s.sha(s.OUT/'config.json'),code=s.sha(s.OUT/'shot017a.py')))
                base=s.OUT/'tasks'/f'outer-{f:02d}'/f'R{n}'/role
                saved=s.read_batch(base/'predictions.npz')
                ids=data['manifest'].patch_id.to_numpy(dtype=str)
                assert saved['signature'].item()==sig
                np.testing.assert_array_equal(saved['ids'],ids)
                np.testing.assert_array_equal(saved['labels'],data['y'])
                cov=s.read_batch(base/'shared_covariance.npz')
                np.testing.assert_array_equal(cov['shots'],s.SHOTS)
                for i in range(0,len(ids),s.C['batch']):
                    d=base/f'{i:04d}_dist.npz'
                    b=s.read_batch(base/f'{i:04d}_measure.npz')
                    assert b['signature'].item()==sig and s.checked(d)
                    assert b['distribution_sha256'].item()==d.with_suffix('.sha256').read_text().strip()
                    j=i+len(b['ids'])
                    np.testing.assert_array_equal(b['ids'],ids[i:j])
                    for tag in s.HEADS:
                        np.testing.assert_array_equal(b[tag],saved[tag][i:j])
                for tag in s.HEADS:
                    ref_p,ref_d=reference[tag]
                    y=data['y']
                    cut=cuts[tag]
                    basem=metrics(y,ref_p,ref_d)
                    subset=table.loc[(table.N==n)&(table.event==event)&(table.model==tag)].set_index(['seed','shots'])
                    assert len(subset)==35
                    for j,seed in enumerate(s.SEEDS):
                        for k,shots in enumerate(s.SHOTS):
                            p=saved[tag][:,j,k]
                            d=p>=cut
                            dst=metrics(y,p,d)
                            row=subset.loc[(seed,shots)]
                            assert row.disagreements==np.count_nonzero(ref_d!=d)
                            errs=[abs(dst[key]-row[key]) for key in dst]+[abs(basem[key]-row[key+'_exact']) for key in basem]
                            assert max(errs)<1e-12,(role,n,event,tag,seed,shots,max(errs))
                            results.append(dict(role=role,event=event,N=n,model=tag,seed=seed,shots=int(shots),
                                                disagreement_count=int(np.count_nonzero(ref_d!=d)),max_metric_difference=float(max(errs))))
                print(f'Independent audit {role} R{n} {event}',flush=True)
    assert len(results)==4200
    s.save_csv(s.OUT/'independent_metrics.csv',results)
    s.save_csv(s.OUT/'exact_head_control.csv',exact_recovered)
    s.save_json(s.OUT/'independent_audit.json',dict(cells=len(results),metric_values=len(results)*14,
                 maximum_exact_head_error=max(x['exact_head_error'] for x in exact_recovered),
                 max_abs_error=max(x['max_metric_difference'] for x in results),all_batch_predictions_and_distribution_digests_verified=True))


if __name__=='__main__':
    audit()
