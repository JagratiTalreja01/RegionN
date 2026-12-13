"""Seals the full fit panel before accessing retrospective evaluation rows."""
from fit import *
import csv
from sklearn.metrics import roc_auc_score,auc, average_precision_score,log_loss
from scipy.stats import rankdata
from threadpoolctl import threadpool_info
from importlib.metadata import version

R=O.parent/'exp-014b.EXd9BG'
MODELS=['C1','C2','C3','C4','C5','C6','A-M2','A-M4','T1','T2','E0-M4','raw-H8','std-H8']
METRICS=['roc_auc','pr_auc','f1','log_loss','brier','recall','specificity']

def table(path,rows):
    tmp=path.with_suffix(path.suffix+'.partial')
    assert not path.exists() and not tmp.exists()
    pd.DataFrame(rows).to_csv(tmp,index=False)
    tmp.replace(path)

def from_archive(path, base):
    entries=dict(s.split()[::-1] for s in (base/'SHA256SUMS').read_text().splitlines())
    assert sha(path)==entries['./'+str(path.relative_to(base))]
    return path

def metric(y,p,rank,cut):
    precision,recall,_=precision_recall_curve(y,rank)
    m={'roc_auc':roc_auc_score(y,rank),'pr_auc':auc(recall,precision),
       'average_precision':average_precision_score(y,rank),'log_loss':log_loss(y,np.clip(p,1e-6,1-1e-6),labels=[0,1]),'brier':np.mean((p-y)**2)}
    pred=p>=cut
    tp=int(np.sum(pred & (y==1)));fp=int(np.sum(pred & (y==0)))
    fn=int(np.sum(~pred & (y==1)));tn=int(np.sum(~pred & (y==0)))
    m.update(f1=2*tp/(2*tp+fp+fn),recall=tp/(tp+fn),specificity=tn/(tn+fp),tn=tn,tp=tp,fn=fn,fp=fp)
    # Independent Mann–Whitney ranks and threshold-grouped integral.
    pos=y.sum();neg=len(y)-pos
    ra=(rankdata(rank)[y==1].sum()-pos*(pos+1)/2)/(pos*neg)
    ix=np.argsort(-rank,kind='stable')
    q=rank[ix]; a=np.cumsum(y[ix])
    end=np.r_[np.flatnonzero(q[:-1]!=q[1:]),len(q)-1]
    prec=a[end]/(end+1); rec=a[end]/pos
    pr=np.trapezoid(np.r_[1,prec],np.r_[0,rec])
    eps=1e-6
    probs=np.clip(p,eps,1-eps)
    ll=-np.mean(y*np.log(probs)+(1-y)*np.log1p(-probs))
    positive=set(np.flatnonzero(pred));actual=set(np.flatnonzero(y))
    independent_counts=[len(positive&actual),len(positive-actual),len(actual-positive),len(set(range(len(y)))-(positive|actual))]
    np.testing.assert_array_equal(independent_counts,[tp,fp,fn,tn])
    alternate_brier=sum((float(a1)-int(a2))**2 for a1,a2 in zip(p,y,strict=True))/len(y)
    np.testing.assert_allclose([ra,pr,ll,alternate_brier],[m[k] for k in ('roc_auc','pr_auc','log_loss','brier')],atol=2e-7,rtol=0)
    return m

def seal():
    all_files={}
    for f in D['folds']:
        for s in D['seeds']:
            d=O/'fits'/f'{f:02}-{s}'
            fit_result=json.loads((d/'complete-10000.json').read_text())
            assert fit_result['exact_archived_trajectory'] and len(fit_result['checkpoints'])==4
            for p in d.iterdir():
                assert not p.name.endswith('.partial')
                all_files[str(p.relative_to(O))]=sha(p)
    record=dict(files=all_files,design_sha=sha(O/'design.json'),models=['Adam-1000','Adam-2000','Adam-5000','Adam-10000','LBFGS'],
                selected_primary_adam='Adam-5000',checkpoint_count=len(all_files),prior_look='all outer events previously examined; Ghana, India, Cambodia seed 7 were pilot events')
    p=O/'evaluation-release.json'
    if p.exists():
        assert json.loads(p.read_text())==record
    else: put(p,record)

def timed(fn):
    for _ in range(3): fn()
    values=[]
    for _ in range(12):
        t=time.perf_counter()
        fn()
        values.append((time.perf_counter()-t)*1000)
    return dict(ms_median=np.median(values),ms_q25=np.quantile(values,.25),ms_q75=np.quantile(values,.75))

def evaluate():
    seal()
    base=pd.read_csv(from_archive(R/'heldout_predictions.csv.gz',R),float_precision='round_trip')
    origin=pd.read_csv(from_archive(R/'consolidated.csv',R),float_precision='round_trip').query("variant == 'frozen'")
    p_new=[]
    rows=[]
    inference=[]
    archive_error={}
    fitrows=[]
    legacy_options=[]
    for f in D['folds']:
        check_ram()
        x,y,m=data(f,'evaluation')
        xt,yt,mt=data(f,'train')
        _,_,mc=data(f,'calibration')
        assert set(m.event_id)=={f} and set(m.scene_id).isdisjoint(set(mt.scene_id)|set(mc.scene_id))
        assert set(m.patch_id).isdisjoint(set(mt.patch_id)|set(mc.patch_id))
        event=m.geography.iloc[0]
        prep=B/'folds'/f'outer-{f:02}'/'preprocessing_stats.json'
        verified(prep)
        for s in D['seeds']:
            d=O/'fits'/f'{f:02}-{s}'
            record=json.loads((d/'complete-10000.json').read_text())
            prior=B/f'seed-{s}'/f'outer-{f:02}'
            old=verified(prior/'C6.joblib')
            old_fit=record['archived_termination']
            fitrows.append(dict(event=event,fold=f,seed=s,model='C6',parameters=91,epochs=1000,evaluations=16000,
                gradient_evaluations=16000,seconds=old_fit['fit_seconds'],training_loss=old_fit['final_training_loss'],
                training_objective=record['adam_training_trace'][40][1],gradient_inf=record['adam_training_trace'][40][2],status='iteration cap'))
            for model in MODELS:
                group=base.loc[(base.event_id==f)&(base.seed==s)&(base.model==model)].sort_values('order')
                np.testing.assert_array_equal(group.patch_id,m.patch_id)
                np.testing.assert_array_equal(group.scene_id,m.scene_id)
                np.testing.assert_array_equal(group.y,y)
                p=group.probability.to_numpy()
                rank=group.rank_score.to_numpy()
                cut=float(group.cutoff.iloc[0]); assert group.cutoff.nunique()==1
                v=metric(y,p,rank,cut)
                r=origin[(origin.event_id==f)&(origin.seed==s)&(origin.model==model)].iloc[0]
                # Archived float32 log-loss clipping and summation can differ near the boundaries.
                err=max(abs(v[k]-float(r[k])) for k in ['roc_auc','pr_auc','average_precision','f1','brier','recall','specificity'])
                archive_error[model]=max(err,archive_error.get(model,0))
                assert err<2e-7
                prior_diff=abs(v['log_loss']-float(r['log_loss']))
                archive_error[model+'_log_loss']=max(prior_diff,archive_error.get(model+'_log_loss',0))
                assert prior_diff<2e-7
                rows.append(dict(fold=f,event=event,seed=s,model=model,threshold=cut,**v))
            oldpred=base.loc[(base.event_id==f)&(base.seed==s)&(base.model=='C6')].sort_values('order').probability
            np.testing.assert_array_equal(oldpred.to_numpy(dtype='float32'),joblib.load(old).predict_proba(x)[:,1])
            for label in ['Adam-1000','Adam-2000','Adam-5000','Adam-10000','LBFGS']:
                model=joblib.load(d/f'{label}.joblib')
                start=time.perf_counter()
                if label=='LBFGS':
                    p=expit(logits(model['weights'],x))
                    independent=expit(np.einsum('ij,j->i',np.tanh(np.einsum('ij,jk->ik',x,model['weights'][:72].reshape(8,9))+model['weights'][81:90]),model['weights'][72:81])+model['weights'][90])
                    np.testing.assert_allclose(p,independent,atol=2e-13,rtol=0)
                    a=record['lbfgs']
                    fitrows.append(dict(event=event,fold=f,seed=s,model=label,parameters=len(model['weights']),epochs=np.nan,
                        evaluations=a['evaluations'],gradient_evaluations=a['evaluations'],seconds=a['seconds'],training_loss=np.nan,
                        training_objective=a['loss'],gradient_inf=a['gradient_inf'],status=a['message'],iterations=a['iterations']))
                else:
                    p=model['model'].predict_proba(x)[:,1]
                    v=arrays(model['model']); assert len(v)==91
                    np.testing.assert_allclose(p,expit(logits(v.astype(float),x)),atol=2e-6,rtol=0)
                    epoch=model['epoch']; t=record['checkpoints'][str(epoch)]
                    objective_row=next(row for row in record['adam_training_trace'] if row[0]==epoch)
                    fitrows.append(dict(event=event,fold=f,seed=s,model=label,parameters=len(v),epochs=epoch,
                        evaluations=t['updates'],gradient_evaluations=t['updates'],seconds=t['seconds'],training_loss=objective_row[3],
                        training_objective=objective_row[1],gradient_inf=objective_row[2],status='iteration cap'))
                seconds=time.perf_counter()-start
                cut=model['threshold']
                if label=='Adam-1000':
                    np.testing.assert_array_equal(oldpred.to_numpy(dtype=p.dtype),p)
                rows.append(dict(fold=f,event=event,seed=s,model=label,threshold=cut,inference_s=seconds,**metric(y,p,p,cut)))
                p_new.append(pd.DataFrame(dict(fold=f,seed=s,model=label,patch_id=m.patch_id,y=y,probability=p,threshold=cut)))
        for tag in ('C1','C2','C3','C4','C5'):
            path=verified(B/'seed-7'/f'outer-{f:02}'/f'{tag}.joblib')
            estimator=joblib.load(path)
            last=estimator[-1] if tag=='C5' else estimator
            props=last.get_params()
            count=(last.dual_coef_.size+last.intercept_.size+last.probA_.size+last.probB_.size if tag in ('C3','C4') else last.coef_.size+last.intercept_.size)
            edges=[(0,1),(2,3),(4,5),(6,7),(0,2),(1,3),(2,4),(3,5),(4,6),(5,7)]
            def design(x):
                return np.column_stack([x,*[x[:,i]*x[:,j] for i,j in edges]]) if tag=='C5' else x
            probs=estimator.predict_proba(design(x))[:,1]
            group=base.loc[(base.event_id==f)&(base.seed==7)&(base.model==tag)].sort_values('order')
            np.testing.assert_allclose(probs,group.probability,atol=2e-7,rtol=0)
            legacy_options.append(dict(fold=f,model=tag,parameters=count,hyperparameters=props,checkpoint_sha=sha(path),
                support_vectors=int(last.support_.size) if tag in ('C3','C4') else None,
                support_bytes=int(last.support_vectors_.nbytes) if tag in ('C3','C4') else None))
            for n in (1,32,256):
                a=xt[:n]
                inference.append(dict(fold=f,model=tag,batch=n,component='feature transformation and classifier inference',**timed(lambda:estimator.predict_proba(design(a)))))
        for tag in ('Adam-5000','LBFGS'):
            q=joblib.load(O/'fits'/f'{f:02}-7'/f'{tag}.joblib')
            for n in (1,32,256):
                a=xt[:n]
                fn=(lambda:expit(logits(q['weights'],a))) if tag=='LBFGS' else (lambda:q['model'].predict_proba(a))
                inference.append(dict(fold=f,model=tag,batch=n,component='classifier inference on frozen standardized features',**timed(fn)))
    table(O/'primary-cell-metrics.csv',rows)
    table(O/'fit-resources.csv',fitrows)
    table(O/'inference.csv',inference)
    put(O/'archived-classical-configurations.json',legacy_options)
    put(O/'archive-metric-deltas.json',archive_error)
    tmp=O/'predictions.csv.gz.partial'
    assert not (O/'predictions.csv.gz').exists()
    pd.concat(p_new,ignore_index=True).to_csv(tmp,index=False,compression={'method':'gzip','mtime':0})
    tmp.replace(O/'predictions.csv.gz')
    put(O/'platform.json',dict(cpu=next(ln.split(':')[1].strip() for ln in Path('/proc/cpuinfo').read_text().splitlines() if ln.startswith('model name')),
        cores=os.cpu_count(),versions={n:version(n) for n in ('numpy','scipy','pandas','scikit-learn','joblib','qiskit','matplotlib','threadpoolctl')},
        threadpools=[{k:d[k] for k in ('user_api','internal_api','num_threads','version')} for d in threadpool_info()]))

if __name__=='__main__':
    evaluate()
