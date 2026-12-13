"""Read-only frozen-head diagnostics using EXP-017A cached observables."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import json
import sys
import time

OUT=Path(__file__).resolve().parent
A=OUT.parent/'exp-017a.2o6stK'
sys.path.insert(0,str(A))
import shot017a as a
from shot017a import np,pd,mem,rss,sha,save_csv,save_json,src,old,theta,ref
from scipy.special import expit,logit
from audit017a import metrics as independently_reproduce

CFG=json.loads((OUT/'config.json').read_text())
HEADS=CFG['heads']
PRIMARY=CFG['counterfactual_heads']
SHOTS=a.SHOTS
SEEDS=a.SEEDS
STAT=['roc_auc','pr_auc','f1','log_loss','brier','sensitivity','specificity']
clock=OUT/'active_runtime.json'
started=time.monotonic()
prior=json.loads(clock.read_text())['active_seconds'] if clock.exists() else 0
source_manifest={name.lstrip('*').removeprefix('./'):digest
                 for digest,name in [line.split(maxsplit=1) for line in (A/'SHA256SUMS').read_text().splitlines()]}
old_train_manifest={name.lstrip('*').removeprefix('./'):digest
                 for digest,name in [line.split(maxsplit=1) for line in (ref.REF/'SHA256SUMS').read_text().splitlines()]}


def guard():
    assert elapsed()<CFG['budget_s'],'Active runtime limit'
    m=mem()
    assert m['MemAvailable']>=CFG['ram_headroom']*m['MemTotal'],'RAM guard'


def elapsed():
    return prior+time.monotonic()-started


def ledger():
    save_json(clock,dict(active_seconds=elapsed(),wall_seconds=time.time()-int((OUT/'start_epoch').read_text())))


def verify(path,root,manifest):
    assert sha(path)==manifest[str(path.relative_to(root))],path


def checked(path):
    verify(path,A,source_manifest)
    side=path.with_suffix('.sha256')
    verify(side,A,source_manifest)
    assert source_manifest[str(path.relative_to(A))]==side.read_text().strip()
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def descriptors(tag,n):
    answer=[]
    if 'H' in tag:
        answer.extend(('X',str(i)) for i in range(n))
    answer.extend(('Z',str(i)) for i in range(n))
    if tag=='M4' or 'H8' in tag:
        answer.extend(('ZZ',f'{i}-{j}') for i,j in src.edge_list(n))
    if 'H7' in tag:
        answer.extend(('product',f'{i}-{j}') for i,j in src.edge_list(n))
    return answer


def transform(clf,scaler):
    w=clf.coef_[0]
    b=float(clf.intercept_[0])
    if scaler is None:
        return w,b
    beta=w/scaler.scale_
    return beta,b-float(scaler.mean_@beta)


def variance(c,z,j):
    all_q=np.r_[z,j]
    zcase=np.r_[z,np.zeros_like(j)]
    jcase=np.r_[np.zeros_like(z),j]
    f=lambda b:float(b@c@b)
    vz,vj=f(zcase),f(jcase)
    return dict(full=f(all_q),diagonal=float(np.diag(c)@(all_q**2)),z=vz,zz=vj,cross=f(all_q)-vz-vj)


def summarize(x):
    y=np.ravel(x)
    return dict(mean=float(y.mean()),rmse=float(np.sqrt(np.mean(y*y))),
                mae=float(abs(y).mean()),p50_abs=float(np.quantile(abs(y),.5)),
                p95_abs=float(np.quantile(abs(y),.95)),p99_abs=float(np.quantile(abs(y),.99)),
                max_abs=float(abs(y).max()))


def raw_matrix(x,z,j,tag):
    if tag=='M3':
        return z
    if tag=='M4':
        return np.concatenate((z,j),axis=-1)
    if 'H7' in tag:
        l,r=np.asarray(src.edge_list(x.shape[-1])).T
        j=z[...,l]*z[...,r]
    return np.concatenate((np.broadcast_to(x,z.shape),z,j),axis=-1)


def probability(clf,scaler,data):
    return clf.predict_proba(data if scaler is None else scaler.transform(data))[:,1]


def training(f,n):
    d=ref.prod.root(f,n)
    p=d/'train_observables.npz'
    verify(p,ref.REF,old_train_manifest)
    train=old.load(f,n,'train')
    base=old.source(f)/'train'
    raw_input_hashes=json.loads((ref.REF/'input_sha256.json').read_text())
    for p0 in (base/f'R{n}.npz',base/'sample_manifest.csv',d/'step_1000.npz'):
        if p0.is_relative_to(ref.REF):
            verify(p0,ref.REF,old_train_manifest)
        else:
            assert sha(p0)==raw_input_hashes[str(p0)]
    with np.load(p,allow_pickle=False) as p:
        x,z,j=(p[k] for k in ('X','Z','J'))
    np.testing.assert_array_equal(x,train['X'])
    models={}
    coeff,geometry,correlation,singular,parameters=[],[],[],[],[]
    for tag in HEADS:
        q=d/f'{tag}.joblib'
        verify(q,ref.REF,old_train_manifest)
        clf,sc=ref.joblib.load(q)
        beta,b=transform(clf,sc)
        v=raw_matrix(x,z,j,tag)
        mean=np.mean(v,axis=0,dtype=float)
        std=np.std(v,axis=0,dtype=float)
        if sc is not None:
            np.testing.assert_allclose(sc.mean_,mean,atol=1e-12,rtol=0)
            np.testing.assert_allclose(sc.var_,std**2,atol=1e-12,rtol=0)
        residual=float(np.max(abs(v@beta+b-clf.decision_function(v if sc is None else sc.transform(v)))))
        assert residual<1e-10,(tag,residual)
        labels=descriptors(tag,n)
        assert len(labels)==v.shape[1]
        fitted_scale=sc.scale_ if sc is not None else np.ones(len(beta))
        s0=np.linalg.svd(v-mean,compute_uv=False)
        s1=np.linalg.svd((v-mean)/fitted_scale,compute_uv=False)
        rank=int(np.count_nonzero(s0>s0[0]*max(v.shape)*np.finfo(float).eps))
        for idx,(s,t) in enumerate(zip(s0,s1)):
            singular.append(dict(model=tag,index=idx+1,singular_raw=s,singular_fitted=t))
        byfeat=dict(model=tag,rank=rank,columns=len(beta),condition_raw=float(s0[0]/s0[-1]),condition_fitted=float(s1[0]/s1[-1]),
                    intercept_fitted=float(clf.intercept_[0]),intercept_raw=b,train_logit_reconstruction_error=residual)
        parameters.append(byfeat)
        cor=np.corrcoef(v,rowvar=False)
        for i,(g,k) in enumerate(labels):
            coeff.append(dict(model=tag,feature_index=i,group=g,feature=k,coefficient_fitted=clf.coef_[0][i],
                              effective_coefficient=beta[i],fitted_scale=fitted_scale[i],
                              fitted_center=sc.mean_[i] if sc is not None else 0.,
                              training_mean=mean[i],training_std=std[i],training_variance=std[i]**2,
                              training_min=v[:,i].min(),training_max=v[:,i].max(),training_range=np.ptp(v[:,i])))
            for l,other in enumerate(labels):
                correlation.append(dict(model=tag,i=i,j=l,correlation=cor[i,l]))
        for g in ['all',*dict.fromkeys(x[0] for x in labels)]:
            keep=np.ones(len(labels),bool) if g=='all' else np.array([q[0]==g for q in labels])
            geometry.append(dict(model=tag,group=g,fitted_l1=abs(clf.coef_[0][keep]).sum(),fitted_l2=np.linalg.norm(clf.coef_[0][keep]),
                                 effective_l1=abs(beta[keep]).sum(),effective_l2=np.linalg.norm(beta[keep]),
                                 effective_max=abs(beta[keep]).max(),train_std_median=float(np.median(std[keep]))))
        models[tag]=(clf,sc,beta,b,std,labels)
    return models,train,dict(coefficients=coeff,coefficient_norms=geometry,singular_values=singular,
                             training_geometry=parameters,correlations=correlation)


def training_covariance(f,n,models,train):
    eligible=np.flatnonzero(train['manifest'].historical_split=='train')
    ids=np.random.default_rng(CFG['training_subset_seed']+f).choice(eligible,CFG['training_covariance_subset_size'],replace=False)
    guard()
    x=train['X'][ids]
    dist,norm=a.distribution(src.Dense(n),x,theta(f,n))
    sign,mask=a.signs_and_masks(n)
    sfloat=sign.astype(float)
    # Two distinct calculations of the exact conditional covariance.
    fw=a.walsh(dist)
    mu=fw[:,mask]
    xor=np.bitwise_xor(mask[:,None],mask[None,:])
    sigma=fw[:,xor]-mu[:,:,None]*mu[:,None,:]
    check=np.stack([sfloat.T@(sfloat*p[:,None]) for p in dist])
    direct=check-mu[:,:,None]*mu[:,None,:]
    error=float(np.max(abs(direct-sigma)))
    assert error<1e-10
    measured=np.stack([a.nested(p,sign,f,n,'train',int(i))[0] for p,i in zip(dist,ids)])
    diff=measured-mu[:,None,None,:]
    result=[]
    l,r=np.asarray(src.edge_list(n)).T
    for name,(clf,scale,beta,b,_,_) in models.items():
        base=raw_matrix(x,mu[:,:n],mu[:,n:],name)
        points=raw_matrix(x[:,None,None,:],measured[...,:n],measured[...,n:],name)
        dl=(points-base[:,None,None,:])@beta
        off=n if 'H' in name else 0
        w=np.zeros_like(mu)
        w[:,:n]=beta[off:off+n]
        if 'H7' in name:
            for k,(i,j) in enumerate(src.edge_list(n)):
                w[:,i]+=beta[off+n+k]*mu[:,j]
                w[:,j]+=beta[off+n+k]*mu[:,i]
        elif name!='M3':
            w[:,n:]=beta[off+n:]
        linear=np.einsum('bskj,bj->bsk',diff,w)
        theo=np.einsum('bi,bij,bj->b',w,sigma,w).mean()
        diag=np.mean(np.einsum('bi,bi->b',w*w,np.diagonal(sigma,axis1=1,axis2=2)))
        for k,S in enumerate(SHOTS):
            v=dl[:,:,k]
            lv=linear[:,:,k]
            actual=float(v.var(axis=1,ddof=1).mean())
            empirical=float(lv.var(axis=1,ddof=1).mean())
            approx=theo/S
            assert abs(actual-empirical)<1e-10 if 'H7' not in name else True
            result.append(dict(model=name,shots=int(S),theory_type='first_order' if 'H7' in name else 'exact_linear',
                               empirical_actual_variance=actual,empirical_linearized_variance=empirical,
                               theoretical_variance=approx,diagonal_only_variance=diag/S,
                               exact_linearized_rmse=summarize(v-lv)['rmse'],actual_mean=float(v.mean()),
                               ratio_empirical_to_theory=actual/approx))
    return result,dict(patch_ids=train['manifest'].patch_id.iloc[ids].tolist(),checked_covariance_max_difference=error,
                       max_norm_error=norm,regenerated_bounded_distributions=len(ids))


def inference(f,n,role,models):
    d=A/'tasks'/f'outer-{f:02d}'/f'R{n}'/role
    data,cached,cuts,_,targets,_=a.archive.load_cohort(f,n,role)
    arc=ref.prod.root(f,n)
    for path in (arc/f'{role}_observables.npz',arc/f'{role}.csv',arc/'thresholds.json'):
        verify(path,ref.REF,old_train_manifest)
    ids=data['manifest'].patch_id.to_numpy(dtype=str)
    y=data['y']
    saved=checked(d/'predictions.npz')
    np.testing.assert_array_equal(saved['ids'],ids)
    np.testing.assert_array_equal(saved['labels'],y)
    pieces=[]
    for i in range(0,len(ids),a.C['batch']):
        guard()
        p=checked(d/f'{i:04d}_measure.npz')
        np.testing.assert_array_equal(p['ids'],ids[i:i+len(p['ids'])])
        for tag in HEADS:
            np.testing.assert_array_equal(p[tag],saved[tag][i:i+len(p['ids'])])
        pieces.append(p['observables'])
    measured=np.concatenate(pieces)
    del pieces
    cov=checked(d/'shared_covariance.npz')
    np.testing.assert_array_equal(cov['shots'],SHOTS)
    x,z,j=cached['X'],cached['Z'],cached['J']
    l,r=np.asarray(src.edge_list(n)).T
    dz=measured[...,:n]-z[:,None,None,:]
    dj=measured[...,n:]-j[:,None,None,:]
    archive_table=pd.read_csv(A/f'{role}_metrics.csv',float_precision='round_trip')
    event=a.C['folds'][str(f)]
    arcrows=archive_table.loc[(archive_table.event==event)&(archive_table.N==n)].set_index(['model','seed','shots'])
    features,logits,margins,margin_bins,margin_rows,counter,verification=[],[],[],[],[],[],[]
    for tag,(clf,sc,beta,b,std,desc) in models.items():
        guard()
        base=raw_matrix(x,z,j,tag)
        cut=cuts[tag]
        refp,refd=targets[tag]
        exact_logit=base@beta+b
        assert float(np.max(abs(expit(exact_logit)-refp)))<1e-10
        full=raw_matrix(x[:,None,None,:],measured[...,:n],measured[...,n:],tag)
        shape=full.shape[:-1]
        flat=full.reshape(-1,full.shape[-1])
        raw_logit=full@beta+b
        original_logit=clf.decision_function(flat if sc is None else sc.transform(flat)).reshape(shape)
        reconstructed=float(abs(raw_logit-original_logit).max())
        probability_diff=float(np.max(abs(expit(original_logit)-saved[tag])))
        assert reconstructed<1e-10 and probability_diff<1e-10,(tag,reconstructed,probability_diff)
        bygroup={}
        delta=full-base[:,None,None,:]
        for group in dict.fromkeys(c[0] for c in desc):
            mask=np.array([c[0]==group for c in desc])
            bygroup[group]=delta[...,mask]@beta[mask]
        if 'X' in bygroup:
            assert np.count_nonzero(bygroup['X'])==0
        perturb=original_logit-exact_logit[:,None,None]
        reconstructed_groups=float(abs(sum(bygroup.values())-perturb).max())
        assert reconstructed_groups<1e-10
        verification.append(dict(model=tag,raw_logit_error=reconstructed,probability_error=probability_diff,
                                 group_sum_error=reconstructed_groups,exact_probability_error=float(abs(expit(exact_logit)-refp).max())))
        edgegroup='product' if 'H7' in tag else 'ZZ'
        off=n if 'H' in tag else 0
        bz=beta[off:off+n]
        bj=beta[off+n:] if tag!='M3' else np.zeros(len(l))
        first_order=None
        if edgegroup=='product':
            linear=dz[...,l]*z[:,None,None,r]+dz[...,r]*z[:,None,None,l]
            exact_remainder=dz[...,l]*dz[...,r]@bj
            first_order=bygroup['Z']+linear@bj
            np.testing.assert_allclose(perturb-first_order,exact_remainder,atol=1e-10,rtol=0)
        threshold_logit=float(logit(cut))
        p_margin=refp-cut
        logit_margin=exact_logit-threshold_logit
        adjacent=abs(p_margin)<=CFG['numeric_probability_boundary']
        for idx,id in enumerate(ids):
            margins.append(dict(model=tag,patch_id=id,label=y[idx],reference_probability=refp[idx],
                                reference_decision=int(refd[idx]),threshold=cut,probability_margin=p_margin[idx],
                                logit_margin=logit_margin[idx],numeric_boundary=bool(adjacent[idx]),extreme_cutoff=not np.isfinite(threshold_logit)))
        bins=np.r_[CFG['absolute_logit_margin_bin_edges'],np.inf]
        idxbin=np.searchsorted(bins,abs(logit_margin),side='right')-1
        idxbin=np.minimum(idxbin,len(bins)-2)
        base_metric=independently_reproduce(y,refp,refd)
        if tag in PRIMARY:
            zonly=expit(exact_logit[:,None,None]+bygroup['Z'])
            jonly=expit(exact_logit[:,None,None]+bygroup['ZZ'])
            for k,cond in [('B',zonly),('C',jonly)]:
                qz=measured[...,:n] if k=='B' else np.broadcast_to(z[:,None,None,:],measured[...,:n].shape)
                qj=measured[...,n:] if k=='C' else np.broadcast_to(j[:,None,None,:],measured[...,n:].shape)
                explicit=raw_matrix(x[:,None,None,:],qz,qj,tag).reshape(-1,base.shape[1])
                np.testing.assert_allclose(cond.ravel(),probability(clf,sc,explicit),atol=1e-10,rtol=0)
        for q,S in enumerate(SHOTS):
            split_vars={}
            if first_order is None:
                split_vars={prefix+'_'+k:v for prefix,c in [('theory',cov['theory'][q]),('empirical',cov['empirical'][q])]
                           for k,v in variance(c,bz,bj).items()}
                sample_var=float(perturb[:,:,q].var(axis=1,ddof=1).mean())
                assert abs(sample_var-split_vars['empirical_full'])<1e-10
            feature_noise=delta[:,:,q,:]
            for ss,seed in enumerate(SEEDS):
                fl=feature_noise[:,ss,:]
                rmse=np.sqrt(np.mean(fl*fl,axis=0))
                mae=np.mean(abs(fl),axis=0)
                scaled=fl/(sc.scale_ if sc is not None else np.ones(len(beta)))
                for c,(g,label) in enumerate(desc):
                    error_std=std[c]
                    features.append(dict(model=tag,shots=int(S),seed=seed,group=g,feature=label,feature_index=c,
                        raw_mae=mae[c],raw_rmse=rmse[c],raw_error_abs_p95=float(np.quantile(abs(fl[:,c]),.95)),
                        fitted_input_rmse=np.sqrt(np.mean(scaled[:,c]**2)),training_sd=error_std,
                        rmse_over_training_sd=rmse[c]/error_std if error_std else np.nan,
                        snr_training_sd_over_rmse=error_std/rmse[c] if rmse[c] else np.inf,
                        effective_coefficient=beta[c],abs_effective_coefficient=abs(beta[c]),
                        signed_logit_bias=fl[:,c].mean()*beta[c],logit_rmse=rmse[c]*abs(beta[c])))
                p=saved[tag][:,ss,q]
                flip=(p>=cut)!=refd
                signed=perturb[:,ss,q]
                dprob=abs(p-refp)
                zg=bygroup['Z'][:,ss,q]
                jg=bygroup.get(edgegroup)
                jv=np.zeros_like(zg) if jg is None else jg[:,ss,q]
                diag=dict(logit_energy_diagonal=float(np.mean(zg**2+jv**2)),
                          logit_energy_cross=float(2*np.mean(zg*jv)),
                          logit_group_covariance=float(np.mean((zg-zg.mean())*(jv-jv.mean()))))
                for component,xv in [('total',signed),('Z',zg),(edgegroup,jv),('X',np.zeros_like(zg))]:
                    if component=='X' and 'X' not in bygroup or component==edgegroup and jg is None:
                        continue
                    logits.append(dict(model=tag,shots=int(S),seed=seed,component=component,**summarize(xv),**diag,
                                       linearization_residual_rmse=summarize(signed-first_order[:,ss,q])['rmse'] if first_order is not None else 0.,
                                       **split_vars))
                for k in np.unique(idxbin):
                    inside=idxbin==k
                    who=inside&flip
                    lowered=who&refd
                    raised=who&~refd
                    margin_bins.append(dict(model=tag,shots=int(S),seed=seed,lo=bins[k],hi=bins[k+1],samples=int(inside.sum()),
                        disagreements=int(who.sum()),rate=float(who.sum()/inside.sum()),adjacent_flips=int((who&adjacent).sum()),
                        numerical_tolerance_flips=int((who&adjacent&(dprob<=CFG['numeric_probability_boundary'])).sum()),
                        new_fp=int((raised&(y==0)).sum()),new_fn=int((lowered&(y==1)).sum()),
                        corrected_fp=int((lowered&(y==0)).sum()),corrected_fn=int((raised&(y==1)).sum())))
                actual=independently_reproduce(y,p,p>=cut)
                if tag in PRIMARY:
                    for condition,pp,dd in [('A',refp,refd),('B',zonly[:,ss,q],zonly[:,ss,q]>=cut),
                                             ('C',jonly[:,ss,q],jonly[:,ss,q]>=cut),('D',p,p>=cut)]:
                        observed=base_metric if condition=='A' else independently_reproduce(y,pp,dd)
                        counter.append(dict(model=tag,seed=seed,shots=int(S),condition=condition,
                                            disagreement_rate=float((dd!=refd).mean()),**observed,
                                            **{k+'_delta':observed[k]-base_metric[k] for k in STAT}))
                recorded=arcrows.loc[(tag,seed,S)]
                assert max(abs(actual[k]-recorded[k]) for k in STAT)<1e-12
                assert int(flip.sum())==recorded.disagreements
                margin_rows.append(dict(model=tag,shots=int(S),seed=seed,**actual,
                                       exact_roc_auc=base_metric['roc_auc'],exact_pr_auc=base_metric['pr_auc'],
                                       exact_f1=base_metric['f1'],disagreement_rate=float(flip.mean()),
                                       median_abs_reference_logit_margin=float(np.median(abs(logit_margin))),
                                       median_abs_probability_margin=float(np.median(abs(p_margin))),
                                       mean_absolute_probability_change=float(dprob.mean()),
                                       p95_abs_probability_change=float(np.quantile(dprob,.95)),
                                       strict_disagreements=int(flip.sum()),genuine_outside_boundary=int((flip&~adjacent).sum()),
                                       threshold_adjacent=int((flip&adjacent).sum()),numerical_tolerance_flips=int((flip&adjacent&(dprob<=1e-8)).sum())))
    return dict(feature_noise=features,logit_decomposition=logits,exact_margins=margins,margin_bins=margin_bins,
                raw_standardized_comparison=margin_rows,counterfactual_metrics=counter,verification=verification)


def unit(pair):
    f,n=pair
    prefix=OUT/'tasks'/f'{f:02d}-R{n}'
    prefix.mkdir(exist_ok=True)
    seal=prefix/'seal.json'
    if seal.exists():
        record=json.loads(seal.read_text())
        for filename,dg in record['tables'].items():
            assert sha(prefix/filename)==dg
        return record
    mark=time.perf_counter()
    guard()
    models,train,out=training(f,n)
    tc,test=training_covariance(f,n,models,train)
    out['training_covariance']=tc
    all_rows={k:[dict(role='train',**r) for r in rows] for k,rows in out.items()}
    for role in a.ROLES:
        for k,rows in inference(f,n,role,models).items():
            all_rows.setdefault(k,[]).extend(dict(role=role,**r) for r in rows)
    hashes={}
    for key,rows in all_rows.items():
        p=prefix/f'{key}.csv'
        save_csv(p,[dict(event=a.C['folds'][str(f)],N=n,**row) for row in rows])
        hashes[p.name]=sha(p)
    record=dict(event=a.C['folds'][str(f)],N=n,seconds=time.perf_counter()-mark,peak_rss_kib=rss(),tables=hashes,
                covariance_verification=test)
    save_json(seal,record)
    print(f'Sealed {record["event"]} Region{n}, elapsed {record["seconds"]:.2f}s',flush=True)
    return record


def main():
    with (OUT/'production.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ('calibration_seal.json','calibration_metrics.csv','evaluation_metrics.csv','independent_audit.json','config.json'):
            verify(A/name,A,source_manifest)
        ledger()
        records=[]
        with ProcessPoolExecutor(max_workers=CFG['workers']) as pool:
            pending={pool.submit(unit,(f,n)) for n in a.WIDTHS for f in a.FOLDS}
            while pending:
                done,pending=wait(pending,timeout=2,return_when=FIRST_COMPLETED)
                guard()
                for future in done:
                    records.append(future.result())
                ledger()
        save_json(OUT/'verification.json',records)
        for csv0 in sorted((OUT/'tasks'/'02-R8').glob('*.csv')):
            tab=[pd.read_csv(OUT/'tasks'/f'{f:02d}-R{n}'/csv0.name) for n in a.WIDTHS for f in a.FOLDS]
            save_csv(OUT/csv0.name,pd.concat(tab,ignore_index=True))
        ledger()


if __name__=='__main__':
    main()
