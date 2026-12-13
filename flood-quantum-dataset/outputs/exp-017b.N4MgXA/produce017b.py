"""Resumable ideal/readout and exact-density Region8 cohort comparisons."""
from noise017b import *

def cell(f,n,role,scope):
    p=OUT/'tasks'/f'{f:02d}-R{n}'/role/scope
    p.mkdir(parents=True,exist_ok=True)
    return p

def read(p):
    s=p.with_suffix('.sha256')
    if not p.exists() and not s.exists():
        return None
    if not p.exists() or not s.exists() or sha(p)!=s.read_text().strip():
        from uuid import uuid4
        archive=p.parent/'quarantine'/uuid4().hex
        archive.mkdir(parents=True)
        for q in (p,s):
            if q.exists():q.rename(archive/q.name)
        return None
    with np.load(p,allow_pickle=False) as source:
        return {k:source[k] for k in source.files}

def scope_seal(g):
    note=OUT/'design_seal.json'
    if note.exists():
        proof=json.loads(note.read_text())
        for p,s in proof.items():
            assert sha(OUT/p)==s
        return
    rows=[]
    for f in FOLDS:
        for role in ROLES:
            data=old.load(f,8,role)
            md=data['manifest']
            y=data['y']
            k=g['r8_gate_rows_per_role']
            if k in (0,len(y)):
                choice=np.arange(k)
            else:
                rng=np.random.default_rng(np.random.SeedSequence([CFG['subset_seed_namespace'],f,a.C['role_codes'][role]]))
                n1=round(k*float(y.mean()))
                choice=np.sort(np.r_[rng.choice(np.flatnonzero(y==1),n1,replace=False),
                                     rng.choice(np.flatnonzero(y==0),k-n1,replace=False)])
            for i in choice:
                rows.append(dict(fold=f,role=role,position=i,patch_id=md.patch_id.iloc[i],
                                 scene_id=md.scene_id.iloc[i],event_id=md.event_id.iloc[i],label=int(y[i])))
    if rows:
        save_csv(OUT/'r8_gate_manifest.csv',rows)
    else:
        save_csv(OUT/'r8_gate_manifest.csv',pd.DataFrame(columns=['fold','role','position','patch_id','scene_id','event_id','label']))
    keys=['config.json','training_preflight.json','r8_gate_manifest.csv','noise017b.py','produce017b.py']
    save_json(note,{x:sha(OUT/x) for x in keys})


def load(f,n,role):
    d,c,cuts,heads,targets,sig=a.archive.load_cohort(f,n,role)
    a3=A3/'tasks'/f'{f:02d}-R{n}'
    a0=frozen.A/'tasks'/f'outer-{f:02d}'/f'R{n}'/role
    xp=frozen.checked(a0/'predictions.npz')
    a3check(a3/f'{role}_predictions.npz')
    a3check(a3/'thresholds.json')
    a3check(a3/'heads.json')
    with np.load(a3/f'{role}_predictions.npz',allow_pickle=False) as npz:
        a3p={k:npz[k] for k in ['ids','labels','8192-R5_exact','8192-R5_shot']+
                 (['8192-R4_exact','8192-R4_shot'] if n==16 else [])}
    ids=d['manifest'].patch_id.to_numpy(dtype=str)
    np.testing.assert_array_equal(ids,xp['ids'])
    np.testing.assert_array_equal(ids,a3p['ids'])
    np.testing.assert_array_equal(a3p['labels'],d['y'])
    x=c['X'];q=np.column_stack((c['Z'],c['J']))
    full=np.column_stack((x,q))
    models={}
    for tag in ('M4','std-H8','raw-H8'):
        beta,b=frozen.transform(*heads[tag])
        if tag=='M4':
            beta=np.r_[np.zeros(n),beta]
        exact_log=full@beta+b
        exact,decision=targets[tag]
        np.testing.assert_allclose(expit(exact_log),exact,atol=1e-10,rtol=0)
        models[tag]=(beta[n:],exact_log,exact,decision,xp[tag][:,:,SI],cuts[tag])
    threshold=json.loads((a3/'thresholds.json').read_text())
    metadata=json.loads((a3/'heads.json').read_text())
    for model in ('R5','R4') if n==16 else ('R5',):
        theta0=next(r for r in metadata if r['training_shots']==8192 and r['model']==model)
        beta=np.asarray(theta0['beta'])
        if model=='R5':
            beta=np.r_[beta,np.zeros(q.shape[1])]
        cut=threshold[f'8192-{model}']['primary']
        exact_log=full@beta+theta0['intercept']
        ep=a3p[f'8192-{model}_exact']
        sp=a3p[f'8192-{model}_shot'][:,:,SI]
        np.testing.assert_allclose(expit(exact_log),ep,atol=1e-10,rtol=0)
        if model=='R5':
            np.testing.assert_array_equal(sp,np.broadcast_to(ep[:,None,None],sp.shape))
            assert not beta[n:].any()
        models[model]=(beta[n:],exact_log,ep,ep>=cut,sp,cut)
    return ids,d['y'],models,x,q,a0


def basis_and_ideal(a0, positions, ids):
    size=a.C['batch']
    p=[];obs=[]
    for j in np.unique((positions//size)*size):
        pdf=frozen.checked(a0/f'{j:04d}_dist.npz')
        measure=frozen.checked(a0/f'{j:04d}_measure.npz')
        take=positions[(positions>=j)&(positions<j+size)]-j
        np.testing.assert_array_equal(pdf['ids'][take],ids[take+j])
        np.testing.assert_array_equal(measure['ids'][take],ids[take+j])
        p.append(pdf['probabilities'][take])
        obs.append(measure['observables'][take][:,:,SI])
    return np.concatenate(p),np.concatenate(obs)


def summarize(x):
    return dict(bias=float(np.mean(x)),rmse=float(np.sqrt(np.mean(x*x))),mae=float(np.mean(abs(x))),maximum=float(np.max(abs(x))))


def collect(f,n,role,scope):
    p=cell(f,n,role,scope)
    seal=p/'done.json'
    if seal.exists():
        for k,h in json.loads(seal.read_text()).items():
            assert sha(p/k)==h
        return
    guard()
    start0=time.perf_counter()
    ids,y,models,x,q,a0=load(f,n,role)
    if scope=='readout':
        cases=[('N1',level) for level in LEVELS]
        selected=np.arange(len(ids))
    else:
        cases=[(arm,level) for arm in ('N2','N3','N4') for level in LEVELS]
        m=pd.read_csv(OUT/'r8_gate_manifest.csv').query('fold==@f and role==@role')
        selected=m.position.to_numpy()
        assert len(selected)>0 and n==8
        np.testing.assert_array_equal(m.patch_id,ids[selected])
        np.testing.assert_array_equal(m.label,y[selected])
    sign,masks=a.signs_and_masks(n)
    clusters={lv:mask_cdf(n,v[2]) for lv,v in LEVELS.items() if scope=='readout' or True}
    engines={key:gate_sim('density_matrix',*noiseflag(*key)[:2]) for key in cases if key[0]!='N1'}
    exacttheta=theta(f,n)
    blocks=[]
    gate_seconds=0.;sampling_seconds=0.;io_seconds=0.
    for i in range(0,len(selected),CFG['batch']):
        guard()
        points=selected[i:i+CFG['batch']]
        path=p/f'{i:04d}.npz'
        packet=read(path)
        if packet is None:
            tick=time.perf_counter()
            p0,ideal=basis_and_ideal(a0,points,ids)
            io_time=time.perf_counter()-tick
            base=np.asarray([uniforms(f,n,role,r) for r in points])
            u,v=base[:,0],base[:,1]
            bit=np.stack([draw(z,w) for z,w in zip(p0,u)])
            n0=np.stack([observables(b,sign) for b in bit])
            np.testing.assert_array_equal(n0,ideal)
            archive=dict(ids=ids[points],ideal=ideal)
            sec_gate=0.;sec_shot=0.
            for arm,level in cases:
                _,_,e=noiseflag(arm,level)
                pg=p0
                if arm!='N1':
                    pg,ss=density(n,engines[arm,level],x[points],exacttheta)
                    sec_gate+=ss
                tick=time.perf_counter()
                mean,sigma=conditional_moments(pg,masks,e,n)
                bs=bit if arm=='N1' else np.stack([draw(z,w) for z,w in zip(pg,u)])
                d=np.stack([observables(flipped(b,w,clusters[level]) if e else b,sign) for b,w in zip(bs,v)])
                if arm=='N1':
                    np.testing.assert_allclose(mean,q[points]*(1-2*e)**np.r_[[1]*n,[2]*(q.shape[1]-n)],atol=1e-10,rtol=0)
                key=f'{arm}_{level}'
                archive[key]=d
                archive[key+'_mean']=mean
                archive[key+'_covariance_sum']=sigma.sum(0)
                sec_shot+=time.perf_counter()-tick
            archive.update(timing=np.asarray([sec_gate,sec_shot,io_time]))
            a.np_file(path,**archive)
            packet=archive
        np.testing.assert_array_equal(packet['ids'],ids[points])
        gate_seconds+=packet['timing'][0];sampling_seconds+=packet['timing'][1];io_seconds+=packet['timing'][2]
        blocks.append(packet)
        if len(blocks)%16==0:
            print(f'{scope} {EVENT[str(f)]} R{n} {role} {min(i+CFG["batch"],len(selected))}/{len(selected)}',flush=True)
    ideal_q=np.concatenate([r['ideal'] for r in blocks])
    reference_q=q[selected]
    y=y[selected]
    arrays=dict(ids=ids[selected],labels=y)
    mrows=[];orows=[];lrows=[]
    for arm,level in [('N0','ideal'),*cases]:
        key=f'{arm}_{level}'
        samples=ideal_q if arm=='N0' else np.concatenate([r[key] for r in blocks])
        mean=reference_q if arm=='N0' else np.concatenate([r[key+'_mean'] for r in blocks])
        sigma=None if arm=='N0' else sum(r[key+'_covariance_sum'] for r in blocks)/len(selected)
        for j,s in enumerate(SHOTS):
            for group,k in [('Z',slice(0,n)),('ZZ',slice(n,None))]:
                sys0=summarize(mean[:,k]-reference_q[:,k])
                sample=samples[:,:,j,k]
                scatter=np.asarray(sample.var(axis=1,ddof=1)).mean(0)
                pooled=sample-sample.mean(axis=1,keepdims=True)
                flat=pooled.reshape(-1,pooled.shape[-1])
                em_cov=flat.T@flat/(len(selected)*(len(CFG['seeds'])-1))
                covariance_gap=float(np.max(abs(em_cov-sigma[k,k]/s))) if sigma is not None else None
                for rep,seed in enumerate(CFG['seeds']):
                    noisy=sample[:,rep]
                    orows.append(dict(arm=arm,level=level,shots=int(s),seed=seed,group=group,
                    systematic_bias=sys0['bias'],systematic_rmse=sys0['rmse'],empirical_var=float(scatter.mean()),
                    theory_var=float(np.diag(sigma)[k].mean()/s) if sigma is not None else None,
                    covariance_crosscheck_max=covariance_gap,
                    **{q+'_vs_ideal_shot':v for q,v in summarize(noisy-ideal_q[:,rep,j,k]).items()},
                    **{q+'_vs_exact':v for q,v in summarize(noisy-reference_q[:,k]).items()}))
        for name,(beta,exlog,ep,ed,idealpred,cut) in models.items():
            b=beta;exact=ep[selected]; exact_d=ed[selected]
            ideal=idealpred[selected]
            simlog=exlog[selected,None,None]+(samples-reference_q[:,None,None])@b
            ilog=exlog[selected,None,None]+(ideal_q-reference_q[:,None,None])@b
            np.testing.assert_allclose(expit(ilog),ideal,atol=1e-10,rtol=0)
            pred=ideal if arm=='N0' or name=='R5' else expit(simlog)
            if name=='R5':
                np.testing.assert_array_equal(pred,ideal)
                assert not np.any(simlog-ilog)
            arrays[f'{key}_{name}']=pred
            if arm=='N0':
                arrays[f'exact_{name}']=exact
                arrays[f'exact_decision_{name}']=exact_d
            dlog=(mean-reference_q)@b
            for j,s in enumerate(SHOTS):
                logitdiff=simlog[:,:,j]-ilog[:,:,j]
                logit_exact=simlog[:,:,j]-exlog[selected,None]
                lrows.append(dict(arm=arm,level=level,model=name,shots=int(s),**{q+'_systematic':v for q,v in summarize(dlog).items()},
                    **{q+'_vs_ideal_shot':v for q,v in summarize(logitdiff).items()},
                    **{q+'_vs_exact':v for q,v in summarize(logit_exact).items()},
                    conditional_variance_empirical=float(simlog[:,:,j].var(axis=1,ddof=1).mean()),
                    conditional_variance_theory=float(b@sigma@b/s) if sigma is not None else None,
                    coefficient_l2=float(np.linalg.norm(b))))
                for rep,seed in enumerate(CFG['seeds']):
                    pr=pred[:,rep,j]
                    decisions=pr>=cut
                    reference=ideal[:,rep,j]
                    d0=reference>=cut
                    row=frozen.independently_reproduce(y,pr,decisions)
                    old0=frozen.independently_reproduce(y,reference,d0)
                    exact_metric=frozen.independently_reproduce(y,exact,exact_d)
                    mrows.append(dict(arm=arm,level=level,model=name,threshold=cut,shots=int(s),seed=seed,rows=len(y),
                        disagreement_ideal=float(np.mean(decisions!=d0)),disagreement_exact=float(np.mean(decisions!=exact_d)),
                        **row,**{k+'_delta_ideal':row[k]-old0[k] for k in METRIC},
                        **{k+'_delta_exact':row[k]-exact_metric[k] for k in METRIC},
                        **{k+'_ideal':old0[k] for k in METRIC},**{k+'_exact':exact_metric[k] for k in METRIC}))
    a.np_file(p/'predictions.npz',**arrays)
    for name,rows in [('metrics',mrows),('observables',orows),('logits',lrows)]:
        save_csv(p/f'{name}.csv',rows)
    save_json(p/'resources.json',dict(N=n,rows=len(selected),fold=f,role=role,scope=scope,classes=np.bincount(y).tolist(),
        density_circuits=len(selected)*len(cases) if scope=='gate' else 0,trajectory_executions=0,
        # Number of sampled basis indexes; the three N1 masks share the ideal indexes.
        sampled_basis_indices=len(selected)*len(CFG['seeds'])*NMAX*(len(cases) if scope=='gate' else 1),
        elapsed_s=time.perf_counter()-start0,density_s=gate_seconds,sampling_and_moments_s=sampling_seconds,
        source_io_s=io_seconds,peak_rss_kib=rss()))
    seals=['metrics.csv','observables.csv','logits.csv','resources.json','predictions.npz','predictions.sha256']
    save_json(seal,{k:sha(p/k) for k in seals})
    print(f'Sealed {scope} {EVENT[str(f)]} Region{n} {role}',flush=True)


def parallel(jobs):
    with ProcessPoolExecutor(max_workers=CFG['workers']) as pool:
        tasks={pool.submit(collect,*job) for job in jobs}
        while tasks:
            done,tasks=wait(tasks,timeout=2,return_when=FIRST_COMPLETED)
            for work in done:
                work.result()
            ledger()
            guard()


def main():
    with (OUT/'production.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        g=json.loads((OUT/'training_preflight.json').read_text())
        scope_seal(g)
        if not g['readout_allowed']:
            print('Readout budget gate closed.',flush=True)
            return
        jobs=[(f,n,role,'readout') for n in WIDTHS for f in FOLDS for role in ROLES]
        parallel(jobs)
        ledger()
        if g['r8_gate_rows_per_role']:
            add=[(f,8,role,'gate') for f in FOLDS for role in ROLES]
            parallel(add)
            jobs+=add
        for name in ('metrics','observables','logits','resources'):
            rows=[]
            for f,n,role,scope in jobs:
                p=cell(f,n,role,scope)
                if name=='resources':
                    rows.append(pd.DataFrame([json.loads((p/'resources.json').read_text())]))
                else:
                    tbl=pd.read_csv(p/f'{name}.csv')
                    rows.append(tbl.assign(event=EVENT[str(f)],fold=f,N=n,role=role,scope=scope))
            save_csv(OUT/f'{name}.csv',pd.concat(rows,ignore_index=True))
        ledger()


if __name__=='__main__':
    main()
