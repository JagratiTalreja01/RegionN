"""Offline measurement audit. Only archived inputs are used."""
from pathlib import Path
import csv, hashlib, json, resource, subprocess, time
import numpy as np
import joblib
from scipy.special import expit, xlogy
from scipy.stats import beta, fisher_exact, norm
from qiskit import qpy

O=Path(__file__).resolve().parent
B=O.parent/'exp-018b.trFno9'
A=O.parent/'exp-018a2.5EMcnS'
IDEAL=O.parent/'exp-018a.cqr2BP'
PROD=O.parent/'exp-015c.3rcpvC'
C=O.parent/'exp-017c.W5hlFv'
N=4096
EDGES=[(i,i+1) for i in (0,2,4,6)]+[(i,i+2) for i in range(6)]
PAIRS=[(i,j) for i in range(8) for j in range(i+1,8)]
LABELS=[f'Z{i}' for i in range(8)]+[f'Z{i}Z{j}' for i,j in EDGES]
BASIS=np.array([[int(b[-i-1]) for i in range(8)] for b in map('{:08b}'.format,range(256))])
SIGN=1-2*BASIS
PARITY=np.column_stack([SIGN,*[SIGN[:,i]*SIGN[:,j] for i,j in EDGES]])
XOR=np.bitwise_xor.outer(np.arange(256),np.arange(256))
START=time.monotonic()
MEM=[]

def gate():
    values=dict((k,int(v.split()[0])) for k,v in (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines()))
    MEM.append(values['MemAvailable']/values['MemTotal'])
    assert MEM[-1]>=.25 and time.monotonic()-START<1800

def read(p):
    return json.loads(p.read_text())

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def write(name, value):
    p=O/name
    tmp=p.with_name(p.name+'.partial')
    assert not p.exists()
    with tmp.open('x') as f:
        if p.suffix=='.csv':
            writer=csv.DictWriter(f,fieldnames=list(value[0]))
            writer.writeheader()
            writer.writerows(value)
        else:
            json.dump(value,f,indent=2,allow_nan=False,default=lambda x:x.tolist())
    tmp.replace(p)

def matches(x,y,atol=1e-12):
    np.testing.assert_allclose(x,y,atol=atol,rtol=0)

def parity(x):
    return x@PARITY

def covariance(p):
    m=parity(p)
    return (PARITY.T*p)@PARITY-np.outer(m,m)

def hist(row):
    bits=row['shots']
    assert len(bits)==row['num_shots']==N and row['num_bits']==8 and row['registers']==['c']
    assert all(len(s)==8 and set(s)<=set('01') for s in bits)
    code=np.array([int(s,2) for s in bits])
    n=np.bincount(code,minlength=256)
    assert {f'{i:08b}':int(n[i]) for i in np.flatnonzero(n)}==row['counts']
    matches(PARITY[code].mean(0),parity(n/N))
    return n

def model_moments(mu,a,b):
    alpha=1-a-b
    d=b-a
    z=mu[..., :8]
    zz=np.stack([alpha[...,i]*alpha[...,j]*mu[...,8+k]+alpha[...,i]*d[...,j]*z[...,i]+d[...,i]*alpha[...,j]*z[...,j]+d[...,i]*d[...,j] for k,(i,j) in enumerate(EDGES)],axis=-1)
    return np.concatenate([alpha*z+d,zz],axis=-1)

def correct(y,a,b):
    alpha=1-a-b
    d=b-a
    z=(y[..., :8]-d)/alpha
    zz=np.stack([(y[...,8+k]-alpha[...,i]*d[...,j]*z[...,i]-d[...,i]*alpha[...,j]*z[...,j]-d[...,i]*d[...,j])/(alpha[...,i]*alpha[...,j]) for k,(i,j) in enumerate(EDGES)],axis=-1)
    return np.concatenate([z,zz],axis=-1)

def channel(a,b):
    t=np.ones((256,256))
    for i in range(8):
        p1=np.where(BASIS[:,i]==1,1-b[i],a[i])[:,None]
        t*=np.where(BASIS[None,:,i]==1,p1,1-p1)
    matches(t.sum(1),1)
    return t

def tensor_channel(p,a,b):
    arr=p.reshape(2,2,2,2,2,2,2,2)
    for i in range(8):
        old=np.moveaxis(arr,7-i,-1)
        arr=np.moveaxis(old@np.array([[1-a[i],a[i]],[b[i],1-b[i]]]),-1,7-i)
    return arr.ravel()

def intervals(v):
    return np.quantile(v,[.025,.975],axis=0).T

def dist(p,q):
    m=(p+q)/2
    return np.stack([np.abs(p-q).sum(axis=-1)/2,
                     np.sqrt(np.maximum(0,((np.sqrt(p)-np.sqrt(q))**2).sum(axis=-1)/2)),
                     (xlogy(p,p)-xlogy(p,m)+xlogy(q,q)-xlogy(q,m)).sum(axis=-1)/(2*np.log(2))],axis=-1)

def summary(d):
    return dict(Z_MAE=np.abs(d[..., :8]).mean(-1),ZZ_MAE=np.abs(d[...,8:]).mean(-1),RMSE=np.sqrt((d*d).mean(-1)),max_abs=np.abs(d).max(-1))

def controls(ns, mapping, rng):
    counts=np.stack([ns[0],ns[1][::-1]])
    probs=counts/N
    patterns=[]
    pairs=[]
    wires=[]
    lo=[]; hi=[]; boot=[]
    z=norm.ppf(.975)
    for d,p in enumerate(probs):
        boot.append(np.concatenate([rng.multinomial(N,p,size=256) for _ in range(16)])/N)
        n=counts[d]@BASIS
        a=n/N
        safe=.05/(2*16)
        l=np.where(n>0,beta.ppf(safe,n,N-n+1),0)
        h=np.where(n<N,beta.ppf(1-safe,n+1,N-n),1)
        lo.append(l)
        hi.append(h)
        half=z*np.sqrt(a*(1-a)/N+z*z/(4*N*N))/(1+z*z/N)
        mid=(a+z*z/(2*N))/(1+z*z/N)
        for i,k in enumerate(n):
            wires.append(dict(control=d,logical=i,physical=mapping[i],flips=int(k),nonflips=int(N-k),rate=a[i],
                              wilson_low=mid[i]-half[i],wilson_high=mid[i]+half[i],family_CP_low=l[i],family_CP_high=h[i]))
        for i,j in PAIRS:
            ij=int(counts[d]@(BASIS[:,i]*BASIS[:,j]))
            expected=a[i]*a[j]
            stat=fisher_exact([[ij,int(n[i])-ij],[int(n[j])-ij,N-int(n[i])-int(n[j])+ij]])
            bp=boot[d]
            rates=bp@BASIS[:,[i,j]]
            excess=bp@(BASIS[:,i]*BASIS[:,j])-rates.prod(1)
            low,high=intervals(excess)
            denom=np.sqrt(a[i]*a[j]*(1-a[i])*(1-a[j]))
            pairs.append(dict(control=d,i=i,j=j,physical_i=mapping[i],physical_j=mapping[j],joint_count=ij,
              joint=ij/N,independent=expected,excess=ij/N-expected,excess_boot_low=low,excess_boot_high=high,
              phi=(ij/N-expected)/denom,fisher_p=stat.pvalue))
        patterns.extend(dict(control=d,mask=f'{i:08b}',count=int(c),probability=c/N) for i,c in enumerate(counts[d]))
    order=sorted(range(len(pairs)),key=lambda i:pairs[i]['fisher_p'])
    adjusted=np.minimum(1,np.maximum.accumulate([pairs[i]['fisher_p']*(56-k) for k,i in enumerate(order)]))
    for i,p in zip(order,adjusted,strict=True):
        pairs[i]['holm_p']=p
    rates=probs@BASIS
    a,b=np.stack(boot)@BASIS
    asym=intervals(b-a)
    for w in wires:
        i=w['logical']
        w.update(b_minus_a=rates[1,i]-rates[0,i],asym_low=asym[i,0],asym_high=asym[i,1])
    write('control-wires.csv',wires)
    write('control-pairs.csv',pairs)
    write('control-patterns.csv',patterns)
    write('control-summary.json',dict(mean_rates=rates.mean(1),max_rates=rates.max(1),max_absolute_directional_gap=np.abs(rates[1]-rates[0]).max(),holm_significant_pairs=sum(x['holm_p']<.05 for x in pairs)))
    return probs,rates,np.asarray(lo),np.asarray(hi),a,b

def archive():
    gate()
    counts={}
    for base in (B,A,IDEAL):
        subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=base,check=True)
        counts[base.name]=len((base/'SHA256SUMS').read_text().splitlines())
    m=read(A/'pilot_manifest.json')
    old=read(IDEAL/'pilot_manifest.json')
    assert sha(A/'pilot.qpy')==m['qpy_sha256'] and sha(IDEAL/'pilot_manifest.json')==m['archived_reference_sha256']
    assert all({k:v for k,v in r.items() if k!='mapping'}=={k:v for k,v in s.items() if k!='mapping'} for r,s in zip(m['circuits'],old['circuits'],strict=True))
    assert sum(r['shots'] for r in m['circuits'])==m['shots_total']==20480
    r0=read(A/'ranking.json')[0]
    assert r0['task']==m['selected_task'] and r0['initial_layout']==m['initial_layout'] and r0['final_layout']==m['final_layout']
    ranked=next(r for r in read(C/'compile_results.json') if r['task']==r0['task'])
    assert sha(Path(r0['qpy_path']))==ranked['qpy_sha256']
    with (A/'pilot.qpy').open('rb') as f:
        qs={q.name:q for q in qpy.load(f)}
    raw=[]
    audits=[]
    for stage,idx in [('controls',0),('e0',1)]:
        names=m['stage_order'][idx]
        it=read(B/f'{stage}-intent.json')
        receipt=read(B/f'{stage}-receipt.json')
        assert it['manifest_sha256']==sha(A/'pilot_manifest.json') and it['qpy_sha256']==m['qpy_sha256']
        assert it['tag']==receipt['tag'] and it['circuit_ids']==names and it['shots_per_circuit']==N
        assert {k:v for k,v in it['options'].items() if k!='environment'}==m['options']
        assert it['backend']==m['backend'] and it['options']['environment']['job_tags']==[it['tag']]
        assert all(read(B/f'{stage}-submit-guard.json').values())
        assert read(B/'server-reconciliation.json')[stage]['status']=='DONE'
        for row, name in zip(read(B/f'{stage}-raw.json'),names,strict=True):
            q=qs[name]
            assert not q.parameters and [(cr.name,cr.size) for cr in q.cregs]==[('c',8)]
            measure=sorted((q.find_bit(g.clbits[0]).index,q.find_bit(g.qubits[0]).index) for g in q.data if g.operation.name=='measure')
            assert [i for i,_ in measure]==list(range(8))
            mapping=[j for _,j in measure]
            assert name==row['circuit'] and mapping==row['measurement_map']==it['circuit_mapping'][name]
            assert mapping==next(r['mapping'] for r in m['circuits'] if r['circuit']==name)
            n=hist(row)
            raw.append(n)
            audits.append(dict(stage=stage,circuit=name,job_id=receipt['job_id'],shots=int(n.sum()),mapping=mapping))
    assert audits[0]['job_id']=='dc7f6fls2omc738jibv0' and audits[-1]['job_id']=='dc7f75ds2omc738jid2g'
    prev=read(B/'controls-review.json')
    assert prev['passed']
    for n,r in zip(raw[:2],prev['rows'],strict=True):
        expected=np.r_[np.repeat(1 if r['circuit']=='zero' else -1,8),np.ones(10)]
        values=parity(n/N)
        matches(values,np.r_[r['Z'],r['ZZ']])
        assert max(abs(expected[:8]-values[:8]))/2<=.05
    write('artifact-audit.json',dict(verified_checksum_entries=counts,rows=audits,layout=m['initial_layout'],final_layout=m['final_layout'],
             original_controls_passed=True,verification_scope='client-side circuit identity verified; IBM lookup did not expose server PUB payloads'))
    return m,raw

def bounds(a,b,upper):
    # On a fixed ideal bit pair, parity reverses iff exactly one measured bit flips.
    # Flips below 0.5 make odd-flip probability monotone in both directional rates.
    directions=np.array([a,b])
    assert np.max(upper)<.5
    def pair_bound(s,i,j):
        x,y=s[:,i,None],s[None,:,j]
        return 2*np.max(x+y-2*x*y)
    out=np.r_[2*directions.max(0),[pair_bound(directions,i,j) for i,j in EDGES]]
    cap=np.r_[2*upper.max(0),[pair_bound(upper,i,j) for i,j in EDGES]]
    full=channel(a,b)
    matches(out,np.abs(parity(full)-PARITY).max(0))
    matches(cap,np.abs(parity(channel(*upper))-PARITY).max(0))
    return out,cap

def resource_audit():
    ref=read(B/'server-reconciliation.json')
    template=read(A/'numerical.json')
    usage=[ref[k]['usage'] for k in ('controls','e0')]
    secs=[e['qpu_charge_time_seconds'] for e in usage]
    ru=[e['value'] for e in usage]
    allow=ref['account_after']
    initial=read(B/'controls-submit-allowance.json')['usage']
    assert secs==[4,5] and ru==[.064057,.082706]
    assert sum(secs)==9 and round(sum(ru),6)==.146763
    assert allow['usage_remaining_seconds']==591 and allow['usage_remaining_ru']==9.853237
    matches([initial['usage_remaining_seconds']-591,initial['usage_remaining_ru']-9.853237],[9,.146763])
    assert ref['controls']['usage']['status']==ref['e0']['usage']['status']=='complete'
    if isinstance(template,dict):
        rows=next(v for v in template.values() if isinstance(v,list) and len(v)==5 and isinstance(v[0],dict) and 'schedule_s' in v[0])
    else:
        rows=template
    estimate=sum(row['schedule_s'] for row in rows)*N
    delay=read(B/'controls-intent.json')['default_rep_delay_s']
    estimate+=5*N*delay
    matches(estimate,5.212110848,atol=1e-9)
    write('resource-audit.json',dict(seconds=secs,RU=ru,total_seconds=sum(secs),total_RU=sum(ru),allowance=allow,
          estimate_s=estimate,actual_minus_estimate_s=9-estimate,relative_to_estimate=(9-estimate)/estimate,
          relative_to_actual=(9-estimate)/9))

def patch(record,n,masks,rates,upper,ab,bb,rng,sim):
    gate()
    name=record['circuit']
    frozen=read(C/'frozen_inputs.json')['8'][name]
    assert frozen['patch_id']==record['patch_id']
    directory=PROD/f"outer-{frozen['fold']:02d}"/'R8'
    archive_checks=dict((row.split()[1],row.split()[0]) for row in (PROD/'SHA256SUMS').read_text().splitlines())
    hashes={}
    for filename in ('M4.joblib','thresholds.json'):
        path=directory/filename
        hashes[filename]=sha(path)
        assert hashes[filename]==archive_checks['./'+str(path.relative_to(PROD))]
    head,scale=joblib.load(directory/'M4.joblib')
    cut=read(directory/'thresholds.json')['M4']
    assert cut==record['threshold'] and list(head.classes_)==[0,1]
    unit=np.eye(18)
    intercept=float(head.intercept_[0])
    w=head.coef_[0].copy()
    if scale is not None:
        w=w/(scale.scale_ if scale.with_std else 1)
        if scale.with_mean:
            intercept-=scale.mean_@w
    def predict(z):
        return z@w+intercept
    def verify_head(u):
        inp=u[None] if scale is None else scale.transform(u[None])
        matches(predict(u),head.decision_function(inp)[0])
        matches(expit(predict(u)),head.predict_proba(inp)[0,1])
    p=np.asarray(record['probabilities'])
    assert p.min()>=0 and abs(p.sum()-1)<1e-12
    p=p/p.sum()
    h=n/N
    mu=parity(p)
    hw=parity(h)
    matches(mu,np.r_[record['Z'],record['ZZ']])
    q=p@channel(*rates)
    matches(q,tensor_channel(p,*rates))
    ro=parity(q)
    matches(ro,model_moments(mu,*rates))
    corr=correct(hw,*rates)
    matches(model_moments(corr,*rates),hw)
    # Independent inversion of the affine parity map. No distribution inversion.
    offset=model_moments(np.zeros(18),*rates)
    mat=model_moments(unit,*rates)-offset
    matches(corr,np.linalg.solve(mat.T,hw-offset))
    conditional=[p@m[XOR] for m in masks]
    for v,m in zip(conditional,masks,strict=True):
        matches(v,sum(m[i]*p[XOR[i]] for i in np.flatnonzero(m)))
    a,b=rates
    bounds0,bounds95=bounds(a,b,upper)
    resid=hw-ro
    err=hw-mu
    eq=ro-mu
    matches(err,eq+resid)
    contribution=np.vstack([err,eq,resid])*w
    matches(contribution.sum(1),[predict(hw)-predict(mu),predict(ro)-predict(mu),predict(hw)-predict(ro)])
    previous=next(r for r in read(B/'patch-comparison.json') if r['circuit']==name)
    matches([predict(hw),predict(mu),expit(predict(hw)),expit(predict(mu))],
            [previous['hardware_logit'],previous['ideal_logit'],previous['hardware_probability'],record['M4_probability']])
    assert bool(expit(predict(hw))>=cut)==previous['hardware_decision']
    assert bool(expit(predict(mu))>=cut)==record['decision']
    stats=summary(err)
    passed=dict(Z_MAE=stats['Z_MAE']<=.08,ZZ_MAE=stats['ZZ_MAE']<=.12,max_abs_error=stats['max_abs']<=.20)
    assert passed==previous['passed'] and not all(passed.values())
    matches([stats['Z_MAE'],stats['ZZ_MAE'],stats['RMSE'],stats['max_abs'],err.mean()],
      [previous['criteria']['Z_MAE'],previous['criteria']['ZZ_MAE'],previous['RMSE'],previous['criteria']['max_abs_error'],previous['bias']])
    matches(covariance(h)/(N-1),previous['mean_covariance'])
    assert bool(stats['max_abs']<=record['simultaneous_95_max_abs'])==previous['within_joint_ideal_shot_band']

    hb=np.concatenate([rng.multinomial(N,h,size=256) for _ in range(16)])/N
    bm=parity(hb)
    br=model_moments(mu,ab,bb)
    bc=correct(bm,ab,bb)
    means={'ideal':mu,'independent':ro,'hardware':hw,'corrected':corr,
           'xor_zero':parity(conditional[0]),'xor_one':parity(conditional[1]),
           'hardware_Z_exact_ZZ':np.r_[hw[:8],mu[8:]],'exact_Z_hardware_ZZ':np.r_[mu[:8],hw[8:]]}
    outputs={}
    for mode,u in means.items():
        verify_head(u)
        logit=float(predict(u))
        probability=float(expit(logit))
        outputs[mode]=dict(observables=u,logit=logit,probability=probability,decision=probability>=cut,
            probability_error=probability-record['M4_probability'],**summary(u-mu))
    bt={'measurement_only':bm,'control_only_model':br,'combined_residual':bm-br,
        'measurement_only_corrected':correct(bm,*rates),'control_only_corrected':correct(hw,ab,bb),
        'joint_corrected':bc}
    un={}
    for key,v in bt.items():
        logit=predict(v) if key!='combined_residual' else v@w
        un[key]=dict(observable_interval=intervals(v),logit_interval=intervals(logit),
            probability_interval=None if key=='combined_residual' else intervals(expit(logit)),
            covariance=np.cov(v,rowvar=False),
            metrics_interval=None if key=='combined_residual' else {k:intervals(d) for k,d in summary(v-mu).items()})
    un['shot_covariance_mean']=covariance(h)/(N-1)
    un['logit_shot_standard_error']=float(np.sqrt(w@un['shot_covariance_mean']@w))
    br_i=intervals(bm-br)
    decomp=[]
    for j,label in enumerate(LABELS):
        decomp.append(dict(circuit=name,observable=label,exact=mu[j],independent=ro[j],hardware=hw[j],corrected=corr[j],
            xor_zero=means['xor_zero'][j],xor_one=means['xor_one'][j],observed_error=err[j],
            modeled_error=eq[j],residual=resid[j],residual_low=br_i[j,0],residual_high=br_i[j,1],
            coefficient=w[j],observed_logit_contribution=contribution[0,j],modeled_logit_contribution=contribution[1,j],
            residual_logit_contribution=contribution[2,j],point_bound=bounds0[j],family_control_bound=bounds95[j],
            exceeds_point_bound=bool(abs(err[j])>bounds0[j]),exceeds_family_control_bound=bool(abs(err[j])>bounds95[j]),
            exceeds_with_measurement_interval=bool(intervals(bm[:,j]-mu[j])[0]>bounds95[j] or intervals(bm[:,j]-mu[j])[1]<-bounds95[j])))
    distributions=dict(ideal=p,independent=q,hardware=h,xor_zero=conditional[0],xor_one=conditional[1])
    ds=[]
    pairs=[('ideal','independent'),('ideal','hardware'),('independent','hardware'),('xor_zero','hardware'),('xor_one','hardware')]
    for x,y in pairs:
        distance=dist(distributions[x],distributions[y])
        matches(distance,dist(distributions[y],distributions[x]))
        draws=np.concatenate([sim.multinomial(N,distributions[x],size=256) for _ in range(16)])/N
        refs=dist(distributions[x],draws)
        assert np.all(distance>=-1e-12)
        ds.append(dict(reference=x,comparison=y,point=distance,
           matched_sampling_interval=intervals(refs),matched_sampling_95=np.quantile(refs,.95,axis=0),
           empirical_tail=(1+np.sum(refs>=distance,axis=0))/(len(refs)+1) if y=='hardware' else None))
    dist_summary={k:dict(entropy_bits=-xlogy(v,v).sum()/np.log(2),top1=np.max(v),top8=np.sort(v)[-8:].sum(),
                           nonzero=np.count_nonzero(v),one_bit_probability=v@BASIS,
                           geographic_pair_11_probability=[v@(BASIS[:,i]*BASIS[:,j]) for i,j in EDGES]) for k,v in distributions.items()}
    return dict(circuit=name,patch=record['patch_id'],fold=frozen['fold'],head_hashes=hashes,head_scaler=type(scale).__name__,
         intercept=intercept,coefficients=w,threshold=cut,original_passed=passed,results=outputs,
         corrected_out_of_range=[LABELS[j] for j in np.flatnonzero(abs(corr)>1)],
         minimum_alpha=float(np.min(1-a-b)),pair_minimum_alpha_product=min((1-a[i]-b[i])*(1-a[j]-b[j]) for i,j in EDGES),
         observable_affine_condition=np.linalg.cond(mat),sum_Z=contribution[:,:8].sum(1),sum_ZZ=contribution[:,8:].sum(1),
         absolute_contribution_sum=np.abs(contribution).sum(1),distributions=ds,distribution_summary=dist_summary,
         uncertainty=un),decomp,[dict(circuit=name,basis=f'{i:08b}',**{k:v[i] for k,v in distributions.items()}) for i in range(256)]

def main():
    spec=read(O/'design.json')
    rng=np.random.default_rng(spec['bootstrap_seed'])
    sim=np.random.default_rng(spec['reference_seed'])
    m,n=archive()
    masks,rates,lower,upper,ab,bb=controls(n,m['circuits'][0]['mapping'],rng)
    results=[]; observables=[]; bitstrings=[]
    for r,nh in zip(m['circuits'][2:],n[2:],strict=True):
        result,obs,bits=patch(r,nh,masks,rates,upper,ab,bb,rng,sim)
        results.append(result);observables.extend(obs);bitstrings.extend(bits)
    write('patches.json',results)
    write('observables.csv',observables)
    write('bitstrings.csv',bitstrings)
    resource_audit()
    gate()
    write('audit-runtime.json',dict(seconds=time.monotonic()-START,minimum_RAM_available_fraction=min(MEM),
          peak_worker_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
if __name__=='__main__':
    main()
