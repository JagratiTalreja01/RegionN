"""Freeze, train and evaluate EXP-013A without training any quantum circuit."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib,json,resource,sys,subprocess
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import log_loss,roc_auc_score

import reduced as m

OUT=Path(__file__).resolve().parent
F=m.r.F
R=m.r.OUT
p,e=m.p,m.e
SHA=m.r.sha
CFG=json.loads((OUT/"config.json").read_text())
EVENTS={int(k):v for k,v in CFG["folds"].items()}
HEADS=[f"M{i}" for i in range(1,5)]
NEW=[f"{name}-{head}" for name in ("S","A") for head in HEADS]+["T1","T2","T3"]
REF=[f"C{i}" for i in range(1,7)]+[f"E{j}-M{i}" for j in range(2) for i in range(1,6)]+["E2-M4","R4-M4"]


def root(fold):return OUT/f"outer-{fold:02d}"


def data(fold,role):return m.r.load(fold,role)


def jsonread(path):return json.loads(path.read_text())


def initial(fold):
    with np.load(m.r.artifact(fold,7,"E1",0),allow_pickle=False) as f:
        return m.archived.coefficients(f["theta"])


def batch_plan(fold):
    rnd=np.random.RandomState(7)
    initial_theta=rnd.uniform(-.05,.05,(3,8,3)).astype(np.float32)
    with np.load(m.r.artifact(fold,7,"E1",0),allow_pickle=False) as ck:
        np.testing.assert_array_equal(initial_theta,ck["theta"])
    rows=[]
    for t in range(1,1001):
        rows.append(rnd.choice(4000,256,replace=False))
        rnd.choice([-1.,1.],size=(3,8,3)).astype(np.float32)
        if t in (120,250,500,750,1000):
            with np.load(m.r.artifact(fold,7,"E1",t),allow_pickle=False) as ck:
                for key,val in zip(("rng_algorithm","rng_keys","rng_pos","rng_gauss","rng_cached"),rnd.get_state()):
                    np.testing.assert_array_equal(ck[key],val)
    return np.array(rows)


def reduced_step(tag,phi,y,t,theta,first,second,rng):
    if tag=="A":return m.step_adam(phi,y,theta,first,second,t)
    a,c=e.shared.radians(t)
    delta=rng.choice([-1.,1.],size=(8,2))
    losses=[]
    for signed in (1,-1):
        z=m.obs(phi,m.axes(theta+signed*c*delta))[:,0]
        losses.append(log_loss(y,e.readout.probs(z),labels=[0,1]))
    grad=(losses[0]-losses[1])/(2*c)*delta
    return theta-a*grad,first,second,float(np.mean(losses)),grad


def save(path,theta,first,second,rng,step,history,sec):
    e.npz(path,theta=theta,first=first,second=second,rng=json.dumps(rng.bit_generator.state),
          step=step,history=json.dumps(history),fit_seconds=sec)


def read_checkpoint(path):
    with np.load(path,allow_pickle=False) as z:
        rng=np.random.default_rng()
        rng.bit_generator.state=json.loads(str(z["rng"]))
        return z["theta"].copy(),z["first"].copy(),z["second"].copy(),rng,int(z["step"]),json.loads(str(z["history"])),float(z["fit_seconds"])


def verify():
    assert Path(sys.prefix).name=="region_quantum"
    assert subprocess.check_output(["git","branch","--show-current"],text=True).strip()=="region-n-revision"
    assert SHA(OUT/"config.json")==(OUT/"config.sha256").read_text().split()[0]
    checked={}
    for repo in (F,R,m.r.A,m.r.R4,m.r.b.D):
        m.r.b.checked_inventory(repo,checked)
    for path,digest in jsonread(F/"upstream_sha256.json").items():
        assert SHA(path)==digest
        checked[path]=digest
    for path in (OUT/"config.json",OUT/"study.py",OUT/"reduced.py",OUT/"run.sh",R/"analytic_e1.py"):
        checked[str(path)]=SHA(path)
    rng=np.random.default_rng(710)
    gradients=[]; init=[]; restart=[]
    for f,event in EVENTS.items():
        d=root(f);d.mkdir(exist_ok=True)
        roles={z:data(f,z) for z in ("train","calibration","evaluation")}
        for key in ("patch_id","scene_id","event_id","geography","catalog_s1_datetime"):
            sets=[set(z["manifest"][key]) for z in roles.values()]
            assert len(set.union(*sets))==sum(map(len,sets))
        for role,v in roles.items():
            src=F/f"folds/outer-{f:02d}"/role/"sample_manifest.csv"
            assert SHA(src)==jsonread(F/"frozen_inputs.json")[str(src.relative_to(F))]
            (d/f"{role}_manifest.csv").write_bytes(src.read_bytes())
        t=roles["train"]
        phi=m.basis(t["X"][:64]);y=t["y"][:64]
        co=initial(f);theta=m.to_angles(co)
        np.testing.assert_allclose(m.axes(theta),co,atol=2e-12,rtol=0)
        z=m.obs(phi,m.axes(theta)); ref=m.archived.observables(t["X"][:64],co,m.L,m.R)
        np.testing.assert_allclose(z,ref,atol=2e-12,rtol=0)
        np.testing.assert_allclose(e.readout.probs(z[:,0]),e.readout.probs(ref[:,0]),atol=2e-7,rtol=0)
        init.append(dict(event=event,max_observable_error=float(abs(z-ref).max()),
                         max_probability_error=float(abs(e.readout.probs(z[:,0])-e.readout.probs(ref[:,0])).max())))
        batches=batch_plan(f)
        np.save(d/"initial_coefficients.npy",co);np.save(d/"initial_angles.npy",theta);np.save(d/"archived_batches.npy",batches)
        for i,at in enumerate([theta,theta+rng.normal(0,.25,theta.shape),theta+rng.normal(0,.8,theta.shape),theta+rng.normal(0,1.5,theta.shape)]):
            _,g=m.objective(phi,y,at,True)
            diffs=[]
            for unit in np.eye(16).reshape(16,8,2)*1e-5:
                diffs.append((m.objective(phi,y,at+unit)-m.objective(phi,y,at-unit))/2e-5)
            target=np.array(diffs).reshape(8,2)
            abs_error=float(abs(g-target).max())
            rel=float(np.linalg.norm(g-target)/np.linalg.norm(g))
            cos=float(np.sum(g*target)/(np.linalg.norm(g)*np.linalg.norm(target)))
            assert abs_error<2e-9 and rel<2e-6 and cos>.999999
            gradients.append(dict(event=event,parameter_state=i,absolute_error=abs_error,relative_error=rel,cosine=cos))
        # Test the same serialized recovery path used by production fits.
        trphi=m.basis(t["X"])
        for tag in ("S","A"):
            q=theta.copy();first=np.zeros_like(q);second=first.copy();rg=np.random.default_rng(7)
            for j in range(1,4):
                ids=batches[j-1];q,first,second,*_=reduced_step(tag,trphi[ids],t["y"][ids],j,q,first,second,rg)
            path=d/f"{tag}_restart_step3.npz"
            if not path.exists(): save(path,q,first,second,rg,3,[],0.)
            for j in range(4,7):
                ids=batches[j-1];q,first,second,*_=reduced_step(tag,trphi[ids],t["y"][ids],j,q,first,second,rg)
            v,fm,sv,new,step,*_=read_checkpoint(path)
            for j in range(step+1,7):
                ids=batches[j-1];v,fm,sv,*_=reduced_step(tag,trphi[ids],t["y"][ids],j,v,fm,sv,new)
            for a,b in [(q,v),(first,fm),(second,sv)]:np.testing.assert_array_equal(a,b)
            assert rg.bit_generator.state==new.bit_generator.state
            restart.append(dict(event=event,optimizer=tag,checkpoint_step=3,through_step=6,exact=True))
    pd.DataFrame(init).to_csv(OUT/"initial_equivalence.csv",index=False)
    pd.DataFrame(gradients).to_csv(OUT/"gradient_verification.csv",index=False)
    pd.DataFrame(restart).to_csv(OUT/"restart_verification.csv",index=False)
    e.write(OUT/"input_sha256.json",checked)
    print("Frozen archive, initial observables, 12 analytical gradient checks and all restarts verified.",flush=True)


def reduced_fit(fold,tag,phi,labels):
    d=root(fold)/tag;d.mkdir(exist_ok=True)
    t=np.load(root(fold)/"initial_angles.npy")
    batches=np.load(root(fold)/"archived_batches.npy")
    first=np.zeros_like(t);second=first.copy();rng=np.random.default_rng(7)
    history=[];sec=0.;start=0
    found=sorted(d.glob("step_*.npz"))
    if found:t,first,second,rng,start,history,sec=read_checkpoint(found[-1])
    ids=np.random.default_rng(633).choice(len(phi),256,replace=False)
    def monitor(theta):
        z=m.obs(phi[ids],m.axes(theta));prob=e.readout.probs(z[:,0])
        return dict(monitor_bce=float(log_loss(labels[ids],prob,labels=[0,1])),
                    monitor_auc=float(roc_auc_score(labels[ids],prob)))
    if not found:
        history.append(dict(step=0,coefficients=m.axes(t).tolist(),**monitor(t)))
        save(d/"step_0000.npz",t,first,second,rng,0,history,sec)
    for j in range(start+1,1001):
        tick=perf_counter();q=batches[j-1];before=t.copy()
        t,first,second,loss,g=reduced_step(tag,phi[q],labels[q],j,t,first,second,rng)
        sec+=perf_counter()-tick
        coords=m.axes(t)
        norm_error=float(abs((coords**2).sum(1)-1).max())
        assert np.isfinite(t).all() and np.isfinite(loss) and norm_error<2e-12
        row=dict(step=j,batch_bce=loss,gradient_norm=float(np.linalg.norm(g)),
                 update_norm=float(np.linalg.norm(t-before)),coefficients=coords.tolist(),norm_error=norm_error)
        if j in (120,250,500,750,1000):row.update(monitor(t))
        history.append(row)
        if j%25==0 or j==120:save(d/f"step_{j:04d}.npz",t,first,second,rng,j,history,sec)
    if not (d/"history.json").exists():e.write(d/"history.json",history)
    return m.axes(t),dict(updates=1000,objective_evaluations=2000 if tag=="S" else 1000,
                         forward_samples=512000 if tag=="S" else 256000,
                         gradient_evaluations=0 if tag=="S" else 1000,spsa_estimates=1000 if tag=="S" else 0,
                         gradient_samples=0 if tag=="S" else 256000,monitoring_samples=1536,
                         fit_seconds=sec,statevectors=0)


def fit(fold):
    d=root(fold)
    if (d/"thresholds.json").exists():return
    train=data(fold,"train");cal=data(fold,"calibration")
    tr=m.basis(train["X"]);ca=m.basis(cal["X"])
    fits={};scores={}
    for tag in ("S","A"):
        abc,cost=reduced_fit(fold,tag,tr,train["y"])
        dest=d/tag
        np.save(dest/"coefficients.npy",abc)
        t=perf_counter(); z=m.obs(tr,abc); k=m.obs(ca,abc); cost["fit_feature_extraction_seconds"]=perf_counter()-t
        if not (dest/"fit_observables.npz").exists():e.npz(dest/"fit_observables.npz",train=z,calibration=k)
        fits[tag]=cost
        scores[tag+"-M1"]=e.readout.probs(k[:,0])
        for head in HEADS[1:]:
            start=perf_counter()
            clf=e.LogisticRegression(**e.readout.SETTINGS).fit(p.features(z,head),train["y"])
            fits[tag+"-"+head]=dict(fit_seconds=perf_counter()-start,iterations=clf.n_iter_.tolist())
            joblib.dump(clf,dest/f"{head}.joblib")
            scores[tag+"-"+head]=clf.predict_proba(p.features(k,head))[:,1]
    for tag in ("T1","T2","T3"):
        spaces=2 if tag=="T2" else 1
        start=perf_counter();x=m.expanded(tr,spaces);y=m.expanded(ca,spaces);sec=perf_counter()-start
        if tag=="T3":
            original=jsonread(F/"config.json")["classical"]["mlp"]
            from sklearn.neural_network import MLPClassifier
            clf=MLPClassifier(**{**original,"hidden_layer_sizes":(4,)})
        else:
            clf=e.LogisticRegression(**e.readout.SETTINGS)
        import warnings
        start=perf_counter()
        with warnings.catch_warnings(record=True) as warned:
            warnings.simplefilter("always");clf.fit(x,train["y"])
        fit_cost=perf_counter()-start
        joblib.dump(clf,d/f"{tag}.joblib")
        scores[tag]=clf.predict_proba(y)[:,1]
        fits[tag]=dict(fit_seconds=fit_cost,fit_feature_extraction_seconds=sec,iterations=np.asarray(clf.n_iter_).tolist(),
                       warnings=[str(w.message) for w in warned],scalars=115 if tag=="T2" else 25 if tag=="T1" else 105)
        if tag=="T3":
            assert sum(v.size for v in clf.coefs_+clf.intercepts_)==105
            fits[tag].update(optimizer_updates=clf._optimizer.t,epochs=clf.n_iter_,loss_curve=clf.loss_curve_,
                             cap=clf.n_iter_==1000)
    cut={key:p.B.threshold_for(cal["y"],value) for key,value in scores.items()}
    for name,val in [("fit_costs.json",fits)]:
        if not (d/name).exists():e.write(d/name,val)
    if not (d/"calibration_predictions.csv").exists():output(d/"calibration_predictions.csv",cal,scores,cut)
    if not (d/"thresholds.json").exists():e.write(d/"thresholds.json",cut)


def output(path,hold,scores,cut):
    md=hold["manifest"][["patch_id","scene_id","event_id","order"]]
    pred=pd.concat([md.assign(y=hold["y"],model=key,probability=v,rank_score=v,cutoff=cut[key],
                              predicted=(v>=cut[key]).astype(int),fixed=(v>=.5).astype(int))
                    for key,v in scores.items()])
    e.publish(path,lambda out:pred.to_csv(out,index=False,float_format="%.17g"))


def evaluate(fold):
    d=root(fold)
    if (d/"evaluation_costs.json").exists():return
    hold=data(fold,"evaluation")
    t=perf_counter();phi=m.basis(hold["X"]);basis_time=perf_counter()-t
    inf={};scores={}
    for tag in ("S","A"):
        t=perf_counter();z=m.obs(phi,np.load(d/tag/"coefficients.npy"));state_time=perf_counter()-t
        np.save(d/tag/"evaluation_observables.npy",z)
        for head in HEADS:
            clf=joblib.load(d/tag/f"{head}.joblib") if head!="M1" else None
            t=perf_counter()
            x=None if head=="M1" else p.features(z,head)
            pr=e.readout.probs(z[:,0]) if head=="M1" else clf.predict_proba(x)[:,1]
            inf[tag+"-"+head]=basis_time+state_time+perf_counter()-t
            assert np.isfinite(pr).all()
            scores[tag+"-"+head]=pr
    for tag in ("T1","T2","T3"):
        clf=joblib.load(d/f"{tag}.joblib")
        start=perf_counter();x=m.expanded(phi,2 if tag=="T2" else 1);pr=clf.predict_proba(x)[:,1]
        inf[tag]=basis_time+perf_counter()-start
        scores[tag]=pr
    cut=jsonread(d/"thresholds.json")
    if not (d/"evaluation_predictions.csv").exists():output(d/"evaluation_predictions.csv",hold,scores,cut)
    e.write(d/"evaluation_costs.json",inf)


def run():
    for path,sha in jsonread(OUT/"input_sha256.json").items():assert SHA(path)==sha,path
    for task in (fit,evaluate):
        if task==evaluate:
            path=OUT/"evaluation_seal.json"
            paths=[q for f in EVENTS for q in root(f).rglob("*") if q.name in ("thresholds.json","calibration_predictions.csv","step_1000.npz","coefficients.npy") or q.suffix==".joblib"]
            seal={str(k.relative_to(OUT)):SHA(k) for k in [*paths,OUT/"config.json"]}
            if not path.exists():e.write(path,seal)
            assert seal==jsonread(path)
            assert sum(x.endswith("thresholds.json") for x in seal)==3
            print("Sealed all 33 new calibration cutoffs before held-out inference.",flush=True)
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(task,EVENTS))
    print("Finished six reduced fits, nine classical fits, paired readouts and evaluation.",flush=True)


if __name__=="__main__":
    {"verify":verify,"run":run}[sys.argv[1]]()
