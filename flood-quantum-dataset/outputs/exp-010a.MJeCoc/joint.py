"""Budget-matched joint Region8 optimization on frozen EXP-009F folds."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from importlib import metadata
import hashlib
import json
from pathlib import Path
import random
import resource
import subprocess
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_info

OUT = Path(__file__).resolve().parent
F = OUT.parent / "exp-009f.udq3Z3"
A = OUT.parent / "exp-009a.5RME12"
ARCHIVE = OUT.parent / "exp-008.u9tSWK"
sys.path.insert(0, str(F))
import worker as base

cfg = json.loads((OUT / "config.json").read_text())
readout = base.readout
B = base.B
npz = base.accelerated.atomic_arrays
write = base.accelerated.atomic_json
publish = base.accelerated.publish
SEED = cfg["seed"]
NTRAIN = 4000
LAMBDA = 1 / NTRAIN
EVENTS = {2: "Ghana", 3: "India", 4: "Cambodia"}
SIGNS = np.column_stack((readout.MEAN, readout.Z, readout.ZZ))


def sha(path):
    return base.sha(path)


def reference(fold):
    return F / "seed-7" / f"outer-{fold:02d}"


def directory(fold, tag):
    return OUT / f"outer-{fold:02d}" / tag


def load(fold, role):
    base.OUT = F
    return base.load_role(fold, role)


def model():
    return base.model_quantum("improved")


def radians(step):
    a = .15 / (step+1)**.602 if step <= 120 else (.15/122**.602)*(122/(step+1))**.3
    return a, .07 / (step+1)**.101


def observables(model, x):
    state = model.states(x)
    return (state.real**2 + state.imag**2) @ SIGNS


def head(tag):
    size = len(cfg["models"][tag])
    w = np.zeros(size + 1)
    if tag == "J1":
        w[0] = 2.
    else:
        w[:8] = .25
    return w


def objective(features, y, weights):
    logits = features @ weights[:-1] + weights[-1]
    bce = np.mean(np.logaddexp(0., logits) - y*logits)
    p = expit(logits)
    error = p-y
    penalty = .5*LAMBDA*np.dot(weights[:-1], weights[:-1])
    gradient = np.r_[features.T @ error / len(y) + LAMBDA*weights[:-1], error.mean()]
    return float(bce+penalty), float(bce), gradient, p


def adam(weights, gradient, first, second, step):
    options = cfg["adam"]
    b1,b2=options["beta1"],options["beta2"]
    first = b1*first + (1-b1)*gradient
    second = b2*second + (1-b2)*gradient**2
    update = options["lr"]*(first/(1-b1**step)) / (np.sqrt(second/(1-b2**step))+options["eps"])
    return weights-update, first, second


def checkpoint(path, model, weights, m, v, history, elapsed, gradient_seconds, extraction_seconds):
    rng=np.random.get_state()
    npz(path,theta=model.theta,weights=weights,m=m,v=v,history=json.dumps(history),elapsed=elapsed,
        gradient_seconds=gradient_seconds,extraction_seconds=extraction_seconds,
        rng_algorithm=rng[0],rng_keys=rng[1],rng_pos=rng[2],rng_gauss=rng[3],rng_cached=rng[4],
        python_rng=json.dumps(random.getstate()),circuits=model.circuit_count,step=history[-1]["step"])


def restore(path, model):
    with np.load(path,allow_pickle=False) as f:
        model.theta=f["theta"].copy()
        model.circuit_count=int(f["circuits"])
        np.random.set_state((str(f["rng_algorithm"]),f["rng_keys"],int(f["rng_pos"]),
                             int(f["rng_gauss"]),float(f["rng_cached"])))
        random.setstate(base.accelerated.unpack_tuple(json.loads(str(f["python_rng"]))))
        return f["weights"].copy(),f["m"].copy(),f["v"].copy(),json.loads(str(f["history"])),float(f["elapsed"]),float(f["gradient_seconds"]),float(f["extraction_seconds"])


def matched_rng(path):
    state=np.random.get_state()
    with np.load(path,allow_pickle=False) as f:
        for name, value in zip(("rng_algorithm","rng_keys","rng_pos","rng_gauss","rng_cached"), state):
            np.testing.assert_array_equal(f[name],value)
        assert str(f["python_rng"])==json.dumps(random.getstate())


def verify_inputs():
    assert Path(sys.prefix).name=="region_quantum"
    assert subprocess.check_output(["git","branch","--show-current"],text=True).strip()=="region-n-revision"
    assert sha(OUT/"config.json")== (OUT/"config.sha256").read_text().split()[0]
    digest={rel:h for h,rel in (line.split(maxsplit=1) for line in (F/"SHA256SUMS").read_text().splitlines())}
    checked={}
    for rel,h in digest.items():
        if rel.startswith(("./folds/outer-02/","./folds/outer-03/","./folds/outer-04/",
                           "./seed-7/outer-02/","./seed-7/outer-03/","./seed-7/outer-04/")) or rel in (
                "./config.json","./frozen_inputs.json","./upstream_sha256.json","./evaluation_release.json",
                "./consolidated.csv","./worker.py","./serial_parallel_equivalence.csv","./pilot_metric_reuse_verification.csv"):
            path=F/rel
            assert sha(path)==h,rel
            checked[str(path)]=h
    for filename in ("frozen_inputs.json","upstream_sha256.json"):
        data=json.loads((F/filename).read_text())
        for rel,h in data.items():
            if filename=="frozen_inputs.json" and not rel.startswith(("folds/outer-02/","folds/outer-03/","folds/outer-04/")):
                continue
            path=F/rel if filename=="frozen_inputs.json" else Path(rel)
            assert sha(path)==h,rel
            checked[str(path)]=h
    for rel,h in [(ARCHIVE/"seed_7/scale_0.25/history.csv","72dd2548feeed429a2503aa226d1865594d0671d77bb1cf87ed2438c6935099b")]:
        assert sha(rel)==h
        checked[str(rel)]=h
    for path in (OUT/"joint.py",OUT/"config.json",OUT/"run.sh"):
        checked[str(path)]=sha(path)
    assert base.CFG["quantum"]["improved"]=={"scale":.25,"topology":"aligned 4x2","updates":1000,
                                           "a_t":"0.15/(t+1)^0.602 through 120, then 0.15/122^0.602*(122/(t+1))^0.3"}
    return checked


def preflight():
    hashes=verify_inputs()
    source=Path(sys.prefix)/"lib/python3.11/site-packages/sklearn/linear_model/_logistic.py"
    assert "l2_reg_strength = 1.0 / (C * sw_sum)" in source.read_text()
    hashes[str(source)]=sha(source)
    from sklearn._loss.loss import HalfBinomialLoss
    from sklearn.linear_model._linear_loss import LinearModelLoss
    sc_loss=LinearModelLoss(base_loss=HalfBinomialLoss(),fit_intercept=True)
    schedule=pd.read_csv(ARCHIVE/"seed_7/scale_0.25/history.csv").set_index("step")
    for step in range(1,1001):
        np.testing.assert_allclose(radians(step),schedule.loc[step,["a_t","c_t"]].to_numpy(dtype=float),rtol=1e-13,atol=1e-16)
    observations=[]
    references=[]
    checks={"finite_difference_max":0.,"sklearn_objective_max_delta":0.,"initial_logit_max":0.,
            "initial_probability_max":0.,"verification_statevectors":0,"qiskit_reference_statevectors":0}
    for fold in EVENTS:
        train=load(fold,"train")
        for role,n in [("train",4000),("calibration",2000),("evaluation",2000)]:
            m=pd.read_csv(F/f"folds/outer-{fold:02d}"/role/"sample_manifest.csv")
            assert len(m)==n and m.patch_id.is_unique
            assert sha(F/f"folds/outer-{fold:02d}"/role/"sample_manifest.csv")==sha(reference(fold)/f"{role}_manifest.csv")
        rng=np.random.default_rng(810)
        ids=rng.choice(4000,64,replace=False)
        subset={"X":train["X"][ids],"y":train["y"][ids]}
        x,y=subset["X"],subset["y"].astype(float)
        B.set_seed(SEED)
        m=model()
        initial=m.theta.copy()
        with np.load(reference(fold)/"improved/initial.npz",allow_pickle=False) as f:
            np.testing.assert_array_equal(initial,f["theta"])
        matched_rng(reference(fold)/"improved/initial.npz")
        obs=observables(m,x)
        references.append({"fold":fold,**readout.check(SEED,"initial",initial,subset,obs)})
        checks["qiskit_reference_statevectors"]+=12
        for tag,columns in cfg["models"].items():
            w=head(tag)
            features=obs[:,columns]
            loss,_,g,p=objective(features,y,w)
            checks["initial_logit_max"]=max(checks["initial_logit_max"],float(np.abs(features@w[:-1]-2*obs[:,0]).max()))
            checks["initial_probability_max"]=max(checks["initial_probability_max"],float(np.abs(p-readout.probs(obs[:,0])).max()))
            assert checks["initial_logit_max"] < 2e-14 and checks["initial_probability_max"] < 2e-7
            test_w=w+rng.normal(0,.20,w.shape)
            loss,_,g,_=objective(features,y,test_w)
            sk_loss,sk_grad=sc_loss.loss_gradient(test_w,features,y,l2_reg_strength=LAMBDA)
            np.testing.assert_allclose([loss,*g],[sk_loss,*sk_grad],rtol=0,atol=2e-12)
            checks["sklearn_objective_max_delta"]=max(checks["sklearn_objective_max_delta"],float(np.max(np.abs(np.r_[loss,g]-np.r_[sk_loss,sk_grad]))))
            fd=[]
            for j in range(len(w)):
                perturb=np.eye(len(w))[j]*1e-5
                fd.append((objective(features,y,test_w+perturb)[0]-objective(features,y,test_w-perturb)[0])/2e-5)
            np.testing.assert_allclose(fd,g,atol=2e-9,rtol=0)
            checks["finite_difference_max"]=max(checks["finite_difference_max"],float(np.abs(fd-g).max()))
            old=m.theta.copy()
            updated,first,second=adam(w,g,np.zeros_like(w),np.zeros_like(w),1)
            np.testing.assert_allclose(updated,w-.01*g/(np.abs(g)+1e-8),atol=1e-15,rtol=0)
            # Step two independent scalar-moment check (also applied to bias).
            updated2,_,_=adam(updated,-.5*g,first,second,2)
            ref_m=(.9*.1*g-.1*.5*g)/(1-.9**2)
            ref_v=(.999*.001*g*g+.001*.25*g*g)/(1-.999**2)
            np.testing.assert_allclose(updated2,updated-.01*ref_m/(np.sqrt(ref_v)+1e-8),atol=2e-15,rtol=0)
            np.testing.assert_array_equal(m.theta,old)
            for state, step in [("initial",1),("checkpoint_120",120),("checkpoint_500",500),("checkpoint_1000",1000)]:
                if state=="initial":
                    theta=initial.copy()
                else:
                    with np.load(reference(fold)/f"improved/step_{step:04d}.npz",allow_pickle=False) as f:
                        theta=f["theta"].copy()
                test_w=w if step==1 else w + .2*np.sin(np.arange(len(w))+step)
                sign=rng.choice([-1.,1.],size=theta.shape).astype(np.float32)
                a,c=radians(step)
                m.theta=theta
                exact=objective(observables(m,x)[:,columns],y,test_w)[2]
                m.theta=(theta+c*sign).astype(np.float32)
                lp,_,gp,_=objective(observables(m,x)[:,columns],y,test_w)
                m.theta=(theta-c*sign).astype(np.float32)
                lm,_,gm,_=objective(observables(m,x)[:,columns],y,test_w)
                approximate=(gp+gm)/2
                before=test_w.copy()
                grad=(lp-lm)/(2*c)*sign
                m.theta=(theta-a*grad).astype(np.float32)
                np.testing.assert_array_equal(test_w,before)
                assert np.all((theta-m.theta)*grad>=-1e-12)
                norm=np.linalg.norm(exact)
                cosine=np.dot(approximate,exact)/(np.linalg.norm(approximate)*norm)
                observations.append(dict(fold=fold,model=tag,state=state,step=step,c_t=c,cosine=cosine,
                                         relative_error=np.linalg.norm(approximate-exact)/norm,
                                         exact_norm=norm,approx_norm=np.linalg.norm(approximate),
                                         norm_difference=np.linalg.norm(approximate)-norm))
            m.theta=initial.copy()
        checks["verification_statevectors"]+=m.circuit_count
    table=pd.DataFrame(observations)
    checks.update(minimum_cosine=float(table.cosine.min()),median_relative_error=float(table.relative_error.median()),
                  max_relative_error=float(table.relative_error.max()))
    gate=cfg["gradient_check"]
    checks["stability_pass"]=checks["minimum_cosine"]>=gate["minimum_cosine"] and checks["median_relative_error"]<=gate["maximum_median_relative_error"] and checks["max_relative_error"]<=gate["maximum_relative_error"]
    table.to_csv(OUT/"gradient_verification.csv",index=False)
    write(OUT/"qiskit_initial_equivalence.json",references)
    write(OUT/"input_sha256.json",hashes)
    checks["versions"]={p:metadata.version(p) for p in ("numpy","scipy","scikit-learn","pandas","qiskit")}
    write(OUT/"numerical_verification.json",checks)
    print(json.dumps(checks),flush=True)
    assert checks["stability_pass"], "Prespecified training-only approximation gate failed"


def training(fold,tag):
    dest=directory(fold,tag)
    dest.mkdir(parents=True,exist_ok=True)
    train=load(fold,"train")
    columns=cfg["models"][tag]
    B.set_seed(SEED)
    m=model()
    w=head(tag)
    path=dest/"step_0000.npz"
    initial=m.theta.copy()
    if not path.exists():
        checkpoint(path,m,w,np.zeros_like(w),np.zeros_like(w),[{"step":0,"weights":w.tolist()}],0.,0.,0.)
    paths=sorted(dest.glob("step_*.npz"))
    w,mom,vel,h,elapsed,gradient_time,extract_time=restore(paths[-1],m)
    with np.load(path,allow_pickle=False) as f:
        np.testing.assert_array_equal(f["theta"],initial)
        np.testing.assert_array_equal(f["weights"],head(tag))
    start=h[-1]["step"]
    checkpoints=set(cfg["checkpoints"])
    for step in range(start+1,1001):
        tick=perf_counter()
        x,y=B.sample_minibatch(train["X"],train["y"],256)
        delta=np.random.choice([-1.,1.],size=m.theta.shape).astype(np.float32)
        a,c=radians(step)
        theta=m.theta.copy()
        observe=perf_counter()
        m.theta=(theta+c*delta).astype(np.float32)
        plus=observables(m,x)
        m.theta=(theta-c*delta).astype(np.float32)
        minus=observables(m,x)
        extract_time+=perf_counter()-observe
        observe=perf_counter()
        lp,bp,gp,pp=objective(plus[:,columns],y,w)
        lm,bm,gm,pm=objective(minus[:,columns],y,w)
        g=(gp+gm)/2
        gradient_time+=perf_counter()-observe
        qg=(lp-lm)/(2*c)*delta
        m.theta=(theta-a*qg).astype(np.float32)
        updated,mom,vel=adam(w,g,mom,vel,step)
        assert np.isfinite(m.theta).all() and np.isfinite(updated).all() and np.isfinite(g).all()
        elapsed+=perf_counter()-tick
        h.append(dict(step=step,bce=(bp+bm)/2,objective=(lp+lm)/2,quantum_update_norm=float(np.linalg.norm(m.theta-theta)),
                      classical_update_norm=float(np.linalg.norm(updated-w)),quantum_gradient_norm=float(np.linalg.norm(qg)),
                      classical_gradient_norm=float(np.linalg.norm(g)),coefficient_norm=float(np.linalg.norm(updated[:-1])),
                      bias=float(updated[-1]),a_t=a,c_t=c,confidence=float(np.maximum((pp+pm)/2,1-(pp+pm)/2).mean()),
                      observable_mean=((plus.mean(0)+minus.mean(0))/2).tolist(),
                      observable_variance=((plus.var(0)+minus.var(0))/2+(plus.mean(0)-minus.mean(0))**2/4).tolist(),
                      weights=updated.tolist(),nonfinite=0,clipped=0))
        w=updated
        if step in checkpoints or step%25==0:
            if step in checkpoints:
                matched_rng(reference(fold)/f"improved/step_{step:04d}.npz")
            checkpoint(dest/f"step_{step:04d}.npz",m,w,mom,vel,h,elapsed,gradient_time,extract_time)
        if step in checkpoints:
            print(fold,tag,step,lp,lm,flush=True)
    assert m.circuit_count==512000 and len(h)==1001
    if not (dest/"history.json").exists():
        write(dest/"history.json",h)
        write(dest/"training_cost.json",{"fit_seconds":elapsed,"classical_gradient_seconds":gradient_time,
                                        "observable_extraction_seconds":extract_time,"optimizer_statevectors":m.circuit_count,
                                        "quantum_updates":1000,"adam_updates":1000,"peak_worker_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    return fold,tag


def collect(m,data):
    t=perf_counter()
    values=np.concatenate([observables(m,data["X"][i:i+256]) for i in range(0,len(data["y"]),256)])
    return values,perf_counter()-t


def prediction_table(data, outputs, thresholds):
    manifest=data["manifest"][["patch_id","scene_id","event_id","order"]]
    return pd.concat([manifest.assign(y=data["y"],model=tag,probability=p,rank_score=p,cutoff=thresholds[tag],
                                      predicted=(p>=thresholds[tag]).astype(int),fixed=(p>=.5).astype(int))
                      for tag,p in outputs.items()],ignore_index=True)


def inference(weights,klass,obs,columns):
    t=perf_counter()
    x=obs[:,columns]
    p=expit(x@weights[:-1]+weights[-1])
    elapsed=perf_counter()-t
    t=perf_counter()
    p2=klass.predict_proba(x)[:,1]
    return p,p2,elapsed,perf_counter()-t


def freeze(fold,tag):
    dest=directory(fold,tag)
    if (dest/"thresholds.json").exists():
        return
    train=load(fold,"train")
    cal=load(fold,"calibration")
    m=model()
    w,_,_,h,*_=restore(dest/"step_1000.npz",m)
    assert h[-1]["step"]==1000
    count=m.circuit_count
    otr,tt=collect(m,train)
    ocal,ct=collect(m,cal)
    assert m.circuit_count-count==6000
    columns=cfg["models"][tag]
    t=perf_counter()
    klass=LogisticRegression(**readout.SETTINGS).fit(otr[:,columns],train["y"])
    refit=perf_counter()-t
    p,p2,tp,t2=inference(w,klass,ocal,columns)
    outputs={tag:p,tag+"R":p2}
    assert all(np.isfinite(p).all() for p in outputs.values())
    thresholds={k:B.threshold_for(cal["y"],v) for k,v in outputs.items()}
    if not (dest/"refit.joblib").exists():
        publish(dest/"refit.joblib",lambda f:joblib.dump(klass,f))
        npz(dest/"fit_observables.npz",train=otr,calibration=ocal)
        publish(dest/"calibration_predictions.csv",lambda f:prediction_table(cal,outputs,thresholds).to_csv(f,index=False,float_format="%.17g"))
        write(dest/"freeze_cost.json",{"train_extract_seconds":tt,"cal_extract_seconds":ct,"refit_seconds":refit,
                                       "refit_iterations":klass.n_iter_.tolist(),"joint_cal_head_seconds":tp,
                                       "refit_cal_head_seconds":t2,"extraction_statevectors":6000})
    write(dest/"thresholds.json",thresholds)


def evaluate(fold,tag):
    dest=directory(fold,tag)
    if (dest/"evaluation_cost.json").exists():
        return
    eval_data=load(fold,"evaluation")
    m=model()
    w,_,_,_,*_=restore(dest/"step_1000.npz",m)
    before=m.circuit_count
    obs,elapsed=collect(m,eval_data)
    assert m.circuit_count-before==2000
    columns=cfg["models"][tag]
    klass=joblib.load(dest/"refit.joblib")
    p,p2,tp,t2=inference(w,klass,obs,columns)
    frozen=readout.probs(obs[:,0])
    assert all(np.isfinite(a).all() for a in (p,p2,frozen))
    # Replay a representative checkpoint slice on a fresh engine and reloaded head.
    index=np.random.default_rng(220).choice(2000,size=32,replace=False)
    again=model()
    wb,_,_,_,*_=restore(dest/"step_1000.npz",again)
    ob=observables(again,eval_data["X"][index])
    c,d,*_=inference(wb,joblib.load(dest/"refit.joblib"),ob,columns)
    for left,right in [(obs[index],ob),(p[index],c),(p2[index],d)]:
        np.testing.assert_allclose(left,right,rtol=0,atol=2e-12)
    thresholds=json.loads((dest/"thresholds.json").read_text())
    if not (dest/"evaluation_observables.npy").exists():
        publish(dest/"evaluation_observables.npy",lambda f:np.save(f,obs,allow_pickle=False))
    if not (dest/"evaluation_predictions.csv").exists():
        publish(dest/"evaluation_predictions.csv",lambda f:prediction_table(eval_data,{tag:p,tag+"R":p2},thresholds).to_csv(f,index=False,float_format="%.17g"))
    write(dest/"evaluation_cost.json",{"extraction_seconds":elapsed,"joint_head_seconds":tp,"refit_head_seconds":t2,
                                     "joint_end_to_end_seconds":elapsed+tp,"refit_end_to_end_seconds":elapsed+t2,
                                     "statevectors":2000,"reload_check_statevectors":32})


def dispatch(task):
    phase,fold,tag=task
    assert all(p["num_threads"]==1 for p in threadpool_info())
    path=OUT/"logs"
    path.mkdir(exist_ok=True)
    with (path/f"{phase}-{fold}-{tag}.log").open("a",buffering=1) as log,redirect_stdout(log),redirect_stderr(log):
        t=perf_counter()
        {"fit":training,"freeze":freeze,"evaluation":evaluate}[phase](fold,tag)
        return dict(phase=phase,fold=fold,model=tag,seconds=perf_counter()-t,
                    peak_worker_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def stage(phase, records):
    with ProcessPoolExecutor(max_workers=6) as pool:
        for row in pool.map(dispatch,[(phase,fold,tag) for fold in EVENTS for tag in cfg["models"]]):
            records.append(row)
            print(json.dumps(row),flush=True)


def run():
    check=json.loads((OUT/"numerical_verification.json").read_text())
    assert check["stability_pass"]
    for name,h in json.loads((OUT/"input_sha256.json").read_text()).items():
        assert sha(name)==h,name
    records=[]
    stage("fit",records)
    stage("freeze",records)
    paths=[]
    for fold in EVENTS:
        for tag in cfg["models"]:
            dest=directory(fold,tag)
            paths.extend(dest/name for name in ("step_1000.npz","refit.joblib","thresholds.json","calibration_predictions.csv","fit_observables.npz"))
    seal={str(p.relative_to(OUT)):sha(p) for p in paths}
    seal["config.json"]=sha(OUT/"config.json")
    target=OUT/"evaluation_seal.json"
    if not target.exists():
        write(target,seal)
    assert seal==json.loads(target.read_text())
    for name,h in seal.items():
        assert sha(OUT/name)==h
    print("All 18 calibration thresholds sealed before held-out inference.",flush=True)
    stage("evaluation",records)
    pd.DataFrame(records).to_csv(OUT/"worker_resources.csv",index=False)


if __name__=="__main__":
    {"preflight":preflight,"run":run}[sys.argv[1]]()
