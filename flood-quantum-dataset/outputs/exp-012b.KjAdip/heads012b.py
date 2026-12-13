"""Training-only heads and a global calibration/evaluation seal."""
from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

import run012b as r
p,e=r.p,r.e
OUT=r.OUT
HEADS=[f"M{i}" for i in range(1,6)]
WORK=[(f,s,t) for f,s,t in r.ALL if (f,s) not in r.PILOT]


def obj(path): return json.loads(path.read_text())


def cache(f,s,t,role):
    if t=="E0" or (f,s) in r.PILOT:
        root=r.b.ref(f,s) if t=="E0" else r.prior(f,t)
        prefix="improved_" if t=="E0" else ""
        if role=="evaluation": return np.load(root/f"{prefix}evaluation_observables.npy",allow_pickle=False),0.,0
        with np.load(root/f"{prefix}fit_observables.npz",allow_pickle=False) as z: return z[role],0.,0
    m=r.model(f,s,t,1000)
    x,sec=e.collect(m,r.load(f,role))
    return x,sec,m.circuit_count


def source(f,s,t,head):
    if t=="E0" and head in HEADS[1:4]: return r.b.ref(f,s)/f"Q{head[-1]}.joblib"
    if (f,s) in r.PILOT: return r.prior(f,t)/f"{head}.joblib"
    return r.dest(f,s,t)/f"{head}.joblib"


def predict(f,s,t,z,heads):
    probs={};times={}
    for h in heads:
        if h!="M1": model=joblib.load(source(f,s,t,h))
        start=perf_counter()
        pred=e.readout.probs(z[:,0]) if h=="M1" else model.predict_proba(p.features(z,h))[:,1]
        times[h]=perf_counter()-start
        assert np.isfinite(pred).all()
        probs[h]=pred
    return probs,times


def frame(data,probs,cuts):
    ids=data["manifest"][["patch_id","scene_id","event_id","order"]]
    return pd.concat([ids.assign(y=data["y"],model=h,probability=v,rank_score=v,cutoff=cuts[h],
                                 predicted=(v>=cuts[h]).astype(int),fixed=(v>=.5).astype(int)) for h,v in probs.items()])


def parity(t,z,probs):
    if t!="E1": return {}
    feature=float(abs(p.features(z,"M4")-p.features(z,"M5")).max())
    probability=float(abs(probs["M4"]-probs["M5"]).max())
    assert feature<2e-12 and probability<2e-10
    return dict(max_feature_difference=feature,max_probability_difference=probability)


def freeze(f,s,t):
    d=r.dest(f,s,t);d.mkdir(parents=True,exist_ok=True)
    if (d/"thresholds.json").exists(): return
    train=r.load(f,"train");cal=r.load(f,"calibration")
    tr,ts,tn=cache(f,s,t,"train")
    ca,cs,cn=cache(f,s,t,"calibration")
    heads=["M5"] if t=="E0" else HEADS[1:]
    if t!="E0": assert (tn,cn)==(4000,2000)
    fit={}
    for h in heads:
        start=perf_counter()
        m=e.LogisticRegression(**e.readout.SETTINGS).fit(p.features(tr,h),train["y"])
        fit[h]=perf_counter()-start
        assert m.coef_.shape==(1,{"M2":1,"M3":8,"M4":18,"M5":18}[h])
        path=d/f"{h}.joblib"
        if not path.exists(): e.publish(path,lambda tmp:joblib.dump(m,tmp))
    probs,times=predict(f,s,t,ca,HEADS)
    cut={h:p.B.threshold_for(cal["y"],v) for h,v in probs.items()}
    if t=="E0":
        old=obj(r.b.ref(f,s)/"thresholds.json")
        prior=e.read(r.b.ref(f,s)/"calibration_predictions.csv")
        for i in range(1,5):
            tag,key=f"M{i}",f"Q{i}"
            former=prior[prior.model==key]
            np.testing.assert_allclose(probs[tag],former.probability,atol=2e-12,rtol=0)
            probs[tag]=former.probability.to_numpy()
            cut[tag]=p.B.threshold_for(cal["y"],probs[tag])
            assert cut[tag]==old[key]
    a=parity(t,ca,probs)
    if t=="E1":
        a["max_training_feature_difference"]=float(abs(p.features(tr,"M4")-p.features(tr,"M5")).max())
        assert a["max_training_feature_difference"]<2e-12
    if t!="E0" and not (d/"fit_observables.npz").exists(): e.npz(d/"fit_observables.npz",train=tr,calibration=ca)
    if not (d/"calibration_predictions.csv").exists():
        e.publish(d/"calibration_predictions.csv",lambda f:frame(cal,probs,cut).to_csv(f,index=False,float_format="%.17g"))
    if not (d/"freeze_cost.json").exists():
        e.write(d/"freeze_cost.json",dict(fit_s=fit,training_extract_s=ts,calibration_extract_s=cs,
                                          calibration_head_s=times,statevectors=tn+cn,errors=a))
    e.write(d/"thresholds.json",cut)


def evaluate(f,s,t):
    d=r.dest(f,s,t)
    if (d/"evaluation_cost.json").exists(): return
    data=r.load(f,"evaluation")
    z,sec,n=cache(f,s,t,"evaluation")
    wants=["M5"] if t=="E0" else HEADS
    out,times=predict(f,s,t,z,wants)
    errs=parity(t,z,out)
    reload=0
    if t!="E0":
        q=r.model(f,s,t,1000);ids=np.random.default_rng(1205).choice(2000,32,replace=False)
        new=e.obs(q,data["X"][ids])
        fresh,_=predict(f,s,t,new,wants)
        for k in out: np.testing.assert_allclose(fresh[k],out[k][ids],atol=2e-12,rtol=0)
        np.testing.assert_allclose(new,z[ids],atol=2e-12,rtol=0)
        reload=q.circuit_count
    cut=obj(d/"thresholds.json")
    pred=frame(data,out,cut)
    if t=="E0":
        prior=e.read(r.b.ref(f,s)/"evaluation_predictions.csv")
        prior=prior[prior.model.isin(["Q1","Q2","Q3","Q4"])].copy()
        prior.model=prior.model.str.replace("Q","M")
        pred=pd.concat([prior.drop(columns=["native"]),pred],ignore_index=True)
    if not (d/"evaluation_predictions.csv").exists():
        e.publish(d/"evaluation_predictions.csv",lambda f:pred.to_csv(f,index=False,float_format="%.17g"))
    if t!="E0" and not (d/"evaluation_observables.npy").exists():
        e.publish(d/"evaluation_observables.npy",lambda f:np.save(f,z,allow_pickle=False))
    e.write(d/"evaluation_cost.json",dict(extract_s=sec,head_s=times,statevectors=n,reload_states=reload,errors=errs))


def task(arg):
    stage,*a=arg
    {"freeze":freeze,"evaluate":evaluate}[stage](*a)
    return a


def main():
    assert (OUT/"train_resources.csv").exists()
    for stage in ("freeze","evaluate"):
        if stage=="evaluate":
            seal={"config.json":r.sha(OUT/"config.json")}
            for f,s,t in WORK:
                d=r.dest(f,s,t)
                names=["thresholds.json","calibration_predictions.csv","M5.joblib"]
                if t!="E0":names+=["step_1000.npz","M2.joblib","M3.joblib","M4.joblib"]
                for n in names: seal[str((d/n).relative_to(OUT))]=r.sha(d/n)
            if not (OUT/"evaluation_seal.json").exists():e.write(OUT/"evaluation_seal.json",seal)
            assert seal==obj(OUT/"evaluation_seal.json")
            print("462 newly required thresholds sealed before new held-out inference.",flush=True)
        with ProcessPoolExecutor(max_workers=8) as pool:
            for z in pool.map(task,[(stage,*pair) for pair in WORK]): print(stage,z,flush=True)


if __name__=="__main__":main()
