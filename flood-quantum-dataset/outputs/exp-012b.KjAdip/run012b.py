"""Verified reuse and frozen-fit orchestration for EXP-012B."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout,redirect_stderr
import json,resource,sys,subprocess
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from qiskit.quantum_info import Statevector
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_info

OUT=Path(__file__).resolve().parent
A=OUT.parent/"exp-012a.lXoRD5"
sys.path.insert(0,str(A))
import pilot as p
b,e=p.b,p.e
F=p.F
R4=OUT.parent/"exp-011b.R43rDZ"
cfg=json.loads((OUT/"config.json").read_text())
EV={int(k):v for k,v in cfg["events"].items()}
SEEDS=cfg["seeds"]
TAGS=("E0","E1","E2")
PILOT={(f,7) for f in (2,3,4)}
ALL=[(f,s,t) for s in SEEDS for f in EV for t in TAGS]
NEW=[(f,s,t) for f,s,t in ALL if t!="E0" and (f,s) not in PILOT]
sha=p.sha
write=p.write
load=p.load


def dest(f,s,t):
    return OUT/f"seed-{s}"/f"outer-{f:02d}"/t


def prior(f,t):
    return A/f"outer-{f:02d}"/t


def artifact(f,s,t,step):
    if t=="E0": return b.r0(f,s,step)
    if (f,s) in PILOT: return prior(f,t)/f"step_{step:04d}.npz"
    return dest(f,s,t)/f"step_{step:04d}.npz"


def model(f,s,t,step):
    m=p.model(t)
    with np.load(artifact(f,s,t,step),allow_pickle=False) as ck:
        m.theta=ck["theta"].copy()
    return m


def prefix(t,restart=False):
    x=load(2,"train")
    p.B.set_seed(7); m=p.model(t)
    for step in range(1,7):
        e.update(m,x,step)
        if restart and step==3:
            path=OUT/f"restart_{t}.npz"
            if not path.exists(): e.save_checkpoint(path,m,[{"step":3}],0.)
            m=p.model(t)
            p.ARCH.load_checkpoint(path,m)
    return m.theta.copy(),np.random.get_state()


def verify():
    assert Path(sys.prefix).name=="region_quantum"
    assert subprocess.check_output(["git","branch","--show-current"],text=True).strip()=="region-n-revision"
    assert sha(OUT/"config.json")== (OUT/"config.sha256").read_text().split()[0]
    checked={}
    for root in (A,F,R4,b.D):
        b.checked_inventory(root,checked)
    for path,h in json.loads((F/"upstream_sha256.json").read_text()).items():
        assert sha(path)==h,path
        checked[path]=h
    for path in (OUT/"config.json",OUT/"run012b.py",OUT/"run.sh",A/"pilot.py",R4/"benchmark.py",e.shared.ARCHIVE/"seed_7/scale_0.25/history.csv"):
        checked[str(path)]=sha(path)
    assert [(p.PERM.index(i),p.PERM.index(j)) for i,j in p.EDGES["E2"]]==p.EDGES["E0"]
    policy=json.loads((b.D/"preprocessing_config.json").read_text())
    assert policy["primary_policy"]=="P2" and policy["minimum_region_pair_coverage"]==.5
    raw=pd.read_parquet(b.D/"dataset-v1/eligible_region8_raw.parquet").set_index("patch_id")
    assignment=json.loads((F/"config.json").read_text())["folds"]
    for f in EV:
        roles={r:load(f,r) for r in ("train","calibration","evaluation")}
        assert set(roles["evaluation"]["manifest"].event_id)=={f}
        assert set(roles["calibration"]["manifest"].event_id)=={assignment[str(f)][0]}
        for key in ("patch_id","scene_id","event_id","geography","catalog_s1_datetime"):
            groups=[set(z["manifest"][key]) for z in roles.values()]
            assert len(set.union(*groups))==sum(map(len,groups))
        source=F/f"folds/outer-{f:02d}"
        ss=json.loads((source/"preprocessing_stats.json").read_text())["standardization"]
        tr=np.stack(raw.loc[roles["train"]["manifest"].patch_id,"region8_raw"]).astype(float)
        mu=tr.mean(0); sd=tr.std(0); sd[sd<1e-8]=1
        np.testing.assert_array_equal(mu,ss["mean"])
        np.testing.assert_array_equal(sd,ss["std"])
        for role in roles.values():
            x=np.stack(raw.loc[role["manifest"].patch_id,"region8_raw"])
            np.testing.assert_array_equal(role["X"],((x-mu)/sd).astype(np.float32))
    rng=np.random.default_rng(1204)
    x=np.vstack([np.zeros((1,8),np.float32),rng.normal(size=(4,8)).astype(np.float32),load(2,"train")["X"][:8]])
    params=rng.normal(0,.6,(3,8,3)).astype(np.float32)
    verification=[]
    for tag,resource_spec in zip(TAGS,[(118,21,30),(88,11,0),(118,21,30)]):
        m=p.model(tag);m.theta=params
        a=m.states(x);err=oe=0.
        for row,s in zip(x,a):
            qc=p.circuit(tag,row,params)
            assert (qc.size(),qc.depth(),qc.count_ops().get("cx",0))==resource_spec
            q=Statevector.from_instruction(qc)
            phase=np.vdot(q.data,s)
            err=max(err,float(np.max(abs(s-q.data*phase/abs(phase)))))
            z=[q.expectation_value(e.readout.pauli(i)).real for i in range(8)]
            zz=[q.expectation_value(e.readout.pauli(i,j)).real for i,j in p.EDGES["E0"]]
            oe=max(oe,float(np.max(abs((abs(s)**2)@e.SIGN-np.r_[np.mean(z),z,zz]))))
        assert max(err,oe)<2e-12
        if tag=="E1":
            np.testing.assert_allclose(p.tensor(p.product(x,params)),a,atol=2e-12,rtol=0)
            obs=abs(a)**2@e.SIGN
            np.testing.assert_allclose(p.product_obs(x,params),obs,atol=2e-12,rtol=0)
            assert abs(p.features(obs,"M6")[:,8:]).max()<2e-12
            assert max(abs(p.entropy(p.density(a,k))).max() for k in [[i] for i in range(8)]+[[0,2,4,6],[0,1,2,3]])<2e-12
        first,state=prefix(tag,True)
        with ProcessPoolExecutor(max_workers=2) as pool:
            trials=[pool.submit(prefix,tag) for _ in range(2)]
            for task in trials:
                val,rs=task.result()
                np.testing.assert_array_equal(first,val)
                assert p.ARCH.reference.same_state(state,rs)
        (OUT/f"{tag}_circuit.txt").write_text(str(qc.draw(output="text",fold=-1)))
        verification.append(dict(tag=tag,max_state_error=err,max_observable_error=oe,gates=resource_spec[0],
                                 depth=resource_spec[1],cnot=resource_spec[2],parallel_restart=True))
    pilot_metrics=e.read(A/"per_event_metrics.csv").query("variant=='frozen'")
    reused=[]; count=0
    for f in (2,3,4):
        for t in TAGS:
            m=model(f,7,t,1000)
            q={}
            for role in ("train","calibration","evaluation"):
                data=load(f,role)
                z,_=e.collect(m,data);q[role]=z
            count+=m.circuit_count
            src=b.ref(f,7) if t=="E0" else prior(f,t)
            with np.load(src/("improved_fit_observables.npz" if t=="E0" else "fit_observables.npz")) as z:
                for role in ("train","calibration"):
                    np.testing.assert_allclose(q[role],z[role],atol=2e-12,rtol=0)
            np.testing.assert_allclose(q["evaluation"],np.load(src/("improved_evaluation_observables.npy" if t=="E0" else "evaluation_observables.npy")),atol=2e-12,rtol=0)
            tr=load(f,"train");cal=load(f,"calibration"); ev=load(f,"evaluation")
            cut=json.loads((src/"thresholds.json").read_text())
            preds=e.read(src/"evaluation_predictions.csv")
            calibration=e.read(src/"calibration_predictions.csv")
            for i in range(1,5 if t=="E0" else 6):
                h=f"M{i}"; key=f"Q{i}" if t=="E0" else h
                if i==1:
                    a,c=e.readout.probs(q["calibration"][:,0]),e.readout.probs(q["evaluation"][:,0])
                else:
                    fitted=joblib.load(src/f"{key}.joblib")
                    check=e.LogisticRegression(**e.readout.SETTINGS).fit(p.features(q["train"],h),tr["y"])
                    np.testing.assert_allclose(check.coef_,fitted.coef_,atol=2e-10,rtol=0)
                    np.testing.assert_allclose(check.intercept_,fitted.intercept_,atol=2e-10,rtol=0)
                    a,c=[fitted.predict_proba(p.features(q[z],h))[:,1] for z in ("calibration","evaluation")]
                ac=calibration[calibration.model==key]
                np.testing.assert_array_equal(ac.patch_id,cal["manifest"].patch_id)
                np.testing.assert_allclose(ac.probability,a,atol=2e-12,rtol=0)
                assert cut[key]==p.B.threshold_for(cal["y"],ac.probability.to_numpy())
                np.testing.assert_array_equal(ac.probability.to_numpy()>=cut[key],ac.predicted)
                frame=preds[preds.model==key]
                np.testing.assert_array_equal(frame.patch_id,ev["manifest"].patch_id)
                np.testing.assert_allclose(frame.probability,c,atol=2e-12,rtol=0)
                if t!="E0":
                    roc=roc_auc_score(ev["y"],c)
                    assert abs(roc-pilot_metrics[(pilot_metrics.fold==f)&(pilot_metrics.model==f"{t}-{h}")].roc_auc.iloc[0])<2e-12
            if t!="E0":
                for step in (0,120,250,500,750,1000):
                    m=p.model(t)
                    hist,_,_=p.ARCH.load_checkpoint(artifact(f,7,t,step),m)
                    assert hist[-1]["step"]==step
                    e.shared.matched_rng(b.r0(f,7,step))
                    if step==0:
                        with np.load(b.r0(f,7,0)) as r: np.testing.assert_array_equal(r["theta"],m.theta)
                reused.append(dict(fold=f,event=EV[f],seed=7,architecture=t,source=str(src),final_sha=sha(artifact(f,7,t,1000))))
    write(OUT/"input_sha256.json",checked)
    write(OUT/"preflight.json",dict(verification=verification,pilot=reused,archive_replay_states=count,
                                    qiskit_states=39,accelerated_circuit_states=39,restart_states=3*18*512))
    print("Preflight complete: frozen folds, six pilot pairs, E0 replay, Qiskit and exact restart.",flush=True)


def train_job(pair):
    f,s,t=pair
    assert all(q["num_threads"]==1 for q in threadpool_info())
    out=OUT/"logs"/f"fit-{f}-{s}-{t}.log"
    original=e.model
    e.model=lambda _:p.model(t)
    b.dest=lambda f,s:dest(f,s,t)
    try:
        tick=perf_counter()
        with out.open("a",buffering=1) as log,redirect_stdout(log),redirect_stderr(log): b.training(f,s)
        return dict(fold=f,seed=s,architecture=t,wall_s=perf_counter()-tick,
                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    finally:
        e.model=original


def run():
    for file,digest in json.loads((OUT/"input_sha256.json").read_text()).items(): assert sha(file)==digest,file
    (OUT/"logs").mkdir(exist_ok=True)
    rows=[]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for row in pool.map(train_job,NEW):
            print(json.dumps(row),flush=True); rows.append(row)
    assert len(rows)==84
    pd.DataFrame(rows).to_csv(OUT/"train_resources.csv",index=False)


if __name__=="__main__":
    {"verify":verify,"train":run}[sys.argv[1]]()
