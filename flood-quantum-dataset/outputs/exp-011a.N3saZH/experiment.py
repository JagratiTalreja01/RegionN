"""Verify, train and seal the fixed Region8 encoding pilot."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from qiskit.quantum_info import Statevector
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss,roc_auc_score
from threadpoolctl import threadpool_info

from reupload_engine import B, Reupload, base, qiskit_circuit, scale, shared

OUT=Path(__file__).resolve().parent
F=shared.F
cfg=json.loads((OUT/"config.json").read_text())
EVENTS=shared.EVENTS
REFERENCE=shared.reference
readout=shared.readout
SIGN=shared.SIGNS
sha=shared.sha
write=shared.write
npz=shared.npz
publish=shared.publish
HEADS={"M2":slice(0,1),"M3":slice(1,9),"M4":slice(1,19)}


def model(tag):
    return Reupload(cfg["variants"][tag],scale(tag,cfg["variants"][tag]))


def destination(fold,tag):
    return OUT/f"outer-{fold:02d}"/tag


def old_checkpoint(fold,step):
    return REFERENCE(fold)/"improved"/("initial.npz" if step==0 else f"step_{step:04d}.npz")


def artifact_input(fold,tag,step):
    return old_checkpoint(fold,step) if tag=="R0" else destination(fold,tag)/f"step_{step:04d}.npz"


def load_theta(fold,tag,step,m):
    with np.load(artifact_input(fold,tag,step),allow_pickle=False) as ck:
        m.theta=ck["theta"].copy()


def obs(m,x):
    s=m.states(x)
    return (s.real**2+s.imag**2) @ SIGN


def read(path):
    return pd.read_csv(path,float_precision="round_trip")


def check_inputs():
    assert Path(sys.prefix).name=="region_quantum"
    assert sha(OUT/"config.json")== (OUT/"config.sha256").read_text().split()[0]
    hashes={}
    for entry in ("frozen_inputs.json","upstream_sha256.json","execution_source_sha256.json"):
        for rel,h in json.loads((F/entry).read_text()).items():
            p=F/rel if entry=="frozen_inputs.json" else Path(rel)
            assert sha(p)==h,rel
            hashes[str(p)]=h
    manifest=dict((rel,h) for h,rel in (line.split(maxsplit=1) for line in (F/"SHA256SUMS").read_text().splitlines()))
    for rel,h in manifest.items():
        if rel.startswith(tuple(f"./seed-7/outer-{k:02d}/" for k in EVENTS)) or rel in ("./config.json","./consolidated.csv"):
            assert sha(F/rel)==h,rel
            hashes[str(F/rel)]=h
    for path in [OUT/"reupload_engine.py",OUT/"experiment.py",OUT/"config.json",OUT/"run.sh",
                 shared.OUT/"joint.py",F/"worker.py"]:
        hashes[str(path)]=sha(path)
    return hashes


def preflight():
    hashes=check_inputs()
    rng=np.random.default_rng(3381)
    resources=[]
    tests=[]
    replay=[]
    for fold in EVENTS:
        train=shared.load(fold,"train")
        cal=shared.load(fold,"calibration")
        eval_data=shared.load(fold,"evaluation")
        roles=[d["manifest"] for d in (train,cal,eval_data)]
        for key in ("patch_id","scene_id","event_id","geography","catalog_s1_datetime"):
            sets=[set(d[key]) for d in roles]
            assert sum(map(len,sets))==len(set.union(*sets))
        reference=model("R0")
        load_theta(fold,"R0",1000,reference)
        old=base.model_quantum("improved")
        old.theta=reference.theta.copy()
        x=np.vstack([np.zeros((1,8),np.float32),rng.normal(0,3,(3,8)).astype(np.float32),
                     train["X"][rng.choice(4000,6,replace=False)]])
        np.testing.assert_array_equal(reference.states(x),old.states(x))
        theta=rng.normal(0,.4,(3,8,3)).astype(np.float32)
        zero=None
        for tag,positions in cfg["variants"].items():
            m=model(tag)
            m.theta=theta.copy()
            actual=m.states(x)
            if zero is None:
                zero=actual[0]
            np.testing.assert_allclose(actual[0],zero,atol=2e-13,rtol=0)
            g=qiskit_circuit(x[1],theta,positions,scale(tag,positions))
            ops=g.count_ops()
            assert len(positions)*16 + 102==g.size() and ops["cx"]==30
            assert len(g.parameters)==0 and m.theta.size==72
            if fold==2:
                resources.append(dict(encoding=tag,qubits=8,layers=3,repetitions=len(positions),scale=scale(tag,positions),
                                      encoding_gates=16*len(positions),rotation_gates=72,cnot=30,
                                      logical_gates=g.size(),depth=g.depth(),angles=72,basis=1))
                (OUT/f"{tag}_circuit.txt").write_text(str(g.draw(output="text",fold=-1)))
            errors=[]
            oerrors=[]
            for row,state in zip(x,actual):
                q=Statevector.from_instruction(qiskit_circuit(row,theta,positions,scale(tag,positions)))
                phase=np.vdot(q.data,state)
                errors.append(np.max(np.abs(state-q.data*phase/abs(phase))))
                computed=(state.real**2+state.imag**2)@SIGN
                qz=[q.expectation_value(readout.pauli(i)).real for i in range(8)]
                qzz=[q.expectation_value(readout.pauli(a,b)).real for a,b in base.EDGES]
                oerrors.append(np.max(np.abs(computed-np.r_[np.mean(qz),qz,qzz])))
            assert max(errors)<2e-12 and max(oerrors)<2e-12,(fold,tag,errors,oerrors)
            tests.append(dict(fold=fold,encoding=tag,states=len(x),max_phase_aligned_error=max(errors),
                              max_observable_error=max(oerrors)))
        stored=read(REFERENCE(fold)/"evaluation_predictions.csv")
        z,sec=readout.extract(reference,eval_data)
        np.testing.assert_allclose(z,np.load(REFERENCE(fold)/"improved_evaluation_observables.npy",allow_pickle=False),rtol=0,atol=2e-12)
        for n in range(1,5):
            p=readout.probs(z[:,0]) if n==1 else joblib.load(REFERENCE(fold)/f"Q{n}.joblib").predict_proba(z[:,HEADS[f"M{n}"]])[:,1]
            ref=stored[stored.model==f"Q{n}"]
            np.testing.assert_array_equal(ref.patch_id,eval_data["manifest"].patch_id)
            np.testing.assert_allclose(p,ref.probability,rtol=0,atol=2e-12)
            replay.append(dict(fold=fold,head=f"M{n}",max_abs=float(np.max(abs(p-ref.probability.to_numpy())))))
    pd.DataFrame(resources).to_csv(OUT/"circuit_resources.csv",index=False)
    pd.DataFrame(tests).to_csv(OUT/"qiskit_checks.csv",index=False)
    pd.DataFrame(replay).to_csv(OUT/"r0_prediction_replay.csv",index=False)
    write(OUT/"input_sha256.json",hashes)
    write(OUT/"preflight.json",{"accelerated_verification":6210,"qiskit_verification":150,"checked":True})


def monitor(m, data, step):
    t=perf_counter()
    z=obs(m,data["X"])
    p=readout.probs(z[:,0])
    return dict(step=step,bce=float(log_loss(data["y"],p,labels=[0,1])),
                roc_auc=float(roc_auc_score(data["y"],p)),confidence=float(np.maximum(p,1-p).mean()),
                observable_means=z.mean(0).tolist(),observable_variances=z.var(0).tolist(),
                seconds=perf_counter()-t)


def monitor_data(train):
    ids=np.random.default_rng(633).choice(4000,256,replace=False)
    return {k:train[k][ids] for k in ("X","y")}


def update(m,train,step):
    a,c=shared.radians(step)
    numerator=.15 if step<=121 else a*(step+1)**.602
    x,y=B.sample_minibatch(train["X"],train["y"],256)
    return B.spsa_step(m,x,y,a=numerator,c=.07,t=step)


def save_checkpoint(path,m,history,elapsed):
    base.accelerated.save_checkpoint(path,m,history,[],[],{},elapsed,0.)


def restart_preflight():
    """Verify a real serialized restart before authorizing production fits."""
    d=OUT/"restart_preflight"
    d.mkdir()
    train=shared.load(2,"train")
    results=[]
    for tag in cfg["variants"]:
        B.set_seed(7)
        m=model(tag)
        for step in range(1,4):
            update(m,train,step)
        path=d/f"{tag}.npz"
        save_checkpoint(path,m,[{"step":3}],0.)
        for step in range(4,7):
            update(m,train,step)
        angle=m.theta.copy()
        state=np.random.get_state()
        replay=model(tag)
        base.accelerated.load_checkpoint(path,replay)
        for step in range(4,7):
            update(replay,train,step)
        np.testing.assert_array_equal(angle,replay.theta)
        assert base.accelerated.reference.same_state(state,np.random.get_state())
        results.append(dict(encoding=tag,checkpoint_step=3,replay_to=6,exact_theta_rng=True,
                            evaluations=9*512))
    pd.DataFrame(results).to_csv(OUT/"restart_check.csv",index=False)


def train(fold,tag):
    d=destination(fold,tag)
    d.mkdir(parents=True,exist_ok=True)
    if (d/"training_cost.json").exists():
        return
    data=shared.load(fold,"train")
    mon=monitor_data(data)
    B.set_seed(7)
    m=model(tag)
    with np.load(old_checkpoint(fold,0),allow_pickle=False) as f:
        np.testing.assert_array_equal(m.theta,f["theta"])
    paths=sorted(d.glob("step_*.npz"))
    if paths:
        history,elapsed,_=base.accelerated.load_checkpoint(paths[-1],m)
    else:
        history=[{"step":0,"train_monitor":monitor(m,mon,0)}]
        elapsed=0.
        save_checkpoint(d/"step_0000.npz",m,history,elapsed)
    archived=pd.read_csv(shared.ARCHIVE/"seed_7/scale_0.25/history.csv").set_index("step")
    for step in range(history[-1]["step"]+1,1001):
        tick=perf_counter()
        before=m.theta.copy()
        loss,grad=update(m,data,step)
        elapsed+=perf_counter()-tick
        a,c=shared.radians(step)
        np.testing.assert_allclose([a,c],archived.loc[step,["a_t","c_t"]].to_numpy(dtype=float),rtol=1e-13,atol=1e-16)
        assert np.isfinite(m.theta).all() and np.isfinite(loss)
        row=dict(step=step,batch_loss=float(loss),spsa_gradient_norm=float(grad),
                 update_norm=float(np.linalg.norm(m.theta-before)),parameter_norm=float(np.linalg.norm(m.theta)),
                 a_t=a,c_t=c,nonfinite=0,theta=m.theta.ravel().tolist())
        if step in cfg["checkpoints"]:
            shared.matched_rng(old_checkpoint(fold,step))
            row["train_monitor"]=monitor(m,mon,step)
        history.append(row)
        if step%25==0 or step in cfg["checkpoints"]:
            save_checkpoint(d/f"step_{step:04d}.npz",m,history,elapsed)
        if step in cfg["checkpoints"]:
            print(fold,tag,step,float(loss),flush=True)
    assert m.circuit_count==512000+6*256
    if not (d/"history.json").exists():
        write(d/"history.json",history)
    write(d/"training_cost.json",{"optimizer_statevectors":512000,"monitoring_statevectors":1536,
                                  "updates":1000,"fit_seconds":elapsed,
                                  "monitor_seconds":sum(row["train_monitor"]["seconds"] for row in history if "train_monitor" in row)})


def collect(m,data):
    t=perf_counter()
    a=np.concatenate([obs(m,data["X"][i:i+256]) for i in range(0,len(data["y"]),256)])
    return a,perf_counter()-t


def infer(d,z):
    t=perf_counter()
    probabilities={"M1":readout.probs(z[:,0])}
    times={"M1":perf_counter()-t}
    for tag,sl in HEADS.items():
        estimator=joblib.load(d/f"{tag}.joblib")
        t=perf_counter()
        probabilities[tag]=estimator.predict_proba(z[:,sl])[:,1]
        times[tag]=perf_counter()-t
    return probabilities,times


def predictions(data,outputs,cutoffs):
    m=data["manifest"][["patch_id","scene_id","event_id","order"]]
    return pd.concat([m.assign(y=data["y"],model=tag,probability=p,rank_score=p,cutoff=cutoffs[tag],
                               predicted=p>=cutoffs[tag],fixed=p>=.5) for tag,p in outputs.items()])


def freeze(fold,tag):
    d=destination(fold,tag)
    if (d/"thresholds.json").exists():
        return
    train_data=shared.load(fold,"train")
    cal=shared.load(fold,"calibration")
    m=model(tag)
    load_theta(fold,tag,1000,m)
    ztr,tr=collect(m,train_data)
    zcal,ca=collect(m,cal)
    assert m.circuit_count==6000
    fits={}
    for name,sl in HEADS.items():
        path=d/f"{name}.joblib"
        if not path.exists():
            t=perf_counter()
            estimator=LogisticRegression(**readout.SETTINGS).fit(ztr[:,sl],train_data["y"])
            fits[name]=perf_counter()-t
            publish(path,lambda tmp:joblib.dump(estimator,tmp))
    p,ts=infer(d,zcal)
    t={k:B.threshold_for(cal["y"],v) for k,v in p.items()}
    if not (d/"fit_observables.npz").exists():
        npz(d/"fit_observables.npz",train=ztr,calibration=zcal)
    if not (d/"calibration_predictions.csv").exists():
        publish(d/"calibration_predictions.csv",lambda path:predictions(cal,p,t).to_csv(path,float_format="%.17g",index=False))
    if not (d/"freeze_cost.json").exists():
        write(d/"freeze_cost.json",dict(train_extract_s=tr,calibration_extract_s=ca,readout_fit_s=fits,
                                       readout_inference_s=ts,statevectors=6000))
    write(d/"thresholds.json",t)


def evaluate(fold,tag):
    d=destination(fold,tag)
    if (d/"evaluation_cost.json").exists():
        return
    data=shared.load(fold,"evaluation")
    m=model(tag)
    load_theta(fold,tag,1000,m)
    z,sec=collect(m,data)
    p,ts=infer(d,z)
    assert m.circuit_count==2000
    idx=np.random.default_rng(911).choice(2000,32,replace=False)
    again=model(tag)
    load_theta(fold,tag,1000,again)
    z2=obs(again,data["X"][idx])
    p2,_=infer(d,z2)
    np.testing.assert_allclose(z[idx],z2,rtol=0,atol=2e-12)
    for k in p:
        np.testing.assert_allclose(p[k][idx],p2[k],rtol=0,atol=2e-12)
    t=json.loads((d/"thresholds.json").read_text())
    if not (d/"evaluation_observables.npy").exists():
        publish(d/"evaluation_observables.npy",lambda path:np.save(path,z,allow_pickle=False))
    if not (d/"evaluation_predictions.csv").exists():
        publish(d/"evaluation_predictions.csv",lambda path:predictions(data,p,t).to_csv(path,float_format="%.17g",index=False))
    write(d/"evaluation_cost.json",dict(extract_s=sec,head_s=ts,statevectors=2000,reload_statevectors=32))


def dispatch(task):
    stage,fold,tag=task
    assert all(p["num_threads"]==1 for p in threadpool_info())
    logs=OUT/"logs"
    logs.mkdir(exist_ok=True)
    with (logs/f"{stage}-{fold}-{tag}.log").open("a",buffering=1) as log,redirect_stdout(log),redirect_stderr(log):
        t=perf_counter()
        {"fit":train,"freeze":freeze,"evaluate":evaluate}[stage](fold,tag)
        return dict(stage=stage,fold=fold,encoding=tag,wall_s=perf_counter()-t,
                    peak_worker_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run():
    for path,h in json.loads((OUT/"input_sha256.json").read_text()).items():
        assert sha(path)==h,path
    assert pd.read_csv(OUT/"restart_check.csv").exact_theta_rng.all()
    assert json.loads((OUT/"preflight.json").read_text())["checked"]
    pairs=[(fold,tag) for fold in EVENTS for tag in cfg["variants"] if tag!="R0"]
    records=[]
    for stage in ("fit","freeze","evaluate"):
        if stage=="evaluate":
            paths=[destination(fold,tag)/p for fold,tag in pairs for p in
                   ("thresholds.json","step_1000.npz","M2.joblib","M3.joblib","M4.joblib","calibration_predictions.csv")]
            seal={str(p.relative_to(OUT)):sha(p) for p in [*paths,OUT/"config.json"]}
            if not (OUT/"evaluation_seal.json").exists():
                write(OUT/"evaluation_seal.json",seal)
            assert seal==json.loads((OUT/"evaluation_seal.json").read_text())
            print("48 new thresholds sealed before any new evaluation.",flush=True)
        with ProcessPoolExecutor(max_workers=6) as executor:
            for row in executor.map(dispatch,[(stage,*p) for p in pairs]):
                records.append(row)
                print(json.dumps(row),flush=True)
    pd.DataFrame(records).to_csv(OUT/"worker_resources.csv",index=False)


def verify():
    preflight()
    restart_preflight()
    print("R0 archive replay, all Qiskit circuits and five exact restart tests passed.",flush=True)


if __name__=="__main__":
    {"verify":verify,"run":run}[sys.argv[1]]()
