"""Extend exact EXP-011A R4 to the frozen event/seed grid."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout,redirect_stderr
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import resource
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from qiskit.quantum_info import Statevector
from threadpoolctl import threadpool_info

OUT=Path(__file__).resolve().parent
A=OUT.parent/"exp-011a.N3saZH"
F=OUT.parent/"exp-009f.udq3Z3"
D=OUT.parent/"exp-009d.Plp2nj"
sys.path.insert(0,str(A))
import experiment as e
from reupload_engine import qiskit_circuit

CFG=json.loads((OUT/"config.json").read_text())
SEEDS=CFG["seeds"]
EVENTS={int(k):v for k,v in CFG["events"].items()}
PILOT={(f,s) for f,s in CFG["pilot_reuse"]}
ALL=[(f,s) for s in SEEDS for f in EVENTS]
NEW=[pair for pair in ALL if pair not in PILOT]
sha=e.sha
write=e.write
B=e.B
SCHEDULE=pd.read_csv(e.shared.ARCHIVE/"seed_7/scale_0.25/history.csv").set_index("step")


def dest(fold,seed):
    return OUT/f"seed-{seed}"/f"outer-{fold:02d}"


def ref(fold,seed):
    return F/f"seed-{seed}"/f"outer-{fold:02d}"


def archive(fold):
    return A/f"outer-{fold:02d}"/"R4"


def r0(fold,seed,step):
    return ref(fold,seed)/"improved"/("initial.npz" if step==0 else f"step_{step:04d}.npz")


def configure(fold,seed):
    e.destination=lambda fold,tag:dest(fold,seed)
    e.artifact_input=lambda fold,tag,step:(r0(fold,seed,step) if tag=="R0" else dest(fold,seed)/f"step_{step:04d}.npz")


def checked_inventory(root, checked):
    for line in (root/"SHA256SUMS").read_text().splitlines():
        h,rel=line.split(maxsplit=1)
        path=root/rel
        assert sha(path)==h,path
        checked[str(path)]=h


def prefix(seed,fold,tag):
    """Run a synthetic checkpoint/restart on fitting rows, without altering any archived fit."""
    B.set_seed(seed)
    model=e.model(tag)
    train=e.shared.load(fold,"train")
    initial=model.theta.copy()
    with np.load(r0(fold,seed,0),allow_pickle=False) as ck:
        np.testing.assert_array_equal(ck["theta"],initial)
    e.shared.matched_rng(r0(fold,seed,0))
    prefix=e.destination(fold,tag)
    for step in range(1,7):
        e.update(model,train,step)
    return model.theta.copy(),np.random.get_state()


def checkpoint_restart(fold,seed):
    B.set_seed(seed)
    m=e.model("R4")
    train=e.shared.load(fold,"train")
    for t in range(1,4):
        e.update(m,train,t)
    path=OUT/"restart_step3.npz"
    e.save_checkpoint(path,m,[{"step":3}],0.)
    replay=e.model("R4")
    e.base.accelerated.load_checkpoint(path,replay)
    for t in range(4,7):
        e.update(replay,train,t)
    return replay.theta.copy(),np.random.get_state()


def training(fold,seed):
    root=dest(fold,seed)
    root.mkdir(parents=True,exist_ok=True)
    if (root/"training_cost.json").exists():
        return
    train=e.shared.load(fold,"train")
    monitor=e.monitor_data(train)
    B.set_seed(seed)
    m=e.model("R4")
    with np.load(r0(fold,seed,0),allow_pickle=False) as ck:
        np.testing.assert_array_equal(ck["theta"],m.theta)
    e.shared.matched_rng(r0(fold,seed,0))
    previous=sorted(root.glob("step_*.npz"))
    if previous:
        h,elapsed,_=e.base.accelerated.load_checkpoint(previous[-1],m)
    else:
        h=[dict(step=0,train_monitor=e.monitor(m,monitor,0))]
        elapsed=0.
        e.save_checkpoint(root/"step_0000.npz",m,h,elapsed)
    saved={0,120,250,500,750,1000}
    for t in range(h[-1]["step"]+1,1001):
        start=perf_counter()
        before=m.theta.copy()
        loss,g=e.update(m,train,t)
        elapsed+=perf_counter()-start
        a,c=e.shared.radians(t)
        np.testing.assert_allclose([a,c],SCHEDULE.loc[t,["a_t","c_t"]].to_numpy(dtype=float),rtol=1e-13,atol=1e-16)
        assert np.isfinite(m.theta).all() and np.isfinite(loss)
        row=dict(step=t,batch_loss=float(loss),spsa_gradient_norm=float(g),a_t=a,c_t=c,
                 update_norm=float(np.linalg.norm(m.theta-before)),parameter_norm=float(np.linalg.norm(m.theta)),nonfinite=0)
        if t in saved:
            row["train_monitor"]=e.monitor(m,monitor,t)
        h.append(row)
        if t%25==0 or t in saved:
            # Identical initialization and checkpoint RNG, plus independent draw replay in verification.
            e.shared.matched_rng(r0(fold,seed,t))
            e.save_checkpoint(root/f"step_{t:04d}.npz",m,h,elapsed)
        if t in saved:
            print(fold,seed,t,flush=True)
    assert m.circuit_count==512000+1536 and len(h)==1001
    if not (root/"history.json").exists():
        write(root/"history.json",h)
    write(root/"training_cost.json",dict(optimizer_statevectors=512000,monitoring_statevectors=1536,updates=1000,
                                         fit_seconds=elapsed,monitor_seconds=sum(v["train_monitor"]["seconds"] for v in h if "train_monitor" in v)))


def preflight():
    assert Path(sys.prefix).name=="region_quantum"
    assert subprocess.check_output(["git","branch","--show-current"],text=True).strip()=="region-n-revision"
    assert sha(OUT/"config.json")== (OUT/"config.sha256").read_text().split()[0]
    checked={}
    for root in (F,A,D):
        checked_inventory(root,checked)
    for entry in ("frozen_inputs.json","upstream_sha256.json","execution_source_sha256.json"):
        for rel,h in json.loads((F/entry).read_text()).items():
            path=F/rel if entry=="frozen_inputs.json" else Path(rel)
            assert sha(path)==h,path
            checked[str(path)]=h
    for file in (OUT/"benchmark.py",OUT/"config.json",OUT/"run.sh",A/"experiment.py",A/"reupload_engine.py",
                 e.shared.ARCHIVE/"seed_7/scale_0.25/history.csv"):
        checked[str(file)]=sha(file)
    policy=json.loads((D/"preprocessing_config.json").read_text())
    assert policy["primary_policy"]=="P2" and policy["minimum_region_pair_coverage"]==.5
    raw=pd.read_parquet(D/"dataset-v1/eligible_region8_raw.parquet").set_index("patch_id")
    eligible=pd.read_parquet(D/"dataset-v1/manifest.parquet").query("included").set_index("patch_id")
    assert len(raw)==len(eligible)==56178
    assert set(eligible.historical_split)=={"train","val"}
    assert (eligible.groupby("event_id").corrected_label.nunique()==2).all()
    foldmap=json.loads((F/"config.json").read_text())["folds"]
    for fold in EVENTS:
        d=e.F/f"folds/outer-{fold:02d}"
        roles={role:e.shared.load(fold,role) for role in ("train","calibration","evaluation")}
        assert set(roles["evaluation"]["manifest"].event_id)=={fold}
        assert set(roles["calibration"]["manifest"].event_id)=={foldmap[str(fold)][0]}
        assert len(set(roles["train"]["manifest"].event_id))==7
        for col in ("patch_id","scene_id","event_id","geography","catalog_s1_datetime"):
            sets=[set(item["manifest"][col]) for item in roles.values()]
            assert len(set.union(*sets))==sum(map(len,sets))
        scaler=json.loads((d/"preprocessing_stats.json").read_text())["standardization"]
        assert scaler["fit_role"]=="train"
        assert sha(d/"train/sample_manifest.csv")==scaler["training_sample_manifest_sha256"]
        x=np.stack(raw.loc[roles["train"]["manifest"].patch_id,"region8_raw"]).astype(np.float64)
        mu=x.mean(0)
        sigma=x.std(0)
        sigma[sigma<1e-8]=1
        np.testing.assert_array_equal(mu,scaler["mean"])
        np.testing.assert_array_equal(sigma,scaler["std"])
        for role,data in roles.items():
            ids=data["manifest"].patch_id
            np.testing.assert_array_equal(data["y"],eligible.loc[ids,"corrected_label"])
            np.testing.assert_array_equal(data["X"],((np.stack(raw.loc[ids,"region8_raw"])-mu)/sigma).astype(np.float32))
    rng=np.random.default_rng(710)
    x=np.vstack([np.zeros((1,8),np.float32),rng.normal(size=(3,8)).astype(np.float32),
                 e.shared.load(2,"train")["X"][:8]])
    m=e.model("R4"); rng_theta=rng.normal(0,.4,(3,8,3)).astype(np.float32); m.theta=rng_theta
    q0=e.model("R0"); q0.theta=rng_theta.copy()
    actual=m.states(x)
    np.testing.assert_allclose(actual[0],q0.states(x[:1])[0],atol=2e-13,rtol=0)
    err=oe=0.
    for row,s in zip(x,actual):
        circuit=qiskit_circuit(row,rng_theta,[1,2,3],.25/3)
        assert (circuit.num_qubits,circuit.size(),circuit.depth(),circuit.count_ops()["cx"])==(8,150,25,30)
        q=Statevector.from_instruction(circuit)
        phase=np.vdot(q.data,s); phase/=abs(phase)
        err=max(err,float(np.abs(q.data*phase-s).max()))
        qz=np.array([q.expectation_value(e.readout.pauli(i)).real for i in range(8)])
        zz=[q.expectation_value(e.readout.pauli(a,b)).real for a,b in e.base.EDGES]
        oe=max(oe,float(np.max(np.abs((np.abs(s)**2)@e.SIGN-np.r_[qz.mean(),qz,zz]))))
    assert max(err,oe)<2e-12
    configure(2,7)
    v,s=checkpoint_restart(2,7)
    with ProcessPoolExecutor(max_workers=2) as pool:
        task=pool.submit(prefix,7,2,"R4")
        other=pool.submit(prefix,7,2,"R4")
        for job in (task,other):
            w,state=job.result()
            np.testing.assert_array_equal(v,w)
            assert e.base.accelerated.reference.same_state(s,state)
    reused=[]
    for fold,seed in sorted(PILOT):
        configure(fold,seed)
        src=archive(fold)
        dst=dest(fold,seed)
        dst.parent.mkdir(exist_ok=True,parents=True)
        if not dst.exists():
            shutil.copytree(src,dst)
        for p in src.glob("*"):
            assert sha(p)==sha(dst/p.name)
        for step in (0,120,250,500,750,1000):
            ck=src/f"step_{step:04d}.npz"
            q=e.model("R4")
            e.base.accelerated.load_checkpoint(ck,q)
            e.shared.matched_rng(r0(fold,seed,step))
            assert q.circuit_count==512*step+256*(1+sum(k<=step for k in (120,250,500,750,1000)))
        train=e.shared.load(fold,"train")
        cal=e.shared.load(fold,"calibration")
        evaluation=e.shared.load(fold,"evaluation")
        model=e.model("R4")
        e.load_theta(fold,"R4",1000,model)
        tr,_=e.collect(model,train)
        ca,_=e.collect(model,cal)
        ev,_=e.collect(model,evaluation)
        with np.load(src/"fit_observables.npz",allow_pickle=False) as saved:
            for name,values in [("train",tr),("calibration",ca)]:
                np.testing.assert_allclose(values,saved[name],rtol=0,atol=2e-12)
        np.testing.assert_allclose(ev,np.load(src/"evaluation_observables.npy",allow_pickle=False),rtol=0,atol=2e-12)
        for tag,sl in e.HEADS.items():
            new=e.LogisticRegression(**e.readout.SETTINGS).fit(tr[:,sl],train["y"])
            prior=joblib.load(src/f"{tag}.joblib")
            np.testing.assert_allclose(new.coef_,prior.coef_,rtol=0,atol=2e-12)
            np.testing.assert_allclose(new.intercept_,prior.intercept_,rtol=0,atol=2e-12)
        thresholds=json.loads((src/"thresholds.json").read_text())
        for role,z,data in [("calibration",ca,cal),("evaluation",ev,evaluation)]:
            p,_=e.infer(dst,z)
            saved=e.read(src/f"{role}_predictions.csv")
            for tag,values in p.items():
                frame=saved[saved.model==tag]
                np.testing.assert_array_equal(frame.patch_id,data["manifest"].patch_id)
                np.testing.assert_allclose(values,frame.probability,rtol=0,atol=2e-12)
                threshold=thresholds[tag]
                if role=="calibration":
                    assert B.threshold_for(data["y"],values)==threshold
                np.testing.assert_array_equal(values>=threshold,frame.predicted)
        reused.append(dict(event=EVENTS[fold],fold=fold,seed=seed,source=str(src),final_sha256=sha(src/"step_1000.npz"),thresholds=4,states_replayed=model.circuit_count))
    write(OUT/"input_sha256.json",checked)
    write(OUT/"pilot_reuse.json",reused)
    write(OUT/"preflight.json",dict(qiskit_states=12,accelerated_states=13+18*512+24000,
                                    state_max_error=err,observable_max_error=oe,restart_parallel_exact=True))
    print("All source hashes, folds, pilot fits and serial/parallel restart tests verified.",flush=True)


def job(task):
    stage,fold,seed=task
    configure(fold,seed)
    assert all(x["num_threads"]==1 for x in threadpool_info())
    log=OUT/"logs"/f"{stage}-{fold}-{seed}.log"
    with log.open("a",buffering=1) as f,redirect_stdout(f),redirect_stderr(f):
        t=perf_counter()
        if stage=="fit":
            training(fold,seed)
        elif stage=="freeze":
            e.freeze(fold,"R4")
        else:
            assert (OUT/"evaluation_seal.json").exists()
            e.evaluate(fold,"R4")
        return dict(stage=stage,fold=fold,seed=seed,wall_s=perf_counter()-t,
                    peak_worker_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run():
    assert (OUT/"preflight.json").exists()
    for path,h in json.loads((OUT/"input_sha256.json").read_text()).items():
        assert sha(path)==h,path
    (OUT/"logs").mkdir(exist_ok=True)
    results=[]
    for stage in ("fit","freeze","evaluate"):
        if stage=="evaluate":
            files=[dest(f,s)/name for f,s in NEW for name in (
                "thresholds.json","step_1000.npz","calibration_predictions.csv","M2.joblib","M3.joblib","M4.joblib")]
            seal={str(p.relative_to(OUT)):sha(p) for p in [*files,OUT/"config.json"]}
            if not (OUT/"evaluation_seal.json").exists():
                write(OUT/"evaluation_seal.json",seal)
            assert seal==json.loads((OUT/"evaluation_seal.json").read_text())
            print("All 168 new cutoffs sealed before new evaluation.",flush=True)
        with ProcessPoolExecutor(max_workers=8) as pool:
            for row in pool.map(job,[(stage,*pair) for pair in NEW]):
                results.append(row)
                print(json.dumps(row),flush=True)
    pd.DataFrame(results).to_csv(OUT/"worker_resources.csv",index=False)


if __name__=="__main__":
    {"verify":preflight,"run":run}[sys.argv[1]]()
