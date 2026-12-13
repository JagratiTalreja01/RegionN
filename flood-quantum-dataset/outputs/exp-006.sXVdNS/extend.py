"""Resumable validation-only SPSA continuation to the fixed global step 1000."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd

from engine import OUT, EXP005, BatchedVQC, base, reference
from resume import reconstructed

SEEDS=(7,0,42,21,123)
END=1000
BUDGETS=(120,250,500,750,1000)
BATCH=256
A,C=.15,.07

def atomic_arrays(path, **arrays):
    assert not path.exists()
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        tmp=Path(f.name)
        np.savez_compressed(f,**arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)

def publish(path, write):
    assert not path.exists()
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        staging=Path(folder)/path.name
        write(staging)
        os.replace(staging,path)

def atomic_json(path,data):
    publish(path,lambda part:reference.write(part,data))

def unpack_tuple(value):
    return tuple(unpack_tuple(v) for v in value) if isinstance(value,list) else value

def save_checkpoint(path, model, history, z, p, assessment, fit, infer_total):
    rng=np.random.get_state()
    atomic_arrays(path,theta=model.theta,rng_algorithm=rng[0],rng_keys=rng[1],
                  rng_pos=rng[2],rng_gauss=rng[3],rng_cached=rng[4],
                  python_rng=json.dumps(random.getstate()),history=json.dumps(history),
                  z=z,p=p,assessment=json.dumps(assessment),fit=fit,infer_total=infer_total,
                  circuits=model.circuit_count,step=history[-1]["step"])

def load_checkpoint(path, model):
    with np.load(path,allow_pickle=False) as f:
        model.theta=f["theta"].copy()
        model.circuit_count=int(f["circuits"])
        np.random.set_state((str(f["rng_algorithm"]),f["rng_keys"],int(f["rng_pos"]),
                             int(f["rng_gauss"]),float(f["rng_cached"])))
        random.setstate(unpack_tuple(json.loads(str(f["python_rng"]))))
        history=json.loads(str(f["history"]))
        assert history[-1]["step"]==int(f["step"])
        return history,float(f["fit"]),float(f["infer_total"])

def verify_history(seed, arm, src, train, approved):
    state,py_state,initial,theta120=reconstructed(seed,src)
    model=BatchedVQC(base.CFG,reference.ARMS[arm]) if approved else reference.SpatialVQC(base.CFG,reference.ARMS[arm])
    model.theta=initial.copy()
    base.set_seed(seed)
    generated=np.random.uniform(-.05,.05,size=(3,8,3)).astype(np.float32)
    np.testing.assert_array_equal(generated,initial)
    old=pd.read_csv(src/"history.csv")
    max_angles=max_loss=0.
    for step in range(1,121):
        xb,yb=base.sample_minibatch(train["X"],train["y"],BATCH)
        loss,_=base.spsa_step(model,xb,yb,a=A,c=C,t=step)
        max_loss=max(max_loss,abs(loss-old.loc[step,"batch_loss"]))
        if step%10==0:
            expected=np.load(src/f"checkpoints/theta_{step:03d}.npy",allow_pickle=False)
            max_angles=max(max_angles,float(np.max(np.abs(model.theta-expected))))
    assert reference.same_state(state,np.random.get_state()) and py_state==random.getstate()
    assert max_angles<=2e-6 and max_loss<=1e-7,(max_angles,max_loss)
    return state,py_state,initial,theta120,{"checkpoint_angle_max_abs_difference":max_angles,
           "batch_objective_max_abs_difference":max_loss,"replayed_updates":120,
           "replay_circuits":model.circuit_count,"seed_reconstructed_rng_exact":True,
           "notes":"The extended run loads original EXP-005 theta, not replay theta."}

def eval_validation(model,val):
    state,py_state=np.random.get_state(),random.getstate()
    before=model.circuit_count
    start=perf_counter()
    if isinstance(model,BatchedVQC):
        raw=np.concatenate([model.forward_batch(val["X"][i:i+BATCH]) for i in range(0,len(val["y"]),BATCH)])
        p=base.sigmoid(model.cfg.logit_scale*raw.astype(np.float32)+model.cfg.logit_bias)
    else:
        raw,p,_=base.infer(model,val["X"])
    seconds=perf_counter()-start
    assert model.circuit_count-before==len(val["y"])
    assert np.isfinite(raw).all() and np.isfinite(p).all()
    assert reference.same_state(state,np.random.get_state()) and py_state==random.getstate()
    threshold=base.threshold_for(val["y"],p)
    m=base.assess(val,raw,p,threshold,seconds)
    m["predicted_positive_fraction"]=float((p>=threshold).mean())
    return raw,p,m,seconds

def finalize(out,src,val):
    paths=sorted((out/"checkpoints").glob("step_*.npz"))
    checkpoint_metrics={}
    for path in paths:
        with np.load(path,allow_pickle=False) as f:
            step=int(f["step"])
            a=json.loads(str(f["assessment"]))
            checkpoint_metrics[step]=a
            if step in BUDGETS:
                pred=out/f"validation_{step:04d}.csv"
                if not pred.exists():
                    publish(pred,lambda part:reference.export(part,val,f["z"],f["p"],a["selected"]["threshold"]))
            if step==END:
                totals={"fit_seconds":float(f["fit"]),"extended_monitoring_seconds":float(f["infer_total"]),
                        "extended_circuits":int(f["circuits"]),"full_trajectory_circuits":87440+int(f["circuits"])}
                history=json.loads(str(f["history"]))
    assert len(history)==END-119
    assert totals["extended_circuits"]==880*512+36*2000
    legacy_history=pd.read_csv(src/"history.csv")
    old=json.loads((src/"metrics.json").read_text())
    best_auc_step=max(checkpoint_metrics,key=lambda k:checkpoint_metrics[k]["probability"]["roc_auc"])
    best_loss_step=min(checkpoint_metrics,key=lambda k:checkpoint_metrics[k]["log_loss"])
    old_loss=legacy_history.loc[legacy_history.validation_loss.idxmin()]
    best_auc={"step":best_auc_step,"value":checkpoint_metrics[best_auc_step]["probability"]["roc_auc"]}
    best_loss={"step":best_loss_step,"value":checkpoint_metrics[best_loss_step]["log_loss"]}
    if old["best"]["probability"]["roc_auc"]>=best_auc["value"]:
        best_auc={"step":old["best"]["step"],"value":old["best"]["probability"]["roc_auc"]}
    if old_loss.validation_loss<=best_loss["value"]:
        best_loss={"step":int(old_loss.step),"value":float(old_loss.validation_loss)}
    history_file=out/"history.csv"
    if not history_file.exists():
        publish(history_file,lambda part:pd.concat([legacy_history.iloc[:-1],pd.DataFrame(history)],ignore_index=True).to_csv(part,index=False,mode="x"))
    atomic_json(out/"metrics.json",{"prespecified":{str(k):checkpoint_metrics[k] for k in BUDGETS},
                    "monitoring":checkpoint_metrics,"best_auc":best_auc,"best_log_loss":best_loss,**totals})

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("seed",type=int,choices=SEEDS)
    parser.add_argument("arm",choices=tuple(reference.ARMS))
    args=parser.parse_args()
    seed,arm=args.seed,args.arm
    out=OUT/f"seed_{seed}"/arm
    out.mkdir(parents=True,exist_ok=True)
    if (out/"metrics.json").exists():
        return
    src=EXP005/f"seed_{seed}"/arm
    check=json.loads((OUT/"equivalence.json").read_text())
    approved=check["approved"]=="batched_numpy"
    config=json.loads((src/"configuration.json").read_text())
    data,hashes=reference.frozen({"dataset_sha256":config["benchmark_sha256"]})
    train,val=data["train"],data["val"]
    model=(BatchedVQC if approved else reference.SpatialVQC)(base.CFG,reference.ARMS[arm])
    (out/"checkpoints").mkdir(exist_ok=True)
    checkpoints=sorted((out/"checkpoints").glob("step_*.npz"))
    current={"seed":seed,"arm":arm,"benchmark_sha256":hashes,
             "source_sha256":{p.name:base.digest(p) for p in (OUT/"engine.py",OUT/"resume.py",Path(__file__),OUT/"equivalence.json")},
             "source_exp005":config,"source_theta_120_sha256":base.digest(src/"final_theta.npy"),
             "engine":check["approved"],"steps":[121,END],"monitoring":"global multiples of 25 after 120",
             "budgets":BUDGETS,"test":"hash verification only"}
    if (out/"configuration.json").exists():
        assert json.loads((out/"configuration.json").read_text())==json.loads(json.dumps(current))
    else:
        atomic_json(out/"configuration.json",current)
    if not checkpoints:
        state,py_state,initial,theta120,audit=verify_history(seed,arm,src,train,approved)
        if not (out/"continuation_verification.json").exists():
            atomic_json(out/"continuation_verification.json",audit)
        if not (out/"initial_and_resumed_theta.npz").exists():
            atomic_arrays(out/"initial_and_resumed_theta.npz",initial=initial,resumed=theta120)
        np.random.set_state(state)
        random.setstate(py_state)
        model.theta=theta120.copy()
        frame=pd.read_csv(src/"val_predictions.csv")
        np.testing.assert_array_equal(frame.y,val["y"])
        np.testing.assert_array_equal(frame.patch_id,val["patch_id"])
        p=frame.probability.to_numpy(dtype=np.float32)
        z=frame.mean_z.to_numpy()
        old=json.loads((src/"metrics.json").read_text())["final"]
        old["predicted_positive_fraction"]=float(frame.selected.mean())
        history=[{"step":120,"validation_auc":old["probability"]["roc_auc"],
                  "validation_loss":old["log_loss"],"validation_pr_auc":old["probability"]["pr_auc"],
                  "parameter_norm":float(np.linalg.norm(theta120)),
                  "parameter_displacement":float(np.linalg.norm(theta120-initial))}]
        fit=infer_total=0.
        save_checkpoint(out/"checkpoints/step_0120.npz",model,history,z,p,old,fit,infer_total)
    else:
        history,fit,infer_total=load_checkpoint(checkpoints[-1],model)
        initial=np.load(out/"initial_and_resumed_theta.npz",allow_pickle=False)["initial"]
    for step in range(history[-1]["step"]+1,END+1):
        before=model.circuit_count
        tick=perf_counter()
        initial_step=model.theta.copy()
        xb,yb=base.sample_minibatch(train["X"],train["y"],BATCH)
        loss,gn=base.spsa_step(model,xb,yb,a=A,c=C,t=step)
        fit+=perf_counter()-tick
        assert model.circuit_count-before==512
        row={"step":step,"batch_loss":float(loss),"gradient_norm":float(gn),
             "a_t":A/(step+1)**.602,"c_t":C/(step+1)**.101,
             "parameter_norm":float(np.linalg.norm(model.theta)),
             "parameter_displacement":float(np.linalg.norm(model.theta-initial)),
             "update_norm":float(np.linalg.norm(model.theta-initial_step)),
             "extended_fit_seconds":fit,"extended_circuits":model.circuit_count}
        history.append(row)
        if step%25==0:
            z,p,m,seconds=eval_validation(model,val)
            infer_total+=seconds
            row.update(validation_auc=m["probability"]["roc_auc"],validation_loss=m["log_loss"],
                       validation_pr_auc=m["probability"]["pr_auc"],validation_seconds=seconds,
                       extended_circuits=model.circuit_count)
            save_checkpoint(out/"checkpoints"/f"step_{step:04d}.npz",model,history,z,p,m,fit,infer_total)
            if step in BUDGETS:
                eta=(fit+infer_total)/(step-120)*(END-step)
                print(f"{seed} {arm} step {step}: AUC={row['validation_auc']:.5f}, loss={row['validation_loss']:.5f}; remaining compute ≈{eta:.1f}s",flush=True)
    finalize(out,src,val)

if __name__=="__main__":
    main()
