"""One frozen-data aligned Region8 training arm with a fixed input-angle scale."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
REF=OUT.parent/"exp-007.CqEPgE"
EXP006=OUT.parent/"exp-006.sXVdNS"
sys.path.insert(0,str(EXP006))
import extend as e
B=e.base
SCALES=("0.25","0.50","1.00","1.50","2.00")
STEPS=(0,*range(10,121,10),*range(125,1001,25))

def read(p): return json.loads(p.read_text())

def coefficient(step):
    return .15/(step+1)**.602 if step<=121 else (.15/122**.602)*(122/(step+1))**.3

def match_rng(path,model):
    import random
    with np.load(path,allow_pickle=False) as state:
        for k,v in zip(("rng_algorithm","rng_keys","rng_pos","rng_gauss","rng_cached"),np.random.get_state()):
            np.testing.assert_array_equal(state[k],v)
        assert str(state["python_rng"])==json.dumps(random.getstate())

def run(seed,scale):
    assert Path(sys.prefix).name=="region_quantum" and scale in SCALES and scale!="1.00"
    ref=REF/f"seed_{seed}/aligned"
    cfg=read(ref/"configuration.json")["control"]
    ref006=EXP006/f"seed_{seed}/aligned"
    old=e.EXP005/f"seed_{seed}/aligned"
    for path,h in cfg["source_exp005"]["imported_source_sha256"].items(): e.base.check_file(path,h)
    for name,h in cfg["source_sha256"].items(): e.base.check_file(EXP006/name,h)
    data,hashes=e.reference.frozen({"dataset_sha256":cfg["benchmark_sha256"]})
    train,val=data["train"],data["val"]
    out=OUT/f"seed_{seed}"/f"scale_{scale}"
    if (out/"metrics.json").exists(): return
    (out/"checkpoints").mkdir(parents=True,exist_ok=True)
    config={"seed":seed,"scale":float(scale),"source":str(REF),"train_runner_sha256":B.digest(__file__),
            "dataset_sha256":hashes,"reference_control":cfg,"schedule":"EXP-007 original through 120, then slower 0.3",
            "topology":"aligned","monitoring":STEPS,"budget":1000,"test_access":"hash only"}
    target=out/"configuration.json"
    if not target.exists(): e.atomic_json(target,config)
    else: assert read(target)==json.loads(json.dumps(config))
    B.set_seed(seed)
    model=e.BatchedVQC(replace(B.CFG,input_scale=float(scale)),e.reference.ARMS["aligned"])
    initial=np.load(old/"initial_theta.npy",allow_pickle=False)
    np.testing.assert_array_equal(initial,model.theta)
    paths=sorted((out/"checkpoints").glob("step_*.npz"))
    if paths:
        h,fit,infer=e.load_checkpoint(paths[-1],model)
    else:
        h=[]; fit=infer=0.
        ini=out/"initial_theta.npz"
        if not ini.exists(): e.atomic_arrays(ini,theta=initial)
    rh=pd.read_csv(ref/"history.csv").set_index("step")
    prefix_history=pd.read_csv(old/"history.csv").set_index("step")
    with np.load(old/"rng_trace.npz",allow_pickle=False) as r:
        prefix={k:r[k] for k in r.files}
    for step in range(h[-1]["step"]+1 if h else 0,1001):
        row={"step":step}
        if step:
            shadow=np.random.RandomState(0)
            shadow.set_state(np.random.get_state())
            indices=shadow.choice(4000,size=256,replace=False)
            delta=shadow.choice([-1.,1.],size=initial.shape).astype(np.float32)
            if step<=120:
                np.testing.assert_array_equal(indices,prefix["minibatch_indices"][step-1])
                np.testing.assert_array_equal(delta,prefix["perturbation_signs"][step-1])
            tick=perf_counter(); before=model.theta.copy()
            xb,yb=B.sample_minibatch(train["X"],train["y"],256)
            a=.15 if step<=121 else coefficient(step)*(step+1)**.602
            loss,g=B.spsa_step(model,xb,yb,a=a,c=.07,t=step)
            fit+=perf_counter()-tick
            assert e.reference.same_state(np.random.get_state(),shadow.get_state())
            at=a/(step+1)**.602; ct=.07/(step+1)**.101
            recorded=prefix_history if step<=120 else rh
            assert np.isclose(at,recorded.loc[step,"a_t"],rtol=1e-13,atol=1e-16)
            assert np.isclose(ct,recorded.loc[step,"c_t"],rtol=1e-13,atol=1e-16)
            row.update(batch_loss=float(loss),gradient_norm=float(g),a_t=at,c_t=ct,
                       update_norm=float(np.linalg.norm(model.theta-before)))
        row.update(parameter_norm=float(np.linalg.norm(model.theta)),
                   parameter_displacement=float(np.linalg.norm(model.theta-initial)))
        h.append(row)
        if step in STEPS:
            z,p,m,sec=e.eval_validation(model,val); infer+=sec
            row.update(validation_auc=m["probability"]["roc_auc"],validation_loss=m["log_loss"],
                       validation_pr_auc=m["probability"]["pr_auc"],validation_seconds=sec,
                       circuits=model.circuit_count)
            if step>=120:
                match_rng(ref/f"checkpoints/step_{step:04d}.npz",model)
                with np.load(ref/f"checkpoints/step_{step:04d}.npz",allow_pickle=False) as archived:
                    assert model.circuit_count==87440+int(archived["circuits"])
            e.save_checkpoint(out/"checkpoints"/f"step_{step:04d}.npz",model,h,z,p,m,fit,infer)
            if step in e.BUDGETS: print(seed,scale,step,row["validation_auc"],row["validation_loss"],flush=True)
    stats={}
    for path in sorted((out/"checkpoints").glob("step_*.npz")):
        with np.load(path,allow_pickle=False) as f:
            step=int(f["step"]); m=json.loads(str(f["assessment"])); stats[step]=m
            if step in (0,*e.BUDGETS):
                p=out/f"validation_{step:04d}.csv"
                if not p.exists(): e.publish(p,lambda part:e.reference.export(part,val,f["z"],f["p"],m["selected"]["threshold"]))
    assert model.circuit_count==610000 and len(stats)==49
    path=out/"history.csv"
    if not path.exists(): e.publish(path,lambda p:pd.DataFrame(h).to_csv(p,index=False))
    best=max(stats,key=lambda k:stats[k]["probability"]["roc_auc"])
    e.atomic_json(out/"metrics.json",{"prespecified":{str(k):stats[k] for k in (0,*e.BUDGETS)},
                  "best_auc":{"step":best,"value":stats[best]["probability"]["roc_auc"]},
                  "fit_seconds":fit,"monitoring_seconds":infer,"circuits":model.circuit_count,
                  "verified_initial_theta":True,"matched_rng_prefix_draws":120,"matched_checkpoint_rng_states":37})

if __name__=="__main__": run(int(sys.argv[1]),sys.argv[2])
