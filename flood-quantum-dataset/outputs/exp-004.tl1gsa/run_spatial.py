"""Matched Region8 topology ablation. Only training and validation arrays are opened."""
import hashlib
import itertools
import json
from importlib.metadata import version
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = Path.cwd()
PREVIOUS = OUT.parent / "exp-003.k55kNj"
sys.path.insert(0, str(PREVIOUS))
import run_vqc as base

def spatial_edges(rows, cols):
    """Horizontal row-major links followed by vertical row-major links."""
    if rows < 1 or cols < 1:
        raise ValueError("Grid dimensions must be positive")
    return [(r*cols+c, r*cols+c+1) for r in range(rows) for c in range(cols-1)] + [
        (r*cols+c, (r+1)*cols+c) for r in range(rows-1) for c in range(cols)]

LEGACY = base.EDGES
ALIGNED = [(0,1),(2,3),(4,5),(6,7),(0,2),(1,3),(2,4),(3,5),(4,6),(5,7)]
ARMS = {"legacy":LEGACY,"aligned":spatial_edges(4,2)}

def grid_checks():
    assert ARMS["aligned"] == ALIGNED and spatial_edges(2,4) == LEGACY
    results = {}
    for rows, cols in ((2,2),(4,2),(4,4),(8,4),(8,8),(16,8)):
        n = rows*cols
        edges = spatial_edges(rows,cols)
        assert len(set(edges)) == len(edges) == 2*n-rows-cols
        assert all(0<=a<b<n and abs(a//cols-b//cols)+abs(a%cols-b%cols)==1 for a,b in edges)
        assert edges == spatial_edges(rows,cols)
        horizontal = rows*(cols-1)
        assert all(a//cols==b//cols for a,b in edges[:horizontal])
        assert all(a%cols==b%cols for a,b in edges[horizontal:])
        results[f"Region{n}"] = {"rows":rows,"cols":cols,"edge_count":len(edges),"edges":edges}
    return results

def write(path, obj):
    with path.open("x") as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write("\n")

def circuit_for(x,theta,edges,cfg):
    circuit = base.QuantumCircuit(cfg.n_qubits)
    xs = (cfg.input_scale*x).astype(np.float32)
    for i,value in enumerate(xs):
        circuit.ry(float(value),i)
        circuit.rz(float(.5*value),i)
    for layer in theta:
        for i,(a,b,c) in enumerate(layer):
            circuit.rx(float(a),i)
            circuit.ry(float(b),i)
            circuit.rz(float(c),i)
        for a,b in edges:
            circuit.cx(a,b)
    return circuit

class SpatialVQC(base.VQCModel):
    def __init__(self,cfg,edges):
        super().__init__(cfg)
        self.edges=edges
        self.circuit_count=0

    def _build_circuit(self,x):
        self.circuit_count+=1
        return circuit_for(x,self.theta,self.edges,self.cfg)

def frozen(config):
    bench = base.BENCH
    path = bench/"manifest.json"
    hashes={str(path):base.check_file(path,config["dataset_sha256"][str(path)])}
    manifest=json.loads(path.read_text())
    for key in ("sample_manifest","scaler"):
        spec=manifest[key]
        path=bench/spec["file"]
        hashes[str(path)]=base.check_file(path,spec["sha256"])
    # The ordered manifest spans all splits. Only train/val labels are materialized.
    index = pd.read_csv(bench/"sample_manifest.csv",usecols=["patch_id","scene_id","split","sample_order"])
    index_labels = pd.read_csv(bench/"sample_manifest.csv",usecols=["y"],nrows=6000)["y"]
    assert index.split.tolist()==["train"]*4000+["val"]*2000+["test"]*2000
    assert index.patch_id.is_unique
    for a,b in itertools.combinations(("train","val","test"),2):
        for key in ("patch_id","scene_id"):
            assert set(index.loc[index.split==a,key]).isdisjoint(index.loc[index.split==b,key])
    data={}
    for split,n in (("train",4000),("val",2000),("test",2000)):
        spec=manifest["inputs_and_selected_outputs"][split]
        assert spec["selected_rows"]==n
        path=bench/spec["selected_file"]
        hashes[str(path)]=base.check_file(path,spec["selected_sha256"])
        hashes[spec["path"]]=base.check_file(ROOT/spec["path"],spec["sha256"])
        if split=="test":
            continue
        selected=index.loc[index.split==split]
        with np.load(path,allow_pickle=False) as arrays:
            record={k:arrays[k] for k in ("X","y","patch_id","scene_id","sample_order")}
        assert record["X"].shape==(n,8) and record["X"].dtype==np.float32 and np.isfinite(record["X"]).all()
        assert record["y"].shape==(n,) and record["y"].dtype==np.int64
        np.testing.assert_array_equal(record["y"],index_labels.iloc[selected.index].to_numpy())
        assert {str(k):int((record["y"]==k).sum()) for k in (0,1)}==spec["class_counts"]
        for k in ("patch_id","scene_id","sample_order"):
            np.testing.assert_array_equal(record[k],selected[k].to_numpy())
        np.testing.assert_array_equal(record["sample_order"],np.arange(n))
        record["X"].setflags(write=False)
        data[split]=record
    assert hashes==config["dataset_sha256"]
    return data,hashes

def same_state(a,b):
    return a[0]==b[0] and np.array_equal(a[1],b[1]) and a[2:]==b[2:]

def circuit_check(x,theta):
    # Construct the original once; monitoring cannot affect the training seed.
    original=base.VQCModel(base.CFG)
    original.theta=theta
    result={}
    for name, edges in ARMS.items():
        depths=[]
        for row in x[[0,17,381,2190]]:
            circuit=circuit_for(row,theta,edges,base.CFG)
            expected=original._build_circuit(row)
            assert circuit.num_qubits==8 and circuit.size()==118
            assert dict(circuit.count_ops())=={"rx":24,"ry":32,"rz":32,"cx":30}
            assert theta.shape==(3,8,3)
            for actual,old in zip(circuit.data,expected.data,strict=True):
                assert actual.operation==old.operation
                if actual.operation.name!="cx":
                    assert actual.qubits==old.qubits
            cx=[tuple(circuit.find_bit(q).index for q in inst.qubits) for inst in circuit.data if inst.operation.name=="cx"]
            assert cx==edges*3
            if name=="legacy":
                assert circuit==expected
            depths.append(circuit.depth())
        assert len(set(depths))==1
        result[name]={"logical_depth":depths[0],"gate_count":118,"trainable_angles":72,"cnot_count":30,
                      "edges_per_layer":edges,"cnot_sequence":edges*3,
                      "gate_order":"Ry(x), Rz(0.5x) for each qubit; then for each layer Rx/Ry/Rz on each qubit followed by directed CNOT sequence"}
    return result

def export(path,data, z,p,threshold):
    frame=pd.DataFrame({k:data[k] for k in ("patch_id","scene_id","sample_order","y")})
    frame["mean_z"],frame["probability"]=z,p
    frame["fixed"],frame["selected"]=p>=.5,p>=threshold
    frame.to_csv(path,mode="x",index=False)

def main(name):
    assert Path(sys.prefix).name=="region_quantum"
    branch=subprocess.check_output(["git","branch","--show-current"],text=True).strip()
    assert branch=="region-n-revision"
    previous=json.loads((PREVIOUS/"configuration.json").read_text())
    for path,sha in previous["source_sha256"].items():
        base.check_file(path,sha)
    data,hashes=frozen(previous)
    out=OUT/name
    out.mkdir()
    train,val=data["train"],data["val"]
    old_initial=np.load(PREVIOUS/"initial_theta.npy",allow_pickle=False)
    write(out/"edge_tests.json",grid_checks())
    circuits=circuit_check(train["X"],old_initial)
    write(out/"configuration.json",{"arm":name,"benchmark_sha256":hashes,"branch":branch,
          "source_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
          "runner_sha256":base.digest(__file__),"imported_source_sha256":previous["source_sha256"],
          "source_initial_sha256":base.digest(PREVIOUS/"initial_theta.npy"),
          "environment":{k:version(k) for k in previous["packages"]},
          "python":sys.version,"architecture":vars(base.CFG),"circuits":circuits,
          "seed":base.SEED,"steps":base.STEPS,"batch_size":base.BATCH,"a":base.A,"c":base.C,
          "validation_interval":10,"primary":"final validation probability ROC-AUC",
          "secondary":"final validation log-loss","test_dataset_access":"SHA-256 only; no test labels or predictions"})
    base.set_seed(base.SEED)
    model=SpatialVQC(base.CFG,ARMS[name])
    np.testing.assert_array_equal(model.theta,old_initial)
    initial=model.theta.copy()
    np.save(out/"initial_theta.npy",initial,allow_pickle=False)
    (out/"checkpoints").mkdir()
    traces=[]
    fit_time=0.
    start=perf_counter()
    best_auc=-1.
    for step in range(base.STEPS+1):
        row={"step":step,"batch_loss":None,"gradient_norm":None,"a_t":None,"c_t":None,
             "update_seconds":None,"validation_auc":None,"validation_loss":None,"validation_seconds":None}
        if step:
            shadow=np.random.RandomState()
            shadow.set_state(np.random.get_state())
            indices=shadow.choice(len(train["y"]),size=base.BATCH,replace=False)
            before=model.circuit_count
            tick=perf_counter()
            xb,yb=base.sample_minibatch(train["X"],train["y"],base.BATCH)
            np.testing.assert_array_equal(xb,train["X"][indices])
            np.testing.assert_array_equal(yb,train["y"][indices])
            assert same_state(np.random.get_state(),shadow.get_state())
            delta=shadow.choice([-1.,1.],size=model.theta.shape).astype(np.float32)
            batch_loss,gn=base.spsa_step(model,xb,yb,a=base.A,c=base.C,t=step)
            seconds=perf_counter()-tick
            assert same_state(np.random.get_state(),shadow.get_state())
            assert model.circuit_count-before==2*base.BATCH
            fit_time+=seconds
            traces.append((indices,delta))
            row.update(batch_loss=batch_loss,gradient_norm=gn,a_t=base.A/(step+1)**.602,
                       c_t=base.C/(step+1)**.101,update_seconds=seconds)
        if step%10==0:
            before,py_state=np.random.get_state(),random.getstate()
            z,p,seconds=base.infer(model,val["X"])
            assert same_state(np.random.get_state(),before) and random.getstate()==py_state
            t=base.threshold_for(val["y"],p)
            evaluated=base.assess(val,z,p,t,seconds)
            current_auc=evaluated["probability"]["roc_auc"]
            row.update(validation_auc=current_auc,validation_loss=evaluated["log_loss"],validation_seconds=seconds)
            np.save(out/"checkpoints"/f"theta_{step:03d}.npy",model.theta,allow_pickle=False)
            if name=="legacy":
                np.testing.assert_array_equal(model.theta,np.load(PREVIOUS/"checkpoints"/f"theta_{step:03d}.npy",allow_pickle=False))
            if step==0:
                initial_metrics=evaluated
                export(out/"initial_val_predictions.csv",val,z,p,t)
            if current_auc>best_auc:
                best_auc,best_step,best_metrics=current_auc,step,evaluated
                best_predictions=z,p,t
            elapsed=perf_counter()-start
            eta=(elapsed-(initial_metrics["inference_seconds"]))/step*(base.STEPS-step) if step else None
            print(f"{name} step {step}: AUC={current_auc:.6f}, loss={row['validation_loss']:.6f}, elapsed={elapsed:.1f}s, ETA={eta}",flush=True)
        row.update(parameter_norm=float(np.linalg.norm(model.theta)),parameter_displacement=float(np.linalg.norm(model.theta-initial)),
                   circuits=model.circuit_count,elapsed_seconds=perf_counter()-start)
        pd.DataFrame([row]).to_csv(out/"history.csv",index=False,mode="x" if step==0 else "a",header=step==0)
    np.save(out/"final_theta.npy",model.theta,allow_pickle=False)
    np.savez_compressed(out/"rng_trace.npz",minibatch_indices=np.stack([r[0] for r in traces]),
                        perturbation_signs=np.stack([r[1] for r in traces]))
    export(out/"val_predictions.csv",val,z,p,t)
    export(out/"best_val_predictions.csv",val,*best_predictions)
    counts={"spsa":120*512,"validation":13*2000,"total":model.circuit_count}
    assert counts["spsa"]+counts["validation"]==counts["total"]
    write(out/"metrics.json",{"initial":initial_metrics,"final":evaluated,
          "best":{"step":best_step,**best_metrics},"optimizer_seconds":fit_time,
          "training_wall_seconds":perf_counter()-start,"circuit_evaluations":counts,
          "logical_depth":circuits[name]["logical_depth"]})

if __name__=="__main__":
    main(sys.argv[1])
