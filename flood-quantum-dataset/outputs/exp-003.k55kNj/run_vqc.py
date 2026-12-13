"""Run and instrument the original Region8 CPU Statevector VQC on EXP-002."""
import hashlib
import itertools
import json
import sys
from importlib.metadata import version
from pathlib import Path
import platform
import random
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score, auc, balanced_accuracy_score, confusion_matrix, f1_score,
    log_loss, precision_recall_curve, precision_score, recall_score, roc_auc_score,
)

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from src.models.vqc_region8_sim import (
    VQCConfig, VQCModel, sample_minibatch, set_seed, sigmoid, spsa_step,
)

OUT = Path(__file__).resolve().parent
BENCH = OUT.parent / "exp-002.q90xZx" / "benchmark"
SEED, STEPS, BATCH, A, C = 7, 120, 256, .15, .07
EDGES = [(0,1),(1,2),(2,3),(4,5),(5,6),(6,7),(0,4),(1,5),(2,6),(3,7)]
CFG = VQCConfig(n_qubits=8, layers=3, no_entangle=False, input_scale=1.0,
                logit_scale=2.0, logit_bias=0.0)

class CountedVQC(VQCModel):
    """Count circuit construction without changing the evaluated circuit."""
    circuit_count = 0

    def _build_circuit(self, x):
        self.circuit_count += 1
        return super()._build_circuit(x)

def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def dump(name, data):
    with (OUT / name).open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")

def check_file(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return actual

def load_frozen():
    manifest_path = BENCH / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    hashes = {str(manifest_path): digest(manifest_path)}
    assert manifest["feature_count"] == 8 and manifest["selection_seed"] == 0
    assert manifest["source_feature"] == "region8_z"
    for key in ("sample_manifest", "scaler"):
        spec = manifest[key]
        path = BENCH / spec["file"]
        hashes[str(path)] = check_file(path, spec["sha256"])
    index = pd.read_csv(BENCH / manifest["sample_manifest"]["file"])
    assert set(index.split) == {"train","val","test"} and index.patch_id.is_unique
    data = {}
    for split, n in (("train",4000),("val",2000),("test",2000)):
        spec = manifest["inputs_and_selected_outputs"][split]
        path = BENCH / f"{split}.npz"
        assert spec["selected_file"] == path.name and spec["selected_rows"] == n
        hashes[str(path)] = check_file(path, spec["selected_sha256"])
        hashes[spec["path"]] = check_file(ROOT / spec["path"], spec["sha256"])
        expected = index.loc[index.split == split]
        with np.load(path, allow_pickle=False) as f:
            split_data = {key: f[key] for key in ("X","y","patch_id","scene_id","sample_order")}
        assert split_data["X"].shape == (n,8) and split_data["X"].dtype == np.float32
        assert split_data["y"].shape == (n,) and split_data["y"].dtype == np.int64
        assert np.isfinite(split_data["X"]).all()
        for key in ("y","patch_id","scene_id","sample_order"):
            np.testing.assert_array_equal(split_data[key], expected[key].to_numpy())
        np.testing.assert_array_equal(split_data["sample_order"], np.arange(n))
        assert {str(k): int((split_data["y"] == k).sum()) for k in (0,1)} == spec["class_counts"]
        split_data["X"].setflags(write=False)
        data[split] = split_data
    for a,b in itertools.combinations(data.values(),2):
        for key in ("patch_id","scene_id"):
            assert set(a[key]).isdisjoint(b[key])
    return data, hashes

def infer(model, x):
    start = perf_counter()
    mean_z = np.array([model.forward_expectation(row) for row in x], dtype=np.float64)
    positive = sigmoid(model.cfg.logit_scale * mean_z.astype(np.float32) + model.cfg.logit_bias)
    assert np.isfinite(mean_z).all() and np.isfinite(positive).all()
    return mean_z, positive, perf_counter() - start

def expected_circuit(x, theta):
    q = QuantumCircuit(8)
    for i,value in enumerate(x):
        q.ry(float(value), i)
        q.rz(float(np.float32(.5) * value), i)
    for layer in theta:
        for i,(a,b,c) in enumerate(layer):
            q.rx(float(a), i)
            q.ry(float(b), i)
            q.rz(float(c), i)
        for control,target in EDGES:
            q.cx(control,target)
    return q

def preflight(x):
    original = VQCModel(CFG)
    candidate = CountedVQC(CFG)
    candidate.theta = original.theta.copy()
    assert candidate.theta.shape == (3,8,3)
    vectors = x[[0, 17, 381, 2190]]
    raw,p,_ = infer(candidate, vectors)
    original_p = original.predict_proba(vectors)
    expected_z, actual_z = [], []
    for row in vectors:
        circuit = candidate._build_circuit(row)
        assert circuit == original._build_circuit(row) == expected_circuit(row, candidate.theta)
        assert circuit.num_qubits == 8 and circuit.size() == 118
        assert dict(circuit.count_ops()) == {"rx":24,"ry":32,"rz":32,"cx":30}
        recorded = [tuple(circuit.find_bit(q).index for q in i.qubits)
                    for i in circuit.data if i.operation.name == "cx"]
        assert recorded == EDGES * 3
        state = Statevector.from_instruction(circuit)
        np.testing.assert_allclose(state.data, Statevector.from_instruction(original._build_circuit(row)).data,
                                   rtol=0, atol=1e-12)
        weights = state.probabilities()
        signs = np.array([1 - 2 * bit.bit_count()/8 for bit in range(256)])
        expected_z.append(weights @ signs)
        actual_z.append(original.forward_expectation(row))
    np.testing.assert_allclose(raw, actual_z, rtol=0, atol=1e-12)
    np.testing.assert_allclose(raw, expected_z, rtol=0, atol=1e-12)
    np.testing.assert_allclose(p, original_p, rtol=0, atol=1e-7)
    dump("equivalence.json", {"status":"pass","test_rows":[0,17,381,2190],
         "qubits":8,"gates":118,"trainable_parameters":int(candidate.theta.size),
         "cx_order_per_layer":EDGES,"statevector_and_mean_z_atol":1e-12,
         "probability_atol":1e-7,"max_mean_z_difference_independent":float(np.max(np.abs(raw-expected_z))),
         "max_probability_difference_original":float(np.max(np.abs(p-original_p))),
         "finite_probabilities":True,"extra_transform":False,
         "preflight_statevector_evaluations":len(vectors)*6})
    print("Preflight passed: verified frozen hashes and IDs, 118 gates, 72 angles, and numerical equivalence.",flush=True)

def rank(y, score):
    precision, recall, _ = precision_recall_curve(y, score)
    return {"roc_auc":roc_auc_score(y,score),"pr_auc":auc(recall,precision)}

def loss(y, p):
    return log_loss(y,np.clip(p,1e-6,1-1e-6),labels=[0,1])

def evaluate(y, z, p, threshold):
    decision = p >= threshold
    return {"threshold":threshold,"f1":f1_score(y,decision,zero_division=0),
            "accuracy":accuracy_score(y,decision),"precision":precision_score(y,decision,zero_division=0),
            "recall":recall_score(y,decision,zero_division=0),
            "balanced_accuracy":balanced_accuracy_score(y,decision),
            "confusion":confusion_matrix(y,decision,labels=[0,1]).tolist()}

def threshold_for(y,p):
    precision,recall,cutoffs = precision_recall_curve(y,p)
    f1 = 2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],np.finfo(float).tiny)
    return float(cutoffs[np.flatnonzero(f1 == f1.max())[-1]])

def ranking_and_loss(y,z,p):
    return {"mean_z":rank(y,z),"probability":rank(y,p),"log_loss":loss(y,p),
            "spearman":float(spearmanr(z,p).statistic),
            "unique_mean_z":int(np.unique(z).size),"unique_probability":int(np.unique(p).size),
            "mean_z_range":[float(z.min()),float(z.max())],
            "probability_range":[float(p.min()),float(p.max())]}

def assess(data,z,p,threshold,time):
    y = data["y"]
    return {**ranking_and_loss(y,z,p),"inference_seconds":time,
            "fixed":evaluate(y,z,p,.5),"selected":evaluate(y,z,p,threshold)}

def export(name, data, z, p, t):
    df = pd.DataFrame({key:data[key] for key in ("sample_order","patch_id","scene_id","y")})
    df["mean_z"], df["probability"] = z,p
    df["fixed"],df["selected"] = p>=.5,p>=t
    df.to_csv(OUT / name,index=False,mode="x")

def main():
    branch = subprocess.check_output(["git","branch","--show-current"],text=True).strip()
    assert branch == "region-n-revision" and Path(sys.prefix).name == "region_quantum"
    start = perf_counter()
    data, hashes = load_frozen()
    dump("configuration.json", {"experiment":"EXP-003","branch":branch,
         "commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
         "source_sha256":{str(p):digest(p) for p in (Path(__file__),ROOT/"src/models/vqc_region8_sim.py")},
         "dataset_sha256":hashes,"python":sys.version,"platform":platform.platform(),
         "python_executable":sys.executable,"packages":{p:version(p) for p in
         ("qiskit","qiskit-aer","numpy","pandas","scikit-learn","scipy","matplotlib","pylatexenc","psutil")},
         "architecture":vars(CFG),"backend":"Qiskit Statevector CPU","seed":SEED,"steps":STEPS,
         "batch_size":BATCH,"learning_a":A,"perturbation_c":C,"validation_every":10,
         "threshold":"Max validation F1 over unique probabilities; highest exact tie, p >= cutoff",
         "best_checkpoint":"highest monitored validation probability ROC-AUC; earliest tie, step 0 included",
         "fit_time":"minibatch sampling plus SPSA updates; excludes monitoring, output and checkpoint IO"})
    set_seed(SEED)
    preflight(data["train"]["X"])
    # Restore original initial RNG sequence after checking equivalence.
    set_seed(SEED)
    model = CountedVQC(CFG)
    initial = model.theta.copy()
    np.save(OUT/"initial_theta.npy",initial,allow_pickle=False)
    (OUT/"checkpoints").mkdir()
    val,train = data["val"],data["train"]
    fit_time, best_auc, best_step = 0.,-1.,None
    history, validation_seconds = [],0.
    history_path = OUT/"history.csv"
    train_start = perf_counter()
    for step in range(STEPS+1):
        row = dict(step=step, batch_loss=None, gradient_norm=None, a_t=None, c_t=None,
                   validation_loss=None, validation_auc=None, validation_seconds=None, update_seconds=None,
                   update_circuits=None, training_elapsed_seconds=None, total_circuits=None)
        if step:
            before = model.circuit_count
            tick = perf_counter()
            xb,yb = sample_minibatch(train["X"],train["y"],BATCH)
            batch_loss, gradient_norm = spsa_step(model,xb,yb,a=A,c=C,t=step)
            update_time = perf_counter()-tick
            fit_time += update_time
            assert model.circuit_count-before == 2*BATCH
            row.update(batch_loss=batch_loss,gradient_norm=gradient_norm,a_t=A/(step+1)**.602,
                       c_t=C/(step+1)**.101,update_seconds=update_time,update_circuits=2*BATCH)
        if step % 10 == 0:
            np_state,py_state = np.random.get_state(),random.getstate()
            z,p,elapsed = infer(model,val["X"])
            now = np.random.get_state()
            assert np_state[0]==now[0] and np.array_equal(np_state[1],now[1]) and np_state[2:]==now[2:]
            assert py_state == random.getstate()
            validation_seconds += elapsed
            val_auc = roc_auc_score(val["y"],p)
            row.update(validation_loss=loss(val["y"],p),validation_auc=val_auc,validation_seconds=elapsed)
            np.save(OUT/"checkpoints"/f"theta_{step:03d}.npy",model.theta,allow_pickle=False)
            if val_auc > best_auc:
                best_auc,best_step,best_data=val_auc,step,(z,p,elapsed)
            if step == 0:
                initial_data = z,p,elapsed
            cadence = ((fit_time+validation_seconds-elapsed)/(step or 1)) if step else None
            eta = cadence*(STEPS-step) if step else None
            print(f"Step {step:3d}: validation AUC={val_auc:.6f}, loss={row['validation_loss']:.6f}, "
                  f"circuits={model.circuit_count}, elapsed={perf_counter()-train_start:.1f}s"
                  + (f", estimated remaining={eta:.0f}s" if eta is not None else ""),flush=True)
        row.update(parameter_norm=float(np.linalg.norm(model.theta)),
                   parameter_displacement=float(np.linalg.norm(model.theta-initial)),
                   training_elapsed_seconds=perf_counter()-train_start,total_circuits=model.circuit_count)
        history.append(row)
        pd.DataFrame([row]).to_csv(history_path,index=False,mode="x" if step==0 else "a",header=step==0)
    train_wall = perf_counter()-train_start
    np.save(OUT/"final_theta.npy",model.theta,allow_pickle=False)
    threshold = threshold_for(val["y"],p)
    dump("frozen_threshold.json",{"step":STEPS,"threshold":threshold,"source":"validation only"})
    initial_t = threshold_for(val["y"],initial_data[1])
    best_t = threshold_for(val["y"],best_data[1])
    export("initial_val_predictions.csv",val,*initial_data[:2],initial_t)
    export("best_val_predictions.csv",val,*best_data[:2],best_t)
    export("val_predictions.csv",val,z,p,threshold)
    test = data["test"]
    zt,pt,test_time = infer(model,test["X"])
    export("test_predictions.csv",test,zt,pt,threshold)
    counts = {"spsa_update":STEPS*2*BATCH,"monitoring_validation":13*len(val["y"]),
              "final_test":len(test["y"])}
    assert model.circuit_count == sum(counts.values())
    dump("metrics.json", {"initial_val":assess(val,*initial_data[:2],initial_t,initial_data[2]),
         "best_val":{"step":best_step,**assess(val,*best_data[:2],best_t,best_data[2])},
         "val":assess(val,z,p,threshold,elapsed),"test":assess(test,zt,pt,threshold,test_time),
         "time":{"optimizer_fit_seconds":fit_time,"training_with_monitoring_seconds":train_wall,
                 "all_validation_inference_seconds":validation_seconds,"runner_wall_seconds":perf_counter()-start},
         "statevector_evaluations":{**counts,"primary_run_total":model.circuit_count,"preflight_separate":24}})
    print("Training and final evaluation completed.",flush=True)

if __name__ == "__main__":
    main()
