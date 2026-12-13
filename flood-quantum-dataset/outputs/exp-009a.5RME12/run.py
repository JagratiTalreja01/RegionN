"""Frozen-state readout and matched classical controls on train and validation."""
from dataclasses import replace
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
import resource
from qiskit.quantum_info import Pauli, Statevector
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, roc_auc_score,
                             log_loss)
from sklearn.preprocessing import StandardScaler

OUT=Path(__file__).resolve().parent
EXP006=OUT.parent/"exp-006.sXVdNS"
EXP008=OUT.parent/"exp-008.u9tSWK"
sys.path.insert(0,str(EXP006))
from analyze import paired
import extend as e
from engine import Z as MEAN
B=e.base
SEEDS=e.SEEDS
EDGES=e.reference.ARMS["aligned"]
CHECK=[(0,1),(2,3),(4,5),(6,7),(0,2),(1,3),(2,4),(3,5),(4,6),(5,7)]
assert EDGES==CHECK
Q=np.arange(8)
Z=1.-2.*((np.arange(256)[:,None]>>Q)&1)
L,R=np.array(EDGES).T
ZZ=Z[:,L]*Z[:,R]
M_NAMES=["mean_Z",*[f"Z{i}" for i in Q],*[f"ZZ{a}_{b}" for a,b in EDGES]]
SETTINGS={"C":1.,"solver":"lbfgs","max_iter":2000,"fit_intercept":True,
          "class_weight":None,"random_state":0,"l1_ratio":0.}
PARAMS={"M1":0,"M2":2,"M3":9,"M4":19,"C1":9,"C2":19,"C3":9,"C4":19,"C5":19}
INPUTS={"M1":1,"M2":1,"M3":8,"M4":18,"C1":8,"C2":18,"C3":8,"C4":18,"C5":18}

def read(p):
    return json.loads(p.read_text())

def pauli(*bits):
    return Pauli("".join("Z" if i in bits else "I" for i in range(7,-1,-1)))

def extract(model,d):
    t=perf_counter()
    pieces=[]
    for i in range(0,len(d["y"]),256):
        s=model.states(d["X"][i:i+256])
        p=s.real**2+s.imag**2
        pieces.append(np.column_stack((p@MEAN,p@Z,p@ZZ)))
    features=np.concatenate(pieces)
    assert (np.abs(features)<=1+1e-12).all()
    np.testing.assert_allclose(features[:,0],features[:,1:9].mean(axis=1),atol=2e-14,rtol=0)
    return features,perf_counter()-t

def check(seed,mode,theta,d,features):
    subset=np.random.default_rng(9021).choice(len(d["y"]),size=12,replace=False)
    old=e.reference.SpatialVQC(replace(B.CFG,input_scale=.25),EDGES)
    old.theta=theta
    diffs=[]
    for idx in subset:
        qc=old._build_circuit(d["X"][idx])
        assert qc.num_qubits==8 and qc.size()==118 and qc.depth()==21
        state=Statevector.from_instruction(qc)
        z=np.array([state.expectation_value(pauli(i)).real for i in Q])
        zz=np.array([state.expectation_value(pauli(a,b)).real for a,b in EDGES])
        diffs.append(np.abs(np.r_[z.mean(),z,zz]-features[idx]))
    err=np.max(diffs,axis=0)
    assert err.max()<2e-12
    return {"seed":seed,"representation":mode,"indices":subset.tolist(),"max_mean_z":float(err[0]),
           "max_z":float(err[1:9].max()),"max_zz":float(err[9:].max()),"reference_statevectors":len(subset)}

def measure(y,p):
    threshold=B.threshold_for(y,p)
    return {**B.rank(y,p),"log_loss":float(log_loss(y,np.clip(p,1e-6,1-1e-6),labels=[0,1])),
            "average_precision":float(average_precision_score(y,p)),"brier":float(brier_score_loss(y,p)),
            "fixed":B.evaluate(y,None,p,.5),"selected":B.evaluate(y,None,p,threshold),
            "predicted_positive_fraction":float(np.mean(p>=threshold))}
def probs(mean):
    return B.sigmoid(2.*mean.astype(np.float32))

def diagnostics(m,y):
    def describe(a):
        return {"mean":a.mean(axis=0).tolist(),"sd":a.std(axis=0).tolist(),
                "variance":a.var(axis=0).tolist(),"quantiles_05_50_95":np.quantile(a,[.05,.5,.95],axis=0).tolist()}
    a=m[:,1:]
    singular=np.linalg.svd(a-a.mean(axis=0),compute_uv=False)
    weight=(singular**2)/np.sum(singular**2)
    auc=[float(roc_auc_score(y,z)) for z in m.T]
    zi=m[:,1:9]
    connected=m[:,9:]-zi[:,L]*zi[:,R]
    return {"class":{str(k):describe(m[y==k]) for k in (0,1)},"overall":describe(m),
            "correlation":np.corrcoef(m.T).tolist(),"auc_higher_flood":auc,
            "orientation":["higher" if x>=.5 else "lower" for x in auc],
            "oriented_auc":[max(x,1-x) for x in auc],"singular_values":singular.tolist(),
            "effective_rank_covariance_entropy":float(np.exp(-np.sum(weight*np.log(weight)))),
            "numerical_rank":int(np.linalg.matrix_rank(a-a.mean(axis=0))),
            "connected_ZZ":{"overall":describe(connected),"class":{str(k):describe(connected[y==k]) for k in (0,1)}}}

def fit_head(tag,xtr,ytr,xval,save_to,design_names):
    model=LogisticRegression(**SETTINGS)
    tick=perf_counter()
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        model.fit(xtr,ytr)
    fit=perf_counter()-tick
    begin=perf_counter(); p=model.predict_proba(xval)[:,1]; infer=perf_counter()-begin
    with save_to.open("xb") as f: joblib.dump(model,f)
    return p,{"fit_seconds":fit,"inference_seconds":infer,"iterations":model.n_iter_.tolist(),
              "convergence_warnings":[str(w.message) for w in found if issubclass(w.category,ConvergenceWarning)],
              "other_warnings":[str(w.message) for w in found if not issubclass(w.category,ConvergenceWarning)],
              "feature_names":design_names,"coefficient":model.coef_[0].tolist(),"intercept":float(model.intercept_[0]),
              "l2_coefficient_norm":float(np.linalg.norm(model.coef_))}
def design(z,products):
    return np.column_stack((z,z[:,L]*z[:,R])) if products else z

def main():
    assert Path(sys.prefix).name=="region_quantum"
    branch=subprocess.check_output(["git","branch","--show-current"],text=True).strip()
    assert branch=="region-n-revision"
    cfg=read(EXP008/"seed_7/scale_0.25/configuration.json")
    data,hashes=e.reference.frozen({"dataset_sha256":cfg["dataset_sha256"]})
    features,eq,archived,configuration={},[],[],{}
    for seed in SEEDS:
        previous=EXP008/f"seed_{seed}/scale_0.25"
        prev_cfg=read(previous/"configuration.json")
        assert prev_cfg["scale"]==.25 and prev_cfg["budget"]==1000 and prev_cfg["seed"]==seed and prev_cfg["topology"]=="aligned"
        assert prev_cfg["dataset_sha256"]==hashes
        assert B.digest(EXP008/"train.py")==prev_cfg["train_runner_sha256"]
        for f,h in prev_cfg["reference_control"]["source_sha256"].items(): B.check_file(EXP006/f,h)
        for f,h in prev_cfg["reference_control"]["source_exp005"]["imported_source_sha256"].items(): B.check_file(f,h)
        previous_metrics=read(previous/"metrics.json")
        assert previous_metrics["circuits"]==610000
        ad=OUT/f"seed_{seed}"
        ad.mkdir()
        configuration[str(seed)]={"configuration_sha256":B.digest(previous/"configuration.json"),
             "historical_training_statevectors":512000,"historical_monitoring_statevectors":98000,
             "historical_fit_seconds":previous_metrics["fit_seconds"],"checkpoints":{}}
        for mode,step in (("trained",1000),("untrained",0)):
            ck=previous/f"checkpoints/step_{step:04d}.npz"
            configuration[str(seed)]["checkpoints"][mode]=B.digest(ck)
            with np.load(ck,allow_pickle=False) as f:
                assert int(f["step"])==step
                theta=f["theta"]
            assert theta.shape==(3,8,3)
            if step==0:
                with np.load(previous/"initial_theta.npz",allow_pickle=False) as f:
                    np.testing.assert_array_equal(f["theta"],theta)
            model=e.BatchedVQC(replace(B.CFG,input_scale=.25),EDGES)
            model.theta=theta.copy(); model.theta.setflags(write=False)
            features[seed,mode]={}
            extraction={}
            for split,d in data.items():
                m,t=extract(model,d)
                extraction[split]=t
                feat={k:d[k] for k in ("patch_id","scene_id","sample_order","y")}
                e.atomic_arrays(ad/f"{mode}_{split}_observables.npz",**feat,observables=m,
                                names=np.array(M_NAMES),edges=np.array(EDGES))
                features[seed,mode][split]=m
            e.atomic_json(ad/f"{mode}_extraction.json",{"elapsed_seconds":extraction,"statevectors":model.circuit_count,
                         "peak_rss_kib_cumulative_process":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
            assert model.circuit_count==6000
            eq.append(check(seed,mode,theta,data["val"],features[seed,mode]["val"]))
            if mode=="trained":
                p=probs(features[seed,mode]["val"][:,0])
                ref=pd.read_csv(previous/"validation_1000.csv")
                for k in ("patch_id","scene_id","sample_order","y"):
                    np.testing.assert_array_equal(ref[k],data["val"][k])
                np.testing.assert_array_equal(p,ref.probability.to_numpy(dtype=np.float32))
                r=measure(data["val"]["y"],p)
                expected=previous_metrics["prespecified"]["1000"]
                np.testing.assert_allclose([r["roc_auc"],r["pr_auc"],r["log_loss"]],
                    [expected["probability"]["roc_auc"],expected["probability"]["pr_auc"],expected["log_loss"]],atol=1e-12,rtol=0)
                archived.append({"seed":seed,"max_probability_difference":0.0,**{k:r[k] for k in ("roc_auc","pr_auc","log_loss")}})
            print(f"Seed {seed} {mode} observables verified",flush=True)
    e.atomic_json(OUT/"equivalence.json",{"atol":2e-12,"qubit_convention":"Qiskit little-endian; rightmost Pauli letter is qubit 0",
                 "checks":eq,"m1_archived_exact":archived,"paired_predictions_bit_equal":True})
    e.atomic_json(OUT/"configuration.json",{"branch":branch,"commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
         "packages":{k:version(k) for k in ("scikit-learn","numpy","qiskit","pandas","pyarrow","scipy","joblib","matplotlib")},
         "dataset_sha256":hashes,"runner_sha256":B.digest(__file__),"reference":configuration,"edges":EDGES,
         "feature_names":M_NAMES,"head_settings":SETTINGS,"penalty":"L2 (l1_ratio=0 in scikit-learn 1.9)",
         "quantum_depth":21,"gate_count":118,"statevector_engine_sha256":B.digest(EXP006/"engine.py"),
         "new_spsa_steps":0,"test":"file hashes only"})
    # M1 must be verified for all five seeds before fitting any head.
    ytr,yval=data["train"]["y"],data["val"]["y"]
    all_metrics,all_rows,diags=[],[],{}
    identity={k:data["val"][k] for k in ("patch_id","scene_id","sample_order","y")}
    def register(seed,mode,tag,p,details):
        metric=measure(yval,p)
        all_metrics.append({"seed":seed,"representation":mode,"model":tag,**metric,**details})
        all_rows.append({"seed":seed,"representation":mode,"model":tag,"inputs":INPUTS[tag],"readout_parameters":PARAMS[tag],
                        **{k:metric[k] for k in ("roc_auc","pr_auc","average_precision","log_loss","brier","predicted_positive_fraction")},
                         "f1_fixed":metric["fixed"]["f1"],"f1_selected":metric["selected"]["f1"],
                         "precision_selected":metric["selected"]["precision"],"recall_selected":metric["selected"]["recall"],
                         "balanced_accuracy_selected":metric["selected"]["balanced_accuracy"],
                         "threshold":metric["selected"]["threshold"],"fit_seconds":details["fit_seconds"],"inference_seconds":details["inference_seconds"]})
        return metric
    for (seed,mode),fr in features.items():
        ad=OUT/f"seed_{seed}"
        diags[f"{seed}_{mode}"]={k:diagnostics(v,data[k]["y"]) for k,v in fr.items()}
        pred=pd.DataFrame(identity)
        for tag,sl in (("M1",slice(0,1)),("M2",slice(0,1)),("M3",slice(1,9)),("M4",slice(1,19))):
            if tag=="M1":
                tick=perf_counter(); p=probs(fr["val"][:,0]); infer=perf_counter()-tick
                info={"fit_seconds":0.,"inference_seconds":infer,"iterations":[],"coefficient":[],"intercept":0.,"convergence_warnings":[]}
            else:
                p,info=fit_head(tag,fr["train"][:,sl],ytr,fr["val"][:,sl],ad/f"{mode}_{tag}.joblib",M_NAMES[sl])
            m=register(seed,mode,tag,p,info)
            pred[tag+"_p"]=p; pred[tag+"_selected"]=p>=m["selected"]["threshold"]; pred[tag+"_fixed"]=p>=.5
        pred.to_csv(ad/f"{mode}_predictions.csv",index=False,mode="x")
    e.atomic_json(OUT/"observable_diagnostics.json",diags)

    # EXP-002 uses X directly. For C5, retrieve literal unstandardized Region8
    # vectors by verified patch ID; build raw products then scale jointly on train.
    x={k:d["X"].astype(float) for k,d in data.items()}
    manifest=read(B.BENCH/"manifest.json")
    raw={}
    for k,d in data.items():
        path=manifest["inputs_and_selected_outputs"][k]["path"]
        table=pd.read_parquet(path,columns=["patch_id","scene_id","y","region8"]).set_index("patch_id")
        assert table.index.is_unique
        rows=table.loc[d["patch_id"]]
        np.testing.assert_array_equal(rows.y,d["y"]); np.testing.assert_array_equal(rows.scene_id,d["scene_id"])
        raw[k]=design(np.stack(rows.region8).astype(float),True)
    scaler=StandardScaler().fit(raw["train"])
    with (OUT/"C5_train_scaler.joblib").open("xb") as out: joblib.dump(scaler,out)
    pred=pd.DataFrame(identity)
    for tag in ("C1","C2","C3","C4","C5"):
        def values(k):
            if tag=="C5": return scaler.transform(raw[k])
            z=x[k] if tag in ("C1","C2") else np.cos(.25*x[k])
            return design(z,tag in ("C2","C4"))
        names=[f"x{i}" for i in Q] if tag in ("C1","C2","C5") else [f"z{i}" for i in Q]
        if tag in ("C2","C4","C5"): names += [f"product_{a}_{b}" for a,b in EDGES]
        p,info=fit_head(tag,values("train"),ytr,values("val"),OUT/f"{tag}.joblib",names)
        m=register(None,"classical",tag,p,info)
        pred[tag+"_p"]=p; pred[tag+"_selected"]=p>=m["selected"]["threshold"]; pred[tag+"_fixed"]=p>=.5
    pred.to_csv(OUT/"classical_predictions.csv",index=False,mode="x")
    e.atomic_json(OUT/"metrics.json",all_metrics)
    frame=pd.DataFrame(all_rows)
    frame.to_csv(OUT/"consolidated.csv",index=False,mode="x")
    fields=("roc_auc","log_loss")
    quantum=frame[frame.representation!="classical"].set_index(["representation","model","seed"]).sort_index()
    contrasts={}
    for a,b in (("M2","M1"),("M3","M2"),("M4","M3"),("M4","M1")):
        contrasts[f"{a}_vs_{b}"]={k:paired(quantum.loc[("trained",a),k]-quantum.loc[("trained",b),k]) for k in fields}
    ordered=sorted(contrasts,key=lambda k:contrasts[k]["roc_auc"]["exploratory_two_sided_sign_flip_p"])
    last=0.
    for i,key in enumerate(ordered):
        r=contrasts[key]["roc_auc"]
        last=max(last,min(1.,(4-i)*r["exploratory_two_sided_sign_flip_p"]))
        r["holm_p"]=last
    train_cmp={m:{k:paired(quantum.loc[("trained",m),k]-quantum.loc[("untrained",m),k]) for k in fields} for m in ("M1","M2","M3","M4")}
    deltas=[]
    for (a,b) in (("M2","M1"),("M3","M2"),("M4","M3"),("M4","M1")):
        for seed in SEEDS:
            deltas.append({"comparison":f"{a}_vs_{b}","seed":int(seed),**{k:float(quantum.loc[("trained",a,seed),k]-quantum.loc[("trained",b,seed),k]) for k in fields}})
    pd.DataFrame(deltas).to_csv(OUT/"paired_seeds.csv",index=False,mode="x")
    e.atomic_json(OUT/"paired.json",{"readouts":contrasts,"trained_minus_untrained":train_cmp,"individual":deltas})
    print(frame.groupby(["representation","model"])[["roc_auc","pr_auc","log_loss","brier"]].mean().to_string())

if __name__=="__main__": main()
