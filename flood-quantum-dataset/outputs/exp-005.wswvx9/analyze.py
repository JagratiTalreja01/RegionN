"""Verify and summarize EXP-005. All evaluations use the fixed validation set."""
import hashlib
import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import f1_score, log_loss, roc_auc_score

OUT = Path(__file__).resolve().parent
SEEDS = [7, 0, 42, 21, 123]
ARMS = ["legacy", "aligned"]
OUTCOMES = ["roc_auc", "log_loss", "pr_auc", "f1"]

def dump(name, value):
    with (OUT / name).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")

def hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def summarize(d):
    d = np.asarray(d, dtype=np.float64)
    estimate = d.mean()
    sd = d.std(ddof=1)
    width = t.ppf(.975, len(d)-1)*sd/np.sqrt(len(d))
    star = np.array([np.mean(d*signs) for signs in itertools.product([-1, 1], repeat=len(d))])
    p = np.mean(np.abs(star) >= abs(estimate)-1e-15)
    return {"mean": float(estimate), "median": float(np.median(d)),
            "sd": float(sd), "min": float(d.min()), "max": float(d.max()),
            "above_zero": int(np.sum(d>0)), "below_zero": int(np.sum(d<0)),
            "ties": int(np.sum(d==0)), "exploratory_95pct_paired_t_interval": [float(estimate-width),float(estimate+width)],
            "exact_two_sided_sign_flip_p": float(p), "sign_flips": len(star)}

def main():
    rows, histories, checks = [], [], {}
    reference = json.loads((OUT/"seed_7/legacy/configuration.json").read_text())
    setting_keys = ["benchmark_sha256","branch","source_commit","architecture","circuits",
                    "environment","imported_source_sha256","steps","batch_size","a","c",
                    "validation_interval","primary","secondary","test_dataset_access"]
    for path,expected in {**reference["benchmark_sha256"],**reference["imported_source_sha256"]}.items():
        assert hash_file(path)==expected
    canonical_index = pd.read_csv(OUT/"seed_7/legacy/val_predictions.csv")[["sample_order","patch_id","scene_id","y"]]
    for seed in SEEDS:
        root = OUT / f"seed_{seed}"
        paired = {}
        for arm in ARMS:
            path = root / arm
            cfg = json.loads((path/"configuration.json").read_text())
            assert all(cfg[k]==reference[k] for k in setting_keys)
            assert cfg["seed"]==seed and cfg["arm"]==arm
            source = root/"source_run_spatial.py" if seed==7 else OUT/"run_seed.py"
            assert hash_file(source)==cfg["runner_sha256"]
            hist = pd.read_csv(path/"history.csv")
            valid = hist.dropna(subset=["validation_auc"])
            assert hist.step.tolist()==list(range(121))
            assert valid.step.tolist()==list(range(0,121,10))
            assert hist.circuits.iloc[-1]==87440
            assert len(list((path/"checkpoints").glob("*.npy")))==13
            initial = np.load(path/"initial_theta.npy",allow_pickle=False)
            np.testing.assert_array_equal(initial,np.load(path/"checkpoints/theta_000.npy",allow_pickle=False))
            final = np.load(path/"final_theta.npy",allow_pickle=False)
            np.testing.assert_array_equal(final,np.load(path/"checkpoints/theta_120.npy",allow_pickle=False))
            assert initial.shape==final.shape==(3,8,3)
            with np.load(path/"rng_trace.npz",allow_pickle=False) as f:
                traces = dict(f)
            assert traces["minibatch_indices"].shape==(120,256)
            assert traces["perturbation_signs"].shape==(120,3,8,3)
            paired[arm] = (initial,traces,hist[["a_t","c_t"]].to_numpy())
            m = json.loads((path/"metrics.json").read_text())
            pred = pd.read_csv(path/"val_predictions.csv")
            pd.testing.assert_frame_equal(canonical_index,pred[canonical_index.columns])
            p = pred.probability.to_numpy(dtype=np.float32)
            y = pred.y.to_numpy()
            np.testing.assert_array_equal(pred.selected,p>=m["final"]["selected"]["threshold"])
            assert roc_auc_score(y,p)==m["final"]["probability"]["roc_auc"]
            assert f1_score(y,pred.selected)==m["final"]["selected"]["f1"]
            assert np.isclose(log_loss(y,np.clip(p,1e-6,1-1e-6),labels=[0,1]),m["final"]["log_loss"],atol=1e-12,rtol=0)
            resource=(root/f"{arm}_resources.txt").read_text()
            assert "Exit status: 0" in resource
            first,last=m["initial"],m["final"]
            best=m["best"]
            middle=valid.loc[valid.step==100].iloc[0]
            metrics={"seed":seed,"arm":arm,"archived_exp004":seed==7,
                     "initial_roc_auc":first["probability"]["roc_auc"],"initial_log_loss":first["log_loss"],
                     "roc_auc":last["probability"]["roc_auc"],"log_loss":last["log_loss"],
                     "pr_auc":last["probability"]["pr_auc"],
                     **{k:last["selected"][k] for k in ("threshold","f1","balanced_accuracy","precision","recall")},
                     "predicted_positive_fraction":float(pred.selected.mean()),
                     "fixed_predicted_positive_fraction":float(pred.fixed.mean()),
                     "auc_gain_from_initial":last["probability"]["roc_auc"]-first["probability"]["roc_auc"],
                     "loss_reduction_from_initial":first["log_loss"]-last["log_loss"],
                     "auc_gain_100_120":last["probability"]["roc_auc"]-middle.validation_auc,
                     "loss_reduction_100_120":middle.validation_loss-last["log_loss"],
                     "best_auc":best["probability"]["roc_auc"],"best_step":best["step"],
                     "spsa_seconds":m["optimizer_seconds"],"training_with_monitoring_seconds":m["training_wall_seconds"],
                     "final_inference_seconds":last["inference_seconds"],"circuits":m["circuit_evaluations"]["total"],
                     "peak_rss_kib":int(re.search(r"Maximum resident set size \(kbytes\): (\d+)",resource).group(1)),
                     "logical_depth":m["logical_depth"],"final_parameter_norm":float(hist.parameter_norm.iloc[-1]),
                     "final_parameter_displacement":float(hist.parameter_displacement.iloc[-1]),
                     "gradient_median_first10":float(hist.loc[hist.step.between(1,10),"gradient_norm"].median()),
                     "gradient_median_last10":float(hist.loc[hist.step.between(111,120),"gradient_norm"].median()),
                     "batch_loss_mean_first10":float(hist.loc[hist.step.between(1,10),"batch_loss"].mean()),
                     "batch_loss_mean_last10":float(hist.loc[hist.step.between(111,120),"batch_loss"].mean())}
            rows.append(metrics)
            histories.append(hist.assign(seed=seed,arm=arm))
        l,a=(paired[arm] for arm in ARMS)
        np.testing.assert_array_equal(l[0],a[0])
        np.testing.assert_array_equal(l[2],a[2])
        for key in l[1]:
            np.testing.assert_array_equal(l[1][key],a[1][key])
        checks[str(seed)]={"initial_angles_sha256":hash_file(root/"legacy/initial_theta.npy"),
                           "minibatch_indices_sha256":hashlib.sha256(l[1]["minibatch_indices"].tobytes()).hexdigest(),
                           "perturbation_signs_sha256":hashlib.sha256(l[1]["perturbation_signs"].tobytes()).hexdigest(),
                           "matched_draws":120,"schedule_equal":True,"budget_equal":True}
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/"run_results.csv",index=False,mode="x")
    pd.concat(histories,ignore_index=True).to_csv(OUT/"all_histories.csv",index=False,mode="x")
    arms = {key:frame.loc[frame.arm==key].set_index("seed").loc[SEEDS] for key in ARMS}
    deltas = arms["aligned"][OUTCOMES]-arms["legacy"][OUTCOMES]
    combined = pd.concat([arms[k].drop(columns=["arm"]).add_prefix(k+"_") for k in ARMS] +
                         [deltas.add_prefix("delta_")],axis=1)
    combined.to_csv(OUT/"paired_results.csv",mode="x")
    numeric=[c for c in frame.select_dtypes(include="number") if c!="seed"]
    per_arm={k:{col:{"mean":float(d[col].mean()),"sd":float(d[col].std(ddof=1))}
                for col in numeric} for k,d in arms.items()}
    paired={col:summarize(deltas[col]) for col in OUTCOMES}
    dump("paired_results.json",{"seeds":SEEDS,"runs":rows,"individual_pairs":combined.reset_index().to_dict(orient="records"),
         "paired_differences":paired,"architecture_means_and_sample_sds":per_arm,"pairing_verification":checks,
         "difference":"aligned minus legacy; negative log-loss favors aligned",
         "inference":"exploratory paired Student t interval (df=4); exact two-sided sign-flip of mean difference, 32 assignments",
         "timing":"One legacy and one aligned process overlapped per seed. One seed pair at a time. Seeds 0/42/21/123 set BLAS/OpenMP caps to one; seed 7 archived from EXP-004."})
    print(json.dumps(paired,indent=2))

if __name__ == "__main__":
    main()
