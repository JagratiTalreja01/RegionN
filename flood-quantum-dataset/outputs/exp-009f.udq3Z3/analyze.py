"""Compute verified event/seed metrics, paired summaries, and diagnostics."""
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import t, wasserstein_distance
from sklearn.metrics import brier_score_loss, log_loss, precision_recall_curve

OUT = Path(__file__).resolve().parent
E = OUT.parent/"exp-009e.b5Wgq7"
D = OUT.parent/"exp-009d.Plp2nj"
CONFIG = json.loads((OUT/"config.json").read_text())
EVENTS = {int(k):v[1] for k,v in CONFIG["folds"].items()}
SEEDS=CONFIG["seeds"]
MODELS=[f"C{i}" for i in range(1,7)]+[f"Q{i}" for i in range(6)]
PAIRS=[("Q1","Q0"),("Q2","Q1"),("Q3","Q2"),("Q4","Q3"),("Q4","Q5"),
       ("Q3","C5"),("Q4","C5"),("Q3","C6"),("Q4","C6"),("Q3","C3"),("Q3","C4"),
       ("Q4","C3"),("Q4","C4")]
spec=importlib.util.spec_from_file_location("pilot_metrics",E/"analyze_pilot.py")
pilot=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)
METRICS=pilot.METRICS
OBS=["mean_Z",*[f"Z{i}" for i in range(8)],
     *[f"ZZ{a}_{b}" for a,b in CONFIG["quantum"]["observable_edges"]]]


def folder(seed, event):
    return OUT/f"seed-{seed}"/f"outer-{event:02d}"


def read_csv(path):
    return pd.read_csv(path,float_precision="round_trip")


def describe(x):
    return {"mean":float(np.mean(x)),"sd":float(np.std(x)),
            **{f"q{int(q*100):02d}":float(np.quantile(x,q)) for q in (.05,.5,.95)}}


def aggregate_then_save(metric):
    grouped=metric.groupby(["event_id","event","model","variant"],sort=False)
    event=[]
    for key,g in grouped:
        row=dict(zip(["event_id","event","model","variant"],key))
        for metric_name in METRICS:
            a=g[metric_name].to_numpy()
            row[metric_name]=a.mean()
            row[f"{metric_name}_seed_sd"]=a.std(ddof=1)
        row["underlying_independent_seed_fits"]=1 if key[2] in MODELS[:5] else 5
        event.append(row)
    event=pd.DataFrame(event)
    event.to_csv(OUT/"event_seed_means.csv",index=False)
    macro=[]
    for (model,variant),g in event.groupby(["model","variant"]):
        row=dict(model=model,variant=variant)
        individual=metric[(metric.model==model)&(metric.variant==variant)]
        for key in METRICS:
            values=g[key].to_numpy()
            worst=np.max if key in ("log_loss","brier") else np.min
            row.update({key:values.mean(),f"{key}_event_sd":values.std(ddof=1),
                        f"{key}_mean_seed_sd":g[f"{key}_seed_sd"].to_numpy().mean(),
                        f"{key}_worst_event":worst(values),
                        f"{key}_worst_individual":worst(individual[key].to_numpy())})
        macro.append(row)
    pd.DataFrame(macro).to_csv(OUT/"macro_metrics.csv",index=False)
    seed_macro=metric.groupby(["seed","model","variant"])[METRICS].agg(lambda x:x.to_numpy().mean())
    seed_macro.to_csv(OUT/"seed_macro.csv")
    frozen=event[event.variant=="frozen"].set_index(["model","event"])
    paired=[]
    intervals=[]
    for a,b in PAIRS:
        for key in ("roc_auc","pr_auc","f1","log_loss","balanced_accuracy","brier"):
            delta=frozen.loc[a,key]-frozen.loc[b,key]
            for name,value in delta.items():
                paired.append(dict(comparison=f"{a} − {b}",metric=key,event=name,delta=value))
            arr=delta.to_numpy()
            width=t.ppf(.975,len(arr)-1)*arr.std(ddof=1)/np.sqrt(len(arr))
            orientation=-1 if key in ("log_loss","brier") else 1
            intervals.append(dict(comparison=f"{a} − {b}",metric=key,mean=arr.mean(),median=np.median(arr),
                                  improved=int(np.sum(orientation*arr>1e-12)),ties=int(np.sum(abs(arr)<=1e-12)),
                                  ci_low=arr.mean()-width,ci_high=arr.mean()+width,
                                  method="Exploratory paired event t interval; overlapping fit cohorts. No p-values."))
    pd.DataFrame(paired).to_csv(OUT/"paired_event_differences.csv",index=False)
    pd.DataFrame(intervals).to_csv(OUT/"paired_uncertainty.csv",index=False)


def metrics_and_diagnostics():
    seal=json.loads((OUT/"evaluation_release.json").read_text())
    assert len([p for p in seal["artifacts"] if p.endswith("/thresholds.json")])==45
    roles, metrics, costs, prediction_pool, calibration_bins = [], [], [], [], []
    feature, sensor, observables, confidence, coefficients, histories = [], [], [], [], [], []
    corrected=pd.read_parquet(D/"dataset-v1/manifest.parquet").set_index("patch_id")
    archived=read_csv(E/"per_event_metrics.csv")
    pilot_checks=[]
    for event,name in EVENTS.items():
        source=OUT/f"folds/outer-{event:02d}"
        arrays={}
        role_labels={}
        manifests={}
        for role in ("train","calibration","evaluation"):
            manifest=read_csv(source/role/"sample_manifest.csv")
            manifests[role]=manifest
            arrays[role]=np.load(source/role/"X.npy",allow_pickle=False)
            y=np.load(source/role/"y.npy",allow_pickle=False)
            role_labels[role]=y
            np.testing.assert_array_equal(y,manifest.corrected_label)
            roles.append(dict(event_id=event,event=name,role=role,n=len(y),positives=int(y.sum()),prevalence=y.mean()))
            for band in ("optical_invalid_fraction","sar_invalid_fraction","minimum_regional_coverage"):
                a=corrected.loc[manifest.patch_id,band].to_numpy()
                sensor.append(dict(event_id=event,event=name,role=role,sensor_stat=band,
                                   affected=int((a>0).sum()) if "invalid" in band else int((a<1).sum()),
                                   **describe(a)))
        for j in range(8):
            a,b=arrays["train"][:,j],arrays["evaluation"][:,j]
            feature.append(dict(event_id=event,event=name,region=j,wasserstein=wasserstein_distance(a,b),
                                **{f"train_{k}":v for k,v in describe(a).items()},
                                **{f"eval_{k}":v for k,v in describe(b).items()}))
        shared_prediction=None
        for seed in SEEDS:
            directory=folder(seed,event)
            required=("evaluation_costs.json","thresholds.json","fit_costs.json",
                      "calibration_predictions.csv","evaluation_predictions.csv")
            assert all((directory/file).is_file() for file in required)
            thresholds=json.loads((directory/"thresholds.json").read_text())
            df=read_csv(directory/"evaluation_predictions.csv")
            cal=read_csv(directory/"calibration_predictions.csv")
            assert df.groupby("model").size().eq(2000).all() and set(df.model)==set(MODELS)
            assert cal.groupby("model").size().eq(2000).all() and set(cal.model)==set(MODELS)
            for role, frame in (("evaluation",df),("calibration",cal)):
                for _,group in frame.groupby("model"):
                    np.testing.assert_array_equal(group.patch_id,manifests[role].patch_id)
                    np.testing.assert_array_equal(group.y,role_labels[role])
            df_fixed=df[df.model.isin(MODELS[:5])].reset_index(drop=True)
            if seed==7:
                shared_prediction=df_fixed
            else:
                pd.testing.assert_frame_equal(shared_prediction,df_fixed,check_exact=True)
            fit=json.loads((directory/"fit_costs.json").read_text())["fit"]
            assert fit["legacy"]["spsa_updates"]==120 and fit["improved"]["spsa_updates"]==1000
            assert fit["C6"]["epochs"]==1000 and fit["C6"]["optimizer_updates"]==16000
            mlp=joblib.load(directory/"C6.joblib")
            assert mlp.random_state==seed
            for model in MODELS[8:]:
                head=joblib.load(directory/f"{model}.joblib")
                for index,value in enumerate(head.coef_[0]):
                    coefficients.append(dict(event=name,seed=seed,model=model,coefficient_index=index,weight=value))
                coefficients.append(dict(event=name,seed=seed,model=model,coefficient_index=-1,weight=head.intercept_[0]))
            for arm in ("legacy","improved"):
                h=pd.read_csv(directory/arm/"history.csv")
                histories.append(h.assign(event=name,seed=seed,arm=arm))
            for arm in ("improved","untrained"):
                with np.load(directory/f"{arm}_fit_observables.npz",allow_pickle=False) as npz:
                    train=npz["train"]
                evaluation=np.load(directory/f"{arm}_evaluation_observables.npy",allow_pickle=False)
                assert train.shape==(4000,19) and evaluation.shape==(2000,19)
                for j,ob in enumerate(OBS):
                    a,b=train[:,j],evaluation[:,j]
                    observables.append(dict(event=name,seed=seed,representation=arm,observable=ob,
                                            wasserstein=wasserstein_distance(a,b),mean_shift=b.mean()-a.mean(),
                                            train_mean=a.mean(),eval_mean=b.mean(),train_sd=a.std(),eval_sd=b.std()))
            costs.extend(dict(record,seed=seed,fit_reused_from_pilot=seed==7 and event in (2,3,4),
                              fixed_classical_reuse=seed!=7 and record["model"] in MODELS[:5])
                         for record in pilot.cost_rows(event,name,directory))
            for model, g in df.groupby("model"):
                c=cal[cal.model==model]
                p,r,cut=precision_recall_curve(c.y,c.probability)
                f1=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],np.finfo(float).tiny)
                assert thresholds[model]==cut[np.flatnonzero(f1==f1.max())[-1]]
                y,p,s=(g[col].to_numpy() for col in ("y","probability","rank_score"))
                assert len(np.unique(y))==2 and (g.cutoff==thresholds[model]).all()
                ranking=pilot.ranking(y,s)
                row=dict(event_id=event,event=name,seed=seed,model=model,**ranking,prevalence=y.mean(),
                         log_loss=log_loss(y,np.clip(p,1e-6,1-1e-6),labels=[0,1]),brier=brier_score_loss(y,p))
                for variant,threshold,pred in [("frozen",thresholds[model],g.predicted),("fixed",.5,g.fixed),
                                               *([("native",np.nan,g.native)] if model in ("C3","C4") else [])]:
                    if variant!="native":
                        np.testing.assert_array_equal(p>=threshold,pred)
                    result=dict(**row,variant=variant,threshold=threshold,**pilot.decision(y,pred))
                    metrics.append(result)
                    if seed==7 and event in (2,3,4):
                        ref=archived[(archived.event_id==event)&(archived.model==model)&(archived.variant==variant)].iloc[0]
                        fields=[*METRICS,"tn","fp","fn","tp","threshold"]
                        np.testing.assert_allclose([result[k] for k in fields],ref[fields].to_numpy(dtype=float),
                                                   atol=2e-12,rtol=0,equal_nan=True)
                        pilot_checks.append((event,model,variant))
                binid=np.minimum(np.floor(p*8).astype(int),7)
                bias=p.mean()-y.mean()
                ece=0.
                for j in range(8):
                    mask=binid==j
                    if mask.any():
                        prob=p[mask].mean()
                        obs=y[mask].mean()
                        ece+=mask.mean()*abs(prob-obs)
                        calibration_bins.append(dict(event=name,seed=seed,model=model,bin=j,n=int(mask.sum()),
                                                     sum_probability=float(p[mask].sum()),sum_positive=int(y[mask].sum())))
                confidence.append(dict(event=name,seed=seed,model=model,probability_bias=bias,ece=ece,
                                       mean_confidence=np.maximum(p,1-p).mean(),mean_positive_probability=p[y==1].mean(),
                                       mean_negative_probability=p[y==0].mean()))
            prediction_pool.append(df.assign(seed=seed))
    metrics=pd.DataFrame(metrics)
    assert len(metrics)==45*26 and len(pilot_checks)==3*26
    metrics.to_csv(OUT/"consolidated.csv",index=False)
    aggregate_then_save(metrics)
    pool=pd.concat(prediction_pool)
    pooled=[]
    for (seed,model),g in pool.groupby(["seed","model"]):
        pooled.append(dict(seed=seed,model=model,**pilot.ranking(g.y,g.rank_score)))
    pd.DataFrame(pooled).to_csv(OUT/"pooled_rankings.csv",index=False)
    for name,table in {"role_composition":roles,"costs":costs,"feature_shift":feature,"sensor_diagnostics":sensor,
                       "observable_shift":observables,"confidence_calibration":confidence,"reliability_bins":calibration_bins,
                       "readout_coefficients":coefficients}.items():
        pd.DataFrame(table).to_csv(OUT/f"{name}.csv",index=False)
    pd.concat(histories).to_csv(OUT/"quantum_histories.csv.gz",index=False)
    pilot_rows=pd.DataFrame(pilot_checks,columns=["event_id","model","variant"])
    pilot_rows["metric_replay"]=True
    pilot_rows.to_csv(OUT/"pilot_metric_reuse_verification.csv",index=False)
    print("All 45 event/seed pairs, thresholds and decisions verified from saved artifacts.",flush=True)


if __name__=="__main__":
    metrics_and_diagnostics()
