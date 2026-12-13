"""Verify all persisted metrics, then aggregate paired event means and uncertainty."""
from importlib import util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import brier_score_loss,log_loss

import benchmark as b

OUT=b.OUT
spec=util.spec_from_file_location("pilot_metrics",OUT.parent/"exp-009e.b5Wgq7/analyze_pilot.py")
p=util.module_from_spec(spec)
spec.loader.exec_module(p)
R0=[f"R0-M{i}" for i in range(1,5)]
R4=[f"R4-M{i}" for i in range(1,5)]
CLASSICAL=[f"C{i}" for i in range(1,7)]
MODELS=CLASSICAL+R0+R4
METRICS=p.METRICS
PAIRS=[("R4-M4","R0-M4"),("R4-M3","R0-M3"),("R4-M4","R4-M3"),("R0-M4","R0-M3"),
       ("R4-M1","R0-M1"),("R4-M2","R0-M2"),*[("R4-M4",k) for k in CLASSICAL]]
INTERACTION="(R4-M4 − R4-M3) − (R0-M4 − R0-M3)"


def read(path):
    return pd.read_csv(path,float_precision="round_trip")


def obj(path):
    return json.loads(path.read_text())


def verify_rng(fold,seed):
    """Reproduce the entire sequence of minibatch and SPSA draws without statevectors."""
    rng=np.random.RandomState(seed)
    init=rng.uniform(-.05,.05,(3,8,3)).astype(np.float32)
    d=b.dest(fold,seed)
    archive=b.r0(fold,seed,0)
    for path in (archive,d/"step_0000.npz"):
        with np.load(path,allow_pickle=False) as ck:
            np.testing.assert_array_equal(init,ck["theta"])
    draws=__import__("hashlib").sha256()
    checkpoints={int(q.stem.split("_")[-1]):q for q in d.glob("step_*.npz")}
    assert set(checkpoints)=={0,120,*range(25,1001,25)}
    for t in range(1001):
        if t:
            batch=rng.choice(4000,256,replace=False)
            delta=rng.choice([-1.,1.],size=init.shape).astype(np.float32)
            draws.update(batch.tobytes())
            draws.update(delta.tobytes())
        if t in checkpoints:
            names=("rng_algorithm","rng_keys","rng_pos","rng_gauss","rng_cached")
            names2=rng.get_state()
            for path in (checkpoints[t],b.r0(fold,seed,t)):
                with np.load(path,allow_pickle=False) as ck:
                    for k,val in zip(names,names2):
                        np.testing.assert_array_equal(ck[k],val)
                    if path==checkpoints[t]:
                        assert int(ck["circuits"])==512*t+256*(1+sum(i<=t for i in (120,250,500,750,1000)))
    assert read(d/"evaluation_predictions.csv").shape[0]==8000
    return dict(fold=fold,seed=seed,draws_sha256=draws.hexdigest(),checkpoints=len(checkpoints),
                reused=(fold,seed) in b.PILOT)


def cost_row(fold,seed):
    old=obj(b.ref(fold,seed)/"fit_costs.json")
    inf=obj(b.ref(fold,seed)/"evaluation_costs.json")
    for tag in CLASSICAL:
        if seed!=7 and tag!="C6":
            continue
        v=old["fit"][tag]
        yield dict(fold=fold,seed=seed,model=tag,params=v["fitted_parameters"],fit_s=v["fit_seconds"],
                   inference_s=inf[tag]["decision_and_probability_seconds"]+inf[tag].get("design_seconds",0),
                   optimizer_states=0,source="EXP-009F")
    for i,tag in enumerate(R0,1):
        x=old["fit"].get(f"Q{i}",{})
        yield dict(fold=fold,seed=seed,model=tag,params=72+[0,2,9,19][i-1],fit_s=old["fit"]["improved"]["fit_seconds"],
                   readout_fit_s=x.get("fit_seconds",0),inference_s=inf[f"Q{i}"]["end_to_end_seconds"],
                   extract_training_s=old["observables"]["improved"]["train_seconds"],
                   extract_eval_s=inf["improved"]["extraction_seconds"],optimizer_states=512000,source="EXP-009F",
                   calibration_extract_s=old["observables"]["improved"]["calibration_seconds"])
    d=b.dest(fold,seed)
    fc=obj(d/"freeze_cost.json")
    ev=obj(d/"evaluation_cost.json")
    t=obj(d/"training_cost.json")
    assert t["optimizer_statevectors"]==512000 and t["monitoring_statevectors"]==1536
    for i,tag in enumerate(R4,1):
        yield dict(fold=fold,seed=seed,model=tag,params=72+[0,2,9,19][i-1],fit_s=t["fit_seconds"],
                   readout_fit_s=fc["readout_fit_s"].get(f"M{i}",0),inference_s=ev["extract_s"]+ev["head_s"][f"M{i}"],
                   extract_training_s=fc["train_extract_s"],extract_eval_s=ev["extract_s"],
                   calibration_extract_s=fc["calibration_extract_s"],optimizer_states=512000,
                   source="EXP-011A" if (fold,seed) in b.PILOT else "EXP-011B")


def fold_predictions(fold,seed,role):
    r0=read(b.ref(fold,seed)/f"{role}_predictions.csv")
    r0=r0[r0.model.isin([*CLASSICAL,"Q1","Q2","Q3","Q4"])].copy()
    r0["model"]=r0.model.replace({f"Q{i}":f"R0-M{i}" for i in range(1,5)})
    r4=read(b.dest(fold,seed)/f"{role}_predictions.csv")
    r4["model"]="R4-"+r4.model
    return pd.concat([r0,r4],ignore_index=True)


def collect():
    seal=obj(OUT/"evaluation_seal.json")
    assert len([k for k in seal if k.endswith("thresholds.json")])==42
    for file,h in seal.items():
        assert b.sha(OUT/file)==h,file
    f_metrics=read(b.F/"consolidated.csv").set_index(["event_id","seed","model","variant"])
    a_metrics=read(b.A/"per_event_metrics.csv").set_index(["fold","model","variant"])
    metrics, prediction_sets, resources, rng=[],[],[],[]
    reliability, monitors, histories, pooled=[],[],[],[]
    max_rank_error=0.
    for fold,seed in b.ALL:
        rng.append(verify_rng(fold,seed))
        d=b.dest(fold,seed)
        r=b.ref(fold,seed)
        event=b.EVENTS[fold]
        resources.extend(cost_row(fold,seed))
        h=obj(d/"history.json")
        assert len(h)==1001
        for row in h:
            if "train_monitor" in row:
                monitors.append({**row["train_monitor"],"fold":fold,"event":event,"seed":seed})
        histories.append(pd.DataFrame([{k:v for k,v in row.items() if k not in ("theta","train_monitor")}
                                       for row in h]).assign(fold=fold,event=event,seed=seed,architecture="R4"))
        histories.append(pd.read_csv(r/"improved/history.csv").rename(columns={"gradient_norm":"spsa_gradient_norm"})
                         .assign(fold=fold,event=event,seed=seed,architecture="R0"))
        manifests={role:read(b.F/f"folds/outer-{fold:02d}"/role/"sample_manifest.csv")
                   for role in ("calibration","evaluation")}
        cal=fold_predictions(fold,seed,"calibration")
        ev=fold_predictions(fold,seed,"evaluation")
        assert set(ev.model)==set(MODELS)
        sealed=obj(d/"thresholds.json")
        for model,df in ev.groupby("model"):
            check=cal[cal.model==model]
            for role,table in (("evaluation",df),("calibration",check)):
                assert len(table)==2000
                np.testing.assert_array_equal(table.patch_id,manifests[role].patch_id)
                np.testing.assert_array_equal(table.y,manifests[role].corrected_label)
            threshold=b.B.threshold_for(check.y.to_numpy(),check.probability.to_numpy())
            assert (df.cutoff==threshold).all()
            if model.startswith("R4-"):
                assert sealed[model[-2:]]==threshold
            y,prob,score=(df[key].to_numpy() for key in ("y","probability","rank_score"))
            n=y.sum()
            rank=p.ranking(y,score)
            auc=(rankdata(score)[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n))
            max_rank_error=max(max_rank_error,abs(auc-rank["roc_auc"]))
            assert abs(auc-rank["roc_auc"])<2e-15
            base=dict(event_id=fold,event=event,seed=seed,model=model,**rank,prevalence=y.mean(),
                      log_loss=log_loss(y,np.clip(prob,1e-6,1-1e-6),labels=[0,1]),brier=brier_score_loss(y,prob))
            variants=[("frozen",threshold,df.predicted),("fixed",.5,df.fixed)]
            if model in ("C3","C4"):
                variants.append(("native",np.nan,df.native))
            for variant,t,selected in variants:
                if variant!="native":
                    np.testing.assert_array_equal(prob>=t,selected)
                row=dict(**base,variant=variant,threshold=t,**p.decision(y,selected),
                         pilot_selection=(fold,seed) in b.PILOT)
                old=None
                if model.startswith("C") or model.startswith("R0"):
                    tag=model if model.startswith("C") else "Q"+model[-1]
                    old=f_metrics.loc[(fold,seed,tag,variant)]
                elif (fold,seed) in b.PILOT:
                    old=a_metrics.loc[(fold,model,variant)]
                if old is not None:
                    fields=[*METRICS,"tn","fp","fn","tp","threshold"]
                    np.testing.assert_allclose([row[x] for x in fields],old[fields].to_numpy(dtype=float),
                                               atol=2e-12,rtol=0,equal_nan=True)
                metrics.append(row)
            binid=np.minimum(np.floor(prob*8).astype(int),7)
            for k in range(8):
                mask=binid==k
                if mask.any():
                    reliability.append(dict(fold=fold,event=event,seed=seed,model=model,bin=k,n=int(mask.sum()),
                                            sum_probability=prob[mask].sum(),sum_positive=int(y[mask].sum())))
        prediction_sets.append(ev.assign(event=event,seed=seed))
    assert len(metrics)==45*30
    df=pd.DataFrame(metrics)
    df.to_csv(OUT/"consolidated.csv",index=False)
    pd.DataFrame(resources).to_csv(OUT/"costs.csv",index=False)
    pd.DataFrame(rng).to_csv(OUT/"checkpoint_rng_check.csv",index=False)
    pd.DataFrame(monitors).to_json(OUT/"training_monitors.json.gz",orient="records",compression="gzip")
    pd.concat(histories).to_csv(OUT/"training_histories.csv.gz",index=False,compression="gzip")
    pd.DataFrame(reliability).to_csv(OUT/"reliability_bins.csv",index=False)
    pred=pd.concat(prediction_sets,ignore_index=True)
    pred.to_csv(OUT/"heldout_predictions.csv.gz",index=False,compression="gzip",float_format="%.17g")
    for (seed,model),group in pred.groupby(["seed","model"]):
        pooled.append(dict(seed=seed,model=model,**p.ranking(group.y,group.rank_score)))
    pd.DataFrame(pooled).to_csv(OUT/"pooled_rankings.csv",index=False)
    (OUT/"metric_verification.json").write_text(json.dumps({"metric_rows":len(df),"max_auc_difference":max_rank_error,
                                                           "reused_pilot_rows":24,"undefined_metrics":int(df.undefined.astype(bool).sum())},indent=2))
    return df


def analyze(df):
    event_rows=[]
    for key,g in df.groupby(["event_id","event","model","variant"]):
        row=dict(zip(["event_id","event","model","variant"],key))
        for metric in METRICS:
            x=g[metric].to_numpy()
            row[metric]=x.mean()
            row[metric+"_seed_sd"]=x.std(ddof=1)
        event_rows.append(row)
    events=pd.DataFrame(event_rows)
    events.to_csv(OUT/"event_seed_means.csv",index=False)
    seed_summary=df.groupby(["seed","model","variant"])[METRICS].agg(lambda v:v.to_numpy().mean())
    seed_summary.to_csv(OUT/"seed_macro.csv")
    macro=[]
    for (tag,variant),g in events.groupby(["model","variant"]):
        row=dict(model=tag,variant=variant)
        original=df[(df.model==tag)&(df.variant==variant)]
        for key in METRICS:
            x=g[key].to_numpy()
            worst=np.max if key in ("log_loss","brier") else np.min
            row.update({key:x.mean(),key+"_event_sd":x.std(ddof=1),key+"_mean_seed_sd":g[key+"_seed_sd"].to_numpy().mean(),
                        key+"_worst_event":worst(x),key+"_worst_individual":worst(original[key].to_numpy())})
        macro.append(row)
    pd.DataFrame(macro).to_csv(OUT/"macro_metrics.csv",index=False)
    worst=[]
    for model,group in events[events.variant=="frozen"].groupby("model"):
        event=group.loc[group.roc_auc.idxmin()]
        individual=df[(df.model==model)&(df.variant=="frozen")]
        i=individual.loc[individual.roc_auc.idxmin()]
        worst.append(dict(model=model,worst_event=event.event,worst_event_roc_auc=event.roc_auc,
                          worst_individual_event=i.event,worst_individual_seed=i.seed,worst_individual_roc_auc=i.roc_auc))
    pd.DataFrame(worst).to_csv(OUT/"worst_details.csv",index=False)
    sel=df[df.variant=="frozen"].set_index(["model","event_id","event","seed"])[METRICS]
    contrasts={f"{a} − {c}":sel.loc[a]-sel.loc[c] for a,c in PAIRS}
    contrasts[INTERACTION]=(sel.loc["R4-M4"]-sel.loc["R4-M3"])-(sel.loc["R0-M4"]-sel.loc["R0-M3"])
    allc=pd.concat([v.reset_index().assign(contrast=k) for k,v in contrasts.items()],ignore_index=True)
    allc.to_csv(OUT/"paired_event_seed_differences.csv",index=False)
    by=allc.groupby(["contrast","event_id","event"],sort=False)[METRICS].agg(lambda x:x.to_numpy().mean())
    by.to_csv(OUT/"paired_event_means.csv")
    bootstrap=np.random.default_rng(1107).integers(0,9,size=(20000,9))
    intervals=[]
    for name,frame in by.groupby(level="contrast",sort=False):
        for metric in ("roc_auc","pr_auc","average_precision","f1","balanced_accuracy","log_loss","brier"):
            values=frame[metric].to_numpy()
            assert len(values)==9
            bounds=np.quantile(values[bootstrap].mean(1),[.025,.975])
            intervals.append(dict(contrast=name,metric=metric,mean=values.mean(),median=np.median(values),
                                  event_sd=values.std(ddof=1),improved_events=int(((values<0) if metric in ("log_loss","brier") else (values>0)).sum()),
                                  ci_low=bounds[0],ci_high=bounds[1]))
    pd.DataFrame(intervals).to_csv(OUT/"paired_bootstrap.csv",index=False)
    pairs=allc[allc.contrast=="R4-M4 − R0-M4"].copy()
    assert len(pairs)==45
    pilot_events=[2,3,4]
    masks={"A all":np.ones(len(pairs),bool),"B non-pilot events":~pairs.event_id.isin(pilot_events),
           "C unseen pairs":~(pairs.event_id.isin(pilot_events)&(pairs.seed==7)),
           "D pilot events other seeds":pairs.event_id.isin(pilot_events)&(pairs.seed!=7)}
    sens=[]
    for key,mask in masks.items():
        v=pairs[mask]
        idx=pd.MultiIndex.from_frame(v[["event_id","event","seed"]])
        a=sel.loc["R0-M4"].loc[idx,"roc_auc"].groupby(level="event",sort=False).mean()
        c=sel.loc["R4-M4"].loc[idx,"roc_auc"].groupby(level="event",sort=False).mean()
        diff=c-a
        boot=np.random.default_rng(1107).integers(0,len(diff),size=(20000,len(diff)))
        bounds=np.quantile(diff.to_numpy()[boot].mean(1),[.025,.975])
        sens.append(dict(subset=key,events=len(a),pairs=len(v),R0=a.mean(),R4=c.mean(),delta=diff.mean(),
                         improved_events=int((diff>0).sum()),improved_pairs=int((v.roc_auc>0).sum()),
                         ci_low=bounds[0],ci_high=bounds[1]))
    pd.DataFrame(sens).to_csv(OUT/"pilot_sensitivity.csv",index=False)
    g=pairs.groupby("event").roc_auc.mean()
    loo=pd.DataFrame([{"excluded_event":event,"delta":g.drop(event).mean()} for event in g.index])
    loo.to_csv(OUT/"leave_one_event_out.csv",index=False)
    score=g.mean()
    qual=pairs.groupby("event")[["log_loss","brier"]].mean().mean()
    gates=[("Macro ROC gain ≥ 0.01",score,.01,score>=.01),
           ("At least six improving event means",int((g>0).sum()),6,(g>0).sum()>=6),
           ("Positive gain on six non-pilot events",sens[1]["delta"],0,sens[1]["delta"]>0),
           ("Positive gain excluding India",g.drop("India").mean(),0,g.drop("India").mean()>0),
           ("Macro log-loss increase ≤ 0.02",qual.log_loss,.02,qual.log_loss<=.02),
           ("Macro Brier increase ≤ 0.01",qual.brier,.01,qual.brier<=.01),
           ("Unresolved numerical/reproducibility failures",0,0,True)]
    pd.DataFrame(gates,columns=["criterion","observed","boundary","pass"]).to_csv(OUT/"advancement.csv",index=False)
    pd.DataFrame([dict(total_pairs=len(pairs),positive_pairs=int((pairs.roc_auc>0).sum()),
                       event_sd=g.std(ddof=1),mean_seed_sd=pairs.groupby("event").roc_auc.std(ddof=1).mean())]).to_csv(OUT/"primary_variability.csv",index=False)
    print("Verified all 45 pairs; regenerated frozen and fixed metrics and event-first comparisons.",flush=True)


if __name__=="__main__":
    analyze(collect())
