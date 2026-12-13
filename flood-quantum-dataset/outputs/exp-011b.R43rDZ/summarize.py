"""Create final tables, probability diagnostics and nonduplicated resource accounting."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
CFG=json.loads((OUT/"config.json").read_text())
EVENTS=list(CFG["events"].values())
MODELS=[f"C{i}" for i in range(1,7)]+[f"{r}-M{i}" for r in ("R0","R4") for i in range(1,5)]
PRIMARY="R4-M4 − R0-M4"


def data(name):
    return pd.read_csv(OUT/(name+".csv"))


def obj(path):
    return json.loads(path.read_text())


def markdown(header, rows):
    print("| "+" | ".join(header)+" |")
    print("|"+"|".join(["---"]+["---:"]*(len(header)-1))+"|")
    for r in rows:
        print("| "+" | ".join(str(v) for v in r)+" |")
    print()


def resource():
    r=[]
    for seed in CFG["seeds"]:
        for fold in map(int,CFG["events"]):
            parent=OUT/f"seed-{seed}"/f"outer-{fold:02d}"
            fit=obj(parent/"training_cost.json")
            freeze=obj(parent/"freeze_cost.json")
            eval_cost=obj(parent/"evaluation_cost.json")
            assert fit["updates"]==1000 and fit["optimizer_statevectors"]==512000
            assert freeze["statevectors"]==6000 and eval_cost["statevectors"]==2000 and eval_cost["reload_statevectors"]==32
            r.append(dict(fold=fold,seed=seed,pilot=[fold,seed] in CFG["pilot_reuse"],fit_s=fit["fit_seconds"],
                          monitor_s=fit["monitor_seconds"],optimizer=fit["optimizer_statevectors"],
                          monitor=fit["monitoring_statevectors"],fit_extraction=4000,calibration_extraction=2000,
                          evaluation_extraction=2000,reload_states=32,train_extraction_s=freeze["train_extract_s"],
                          calibration_extraction_s=freeze["calibration_extract_s"],
                          evaluation_extraction_s=eval_cost["extract_s"],
                          readout_fit_s=sum(freeze["readout_fit_s"].values())))
    ledger=pd.DataFrame(r)
    ledger.to_csv(OUT/"unique_resource_ledger.csv",index=False)
    by=ledger.groupby("pilot").sum(numeric_only=True).drop(columns=["fold","seed"])
    by.to_csv(OUT/"resource_totals.csv")
    assert by.loc[False,"optimizer"]==21504000 and ledger.optimizer.sum()==23040000
    pre=obj(OUT/"preflight.json")
    diag=obj(OUT/"diagnostic_statevectors.json")
    count={"new_optimizer":int(by.loc[False,"optimizer"]),"reused_pilot_optimizer":int(by.loc[True,"optimizer"]),
           "new_fit_monitoring":int(by.loc[False,"monitor"]),"new_training_observables":int(by.loc[False,"fit_extraction"]),
           "new_calibration_observables":int(by.loc[False,"calibration_extraction"]),
           "new_evaluation_observables":int(by.loc[False,"evaluation_extraction"]),
           "new_checkpoint_reload":int(by.loc[False,"reload_states"]),
           "preflight_accelerated_including_pilot_replay":pre["accelerated_states"],
           "preflight_qiskit":pre["qiskit_states"],
           "matched_diagnostic_states":diag["matched_training_geometry_states"],
           "controlled_timing_including_warmup":diag["controlled_timing"]}
    count["total_executed"]=sum(v for k,v in count.items() if not k.startswith("reused"))
    (OUT/"statevector_ledger.json").write_text(json.dumps(count,indent=2))


def probabilities():
    d=data("consolidated").query("variant == 'frozen'")
    subset=d[d.model.isin(("R0-M4","R4-M4"))]
    b=data("reliability_bins")
    b=b[b.model.isin(("R0-M4","R4-M4"))].copy()
    b["error"]=(b.sum_probability-b.sum_positive).abs()
    rows=[]
    fields=["roc_auc","pr_auc","f1","log_loss","brier","threshold","predicted_positive_fraction"]
    for (event,model),g in subset.groupby(["event","model"]):
        p=b[(b.event==event)&(b.model==model)].sort_values(["seed","bin"])
        confidence=(p.sum_probability.sum()-p.sum_positive.sum())/p.n.sum()
        ece=p.groupby("seed").error.sum().mean()/2000
        row=dict(event=event,model=model,mean_probability_bias=confidence,
                 mean_seed_ece=ece,prevalence=g.prevalence.iloc[0])
        for key in fields:
            row[f"{key}_mean"]=g[key].mean()
            row[f"{key}_min"]=g[key].min()
            row[f"{key}_max"]=g[key].max()
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/"probability_transfer.csv",index=False)


def tables():
    macro=data("macro_metrics").query("variant == 'frozen'").set_index("model")
    event=data("event_seed_means").query("variant == 'frozen'")
    costs=data("costs")
    rows=[]
    for model in MODELS:
        c=costs[costs.model==model]
        p,q=int(c.params.min()),int(c.params.max())
        count=f"{p:,}" if p==q else f"{p:,}–{q:,}"
        r=macro.loc[model]
        fields=["roc_auc","roc_auc_event_sd","roc_auc_mean_seed_sd","pr_auc","f1","log_loss","brier","roc_auc_worst_event"]
        rows.append([model,count,*[f"{r[k]:.4f}" for k in fields],f"{c.fit_s.mean():.3f} / {c.inference_s.mean():.3f}"])
    markdown(["Model","Fitted scalars","ROC-AUC","Event SD","Seed SD","PR-AUC","F1","Log-loss","Brier","Worst event ROC","Fit / infer s"],rows)
    roc=event.pivot(index="event",columns="model",values="roc_auc").loc[EVENTS,MODELS]
    markdown(["Event",*MODELS],[[name,*[f"{v:.4f}" for v in r]] for name,r in roc.iterrows()])
    pairs=data("paired_event_seed_differences").query("contrast == @PRIMARY")
    rows=[]
    for name in EVENTS:
        g=pairs[pairs.event==name].set_index("seed").loc[CFG["seeds"]].roc_auc
        rows.append([name,*[f"{v:+.4f}" for v in g],f"{g.mean():+.4f}",int((g>0).sum())])
    markdown(["Event",*[f"Seed {s}" for s in CFG["seeds"]],"Mean ΔROC","Improved seeds"],rows)
    sens=data("pilot_sensitivity")
    markdown(["Subset","Events","Pairs","R0-M4","R4-M4","ΔROC","Exploratory 95% interval"],
             [[r.subset,r.events,r.pairs,f"{r.R0:.4f}",f"{r.R4:.4f}",f"{r.delta:+.4f}",
               f"[{r.ci_low:+.4f}, {r.ci_high:+.4f}]"] for r in sens.itertuples()])
    t=data("controlled_timing_summary")
    markdown(["Controlled operation","R0 median [IQR] ms","R4 median [IQR] ms","R4 / R0"],
             [[op,*[f"{g.loc[tag,'median']*1000:.3f} [{g.loc[tag,'q25']*1000:.3f}, {g.loc[tag,'q75']*1000:.3f}]"
                     for tag in ("R0","R4")],f"{g.loc['R4','median']/g.loc['R0','median']:.2f}×"]
              for op in ("evolution","observables","spsa") for g in [t[t.operation==op].set_index("architecture")]])
    gates=data("advancement")
    markdown(["Advancement criterion","Observed","Boundary","Result"],
             [[r.criterion,f"{r.observed:.5f}",f"{r.boundary:.5f}","Pass" if r[4] else "Fail"]
              for r in gates.itertuples()])
    effects=data("paired_bootstrap").query("metric == 'roc_auc'")
    markdown(["Contrast","Mean ΔROC","Median","Improved events","Exploratory 95% interval"],
             [[r.contrast,f"{r.mean:+.4f}",f"{r.median:+.4f}",r.improved_events,
               f"[{r.ci_low:+.4f}, {r.ci_high:+.4f}]"] for r in effects.itertuples()])


if __name__=="__main__":
    resource()
    probabilities()
    tables()
