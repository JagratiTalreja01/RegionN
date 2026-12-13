"""Independent checks and event-first summaries for EXP-012B."""
from importlib.util import spec_from_file_location,module_from_spec
import hashlib,json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata,spearmanr
from sklearn.metrics import brier_score_loss,log_loss

import run012b as r
import heads012b as h
import diagnostics012b as d
OUT=r.OUT
p,e=r.p,r.e
spec=spec_from_file_location("metric_base",OUT.parent/"exp-009e.b5Wgq7/analyze_pilot.py")
old=module_from_spec(spec);spec.loader.exec_module(old)
C=[f"C{i}" for i in range(1,7)]
MODELS=C+[f"{t}-{m}" for t in r.TAGS for m in h.HEADS]+["R4-M4"]
FIELDS=old.METRICS
PRIMARY=[("E0-M4","E1-M4"),("E0-M4","E2-M4"),("E0-M4","E0-M5")]
SECONDARY=[("E0-M3","E1-M3"),("E0-M1","E1-M1"),("E0-M2","E1-M2"),("E1-M4","E2-M4"),
           ("E1-M1","E1-M3"),("E1-M2","E1-M4"),("E1-M2","E1-M5"),
           ("E1-M4","R4-M4"),("E2-M4","R4-M4")]
SECONDARY.extend((f"{t}-{a}",f"{t}-{b}") for t in r.TAGS for a,b in
                 [("M4","M3"),("M5","M3"),("M4","M5"),("M2","M1")])
SECONDARY.extend((f"{t}-M4",c) for t in r.TAGS for c in C)
INTERACTION="Joint × entangling interaction"


def obj(path):return json.loads(path.read_text())


def prior(f,s,t):
    if (f,s) in r.PILOT:return r.prior(f,t)
    return r.dest(f,s,t)


def predictions(f,s,role):
    a=e.read(r.b.ref(f,s)/f"{role}_predictions.csv")
    output=[a[a.model.isin(C)].copy()]
    for t in r.TAGS:
        z=e.read(prior(f,s,t)/f"{role}_predictions.csv")
        if t=="E0":
            z=z[z.model.isin(h.HEADS)].copy()
        else:
            z=z[z.model.isin(h.HEADS)].copy()   # Exclude the pilot-only M6 diagnostic.
        z["model"]=t+"-"+z.model
        output.append(z)
    b=e.read(r.R4/f"seed-{s}"/f"outer-{f:02d}"/f"{role}_predictions.csv")
    b=b[b.model=="M4"].copy();b["model"]="R4-M4"
    return pd.concat([*output,b],ignore_index=True)


def rng_check(f,s,t):
    rnd=np.random.RandomState(s)
    init=rnd.uniform(-.05,.05,(3,8,3)).astype(np.float32)
    path=r.artifact(f,s,t,0)
    with np.load(path,allow_pickle=False) as z: np.testing.assert_array_equal(init,z["theta"])
    sample_hash=hashlib.sha256()
    checkpoints={0,120,*range(25,1001,25)}
    for i in range(1001):
        if i:
            sample_hash.update(rnd.choice(4000,256,replace=False).tobytes())
            sample_hash.update(rnd.choice([-1.,1.],size=init.shape).astype(np.float32).tobytes())
        if i in checkpoints:
            with np.load(r.artifact(f,s,t,i),allow_pickle=False) as ck:
                for k,v in zip(("rng_algorithm","rng_keys","rng_pos","rng_gauss","rng_cached"),rnd.get_state()):
                    np.testing.assert_array_equal(ck[k],v)
                count=512*i+(0 if t=="E0" else 256*(1+sum(j<=i for j in (120,250,500,750,1000))))
                assert int(ck["circuits"])==count
    return dict(fold=f,seed=s,architecture=t,rng_sha=sample_hash.hexdigest(),checkpoints=len(checkpoints))


def quality(f,s,t,ev,cal):
    overlap={}; order=[]
    for role,df in [("calibration",cal),("evaluation",ev)]:
        z=d.stored(f,s,t,role)
        m1=df[df.model==f"{t}-M1"].probability.to_numpy()
        m2=df[df.model==f"{t}-M2"].probability.to_numpy()
        coeff=joblib.load(h.source(f,s,t,"M2")).coef_[0,0]
        ix=np.argsort(z[:,0],kind="stable")
        changes=np.diff(z[ix,0])>0
        inversions=int(((np.diff(m2[ix])<0)&changes).sum())
        ties_split=int(((np.diff(m1[ix])==0)&(np.diff(m2[ix])!=0)).sum())
        order.append(dict(fold=f,event=r.EV[f],seed=s,architecture=t,role=role,coefficient=coeff,
                          strict_monotonic_violations=inversions if coeff>0 else None,ties_split=ties_split))
        if coeff>0:assert inversions==0
        if t=="E1":
            overlap[f"{role}_feature_error"]=float(abs(p.features(z,"M4")-p.features(z,"M5")).max())
            overlap[f"{role}_probability_error"]=float(abs(df[df.model=="E1-M4"].probability.to_numpy()-
                                                         df[df.model=="E1-M5"].probability.to_numpy()).max())
    if t=="E1":
        overlap["train_feature_error"]=float(abs(p.features(d.stored(f,s,t,"train"),"M4")-
                                               p.features(d.stored(f,s,t,"train"),"M5")).max())
        assert max(overlap.values())<2e-10 and max(v for k,v in overlap.items() if "feature" in k)<2e-12
    return dict(fold=f,seed=s,**overlap),order


def costs(f,s):
    site=r.b.ref(f,s)
    train=obj(site/"fit_costs.json");ev=obj(site/"evaluation_costs.json")
    for c in C:
        if s!=7 and c!="C6":continue
        record=train["fit"][c]
        yield dict(fold=f,seed=s,model=c,params=record["fitted_parameters"],fit_s=record["fit_seconds"],
                   inference_s=ev[c]["decision_and_probability_seconds"]+ev[c].get("design_seconds",0))
    for t in r.TAGS:
        path=prior(f,s,t)
        if t=="E0":
            old=train["fit"]["improved"]; ex=ev["improved"]["extraction_seconds"]
            head={f"M{i}":ev[f"Q{i}"]["readout_seconds"] for i in range(1,5)}
            freeze=obj(path/"freeze_cost.json")
            seconds=freeze["fit_s"].copy()
            seconds.update({f"M{i}":train["fit"][f"Q{i}"]["fit_seconds"] for i in (2,3,4)})
            head["M5"]=obj(path/"evaluation_cost.json")["head_s"]["M5"]
            tr= train["observables"]["improved"]["train_seconds"]
        else:
            old=obj(path/"training_cost.json")
            fc=obj(path/"freeze_cost.json"); ec=obj(path/"evaluation_cost.json")
            ex=ec["extract_s"]; head=ec["head_s"]; seconds=fc["fit_s"]; tr=fc["training_extract_s"]
        for i,m in enumerate(h.HEADS):
            yield dict(fold=f,seed=s,model=f"{t}-{m}",params=72+[0,2,9,19,19][i],fit_s=old["fit_seconds"],
                       head_fit_s=seconds.get(m,0),train_extract_s=tr,eval_extract_s=ex,inference_s=ex+head[m],states=512000)
    k=r.R4/f"seed-{s}"/f"outer-{f:02d}"
    train=obj(k/"training_cost.json");ev=obj(k/"evaluation_cost.json")
    yield dict(fold=f,seed=s,model="R4-M4",params=91,fit_s=train["fit_seconds"],inference_s=ev["extract_s"]+ev["head_s"]["M4"])


def collect():
    seal=obj(OUT/"evaluation_seal.json")
    for f,digest in seal.items():assert r.sha(OUT/f)==digest
    assert sum(key.endswith("thresholds.json") for key in seal)==126
    F=e.read(r.F/"consolidated.csv").set_index(["event_id","seed","model","variant"])
    A=e.read(r.A/"per_event_metrics.csv").set_index(["fold","model","variant"])
    R4=e.read(r.R4/"consolidated.csv").set_index(["event_id","seed","model","variant"])
    rows=[];file=[];resources=[];rng=[];parity=[];monotonic=[];bins=[];history=[];monitor=[]
    for f,s,_ in [x for x in r.ALL if x[-1]=="E0"]:
        event=r.EV[f]
        resources.extend(costs(f,s))
        role={k:r.load(f,k)["manifest"] for k in ("calibration","evaluation")}
        ev=predictions(f,s,"evaluation");cal=predictions(f,s,"calibration")
        assert set(ev.model)==set(MODELS)
        for t in r.TAGS:
            rng.append(rng_check(f,s,t))
            err,ordr=quality(f,s,t,ev,cal)
            monotonic.extend(ordr)
            if t=="E1":parity.append(err)
            if t=="E0":
                a=pd.read_csv(r.b.ref(f,s)/"improved/history.csv").rename(columns={"gradient_norm":"spsa_gradient_norm"})
                a["update_norm"]=a.a_t*a.spsa_gradient_norm
                history.append(a.assign(fold=f,seed=s,architecture=t,event=event))
            else:
                hist=obj(prior(f,s,t)/"history.json")
                assert len(hist)==1001
                monitor.extend({**item["train_monitor"],"fold":f,"event":event,"seed":s,"architecture":t} for item in hist if "train_monitor" in item)
                history.append(pd.DataFrame([{k:v for k,v in item.items() if k!="train_monitor"} for item in hist])
                               .assign(fold=f,event=event,seed=s,architecture=t))
        for tag,z in ev.groupby("model"):
            a=cal[cal.model==tag]
            for role_name,dataset in (("calibration",a),("evaluation",z)):
                np.testing.assert_array_equal(dataset.patch_id,role[role_name].patch_id)
                np.testing.assert_array_equal(dataset.y,role[role_name].corrected_label)
            cutoff=p.B.threshold_for(a.y.to_numpy(),a.probability.to_numpy())
            assert (z.cutoff==cutoff).all()
            y,prob,score=(z[c].to_numpy() for c in ("y","probability","rank_score"))
            rank=old.ranking(y,score);n=y.sum()
            assert abs(rank["roc_auc"]-(rankdata(score)[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n)))<2e-15
            perf=dict(event_id=f,event=event,seed=s,model=tag,**rank,prevalence=y.mean(),
                      log_loss=log_loss(y,np.clip(prob,1e-6,1-1e-6),labels=[0,1]),brier=brier_score_loss(y,prob))
            for variant,t,dec in [("frozen",cutoff,z.predicted),("fixed",.5,z.fixed)]:
                np.testing.assert_array_equal(prob>=t,dec)
                data=dict(**perf,variant=variant,threshold=t,**old.decision(y,dec))
                oldrow=None
                if tag in C:oldrow=F.loc[(f,s,tag,variant)]
                if tag.startswith("E0") and not tag.endswith("M5"):oldrow=F.loc[(f,s,"Q"+tag[-1],variant)]
                if (f,s) in r.PILOT and tag[0]=="E":oldrow=A.loc[(f,tag,variant)]
                if tag=="R4-M4":oldrow=R4.loc[(f,s,tag,variant)]
                if oldrow is not None:
                    cols=[*FIELDS,"threshold","tn","fp","fn","tp"]
                    np.testing.assert_allclose([data[k] for k in cols],oldrow[cols].to_numpy(float),rtol=0,atol=2e-12,equal_nan=True)
                rows.append(data)
            k=np.minimum((prob*8).astype(int),7)
            for i in range(8):
                q=k==i
                if q.any():bins.append(dict(event=event,fold=f,seed=s,model=tag,bin=i,n=q.sum(),prob_sum=prob[q].sum(),pos_sum=y[q].sum()))
        file.append(ev.assign(event=event,seed=s))
    assert len(rows)==1980
    df=pd.DataFrame(rows)
    for name,records in {"consolidated":df,"costs":resources,"rng_verification":rng,"e1_head_equivalence":parity,
                         "mean_z_ranking_verification":monotonic,"reliability_bins":bins}.items():
        pd.DataFrame(records).to_csv(OUT/f"{name}.csv",index=False)
    pd.concat(file).to_csv(OUT/"heldout_predictions.csv.gz",index=False,compression="gzip",float_format="%.17g")
    pd.concat(history).to_csv(OUT/"training_history.csv.gz",index=False,compression="gzip")
    pd.DataFrame(monitor).to_json(OUT/"training_monitors.json.gz",orient="records",compression="gzip")
    print("Verified 135 RNG streams, 1980 metric rows, and E1 joint/product equality.",flush=True)
    return df


def summarize(df):
    events=[]
    for ids,v in df.groupby(["event_id","event","model","variant"]):
        row=dict(zip(["event_id","event","model","variant"],ids))
        for k in FIELDS:
            a=v[k].to_numpy();row[k]=a.mean();row[k+"_seed_sd"]=a.std(ddof=1)
        events.append(row)
    event=pd.DataFrame(events);event.to_csv(OUT/"event_seed_means.csv",index=False)
    df.groupby(["seed","model","variant"])[FIELDS].agg(lambda x:x.to_numpy().mean()).to_csv(OUT/"seed_means.csv")
    macro=[];minima=[]
    for (model,variant),g in event.groupby(["model","variant"]):
        row=dict(model=model,variant=variant)
        for k in FIELDS:
            a=g[k].to_numpy()
            row.update({k:a.mean(),k+"_event_sd":a.std(ddof=1),k+"_seed_sd":g[k+"_seed_sd"].to_numpy().mean()})
        v=df[(df.model==model)&(df.variant==variant)]
        edge=g.loc[g.roc_auc.idxmin()]; singular=v.loc[v.roc_auc.idxmin()]
        row.update(worst_event_roc=edge.roc_auc,worst_individual_roc=singular.roc_auc)
        macro.append(row)
        minima.append(dict(model=model,variant=variant,event=edge.event,min_event_auc=edge.roc_auc,
                           individual_event=singular.event,individual_seed=singular.seed,min_individual_auc=singular.roc_auc))
    pd.DataFrame(macro).to_csv(OUT/"macro_metrics.csv",index=False)
    pd.DataFrame(minima).to_csv(OUT/"worst_details.csv",index=False)
    v=df[df.variant=="frozen"].set_index(["model","event_id","event","seed"])[FIELDS]
    contrasts={f"{a} − {b}":v.loc[a]-v.loc[b] for a,b in dict.fromkeys(PRIMARY+SECONDARY)}
    contrasts[INTERACTION]=(v.loc["E0-M4"]-v.loc["E0-M5"])-(v.loc["E1-M4"]-v.loc["E1-M5"])
    pairs=pd.concat([g.reset_index().assign(contrast=name) for name,g in contrasts.items()])
    pairs.to_csv(OUT/"all_paired_differences.csv",index=False)
    grouped=pairs.groupby(["contrast","event_id","event"],sort=False)[FIELDS].agg(lambda x:x.to_numpy().mean())
    grouped.to_csv(OUT/"paired_event_means.csv")
    bootstrap=[]; sensitivity=[];loo=[]
    for title,raw in pairs.groupby("contrast",sort=False):
        event_raw=grouped.loc[title]
        for name in ("roc_auc","pr_auc","f1","log_loss","brier"):
            x=event_raw[name].to_numpy()
            a=np.random.default_rng(1212).integers(0,9,size=(20000,9))
            interval=np.quantile(x[a].mean(1),[.025,.975])
            boot=dict(contrast=title,metric=name,mean=x.mean(),median=np.median(x),event_sd=x.std(ddof=1),
                      seed_sd=raw.groupby("event")[name].std(ddof=1).mean(),improved_events=int(((x<0) if name in ("log_loss","brier") else (x>0)).sum()),
                      improved_pairs=int(((raw[name]<0) if name in ("log_loss","brier") else (raw[name]>0)).sum()),
                      lower=interval[0],upper=interval[1])
            bootstrap.append(boot)
        if title not in [f"{a} − {b}" for a,b in PRIMARY]:continue
        aa,bb=title.split(" − ")
        is_pilot=raw.event_id.isin([2,3,4]); pilot_seed=raw.seed==7
        for tag,mask in [("A all",np.ones(len(raw),bool)),("B six non-pilot",~is_pilot),
                         ("C excluding exact pilot",~(is_pilot&pilot_seed)),("D pilot other seeds",is_pilot&~pilot_seed)]:
            selected=raw[mask]
            idx=pd.MultiIndex.from_frame(selected[["event_id","event","seed"]])
            x=v.loc[aa].loc[idx,"roc_auc"].groupby(level="event",sort=False).mean()
            y=v.loc[bb].loc[idx,"roc_auc"].groupby(level="event",sort=False).mean()
            z=x-y
            draws=np.random.default_rng(1212).integers(0,len(z),size=(20000,len(z)))
            lo,hi=np.quantile(z.to_numpy()[draws].mean(1),[.025,.975])
            sensitivity.append(dict(contrast=title,subset=tag,events=len(z),pairs=len(selected),first=x.mean(),
                                    second=y.mean(),delta=z.mean(),lower=lo,upper=hi))
        deltas=event_raw.roc_auc.droplevel("event_id")
        for name in deltas.index:
            loo.append(dict(contrast=title,excluded_event=name,delta=deltas.drop(name).mean()))
    pd.DataFrame(bootstrap).to_csv(OUT/"paired_bootstrap.csv",index=False)
    pd.DataFrame(sensitivity).to_csv(OUT/"pilot_sensitivity.csv",index=False)
    pd.DataFrame(loo).to_csv(OUT/"leave_one_out.csv",index=False)

    primary="E0-M4 − E1-M4"
    a=grouped.loc[primary]
    gain=-a.roc_auc.mean()
    outside=-next(x["delta"] for x in sensitivity if x["contrast"]==primary and x["subset"].startswith("B"))
    india=-next(x["delta"] for x in loo if x["contrast"]==primary and x["excluded_event"]=="India")
    wins=int((a.roc_auc<0).sum())
    ll=-a.log_loss.mean(); brier=-a.brier.mean()
    gates=[("Macro gain ≥ .01",gain,gain>=.01),("At least six event gains",wins,wins>=6),
           ("Positive six non-pilot",outside,outside>0),("Positive without India",india,india>0),
           ("Log-loss increase ≤ .02",ll,ll<=.02),("Brier increase ≤ .01",brier,brier<=.01),
           ("Unresolved verification failures",0,True)]
    pd.DataFrame(gates,columns=["criterion","observed","pass"]).to_csv(OUT/"advancement.csv",index=False)
    ent=pd.read_csv(OUT/"entanglement.csv")
    fields=["single_mean","single_max","left_right","top_bottom","negativity","mutual_information","absolute_connected","effective_rank"]
    ent.groupby(["architecture","step"])[fields].mean().to_csv(OUT/"entanglement_means.csv")
    ent.groupby(["architecture","step"])[fields].agg(["mean","std","min","max"]).to_csv(OUT/"entanglement_distribution.csv")
    final=ent[ent.step==1000].copy();final["model"]=final.architecture+"-M4"
    joined=final.merge(df[df.variant=="frozen"][["event","seed","model","roc_auc"]],on=["event","seed","model"])
    assoc=[]
    for name,group in [("all",joined),*list(joined.groupby("architecture"))]:
        for field in fields:
            assoc.append(dict(scope=name,field=field,spearman=spearmanr(group[field],group.roc_auc).statistic,n=len(group)))
    pd.DataFrame(assoc).to_csv(OUT/"entanglement_associations.csv",index=False)
    q=df[df.variant=="frozen"]
    q.groupby(["model","event"])[["threshold","predicted_positive_fraction","f1","log_loss","brier"]].agg(
        ["mean","min","max"]).to_csv(OUT/"threshold_transfer.csv")


if __name__=="__main__":summarize(collect())
