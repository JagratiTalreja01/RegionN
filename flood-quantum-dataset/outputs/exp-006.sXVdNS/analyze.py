"""Compare ten fixed trajectories at the prespecified validation budgets."""
import itertools
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import auc, f1_score, log_loss, precision_recall_curve, roc_auc_score

from extend import OUT, EXP005, SEEDS, BUDGETS, reference

ARMS=("legacy","aligned")
FIELDS=("auc","log_loss","pr_auc","f1","balanced_accuracy","predicted_positive_fraction")

def describe(values):
    values=np.asarray(values,dtype=float)
    return {"mean":float(values.mean()),"sd":float(values.std(ddof=1))}

def paired(values):
    x=np.asarray(values,dtype=float)
    m=x.mean()
    sd=x.std(ddof=1)
    width=t.ppf(.975,len(x)-1)*sd/np.sqrt(len(x))
    randomized=[np.mean(x*np.array(s)) for s in itertools.product((-1,1),repeat=len(x))]
    return {"mean":float(m),"sd":float(sd),"median":float(np.median(x)),
            "min":float(x.min()),"max":float(x.max()),"positive":int((x>0).sum()),
            "negative":int((x<0).sum()),"ties":int((x==0).sum()),
            "exploratory_95pct_t_interval":[float(m-width),float(m+width)],
            "exploratory_two_sided_sign_flip_p":float(np.mean(np.abs(randomized)>=abs(m)-1e-15))}

def read(path):
    return json.loads(path.read_text())

def verify_checkpoint_pair(seed):
    root=OUT/f"seed_{seed}"
    a=sorted((root/"legacy/checkpoints").glob("step_*.npz"))
    b=sorted((root/"aligned/checkpoints").glob("step_*.npz"))
    assert [p.name for p in a]==[p.name for p in b] and len(a)==37
    for x,y in zip(a,b,strict=True):
        with np.load(x,allow_pickle=False) as first, np.load(y,allow_pickle=False) as second:
            for k in ("step","rng_algorithm","rng_keys","rng_pos","rng_gauss","rng_cached","python_rng",
                      "circuits"):
                np.testing.assert_array_equal(first[k],second[k])

def main():
    classical_dir=EXP005.parent/"exp-002.q90xZx"
    classical_raw=read(classical_dir/"metrics.json")["val"]
    classical={k:{"auc":v[v["primary_ranking"]]["roc_auc"],"pr_auc":v[v["primary_ranking"]]["pr_auc_trapezoid"],
                  "log_loss":v["log_loss"],"f1":v["selected"]["f1"],
                  "balanced_accuracy":v["selected"]["balanced_accuracy"],
                  "predicted_positive_fraction":sum(row[1] for row in v["selected"]["confusion"])/2000}
               for k,v in classical_raw.items()}
    classical_predictions=pd.read_csv(classical_dir/"val_predictions.csv")
    rows,histories,compute=[],[],[]
    for seed in SEEDS:
        verify_checkpoint_pair(seed)
        for arm in ARMS:
            root=OUT/f"seed_{seed}"/arm
            result=read(root/"metrics.json")
            h=pd.read_csv(root/"history.csv")
            assert h.step.tolist()==list(range(1001))
            assert h.loc[h.validation_auc.notna(),"step"].tolist()==list(range(0,121,10))+list(range(125,1001,25))
            histories.append(h.assign(arm=arm,seed=seed))
            attempts=list(root.glob("attempt.*/resources.txt"))
            peak=max(int(re.search(r"Maximum resident set size \(kbytes\): (\d+)",f.read_text()).group(1)) for f in attempts)
            successful=[f for f in attempts if "Exit status: 0" in f.read_text()]
            wall=[re.search(r"Elapsed .*: (\S+)\n",f.read_text()).group(1) for f in successful]
            compute.append({"seed":seed,"arm":arm,"extended_fit_seconds":result["fit_seconds"],
                            "extended_monitoring_seconds":result["extended_monitoring_seconds"],
                            "full_trajectory_circuits":result["full_trajectory_circuits"],
                            "extended_circuits":result["extended_circuits"],"peak_rss_kib":peak,
                            "successful_command_wall":wall,"attempts":len(attempts),
                            "best_auc":result["best_auc"],"best_log_loss":result["best_log_loss"]})
            for step in BUDGETS:
                raw=result["prespecified"][str(step)]
                pred=pd.read_csv(root/f"validation_{step:04d}.csv")
                for k in ("sample_order","patch_id","scene_id","y"):
                    np.testing.assert_array_equal(classical_predictions[k],pred[k])
                p=pred.probability.to_numpy(dtype=np.float32)
                y=pred.y
                pr,rc,_=precision_recall_curve(y,p)
                assert roc_auc_score(y,p)==raw["probability"]["roc_auc"]
                assert auc(rc,pr)==raw["probability"]["pr_auc"]
                assert np.isclose(log_loss(y,np.clip(p,1e-6,1-1e-6),labels=[0,1]),raw["log_loss"],atol=1e-12,rtol=0)
                np.testing.assert_array_equal(pred.selected,p>=raw["selected"]["threshold"])
                assert f1_score(y,pred.selected)==raw["selected"]["f1"]
                rows.append({"seed":seed,"arm":arm,"step":step,"auc":raw["probability"]["roc_auc"],
                             "pr_auc":raw["probability"]["pr_auc"],"log_loss":raw["log_loss"],
                             **{k:raw["selected"][k] for k in ("threshold","f1","balanced_accuracy","precision","recall")},
                             "predicted_positive_fraction":raw["predicted_positive_fraction"],
                             "validation_inference_seconds":raw["inference_seconds"],
                             "full_circuits":87440+(step-120)*512+((step-100)//25)*2000})
    df=pd.DataFrame(rows)
    history=pd.concat(histories,ignore_index=True)
    summary,changes={},{}
    for step in BUDGETS:
        s=df[df.step==step].set_index(["arm","seed"])
        summary[str(step)]={"arms":{arm:{field:describe(s.loc[arm,field]) for field in FIELDS} for arm in ARMS},
                            "aligned_minus_legacy":{field:paired(s.loc["aligned",field]-s.loc["legacy",field]) for field in FIELDS},
                            "individual":s.reset_index().to_dict(orient="records")}
    tail={}
    for arm in ARMS:
        arm_data=df[df.arm==arm].set_index(["step","seed"])
        changes[arm]={field:paired(arm_data.loc[1000,field]-arm_data.loc[120,field]) for field in FIELDS}
        last=history[history.arm==arm].set_index(["step","seed"])
        tail[arm]={col:paired(last.loc[1000,col]-last.loc[900,col]) for col in ("validation_auc","validation_loss")}
        windows=history[history.arm==arm]
        tail[arm]["diagnostics"]={f"{start}_{end}":{col:describe(
            windows[windows.step.between(start,end)].groupby("seed")[col].median())
            for col in ("update_norm","gradient_norm","a_t","c_t")}
            for start,end in ((121,150),(971,1000))}
    df.to_csv(OUT/"consolidated.csv",index=False,mode="x")
    history.to_csv(OUT/"all_histories.csv",index=False,mode="x")
    reference.write(OUT/"summary.json",{"primary":1000,"budgets":summary,"within_arm_step_1000_minus_120":changes,
                     "late_step_1000_minus_900":tail,"compute":compute,"classical_validation":classical,"fixed_seeds":SEEDS})
    print(df[df.step==1000][["seed","arm","auc","log_loss"]].to_string(index=False))

if __name__=="__main__":
    main()
