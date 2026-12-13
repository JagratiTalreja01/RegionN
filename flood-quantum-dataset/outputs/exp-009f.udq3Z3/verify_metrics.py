"""Independently verify AUC, log-loss and confusion counts against prediction CSVs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

OUT=Path(__file__).resolve().parent


def main():
    cfg=json.loads((OUT/"config.json").read_text())
    ref=pd.read_csv(OUT/"consolidated.csv").set_index(["seed","event_id","model","variant"])
    numerical_errors=[]
    for seed in cfg["seeds"]:
        for outer in map(int,cfg["folds"]):
            directory=OUT/f"seed-{seed}"/f"outer-{outer:02d}"
            d=pd.read_csv(directory/"evaluation_predictions.csv")
            for model,g in d.groupby("model"):
                y=g.y.to_numpy()
                ranks=rankdata(g.rank_score.to_numpy(),method="average")
                positive=int(y.sum())
                negative=len(y)-positive
                auc=(ranks[y==1].sum()-positive*(positive+1)/2)/(positive*negative)
                p=np.clip(g.probability.to_numpy(),1e-6,1-1e-6)
                loss=-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))
                for variant,column in (("fixed","fixed"),("frozen","predicted"),
                                       *((("native","native"),) if model in ("C3","C4") else ())):
                    expected=ref.loc[seed,outer,model,variant]
                    score=g[column].to_numpy()
                    actual=[int(((y==a)&(score==b)).sum()) for a,b in ((0,0),(0,1),(1,0),(1,1))]
                    np.testing.assert_array_equal(actual,expected[["tn","fp","fn","tp"]].to_numpy(dtype=int))
                    numerical_errors.append((abs(auc-expected.roc_auc),abs(loss-expected.log_loss)))
    errors=np.array(numerical_errors)
    assert errors.shape==(1170,2) and errors.max()<=2e-12
    result={"verified_decision_rows":len(errors),"max_auc_difference":float(errors[:,0].max()),
            "max_log_loss_difference":float(errors[:,1].max()),
            "auc_method":"Mann–Whitney statistic with averaged ranks"}
    (OUT/"independent_metric_verification.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()
