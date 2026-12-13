"""Summarize the completed validation-only ablation."""
import json
import re
from pathlib import Path

import pandas as pd

out = Path(__file__).resolve().parent
results = {}
for arm in ("legacy", "aligned"):
    path = out / arm
    history = pd.read_csv(path / "history.csv")
    metrics = json.loads((path / "metrics.json").read_text())
    resources = (out / f"{arm}_resources.txt").read_text()
    assert "Exit status: 0" in resources
    result = {"metrics": metrics,
              "max_rss_kib": int(re.search(r"Maximum resident set size \(kbytes\): (\d+)",resources).group(1)),
              "command_wall": re.search(r"Elapsed .*: (\S+)\n",resources).group(1),
              "batch_loss_first10_mean": float(history.loc[history.step.between(1,10),"batch_loss"].mean()),
              "batch_loss_last10_mean": float(history.loc[history.step.between(111,120),"batch_loss"].mean()),
              "gradient_first10_median": float(history.loc[history.step.between(1,10),"gradient_norm"].median()),
              "gradient_last10_median": float(history.loc[history.step.between(111,120),"gradient_norm"].median()),
              "gradient_range": [float(history.gradient_norm.min()),float(history.gradient_norm.max())],
              "final_parameter_norm": float(history.parameter_norm.iloc[-1]),
              "final_displacement": float(history.parameter_displacement.iloc[-1]),
              "validation_auc_improvement": metrics["final"]["probability"]["roc_auc"]-metrics["initial"]["probability"]["roc_auc"],
              "validation_loss_improvement": metrics["initial"]["log_loss"]-metrics["final"]["log_loss"]}
    for rule in ("fixed","selected"):
        matrix=metrics["final"][rule]["confusion"]
        result[f"{rule}_predicted_positive"]=matrix[0][1]+matrix[1][1]
    results[arm]=result
with (out/"comparison.json").open("x") as f:
    json.dump(results,f,indent=2)
