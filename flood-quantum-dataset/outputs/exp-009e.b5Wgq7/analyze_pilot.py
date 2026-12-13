"""Recompute all pilot scores from saved evaluation and calibration predictions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (auc, average_precision_score, brier_score_loss, confusion_matrix, log_loss,
                             precision_recall_curve, roc_auc_score)

OUT = Path(__file__).resolve().parent
EVENTS = {2: "Ghana", 3: "India", 4: "Cambodia"}
PAIRS = [("Q1", "Q0"), ("Q2", "Q1"), ("Q3", "Q2"), ("Q4", "Q3"), ("Q4", "Q5"),
         ("Q4", "C5"), ("Q4", "C6"), ("Q4", "C3"), ("Q4", "C4")]
METRICS = ["roc_auc", "pr_auc", "average_precision", "prevalence", "f1", "balanced_accuracy", "accuracy",
           "precision", "recall", "specificity", "log_loss", "brier", "predicted_positive_fraction"]


def ranking(y, score):
    if len(np.unique(y)) < 2:
        return dict(roc_auc=np.nan, pr_auc=np.nan, average_precision=np.nan)
    p, r, _ = precision_recall_curve(y, score)
    return dict(roc_auc=roc_auc_score(y, score), pr_auc=auc(r, p), average_precision=average_precision_score(y, score))


def decision(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    def div(n, d):
        return float(n/d) if d else np.nan
    recall, specificity = div(tp, tp+fn), div(tn, tn+fp)
    d = dict(f1=div(2*tp, 2*tp+fp+fn), balanced_accuracy=(recall+specificity)/2,
             accuracy=div(tp+tn, len(y)), precision=div(tp, tp+fp), recall=recall, specificity=specificity,
             predicted_positive_fraction=np.mean(pred), tn=tn, fp=fp, fn=fn, tp=tp)
    d["undefined"] = ",".join(k for k, v in d.items() if pd.isna(v))
    return d


def cost_rows(fold, name, directory):
    fit = json.loads((directory / "fit_costs.json").read_text())
    run = json.loads((directory / "evaluation_costs.json").read_text())
    for tag in sorted(t for t in run if t[0] in "CQ"):
        if tag[0] == "C":
            f = fit["fit"][tag]
            yield dict(event_id=fold, event=name, model=tag, fitted_parameters=f["fitted_parameters"],
                       classical_fit_seconds=f["fit_seconds"], inference_seconds=run[tag]["decision_and_probability_seconds"] +
                       run[tag].get("design_seconds", 0), estimator_iterations=str(f.get("n_iter", [])),
                       mlp_epochs=f.get("epochs"), adam_updates=f.get("optimizer_updates"),
                       convergence_warning=f["convergence_warning"], support_vectors=f.get("support_vectors"),
                       measurement_basis_settings=0, statevector_eval=0)
        else:
            arm = "legacy" if tag == "Q0" else "untrained" if tag == "Q5" else "improved"
            quantum = fit["fit"].get(arm, {})
            head = fit["fit"].get(tag, {})
            observed = fit["observables"][arm]
            yield dict(event_id=fold, event=name, model=tag, fitted_parameters=(0 if tag=="Q5" else 72)+head.get("fitted_parameters", 0),
                       fitted_quantum_parameters=0 if tag=="Q5" else 72,
                       fitted_head_parameters=head.get("fitted_parameters", 0),
                       quantum_fit_seconds=quantum.get("fit_seconds", 0),
                       spsa_updates=quantum.get("spsa_updates", 0),
                       optimizer_statevectors=quantum.get("optimizer_statevectors", 0),
                       train_extraction_seconds=observed.get("train_seconds", 0),
                       calibration_extraction_seconds=observed.get("calibration_seconds", 0),
                       calibration_statevectors=observed.get("calibration", 0), train_statevectors=observed.get("train", 0),
                       qiskit_reference_statevectors=observed.get("qiskit_reference", 0),
                       readout_fit_seconds=head.get("fit_seconds", 0),
                       readout_inference_seconds=run[tag]["readout_seconds"],
                       inference_seconds=run[tag]["end_to_end_seconds"],
                       statevector_eval=run[arm]["evaluation_statevectors"],
                       verification_statevectors=run[arm]["verification_statevectors"],
                       logical_gates=118, depth=21, measurement_basis_settings=1,
                       convergence_warning=head.get("convergence_warning", False))


def main():
    evidence = OUT / "evaluation_verification.json"
    assert evidence.exists()
    metrics, predictions, costs = [], [], []
    for fold, name in EVENTS.items():
        folder = OUT / f"outer-{fold:02d}"
        thresholds = json.loads((folder / "thresholds.json").read_text())
        fit = pd.read_csv(folder / "calibration_predictions.csv", float_precision="round_trip")
        data = pd.read_csv(folder / "evaluation_predictions.csv", float_precision="round_trip")
        manifest = pd.read_csv(folder / "evaluation_manifest.csv")
        assert data.groupby("model").size().eq(2000).all() and data.model.nunique() == 12
        for tag, g in data.groupby("model"):
            reference = fit[fit.model == tag]
            cp, cr, ct = precision_recall_curve(reference.y, reference.probability)
            f1 = 2*cp[:-1]*cr[:-1]/np.maximum(cp[:-1]+cr[:-1], np.finfo(float).tiny)
            assert thresholds[tag] == ct[np.flatnonzero(f1 == f1.max())[-1]]
            np.testing.assert_array_equal(g.patch_id, manifest.patch_id)
            np.testing.assert_array_equal(g.y, manifest.corrected_label)
            y, p, s = (g[c].to_numpy() for c in ("y", "probability", "rank_score"))
            assert len(np.unique(y)) == 2 and (g.cutoff == thresholds[tag]).all()
            row = dict(event_id=fold, event=name, model=tag, **ranking(y,s), prevalence=y.mean(),
                       log_loss=log_loss(y, np.clip(p, 1e-6, 1-1e-6), labels=[0,1]), brier=brier_score_loss(y,p))
            for variant, threshold, pred in [("frozen", thresholds[tag], g.predicted), ("fixed", .5, g.fixed)]:
                np.testing.assert_array_equal(p >= threshold, pred)
                metrics.append(dict(**row, variant=variant, threshold=threshold, **decision(y,pred)))
            if tag in ("C3", "C4"):
                metrics.append(dict(**row, variant="native", threshold=np.nan, **decision(y,g.native)))
        predictions.append(data.assign(event=name))
        costs.extend(cost_rows(fold, name, folder))
    metrics = pd.DataFrame(metrics)
    predictions = pd.concat(predictions, ignore_index=True)
    costs = pd.DataFrame(costs)
    metrics.to_csv(OUT/"per_event_metrics.csv", index=False)
    costs.to_csv(OUT/"costs.csv", index=False)
    pooled = []
    for tag, g in predictions.groupby("model"):
        pooled.append(dict(model=tag, **ranking(g.y,g.rank_score)))
    pd.DataFrame(pooled).to_csv(OUT/"pooled_rankings.csv", index=False)
    rows = []
    for (model, variant), group in metrics.groupby(["model","variant"]):
        assert len(group)==3
        entry = dict(model=model, variant=variant)
        for name in METRICS:
            values = group[name].to_numpy()
            entry[name] = float(values.mean())  # Propagate undefined; never drop a fold.
            entry[f"{name}_sd"] = float(values.std(ddof=1))
            entry[f"{name}_worst"] = float(values.max() if name in {"log_loss","brier"} else values.min())
        rows.append(entry)
    macro = pd.DataFrame(rows)
    macro.to_csv(OUT/"macro_metrics.csv", index=False)
    lead = metrics[metrics.variant=="frozen"].set_index(["model","event"])
    pairs = []
    for a,b in PAIRS:
        for event in EVENTS.values():
            pairs.append(dict(comparison=f"{a} − {b}", event=event,
                              **{m:lead.loc[(a,event),m]-lead.loc[(b,event),m] for m in METRICS}))
    pd.DataFrame(pairs).to_csv(OUT/"prespecified_contrasts.csv", index=False)
    print("Recomputed every metric from persisted predictions; verified all cutoffs and decisions.")



if __name__ == "__main__":
    main()
