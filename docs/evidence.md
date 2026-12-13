# Experimental evidence

The aggregate records below are from completed experiments and manuscript tables. Portable adapters support selected workflows. They do not independently reproduce the paper's production runs.

## Historical three-dataset comparison

These are the test ROC-AUC values reported in the exploratory manuscript tables. Exact cohorts, checkpoints, prediction exports, and label lineage were not independently verified.

| Dataset | VQC (PCA8 → Region8) | Logistic regression (PCA8 → Region8) | RBF-SVM (PCA8 → Region8) |
|---|---:|---:|---:|
| SEN1FLOODS11 | 0.9132 → 0.9317 | 0.8956 → 0.9224 | 0.9351 → 0.9574 |
| DEEPFLOOD | 0.9045 → 0.9216 | 0.8895 → 0.9148 | 0.9265 → 0.9458 |
| SEN12MS | 0.8928 → 0.9087 | 0.8780 → 0.9042 | 0.9140 → 0.9345 |

One development path cast signed −1 to 255 before counting water. Whether particular original runs used that path remains unresolved. The histogram and qualitative panels are illustrative, including any hardware scores they display. The corrected evaluation does not independently establish Region8 superiority over PCA8.

## Corrected benchmark and representation studies

- The [eligible cohort table](../results/aggregate/dataset_accounting.tex) describes SEN1FLOODS11 only. The [principal benchmark](../results/aggregate/principal_predictive_results.tex) uses matched Region8 inputs and event-macro aggregation. C4 uses its decision margin for ranking and fitted probabilities for probability metrics. PR-AUC uses trapezoidal integration.
- The historical validation sweep used scales 0.25, 0.50, 1.00, 1.50 and 2.00. Scale 0.25 had the highest mean ROC-AUC and 0.50 the lowest mean log-loss. The longer horizon and slower schedule improved monitored validation ranking. These observations establish neither causality nor convergence.
- In the [re-upload comparison](../results/aggregate/reupload_comparison.tex), normalized three-upload M4 gained 0.00840 macro ROC-AUC, below the 0.01 advancement threshold. Mean-Z ROC-AUC fell by roughly 0.027. The single upload remains the reference.
- The aligned, separable, and permuted variants test spatial connectivity. The matched H8–H7 comparison substitutes joint ZZ for marginal products. Connected correlations alone do not certify entanglement, and the exact product-state derivation is specific to the separable architecture.

## Implementation and resource evidence

| Evidence | Scope |
|---|---|
| [Logical resources](../results/aggregate/region_n_resources.tex) and [width comparison](../results/aggregate/predictive_scaling.tex) | Structural analysis reaches 256 qubits. The trained quantum comparison covers 8 and 16 qubits and is readout dependent. Exact MPS replay failed the strict calibration-decision gate. Adaptive replay remained gated. |
| [Ideal finite shots](../results/aggregate/finite_shot_selected.tex) | Frozen heads and cutoffs. Selected M4 retrospective passes did not establish a common primary calibration budget. Synthetic noise tests use specified channels, with no claim of device-faithful prediction. |
| [Offline compilation](../results/aggregate/native_examples.tex) | Native counts and depths are target and layout dependent. Scheduled circuit duration excludes queueing and measured device runtime. |
| [Physical observable agreement](../results/aggregate/hardware_observable_agreement.tex) | The Kingston pilot returned 20,480 shots. Two basis controls passed and the three training inputs failed combined agreement. Offline correction reduced errors but did not establish held-out classification performance. |
| [Conditional fault-tolerant estimates](../results/aggregate/fault_tolerant_resources.tex) | Small-width compiled counts and wider planning scenarios are separate. Full routed cost and physical runtime remain unverified. |

Existing repository artwork remains at its original paths. The approved manuscript's architecture, event-wise ranking, angle-scale, optimization, contrasts, scaling and finite-shot figures await repository redistribution clearance. The aggregate source tables provide reviewed quantitative evidence in the meantime.
