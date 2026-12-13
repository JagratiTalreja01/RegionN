# Region-N reproducibility

The portable CPU adapters share the published conventions and expose intermediate values. Production run replay additionally needs the frozen, authorized artifacts listed below. Commands assume this checkout is the current directory.

## Environment

Use the existing region_quantum environment, or create and activate a fresh one in a separate Conda installation:

    conda env create -f environment.yml
    conda activate region_quantum

The file pins the principal packages to the verified research environment. An OS-specific transitive lock and a fresh resolve are pending. IBM Runtime is not a CPU dependency. To inspect the package without importing IBM Runtime, run:

    python -m region_n smoke
    python -m region_n resources
    python -m unittest discover -s tests -v

## Inputs, preprocessing and folds

The current source tree omits inherited processed Parquet files and serialized
model checkpoints. The lightweight workflows use explicitly supplied inputs
or synthetic fixtures. Obtain source imagery and labels from the authorized
dataset sources below, then align and pool the patches locally. Build the fold
CSV and classical model inputs from the resulting features. Exact archived
replays requiring sealed sample roles or fitted parameters still require
authorized access to those artifacts. Removing files from the current tree
leaves them in historical Git commits.


Obtain each dataset from its official distributor and record the release identifier, acquisition terms and file hashes. Keep inputs outside Git. The corrected protocol uses SEN1FLOODS11. The other datasets appear in the exploratory evaluation.

- [Sen1Floods11 upstream release](https://github.com/cloudtostreet/Sen1Floods11)
- [DEEPFLOOD depositor release](https://doi.org/10.6084/m9.figshare.28328339)
- [SEN12MS data record](https://mediatum.ub.tum.de/1474000)

Prepare aligned 32×32 windows with signed LabelHand codes and per-band validity. Use region_n.preprocessing.align_sensor for continuous raster alignment to the label grid, leaving the label codes unchanged. Input channel order is VV, VH, B2, B3, B4, B8. The NPZ must contain sensors (patch, channel, y, x), a same-shaped boolean valid mask, and integer labels (patch, y, x). The pooling adapter applies per-band finite checks, valid-pair eligibility, and the archived signed-label policy. It returns features, binary labels, and original row indices.

    python -m region_n pool aligned_patches.npz pooled.npz --width 8

Join source_rows back to the authorized catalog using the original row order. Supply only corrected and sensor-eligible patches, with patch_id, scene_id, event_id and corrected_label. Event IDs follow the published nine-event protocol. Exact patch, scene and event overlap checks are performed within each outer fold. They do not establish geographic footprint or acquisition-product independence.

    python -m region_n folds eligible.csv runs/folds

Create the runs parent directory before invoking the command. The fold builder cap logic and seed are inherited from the archived preprocessing. It does not regenerate the source catalog or replace the sealed fold manifests. The archived data loader and exact source identities are required to assert a matched production cohort.

## Predictive and implementation workflows

For the classical adapter, pack train_x/train_y, calibration_x/calibration_y and evaluation_x/evaluation_y arrays from one frozen fold. The CLI fits a train-only scaler and reports ROC-AUC. The SVM uses decision margins for ranking. Choose thresholds on calibration only if generating the additional classification metrics. The CLI is not a replacement for the archived C4 calibration or independent nine-event aggregation.

    python -m region_n classical fold.npz --model lr --seed 0
    python -m region_n classical fold.npz --model svm --seed 0
    python -m region_n classical fold.npz --model mlp --seed 0

The eight-qubit probe takes a feature vector and theta shaped (3, 8, 3). Provide the corresponding archived training scaler and the exact authorized circuit parameters. Probes expose individual Z and aligned ZZ observables. The mean-Z objective, SPSA step, separable controls, trigonometric features and hybrid blocks are usable as library functions. Replaying optimizer histories requires the original minibatch/RNG sequence, casts and schedules. This adapter does not claim bitwise production trajectory equivalence. The bounded MPS calculation is a local comparison and does not change the recorded strict acceptance failure.

    python -m region_n probe circuit_inputs.npz --method statevector
    python -m region_n probe circuit_inputs.npz --method mps

Use the numerical table files in results/aggregate together with sha256.json. The unit suite verifies table hashes. All table bodies are manuscript-verified archived evidence. These are aggregate records rather than new predictions.

Offline compilation uses region_n.offline.compile_snapshot with an explicit sanitized Target snapshot in the archived schema. The local suite uses a synthetic target. Optional IBM execution remains a separate authorization and environment decision. Archived hardware execution is intentionally absent from the new entry points. The inherited legacy script is outside the default workflows and must not be invoked during setup or testing. Only authorize device work after backend, budget, inputs and ownership of credentials are reviewed independently. The portable calibration inversion consumes precomputed local parity moments and directional flip rates and does not discover a backend.

## Interpretation and scope

The three-dataset comparison has unresolved historical lineage. Corrected event-disjoint evidence is SEN1FLOODS11-only. Trained quantum predictive comparison reaches 16 qubits. Structural counts extend to 256 qubits. Offline compilation and the bounded physical pilot supply different evidence. The physical pilot yielded observable-agreement failures, and the strongest matched model is a classical MLP. The study has not demonstrated quantum advantage.
