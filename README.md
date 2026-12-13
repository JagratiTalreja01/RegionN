# RegionN
## Spatially-Aware Quantum Encoding for Flood Patch Classification 

Research implementation for:

**Spatially-Aware Quantum Encoding for Flood Patch Classification in Multi-Modal Remote Sensing**

Region8 is a spatially-aware encoding designed for flood classification using multi-modal Sentinel-1 SAR and Sentinel-2 optical imagery.  
Instead of flattening patches before quantum encoding, Region8 preserves coarse spatial layout by pooling a 32×32 image patch into **8 spatial regions**, producing an **8-dimensional vector that maps directly to 8 qubits**.

![Region8](./Figures/Figure2.PNG)
---

# Contents

1. [Introduction](#introduction)
2. [Key Highlights](#key-highlights)
3. [Dependencies](#dependencies)
4. [Dataset Preparation](#dataset-preparation)
5. [Feature Extraction](#feature-extraction)
6. [Training](#training)
7. [Testing](#testing)
8. [Results](#results)
9. [Acknowledgements](#acknowledgements)
10. [Citation](#citation)

---

# Introduction

Flood detection using satellite imagery is important for disaster response and environmental monitoring.  
Multi-modal remote sensing data from **Sentinel-1 SAR** and **Sentinel-2 optical imagery** provide complementary information for detecting flooded regions.

Flattening followed by PCA gives a compact representation. Its components do not explicitly preserve region-to-feature correspondence.

**Region8** introduces a spatially-aware encoding that preserves locality while remaining compatible with **8-qubit quantum models**.

![Historical PCA8 and Region8 comparison diagram](./Figures/FIGURE1.png)

*The legacy illustration draws the pooling grid as two rows by four columns. The implemented grid is four rows by two columns, as shown above.*

Pipeline overview:

```
32×32 patch
    ↓
4 × 2 spatial grid
    ↓
8 region features
    ↓
8-dimensional vector
    ↓
Angle encoding
    ↓
8-qubit Variational Quantum Classifier
```

---


### From Region8 to Region-N

Region-N pools the same 32×32 Sentinel-1 SAR and Sentinel-2 optical patch over finer grids. Each row-major cell maps to one logical qubit. The aligned encoder applies sequential RY/RZ angle encoding, then three layers with local RX/RY/RZ rotations and CNOT connections between neighboring cells. Computational-basis samples estimate individual Z and joint ZZ. Hybrid heads append these observables or products of local Z expectations to the regional inputs.

| Representation | Grid (rows × columns) | Logical qubits | Trainable angles | CNOTs | Logical gates | Logical depth |
|---|---|---:|---:|---:|---:|---:|
| Region8 | 4 × 2 | 8 | 72 | 30 | 118 | 21 |
| Region16 | 4 × 4 | 16 | 144 | 72 | 248 | 25 |
| Region32 | 8 × 4 | 32 | 288 | 156 | 508 | 29 |
| Region64 | 8 × 8 | 64 | 576 | 336 | 1,040 | 33 |
| Region128 | 16 × 8 | 128 | 1,152 | 696 | 2,104 | 41 |
| Region256 | 16 × 16 | 256 | 2,304 | 1,440 | 4,256 | 49 |

[Resource counts](./results/aggregate/region_n_resources.tex) apply to the single-upload, three-layer logical schedule before measurement. Trained quantum prediction was evaluated at eight and sixteen qubits. Larger widths extend the structural analysis. [Matched width results](./results/aggregate/predictive_scaling.tex) distinguish the quantum pilot and the wider classical panels.

# Key Highlights

• **Spatially-aware encoding**  
Region8 preserves spatial layout instead of flattening image patches.

• **Region-to-qubit mapping**  
Each region maps directly to one qubit.

• **Local entanglement topology**  
Direct CNOT connections follow neighboring regions. Correlations can extend beyond individual edges.

• **Fair comparison with classical models**  
Both PCA8 and Region8 produce **different eight-dimensional feature vectors**.

• **Exploratory three-dataset comparison**

Experiments conducted on:

- SEN1FLOODS11  
- DEEPFLOOD  
- SEN12MS  

---

# Dependencies

The CPU workflow was checked in `region_quantum` with Python 3.11.18. [environment.yml](./environment.yml) pins the main scientific packages used in the checks.

```bash
git clone https://github.com/JagratiTalreja01/RegionN.git
cd RegionN
conda env create -f environment.yml
conda activate region_quantum
python -m region_n smoke
python -m unittest discover -s tests -v
```

These commands describe the intended release checkout. In the publication worktree, use the existing environment for local review. A fresh Conda resolve is still pending. See the [reproducibility guide](./docs/reproducibility.md).

---

# Dataset Preparation

Obtain the datasets from the official sources below under their applicable terms. Record the exact releases and checksums. The corrected protocol uses SEN1FLOODS11 only.

### 1. DEEPFLOOD Dataset

Includes Sentinel-1 SAR, Sentinel-2 optical imagery, UAV references, and auxiliary layers.

https://figshare.com/articles/dataset/DEEPFLOOD_DATASET_High-Resolution_Dataset_for_Accurate_Flood_Mappingand_Segmentation/28328339

---

### 2. SEN1FLOODS11 Dataset

https://github.com/cloudtostreet/Sen1Floods11

---

### 3. SEN12MS Dataset

https://mediatum.ub.tum.de/1474000

---

Keep raw datasets outside Git. A local input location is:

```
flood-quantum-dataset/data/raw/
```

Example structure:

```
data
 ├── raw
 │   ├── sen1floods11
 │   ├── deepflood
 │   └── sen12ms
```

---

# Feature Extraction

Generate feature representations.

![Local Entanglement and spatial alignment](./Figures/Figure3.png)

### PCA8 baseline

The [original PCA exporter](./flood-quantum-dataset/src/preprocess/build_features_pca.py) fits the mean and basis on flattened training patches, then applies the same projection to validation and evaluation data. Score standardization also uses training statistics.

### Region8 encoding

The [original Region8 exporter](./flood-quantum-dataset/scripts/build_region8_features.py) divides patches into **eight spatial regions** and combines optical water cues with radar scattering features.

### Corrected annotations and event-disjoint folds

The corrected pipeline preserves signed −1 as NoData and excludes it from the valid-pixel denominator. Optical and radar pairs are pooled over valid observations, with coverage checked for every cell. The nine retrospective folds use distinct training, calibration and evaluation events. The portable fold tool checks patch, scene and event IDs for overlap.

```bash
python -m region_n pool aligned_patches.npz pooled.npz --width 8
mkdir -p runs
python -m region_n folds eligible.csv runs/folds
```

These commands require aligned arrays and a joined catalog of eligible patches. Exact production roles depend on the archived manifests. [Input schemas](./docs/reproducibility.md#inputs-preprocessing-and-folds)

---

# Training

### Logistic Regression and RBF-SVM

The CPU adapters also provide an MLP. Supply frozen role arrays from one fold. Each adapter fits training-only scaling and reports ROC-AUC.

```bash
python -m region_n classical fold.npz --model lr --seed 0
python -m region_n classical fold.npz --model svm --seed 0
python -m region_n classical fold.npz --model mlp --seed 0
```

### Variational Quantum Classifier

![Optimization trajectories](./Figures/conditional/optimization_trajectory.png)

*Exploratory validation ROC-AUC for the shared 120-update SPSA prefix and two extensions to 1,000 updates. Lines are five-seed means and shading shows one standard deviation.* [PDF](./Figures/conditional/optimization_trajectory.pdf)

![Input-angle sensitivity](./Figures/conditional/encoding_scale.png)

*Exploratory validation across five angle scales after 1,000 SPSA updates. Points show individual seeds, and diamonds and whiskers show the mean and sample standard deviation. This cohort predates the corrected benchmark.* [PDF](./Figures/conditional/encoding_scale.pdf)

The [legacy simulator](./flood-quantum-dataset/src/models/vqc_region8_sim.py) preserves the original simulator topology. The controlled study compares aligned, permuted, and separable circuits. Exploratory validation tested five angle scales, SPSA over 120 versus 1,000 updates, and slower learning-rate decay. The normalized three-upload M4 gain missed its advancement threshold.

The readout study compares mean Z, individual Z, joint ZZ, products of local expectations, and hybrid features on matched inputs. For the specified separable circuit, each local expectation is a projection of three trigonometric features and joint ZZ factorizes. [Experimental scope](./docs/evidence.md)

---

# Testing

Use supplied features and variational angles to probe local circuits.

```bash
python -m region_n probe circuit_inputs.npz --method statevector
python -m region_n probe circuit_inputs.npz --method mps
python -m region_n resources
```

The MPS probe is bounded and approximate. These are local workflows rather than full production replay. The [reproducibility guide](./docs/reproducibility.md#predictive-and-implementation-workflows) describes input requirements and the separate authorization boundary for IBM hardware.

Metrics reported:

- AUC  
- Accuracy  
- Precision  
- Recall  
- F1 score  
- Log-loss  

The corrected protocol selects thresholds on calibration data and applies them unchanged to the held-out event.

---

# Results

### Exploratory three-dataset results

The initial PCA8 and Region8 comparison covers SEN1FLOODS11, DEEPFLOOD and SEN12MS. Exact folds, checkpoints, prediction exports and label-processing lineage were not independently verified. [Reported test ROC-AUC across all three datasets](./docs/evidence.md#historical-three-dataset-comparison) provides the historical comparisons.

Original SEN1FLOODS11 example results:

| Model | Feature | AUC | F1 | Accuracy |
|------|------|------|------|------|
| RBF-SVM | Region8 | **0.9574** | **0.8693** | **0.9090** |
| VQC | Region8 | 0.9317 | 0.8184 | 0.8675 |
| Logistic Regression | Region8 | 0.9224 | 0.7834 | 0.8565 |

**Exploratory qualitative examples**

The original patch exhibits remain in the manuscript archive pending redistribution clearance for the underlying imagery.

**Exploratory probability distribution of flooded and non-flooded regions**

![Reported flood and non-flood probability distributions](./Figures/probability_distribution.png)

### Corrected event-disjoint SEN1FLOODS11

![Spatial observable and topology comparisons](./Figures/conditional/04_ablation.png)

*Paired ROC-AUC contrasts for circuit topology and measurement-head changes, including the standardized hybrid comparison of joint ZZ with products of local Z expectations. Dots show event means and diamonds show equal-event averages.* [PDF](./Figures/conditional/04_ablation.pdf)

![Event-wise ranking](./Figures/conditional/03_prediction.png)

*Region8 ROC-AUC on nine retrospective, event-disjoint SEN1FLOODS11 evaluation events. Small points show event means across seed slots and outlined points show equal-event averages.* [PDF](./Figures/conditional/03_prediction.pdf)

The corrected population comprises **56,178 eligible patches across nine flood events** before fold sampling. The [principal benchmark](./results/aggregate/principal_predictive_results.tex) reports event-macro metrics and F1 at the calibration-selected cutoff.

| Model | ROC-AUC | PR-AUC | F1 | Log-loss | Brier score |
|---|---:|---:|---:|---:|---:|
| C6 classical MLP | 0.95004 | 0.85148 | 0.73375 | 0.26371 | 0.08057 |
| C4 balanced RBF-SVM | 0.94280 | 0.83048 | 0.74022 | 0.28286 | 0.08715 |
| A-M2 analytical separable model | 0.93053 | 0.82245 | 0.67501 | 0.32285 | 0.09988 |
| T2 classical trigonometric model | 0.93369 | 0.83585 | 0.71933 | 0.33228 | 0.10211 |
| E0-M4 entangled VQC | 0.91598 | 0.81216 | 0.68944 | 0.33496 | 0.10313 |
| Standardized H7 hybrid | 0.92374 | 0.82051 | 0.70428 | 0.34534 | 0.10417 |
| Standardized H8 hybrid | 0.93385 | 0.83842 | 0.72108 | 0.32772 | 0.09776 |

H8 replaced H7's products of local expectations with joint ZZ while retaining the regional inputs and individual Z block. The matched ROC-AUC gain was **0.01011** and varied by event. The strongest classical MLP achieved the highest principal ROC-AUC. Quantum computational advantage has not been demonstrated.

**Region-N scalability**

![Logical scaling and the width comparison](./Figures/conditional/05_scaling.png)

*Dense complex128 state payload by register width, alongside paired Region16 versus Region8 ROC-AUC differences for three events at seed 7. Positive differences favor Region16.* [PDF](./Figures/conditional/05_scaling.pdf)

### Hardware feasibility

Ideal finite-shot replay found no common tested primary calibration budget. Synthetic noise tested sensitivity to specified channels. Offline IBM Quantum transpilation completed 252 supported cases. For the selected Region8 Kingston circuit, 30 logical CNOTs mapped to 81 native CZ gates at two-qubit depth 35.

In the separate physical pilot, both basis controls passed and all three training-input circuits failed the prespecified combined observable-agreement criteria. Offline readout correction reduced errors but did not clear the agreement limit. The pilot provides no held-out hardware classification estimate. [Hardware and conditional fault-tolerant evidence](./docs/evidence.md#implementation-and-resource-evidence)

---

# Acknowledgements

This work uses publicly available datasets:

- SEN1FLOODS11  
- DEEPFLOOD  
- SEN12MS  

We thank the dataset creators and the remote sensing research community.

This work was supported by NASA Award 80NSSC23M0051 and NSF Award 2401942.

---

# Citation

Jagrati Talreja, Tewodros Syum Gebre, and Leila Hashemi-Beni. *Spatially-Aware Quantum Encoding for Flood Patch Classification in Multi-Modal Remote Sensing.* Manuscript pending resubmission.

See [CITATION.cff](./CITATION.cff) for repository citation metadata.

## Archived experiment implementations

The conditional archive includes original research code and selected unchanged configurations under the original experiment directory names. See the [experiment execution index](./docs/experiment_reproduction_index.md) before running an archive driver. Region-N CPU commands remain bounded adapters. Archived production replay requires separately approved inputs and has not been reverified.
