# Dual-Stream Graph Neural Networks for Robust Anomaly Detection in Physiological Sensor Data

## Abstract
This repository implements and evaluates a comprehensive suite of anomaly detection frameworks for physiological sensor data. We propose a **Hybrid GNN-RF Dual Detector** that significantly outperforms traditional baselines and standalone Graph Neural Networks.

We systematically evaluate four distinct modeling approaches on our primary WBAN dataset and cross-verify our findings on the large-scale MIMIC-IV database.

---

## 1. Introduction
Physiological monitoring requires distinguishing between **patient health anomalies** and **sensor faults**. While traditional methods (DT, RF) offer strong baselines, they often fail to capture the complex, non-linear correlations between sensor channels. Deep learning methods like GNNs capture these dependencies but can struggle with decision boundaries in tabular data.

This project bridges these gaps by evaluating a spectrum of models, culminating in a hybrid architecture that leverages the strengths of both worlds.

## 2. Methodology

### 2.1 Primary Study: WBAN Dataset (72k)
We implement four distinct architectures to benchmark performance on the Wireless Body Area Network (WBAN) dataset.

#### **A. Hybrid GNN-RF Dual Detector (Proposed)**
Our state-of-the-art approach.
- **Mechanism**: A multi-stage pipeline where a **Cluster-GAT Autoencoder** first learns the topological structure of physiological signals.
- **Feature Extraction**: The GNN acts as a feature extractor, generating "signal" vectors (reconstruction errors, Mahalanobis distances).
- **Classification**: These robust signals are fed into dual **Random Forest** ensembles to classify incidents as *Person Anomaly* or *Sensor Fault* with high precision.

#### **B. Vanilla GNN**
A pure deep-learning baseline.
- **Mechanism**: Stacked Graph Attention Networks (GAT) trained end-to-end to reconstruct the input graph.
- **Detection Logic**: Anomalies are flagged solely based on reconstruction error thresholds.
- **Hypothesis**: Tests whether structural learning alone (without ensemble post-processing) is sufficient.

#### **C. Random Forest (RF) Baseline**
A strong statistical baseline.
- **Mechanism**: Standard Random Forest classifier trained on raw features and statistical moments (z-scores, rolling means).
- **Purpose**: Establishes the performance ceiling of non-graph machine learning methods.

#### **D. Decision Tree (DT) Baseline**
- **Mechanism**: Single decision tree classifier.
- **Purpose**: Provides a transparent, interpretable baseline to understand simple decision boundaries.

---

### 2.2 Cross-Verification: MIMIC-IV Dataset
To validate the generalizability and scalability of our proposed Hybrid approach, we extended the experiment to the MIMIC-IV clinical database.

- **Scalable Cluster-GAT**: adapted the GNN architecture to handle large-scale data ($N=2048$ clusters).
- **Validation**: Confirmed that the **Hybrid GNN-RF** approach (`3rf.ipynb`) maintains superior performance (F1 ~0.99) compared to the standalone GNN (`3.ipynb`, F1 ~0.90) even on this independent, larger dataset.

---

## 3. Comparative Analysis & Key Results

We extensively evaluated all models on the 72k dataset. The **Hybrid GNN-RF** model demonstrates a decisive advantage over other approaches.

| Model | Accuracy (Person) | F1-Score (Person) | Precision | Recall | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Hybrid GNN-RF (Proposed)** | **97.9%** | **0.957** | **0.998** | **0.919** | Best overall performance. |
| **Random Forest Baseline** | 87.4% | 0.749 | 0.743 | 0.756 | Good baseline, but higher false positives. |
| **GNN-Enhanced DT** | 86.5% | 0.711 | 0.766 | 0.664 | Simple tree with GNN, lower recall. |
| **Vanilla GNN** | 67.1% | 0.592 | 0.429 | 0.956 | High recall but very low precision (noisy). |

### Performance Insights
- **Why GNN+RF Wins**: The GNN acts as a powerful feature extractor, compressing complex sensor correlations into "signal" features. The Random Forest then efficiently classifies these non-linear signals.
- **Vanilla GNN Weakness**: While it detects most anomalies (high recall), it generates many false alarms (low precision), indicating that reconstruction error alone is too sensitive for this dataset.
- **Baselines**: RF and DT provide reasonable accuracy but fail to reach the >95% reliability required for medical applications.

---

## 4. Usage

### Prerequisites
- Python 3.8+
- PyTorch / PyTorch Geometric
- Scikit-learn, Pandas, NumPy

### Running the Experiments

#### 1. Hybrid GNN-RF (Recommended)
**72k Dataset**
```bash
jupyter notebook 72kdataset/gnn+rf.ipynb
```

**MIMIC-IV Dataset**
```bash
jupyter notebook mimic-4dataset/3rf.ipynb
```

#### 2. Vanilla GNN
```bash
jupyter notebook 72kdataset/2_without_rf.ipynb
```
*(For MIMIC-IV, see `mimic-4dataset/3.ipynb`)*

#### 3. Baselines (RF/DT)
```bash
jupyter notebook 72kdataset/rfonly.ipynb
jupyter notebook 72kdataset/dt.ipynb
```

## 5. Project Structure

```
├── 72kdataset/
│   ├── gnn+rf.ipynb        # [Best] Hybrid GNN-RF (Dual Task)
│   ├── 2_without_rf.ipynb  # Vanilla GNN Model
│   ├── rfonly.ipynb        # Random Forest Baseline
│   ├── dt.ipynb            # Decision Tree / GNN+DT Experiments
│   └── data/               # Dataset
├── mimic-4dataset/
│   ├── 3rf.ipynb           # [Best] Hybrid GNN-RF for MIMIC-4
│   ├── 3.ipynb             # Vanilla GNN for MIMIC-4
│   └── mimic-4.csv         # MIMIC-IV Dataset
└── GNN-1.pdf               # Reference Research Paper
```
