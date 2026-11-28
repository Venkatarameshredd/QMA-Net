# ⚛️ QMA-Net
# Quantum-Enhanced Multi-Scale Haar-Wavelet Attention Network for Brain Tumour Classification

<p align="center">
<img src="https://img.shields.io/badge/Quantum%20ML-QMA--Net-blueviolet?style=for-the-badge">
<img src="https://img.shields.io/badge/Neuro--Oncology-CE--MRI-blue?style=for-the-badge">
<img src="https://img.shields.io/badge/PyTorch-2.x-red?style=for-the-badge">
<img src="https://img.shields.io/badge/PennyLane-0.45%2B-green?style=for-the-badge">
<img src="https://img.shields.io/badge/Reproducible-Research-orange?style=for-the-badge">
</p>

<p align="center">
<b>
Official code and manuscript repository for <i>"Quantum-enhanced multi-scale Haar-wavelet attention network (QMA-Net) for four-class brain tumour classification in contrast-enhanced MRI"</i>
</b>
</p>

---

# 🌟 Overview

**QMA-Net** is a hybrid quantum–classical deep learning framework designed for four-class differential diagnosis of intracranial lesions (**Glioma**, **Meningioma**, **Pituitary Adenoma**, and **No Tumour Control**) on contrast-enhanced T1-weighted magnetic resonance imaging (CE-MRI).

The framework resolves spatial smoothing and noisy intermediate-scale quantum (NISQ) hardware degradation through four coordinated design components:

- **Dual-Stream Spatial–Frequency Extraction:** Pairs a partially fine-tuned **ResNet-18** semantic encoder with a parameter-free orthogonal **2D Haar Discrete Wavelet Transform (DWT)** branch retaining high-frequency edge sub-bands ($LH, HL, HH$).
- **Compact Dual-Axis 6-Qubit PQC ($\mathbb{C}^{64}$):** Bounded $\frac{\pi}{2}\tanh(\cdot)$ projection embeds both representations via alternating $R_Y$ (spatial) and $R_Z$ (wavelet) data re-uploading with forward and reverse cyclic CNOT rings using **36 trainable quantum weights**.
- **Dual-Basis Tomography & QGFR Attention:** Simultaneous longitudinal ($\langle\sigma_z\rangle$) and transverse ($\langle\sigma_x\rangle$) Pauli expectations yield 12 observables that drive **Quantum-Gated Feature Recalibration (QGFR)** over spatial feature channels.
- **Clinical Fidelity, Noise Robustness & Explainability:** Evaluates across 7,200 multi-center scans with Grad-CAM++ anatomical verification and depolarizing noise tolerance up to $p = 0.05$.

```text
Input CE-MRI Slice (N4ITK + Otsu Crop, 160x160x3)
        │
        ├──────────────────────────────┐
        ▼                              ▼
ResNet-18 Spatial Stream       2D Haar Wavelet DWT Stream
(h_sp ∈ R^64 -> q_sp)          (LH, HL, HH -> h_wv ∈ R^32 -> q_wv)
        │                              │
        └──────────────┬───────────────┘
                       ▼
        6-Qubit Dual-Axis PQC Core (36 Params)
        (H^6 -> R_Y + Fwd CNOT -> R_Z + Rev CNOT -> U_3)
                       │
                       ▼
        12 Dual-Basis Observables (6 <σ_z> ⊕ 6 <σ_x>)
                       │
                       ▼
        Post-Quantum BN -> QGFR Attention Gate (g ∈ (0,1)^64)
                       │
                       ▼
        Fused Descriptor z = [q_tilde || h_recal] ∈ R^76 -> 4-Class Softmax
```

---

# 🏗️ Repository Architecture

```text
QMA-Net/
│
├── README.md
├── DATA.md
├── LICENSE
├── requirements.txt
├── paper/                              # Manuscript LaTeX source & high-res figures
│   ├── sn-article.tex
│   ├── sn-bibliography.bib
│   ├── sn-jnl.cls
│   ├── sn-nature.bst
│   └── figures/
│
├── src/
│   ├── stage01_preprocessing/          # N4ITK bias correction, Otsu cranial cropping, splits
│   ├── stage02_dual_encoder/           # ResNet-18 backbone & orthogonal 2D Haar DWT encoder
│   ├── stage03_pqc_qnn/                # Bounded projection, 6-qubit PQC, Post-Quantum BN
│   ├── stage04_qgfr_head/              # QGFR channel attention & fused 4-class QMA-Net model
│   ├── stage05_training_eval/          # Training loop, 20-fold CV, calibration & paired tests
│   └── stage06_noise_explainability/   # Depolarizing noise sweep, ACS/entropy, Grad-CAM++, ablations
│
└── tests/
    └── test_qma_net.py                 # End-to-end architectural, Haar Parseval & PQC unit tests
```

---

# 🔬 Pipeline Stages

## Stage 01 — Clinical Preprocessing (`src/stage01_preprocessing`)
- Intensity inhomogeneity normalization via N4ITK bias-field correction (`n4itk_bias.py`).
- Automated cranial contour isolation via Otsu thresholding and largest connected-component bounding box (`otsu_crop.py`).
- Bilinear resampling to `160 × 160 × 3`, ImageNet standardization ($\mu=[0.485,0.456,0.406], \sigma=[0.229,0.224,0.225]$), and cohort loading (`dataset_loader.py`).

## Stage 02 — Dual-Stream Spatial & 2D Haar Encoder (`src/stage02_dual_encoder`)
- **Spatial Stream (`resnet_spatial.py`):** ResNet-18 stages 1–2 frozen + stages 3–4 fine-tuned, Global Average Pooling (GAP), Linear(`512 -> 64`) + BatchNorm1d + GELU producing $h_{sp} \in \mathbb{R}^{64}$.
- **Wavelet Stream (`haar_dwt.py`, `wavelet_compressor.py`):** Orthonormal 2D Haar decomposition extracting detail sub-bands $[I_{LH} \parallel I_{HL} \parallel I_{HH}] \in \mathbb{R}^{80\times 80\times 9}$ compressed via $3\times 3$ convolutions and GAP to $h_{wv} \in \mathbb{R}^{32}$.

## Stage 03 — 6-Qubit Dual-Axis PQC (`src/stage03_pqc_qnn`)
- **Angle Projection (`angle_projection.py`):** Bounded $\frac{\pi}{2}\tanh(\cdot)$ embedding into $[-\pi/2, +\pi/2]^6$.
- **Quantum Core (`dual_axis_pqc.py`):** Hadamard superposition $H^{\otimes 6}$, Layer 1 $R_Y(q_{sp}\theta_1)$ + forward cyclic CNOT ring, Layer 2 $R_Z(q_{wv}\theta_2)$ + reverse cyclic CNOT ring, Layer 3 $U_3(\theta_3,\phi,\lambda)$ consolidation (**36 trainable quantum parameters**), and joint $\langle\sigma_z\rangle \oplus \langle\sigma_x\rangle \in [-1,1]^{12}$ readout.
- **Stabilization (`post_quantum_bn.py`):** BatchNorm1d(`12`) yielding $\tilde{q} \in \mathbb{R}^{12}$.

## Stage 04 — QGFR Attention & Classification (`src/stage04_qgfr_head`)
- **QGFR (`qgfr_attention.py`):** Sigmoid gate $g = \sigma(W_g\tilde{q} + b_g) \in (0,1)^{64}$ modulating spatial channels $h_{\mathrm{recal}} = h_{sp} \odot g$.
- **Classification (`qma_net.py`):** Concatenated representation $z = [\tilde{q} \parallel h_{\mathrm{recal}}] \in \mathbb{R}^{76}$ fed into a 4-class linear softmax head (`308` parameters).

## Stage 05 — Training, Calibration & Statistical Protocol (`src/stage05_training_eval`)
- Label-smoothed cross-entropy ($\epsilon = 0.05$), AdamW ($\lambda = 10^{-4}$), and OneCycleLR (`max_lr=1e-3`).
- Computes Accuracy, Precision, Sensitivity, Specificity, F1-score, Macro-AUROC, MCC, Cohen's $\kappa$, 10-bin Expected Calibration Error (ECE), Brier score, and paired Wilcoxon / Student's $t$-tests with Cohen's $d$.

## Stage 06 — NISQ Noise Resilience & Explainability (`src/stage06_noise_explainability`)
- Simulates single- and two-qubit depolarizing channels $\mathcal{E}_p(\rho) = (1-p)\rho + \frac{p}{3}\sum_{k\in\{x,y,z\}}\sigma_k\rho\sigma_k$ over $p \in [0, 0.05]$ (`depolarizing_noise.py`).
- Computes Amplitude Concentration Score (ACS) & Shannon entropy (`quantum_dynamics.py`), Grad-CAM++ overlays (`gradcam_pp.py`), and component ablation configurations (`ablation_variants.py`).

---

# 📊 Reported Benchmark Summary

| Architecture | Paradigm | Parameters | Accuracy (%) | Precision (%) | Sensitivity (%) | Specificity (%) | F1-Score (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| ResNet-18 | Classical CNN | 11.2M | 95.00 | 95.12 | 95.00 | 98.33 | 95.05 |
| ResNet-50 | Deep CNN | 25.6M | 95.83 | 95.90 | 95.83 | 98.61 | 95.85 |
| DenseNet-121 | Dense CNN | 8.0M | 96.25 | 96.34 | 96.25 | 98.75 | 96.28 |
| ViT-B/16 | Vision Transformer | 86.6M | 96.25 | 96.40 | 96.25 | 98.75 | 96.30 |
| Swin-T | Shifted-Window ViT | 28.3M | 96.67 | 96.72 | 96.67 | 98.89 | 96.68 |
| Wavelet-CNN | DWT + Classical CNN | 11.8M | 96.94 | 97.02 | 96.94 | 98.98 | 96.97 |
| HQCINN | Hybrid Quantum (8-q) | 11.5M (64 q) | 89.92 | 90.15 | 89.92 | 96.64 | 90.01 |
| HQC-CNN | Hybrid Quantum | 12.1M (128 q) | 97.45 | 97.52 | 97.45 | 99.15 | 97.48 |
| **QMA-Net (Proposed)** | **Wavelet-QNN (6-q)** | **11.2M (36 q)** | **98.75** | **98.79** | **98.75** | **99.58** | **98.75** |

---

# 📂 Installation

```bash
git clone https://github.com/Venkatarameshredd/QMA-Net.git
cd QMA-Net
conda create -n qmanet python=3.10 -y
conda activate qmanet
pip install -r requirements.txt
```

See [DATA.md](DATA.md) for dataset download links and directory placement.

---

# ▶️ Running the Pipeline

```bash
# Stage 01: Verify preprocessing (N4ITK + Otsu crop)
python -m src.stage01_preprocessing.run

# Stage 02: Dual-stream ResNet-18 + 2D Haar DWT feature audit
python -m src.stage02_dual_encoder.run

# Stage 03: 6-Qubit Dual-Axis PQC & Dual-Basis Tomography check
python -m src.stage03_pqc_qnn.run

# Stage 04: Full QMA-Net forward pass & parameter audit
python -m src.stage04_qgfr_head.run

# Stage 05: Training & 20-fold evaluation protocol
python -m src.stage05_training_eval.run --epochs 100 --batch-size 32

# Stage 06: NISQ depolarizing noise sweep (p in [0, 0.05]) & Grad-CAM++
python -m src.stage06_noise_explainability.run

# Run full unit test suite
python -m unittest discover -s tests -v
```

---

# 📜 License, Dataset Ownership & Data Availability

- **Code License (MIT):** The [MIT License](LICENSE) in this repository applies **strictly to the QMA-Net source code and scripts** (`src/`, `tests/`), authored by the manuscript authors.
- **Third-Party Datasets (Not Author-Owned / Not Under MIT):** This study **did not collect primary patient data** and **does not redistribute raw MRI scans** in this repository. All evaluations were conducted on pre-existing, de-identified open-access benchmarks:
  - **Figshare CE-MRI (`3,064` slices, `233` subjects):** Published by Cheng *et al.* (2015) — [Figshare Dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427), governed by its original Figshare terms.
  - **Multi-Center 4-Class CE-MRI (`7,200` scans):** Published by Nickparvar (2021) aggregating Figshare, SARTAJ, and Br35H — [Kaggle Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset), governed by its original Kaggle/upstream source terms.
- **Ethical Approval:** Because both imaging collections are anonymized third-party public repositories, institutional review board (IRB) approval and patient informed consent were not required. See [DATA.md](DATA.md) for dataset provenance, directory structure, and cohort counts.

---

# 📚 Citation

This repository accompanies a manuscript submitted to *Scientific Reports* (**under peer review**). Citation and DOI details will be updated upon publication.
