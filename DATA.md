# 📊 QMA-Net Benchmark Datasets & Data Organization

This document describes the benchmark CE-MRI cohorts, directory structure, preprocessing pipeline, and cohort statistics evaluated in **QMA-Net**.

---

# 📚 Supported Open-Access Cohorts

| Dataset | Source | Scans | Patients / Scope | Classes Included | Ethical Status |
|---|---|---:|---|---|---|
| **Figshare CE-MRI** | Cheng *et al.*, 2015 ([Figshare](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427)) | 3,064 | 233 subjects (T1-weighted CE-MRI) | Glioma (1,426), Meningioma (708), Pituitary (930) | De-identified public cohort |
| **Multi-Center 4-Class CE-MRI** | Nickparvar, 2021 ([Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)) | 7,200 | Aggregated Figshare, SARTAJ & Br35H (1.5 T & 3.0 T) | Glioma (1,621), Meningioma (1,645), Pituitary (1,757), No Tumour (2,177) | De-identified public cohort |

---

# 🏗️ Expected Directory Hierarchy

Download the public dataset(s) from the links above and organize them under `data/` as follows:

```text
data/
│
├── raw/
│   ├── figshare_cemri/
│   │   ├── glioma/
│   │   ├── meningioma/
│   │   └── pituitary/
│   │
│   └── brain_tumor_mri_7200/
│       ├── Training/
│       │   ├── glioma/
│       │   ├── meningioma/
│       │   ├── notumor/
│       │   └── pituitary/
│       └── Testing/
│           ├── glioma/
│           ├── meningioma/
│           ├── notumor/
│           └── pituitary/
│
└── processed/
    └── brain_tumor_160x160/
```

---

# 🔄 Preprocessing Protocol (Stage 01)

Every MRI slice passes through a standardized deterministic pipeline before dual-stream encoding:

1. **N4ITK Bias-Field Correction:** Removes low-frequency MRI coil intensity inhomogeneities.
2. **Otsu Cranial Masking:** Computes binary foreground $M(x,y) = \mathbb{I}[I_{\text{raw}}(x,y) > \tau_{\text{otsu}}]$, isolates the largest connected component, and extracts a tight cranial bounding box.
3. **Resampling & Standardization:** Bilinear resampling to `160 × 160 × 3` followed by channel-wise standardization ($\mu=[0.485,0.456,0.406]$, $\sigma=[0.229,0.224,0.225]$).
4. **Training Augmentation:** Random horizontal flip ($p=0.5$), rotation ($\pm 15^\circ$), and intensity jitter ($\pm 10\%$).

---

# 📈 Cohort Class Breakdown (7,200-Scan Benchmark)

| Class | Held-Out Test Split ($N$) | Full Multi-Center Cohort ($N$) |
|---|---:|---:|
| **Glioma** | 180 | 1,621 |
| **Meningioma** | 180 | 1,645 |
| **Pituitary Adenoma** | 180 | 1,757 |
| **No Tumour Control** | 180 | 2,177 |
| **Total** | **720** | **7,200** |

---

# 📜 Dataset Provenance, Ownership & Licensing Clarity

> [!IMPORTANT]
> **Notice for Peer Reviewers & Editorial Checks:**
> - **No Author-Owned Clinical Data:** The authors did **not** acquire proprietary hospital MRI scans for this study; all evaluations use existing, publicly available, de-identified benchmarks.
> - **MIT License Scope:** The repository's [MIT License](LICENSE) covers **only the QMA-Net source code** (`src/`, `tests/`), **not** the external MRI datasets.
> - **Third-Party Data Terms:** The MRI images are not stored or redistributed in this GitHub repository (`data/` is excluded via `.gitignore`). Users must retrieve them directly from Cheng *et al.* ([Figshare](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427)) and Nickparvar ([Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)) under their original repository licenses and citation terms.
> - **Ethics Exemption:** Because all evaluated imaging collections are anonymized open-access repositories, institutional review board (IRB) review and informed consent did not apply.
