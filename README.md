# SCARLET

**Clinically anchored multimodal survival modelling integrating cardiac magnetic resonance for nonischaemic dilated cardiomyopathy**

SCARLET (*Staged Clinically Anchored Risk Learning from Late Enhancement and Tabular data*) is a two-stage multimodal survival framework for three-year risk stratification in nonischaemic dilated cardiomyopathy (DCM):

1. **Stage I — Clinically anchored multimodal forecast ($p_0$):** Preserves a structured electronic health record (EHR) and cardiac magnetic resonance (CMR) report backbone and incorporates multi-view short-axis late gadolinium enhancement (LGE)-CMR representations via bounded, cross-fitted updates (anchored base ensemble $B_0$, 3D Teacher-MAE / Recon-MAE, bagged offset AFT boosting, residual image hazard head $B$, and dual-student clinical distillation).
2. **Stage II — Consensus-gated reference ordering ($\hat{r}$):** Refines individual risk rankings across two disjoint development reference panels only when at least two of three LGE voting signals ($v_1, v_2, v_3$) oppose the Stage I ordering, using out-of-bag clinical-neighbour follow-up to determine the revised position and enabling explicit pairwise auditing of corrections and reversals.

## Repository contents

```text
SCARLET/
├── README.md                 # Project overview, environment, usage and data notice
├── LICENSE                   # MIT License
├── requirements.txt          # Python package dependencies
├── demo_synthetic.py         # End-to-end CPU smoke test on synthetic multimodal data
├── scarlet/
│   ├── __init__.py
│   ├── preprocessing.py      # Fold-fitted median imputation, scaling and missingness flags
│   ├── mae_3d.py             # Stage I 3D Support-Aware MAE (Teacher-MAE / Recon-MAE) & LGE Student
│   ├── stage1.py             # Stage I base ensemble (B_0), offset AFT, residual hazard head (B) & distillation
│   ├── representations.py    # Stage II LGE signal extractors (v1, v2, v3) & 27-region masked transformer
│   ├── ordering.py           # Stage II OOB donor weights, 2/3 consensus vote gate & step-size scaling
│   ├── pipeline.py           # Self-contained refitted pipeline and temporal/scanner holdout splits
│   └── metrics.py            # IPCW truncated Uno C, grouped bootstrap CIs and pairwise auditing
└── results/                  # Audited aggregate summary files underlying manuscript figures & tables
```

## Installation

Analyses in the manuscript were performed in **Python 3.12** (CPU for tabular survival models, donor forests and holdout audits; NVIDIA L40 GPU for 3D masked autoencoder and student training).

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Quickstart (synthetic end-to-end verification)

Because individual-level patient records and LGE-CMR scans cannot be shared externally, `demo_synthetic.py` generates artificial multimodal inputs matching the exact feature shapes and runs the calculation path on CPU (split leakage checks, regional masked transformer, three LGE signals $v_1$–$v_3$, two disjoint reference panels, 0–3 opposing-vote gating, lower-overlap and seeded reference pairings, step-size scaling, pairwise corrections/reversals, and 1- and 3-year IPCW Uno concordance with 2,000 grouped bootstrap resamples):

```bash
python demo_synthetic.py
```

## Data privacy and aggregate results

Individual-level clinical records, structured CMR reports and LGE-CMR imaging data from Sichuan Provincial People's Hospital are **not** included in this repository owing to patient privacy protections, institutional data-governance regulations and local ethics approval terms (approval no. 2024-693).

Machine-readable **aggregate** summary files (`results/`) containing zero patient-level data or identifiers are archived here to support numerical inspection of the manuscript's figures and tables.

## Citation

If you find this framework or auditing protocol useful in your research, please cite:

```bibtex
@misc{ma2026scarlet,
  title  = {Clinically anchored multimodal survival modelling integrating cardiac magnetic resonance for nonischaemic dilated cardiomyopathy},
  author = {Ma, Qiang and Peng, Liang and Yi, Huahui and Zhang, Jingcheng and Xu, Ke and Yu, Lequan and Peng, Shengkun},
  year   = {2026},
  note   = {Manuscript under review}
}
```

## License

This code is released under the [MIT License](LICENSE).
