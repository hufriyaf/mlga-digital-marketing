# Optimizing Digital Marketing Campaigns Using a Multi-Level Genetic Algorithm

Final-year (B.Sc. Computer Science, Semester VI) research project, Mithibai College / University of Mumbai, 2024-2025.
Supervised by Dr. Ashish Gavande and Dr. Jayshree Ravi.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24822243.svg)](https://doi.org/10.5281/zenodo.24822243)

**Full paper, code, and data (archived together):** https://doi.org/10.5281/zenodo.24822243

## Contents
- `MLGA_Digital_Marketing_Research_Paper.pdf` — the paper (literature review, methodology, implementation, results, limitations)
- `experiments.py` — independent re-implementation of the NSGA-II baseline comparison and sensitivity sweep reported in Section 5.3 (Tables V-VI)
- `results_hv.csv`, `results_summary.csv`, `results_sensitivity.csv` — outputs of `experiments.py` on the dataset below, used directly in Tables V and VI

## Data
R. El Kharoua, "Predict Conversion in Digital Marketing Dataset," Kaggle, 2024, doi: 10.34740/KAGGLE/DSV/8742946 (synthetic, 8,000 records).

## Reproducing Table V / VI
```
pip install numpy pandas scipy
python experiments.py path/to/digital_marketing_campaign_dataset.csv
```
