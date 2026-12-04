# Optimizing Digital Marketing Campaigns Using a Multi-Level Genetic Algorithm

Final-year (B.Sc. Computer Science, Semester VI) research project, Mithibai College / University of Mumbai, 2024-2025.
Supervised by Dr. Ashish Gavande and Dr. Jayshree Ravi.

**Full paper:** `MLGA_Digital_Marketing_Research_Paper.pdf` (this repo; archived copy via the Zenodo DOI badge once added below)

## Contents
- `MLGA_Digital_Marketing_Research_Paper.pdf` — the paper (literature review, methodology, implementation, results, limitations)
- `experiments.py` — independent re-implementation of the NSGA-II baseline comparison and sensitivity sweep reported in Section 5.3 (Tables V-VI)
- `results_hv.csv`, `results_summary.csv`, `results_sensitivity.csv` — outputs of `experiments.py` on the dataset below, used directly in Tables V and VI
- `digital_marketing_campaign_dataset.csv` (not included here — see Data below)

## Data
R. El Kharoua, "Predict Conversion in Digital Marketing Dataset," Kaggle, 2024, doi: 10.34740/KAGGLE/DSV/8742946 (synthetic, 8,000 records).

## Reproducing Table V / VI
```
pip install numpy pandas scipy
python experiments.py path/to/digital_marketing_campaign_dataset.csv
```

## Citation
See `CITATION.cff` or the Zenodo DOI badge above once this repository is archived.
