# Principles of Data Mining — Fall 2026

**CAP 5771 | Deliverable 2 submission package | Team of three**

This repository contains the team's Adult Income classification project: RQ1 model-selection comparisons, RQ2 feature discretization, and RQ3 evaluation of Decision Tree, k-nearest neighbors, and Random Forest against majority-class and random baselines. The final report and supporting experimental outputs have been assembled. **Independent review of the conclusions and RQ1 reproducibility evidence remains the team's responsibility.**

## Team and research questions

| Question | Responsibility | Owner |
|---|---|---|
| RQ1 | Holdout, repeated holdout (seeds 0/1/2), and 3-fold cross-validation; hyperparameter selection | Annette Garcia |
| RQ2 | Original features vs. equal-width, equal-depth and 1D k-means discretization at 3, 5 and 8 bins | Kenneth Currier |
| RQ3 | Five classifiers, test-set metrics, runtime, complexity and interpretability | Daniel Bencomo |

## Final experiment selections

- Cleaned Adult dataset: **30,096 records** from 32,527 source rows after removal of missing rows and duplicates.
- Development set: **25,582** rows; reserved test set: **4,514** rows (the last 15% of the cleaned rows, **without reshuffling**).
- Feature representation: **one-dimensional k-means discretization with 8 bins**, selected from RQ2.
- Model-selection strategy for RQ3: **3-fold cross-validation**, using the settings shown in Annette's RQ1 Table 4.
- Confirmed RQ3 configuration: [`configs/rq3_threefold_final.json`](configs/rq3_threefold_final.json).
- RQ3 full five-model results are in `results/part2/rq3/` and are distinct from preliminary smoke tests.

The models use fitting/preprocessing on development data; the reserved test rows are not used for fitting. The assignment's requirement to display test scores for multiple candidate representations/configurations creates a possible test-reuse limitation that the group should acknowledge in its analysis.

## Reproduce the included outputs

Run from the extracted project directory (the folder containing `requirements.txt`):

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.dataset_summary --data data/adult.data --out results/part2/dataset
python -m experiments.rq2.run_part2 --data data/adult.data --out results/part2/rq2
python -m experiments.rq3.run_part2 --data data/adult.data --selection configs/rq3_threefold_final.json --out results/part2/rq3
```

The **Canvas submission copy includes** `data/adult.data`; the public GitHub repository excludes the instructor-provided dataset and large generated results. The RQ1 commands for reproducing its selection tables are in [PART2_README.md](PART2_README.md). RQ1's original machine-readable result CSVs are **not yet included in this working package**, although the corresponding tables are present in the group report; do not claim that those RQ1 outputs have been independently reproduced from this ZIP.

## Package contents

```text
CAP5771_Part2_Review_Directory/
├── README.md                 # Start here
├── PART2_README.md           # Full command-by-command runbook
├── FINAL_SUBMISSION_CHECKLIST.txt
├── requirements.txt
├── data/adult.data           # Supplied input file (Canvas copy only)
├── configs/rq3_threefold_final.json
├── src/                     # Cleaning, splitting, statistics
├── experiments/rq1/         # RQ1 grid and runner
├── experiments/rq2/         # RQ2 discretization and runner
├── experiments/rq3/         # RQ3 runner and technical smoke harness
├── results/part2/dataset/   # Dataset statistics
├── results/part2/rq2/       # Ten-representation table, ranges, graph
├── results/part2/rq3/       # Full five-model metrics, figures, complexity
└── tests/                   # Automated checks
```

## Report and related material

- [Team Google Doc](https://docs.google.com/document/d/1Vu4EA3jQ-uCuMI-zkmookbP7Sr8KUZKKxVM3mdD3HPk/edit) — combined report with RQ1, RQ2, RQ3, tables, figures and written discussion.
- [CAP 5771 project folder](https://drive.google.com/drive/folders/1iqnPIN3G5rgCF1yLnxTMtcvWTn0cGRX9) — report PDF, code package, supporting files.
- [Public source repository](https://github.com/MFMFUZE/data-mining-fall-2026).
- Source dataset: Becker, B. & Kohavi, R. (1996), *Adult*, UCI Machine Learning Repository, https://doi.org/10.24432/C5XW20.

## Submission and academic integrity

**Canvas requires a directory, not a ZIP alone.** Extract the project ZIP and upload the extracted directory to the group's Canvas page; upload the report PDF as required. Keep the folder structure intact. Verify the report, model-selection process, data leakage limitations and course AI-use disclosure with the team before submission. AI-generated/restructured experiment code must be disclosed as required; the instructor requires the final scientific reasoning to be the students' own.
