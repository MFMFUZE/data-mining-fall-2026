# Deliverable 2 — Reproducibility Runbook (CAP 5771, Fall 2026)

This runbook describes the **current submission package**, not a proposed future experiment. It documents commands, inputs, available results and outstanding reproducibility limitations. Team-authored analysis and interpretation are in the [group report](https://docs.google.com/document/d/1Vu4EA3jQ-uCuMI-zkmookbP7Sr8KUZKKxVM3mdD3HPk/edit).

## Setup and data split

Run all commands from the extracted project directory, where `requirements.txt` and `data/adult.data` are located:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.dataset_summary --data data/adult.data --out results/part2/dataset
```

For the supplied source file, processing drops 2,408 rows with missing values and 23 remaining duplicate rows, leaving **30,096** cleaned records. The first **25,582** are used for development; the **last 4,514**, without further shuffling, form the reserved test set. The test set is not used in preprocessing fitting or hyperparameter training. Data and class-summary CSV/JSON files are under `results/part2/dataset/`.

## RQ2 — Ten feature representations

```bash
python -m experiments.rq2.run_part2 --data data/adult.data --out results/part2/rq2
```

The runner compares original features and equal-width, equal-depth and 1D k-means discretization at **3, 5 and 8 bins** using default Decision Tree and k-NN settings. Existing outputs:

- `results/part2/rq2/rq2_results.csv` — 10 rows, train/test F1 for both models.
- `results/part2/rq2/rq2_bin_ranges.csv` — per-feature bin boundaries/ranges.
- `results/part2/rq2/rq2_results_table.md` — formatted score table.
- `results/part2/rq2/rq2_f1_comparison.png` — comparison figure.

Kenneth's RQ2 work selected **k-means, 8 bins** for the RQ1/RQ3 continuation. Since the assignment asks for test F1 across all 10 representations, using these same test scores for representation selection may make the final reported performance optimistic. The report should make that limitation clear.

## RQ1 — Holdout, repeated holdout and 3-fold CV

All three strategies use the team's **k-means, 8-bin** representation and the 90-configuration search grid (27 Decision Tree, 36 k-NN, 27 Random Forest). From the project root:

```bash
python -m experiments.rq1.run_part2 --data data/adult.data --out results/part2/rq1 --strategy holdout --representation kmeans --bins 8
python -m experiments.rq1.run_part2 --data data/adult.data --out results/part2/rq1 --strategy repeated_holdout --representation kmeans --bins 8
python -m experiments.rq1.run_part2 --data data/adult.data --out results/part2/rq1 --strategy three_fold_cv --representation kmeans --bins 8
```

Each completed strategy generates per-model CSV and Markdown tables (`rq1_<strategy>_<model>.csv` / `.md`) plus `rq1_<strategy>_selection.json`. Holdout uses an 80/20 development split (seed 0); repeated holdout uses three splits (seeds 0, 1, 2); and 3-fold CV uses three stratified folds. The selection score is positive-class (`>50K`) **validation F1**.

**Evidence limitation:** Annette's 90-combination tables and the selected settings are recorded in the group Google Doc, but the original machine-readable full RQ1 result files are **not present in this ZIP**. These full-grid commands can be time-consuming. A future rerun is not equivalent to claiming the existing tables were independently reproduced or verified. For RQ3 reproduction, use the explicitly recorded and selected configuration below; do not require rerunning RQ1 first.

## RQ3 — Confirmed final 3-fold CV comparison

The selected strategy is **three-fold cross-validation**. Annette's RQ1 Table 4 yields these final settings on Kenneth's k-means 8-bin representation:

| Model | Selected settings |
|---|---|
| Decision Tree | depth 10, all split features, entropy |
| k-NN | 25 neighbors, Euclidean distance, inverse-square distance weights |
| Random Forest | 300 trees, depth 20, square-root feature sampling |

Run the **full evaluation**, not the technical smoke-test harness:

```bash
python -m experiments.rq3.run_part2 --data data/adult.data --selection configs/rq3_threefold_final.json --out results/part2/rq3
```

This refits the three learned classifiers on all **25,582** development rows and evaluates them, plus majority and random baselines, on **4,514** reserved test rows. The existing `results/part2/rq3/` directory contains:

- `rq3_five_model_comparison.csv` — test accuracy, positive-class precision/recall/F1, ROC-AUC, training accuracy, fit time, prediction time, total runtime and serialized pipeline bytes.
- `rq3_accuracy_comparison.png` — training-vs-test accuracy.
- `rq3_roc_curves.png` — ROC curves.
- `rq3_metrics_table.png` — formatted metrics table image.
- `rq3_complexity.json` — model sizes, structural measures.
- `rq3_run_metadata.json` — selected representation/strategy and record counts.

The file `configs/rq3_threefold_final.json` is the agreed configuration; `configs/team_selection_TEMPLATE.json`, `experiments/rq3/smoke_config.json` and the earlier `configs/rq3_threefold_provisional.json` (when present) are **not** the final selection. All reported full results must be distinguished from smoke checks. Timing depends on hardware and includes distinct fit and prediction timings; Random Forest uses four CPU workers.

## Report and final submission

The [Google Doc report](https://docs.google.com/document/d/1Vu4EA3jQ-uCuMI-zkmookbP7Sr8KUZKKxVM3mdD3HPk/edit) includes the RQ2 discretization evidence, RQ1 tables, RQ3 five-model metrics and figures, answers to RQ3 questions (c)–(f), and overall discussion. The team must independently verify and approve scientific interpretations and disclose code assistance in accordance with the course's AI policy; the scripts themselves do not author conclusions.

The [project Drive folder](https://drive.google.com/drive/folders/1iqnPIN3G5rgCF1yLnxTMtcvWTn0cGRX9) holds the current PDF report and the submission ZIP. **The professor requests an extracted directory on Canvas, not the ZIP by itself.** Keep `README.md`, `PART2_README.md`, `requirements.txt`, `data/`, `configs/`, `src/`, `experiments/` and `results/` together when uploading.
