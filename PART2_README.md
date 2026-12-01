# Deliverable 2 — Runbook (CAP 5771, Fall 2026)

This project continues the group's Part 1 code and data cleaning. The three researchers own the results and their interpretation. The scripts automate data preparation, table generation, and plotting; they **do not** write scientific conclusions.

## Data setup

Place the provided Adult Income file at `data/adult.data` (this is included only in the **Canvas working copy**, not in the public GitHub repository). Run commands from the directory containing this README.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.dataset_summary --data data/adult.data --out results/part2/dataset
```

The current supplied file has 32,527 raw rows, 2,408 rows with missing entries, 23 duplicates after dropping the missing rows, and 30,096 clean rows. The group's Part 1 split reserves the **last 4,514 clean rows** for test without an additional shuffle, leaving **25,582 development rows**.

## RQ2 — The required 10 dataset comparisons

```bash
python -m experiments.rq2.run_part2 --data data/adult.data --out results/part2/rq2
```

Outputs include `rq2_results.csv` (10 rows, training/test F1 for default Decision Tree and k-NN), `rq2_bin_ranges.csv`, `rq2_results_table.md` with the top scores bold, and `rq2_f1_comparison.png`. The F1 is the positive (`>50K`) class F1. All discretization cut points are fitted on the development portion only. Do not interpret the scores automatically; the team should decide what to conclude.

The project handout explicitly requests the **test** F1 for all 10 configurations. As a result, selecting a representation from those test numbers would reuse the test set and risk overstating final generalization performance. Keep this distinction clear in the team's own interpretation.

## RQ1 — Model selection, after the team chooses its RQ2 representation

The valid hyperparameter grids contain 27 Decision Tree, 36 k-NN, and 27 Random Forest configurations. Each strategy uses F1 for the `>50K` class for consistency with the Deliverable 2 reporting. Replace `original` in the following commands with `equal_width`, `equal_depth`, or `kmeans` and supply `--bins 3`, `--bins 5`, or `--bins 8` if the team selects discretization.

```bash
python -m experiments.rq1.run_part2 --data data/adult.data --out results/part2/rq1 --strategy holdout --representation original
python -m experiments.rq1.run_part2 --data data/adult.data --out results/part2/rq1 --strategy repeated_holdout --representation original
python -m experiments.rq1.run_part2 --data data/adult.data --out results/part2/rq1 --strategy three_fold_cv --representation original
```

Each command writes one CSV and formatted Markdown table per classifier containing the candidate ID, hyperparameters, training/validation/test F1, and the highest **validation** F1. It also writes `rq1_<strategy>_selection.json` containing settings that can be passed straight to RQ3. Fixed holdout uses an 80/20 development split with seed 0; repeated holdout uses seeds 0, 1, 2; 3-fold CV uses three stratified folds. Each model is trained separately in every fold. With the 90-configuration grid, these are compute-intensive full runs.

Validation F1, not training or test F1, determines each strategy's selected configuration. The assignment requests test F1 for every candidate, but that is another case of repeated test-set use worth discussing.

## RQ3 — Your five-model comparison, after RQ1 selections

Choose **one** completed RQ1 selection file after the team decides which strategy to use:

```bash
python -m experiments.rq3.run_part2 --data data/adult.data --selection results/part2/rq1/rq1_holdout_selection.json --out results/part2/rq3
```

RQ3 refits the selected Decision Tree, k-NN, and Random Forest on **all development rows**, and compares them with majority-class and random-prediction baselines. Outputs:

- `rq3_five_model_comparison.csv`: test accuracy, precision, recall, binary F1, ROC-AUC, fit+test-prediction runtime, training accuracy, and serialized model size
- `rq3_accuracy_comparison.png`: the required training-vs-test accuracy figure
- `rq3_roc_curves.png`: ROC curves for all five methods
- `rq3_complexity.json`: model-specific complexity measurements
- `rq3_comparison_table.md`: formatted comparison table with best values bold

**Do not use an RQ1 smoke-selection file as a final result.** Smoke mode exists only to test code. `configs/team_selection_TEMPLATE.json` is a template, not a real selection.

## Required report components

The group should write its own final explanations: contribution statement, detailed AI-use statement, dataset characteristics and preprocessing; RQ2's bin ranges/table and comparison; RQ1's three strategy tables and discussion; and RQ3's five-model metrics, training/test figure, under/overfitting discussion, baseline comparison, metrics discussion and chosen model rationale. Every table/figure needs a title/caption, labeled axes when appropriate, and highlighted top values.

## Canvas submission

The handout requires a **directory, not a ZIP**, uploaded to the team's Canvas group homepage. Keep `README.md`, `PART2_README.md`, `requirements.txt`, `data/`, `src/`, `experiments/`, and `results/` together. The downloadable ZIP is only for transferring the folder: **extract it before uploading the directory to Canvas**. Do not commit the provided dataset or generated large result files to the public GitHub repository.
