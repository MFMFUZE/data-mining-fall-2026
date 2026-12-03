# RQ3 — Model Performance

**Owner:** Daniel Bencomo  
**Course:** CAP 5771, Principles of Data Mining, Fall 2026

**Research question:** How do the classifiers compare in predictive performance, runtime, model size/complexity and interpretability?

## Status

This directory contains an AI-assisted, executed **software scaffold**, not an approved experiment design, verified final findings, or report discussion. The supplied project rules expressly prohibit AI-written evaluation plans, analysis, discussion, and recommendations. Your group must own those parts. Disclose AI-generated/restructured code.

## Run technical check

From the repository root:

```bash
python -m pip install -r requirements.txt
# Place the assigned Adult Income file in data/adult.data OR use --data
python -m experiments.rq3.compare --config experiments/rq3/smoke_config.json --smoke
```

For the original file name, append `--data 'path/to/adult.data(1).txt'`.

The code reserves 15% of the dataset as an untouched test set. It then creates a development-training/validation split; numerical and categorical preprocessing are fitted **only** on development-training rows. All reported metrics are on development validation, never the final test set. In smoke mode only a small portion of development records is used. Smoke output must **not** be cited as project conclusions.

## Fields recorded

- Accuracy, balanced accuracy, macro precision, macro recall, macro F1, positive-class (>50K) F1.
- One-run fit and prediction elapsed time (seconds). These are not stable time benchmarks; the team needs its own justified measurement approach.
- Serialized **entire fitted pipeline** size (bytes), which includes preprocessing objects. This is not a RAM footprint measurement.
- Model structure: Decision Tree nodes/depth/leaves; Random Forest tree count/total nodes/mean depth; k-NN stored training rows/encoded feature count. These are descriptive attributes, not interpretation scores.
- Majority-class and random-prediction baselines.

## Student-owned completion checklist

- [ ] Review the code line by line, test it, and fix issues.
- [ ] Agree on identical split and preprocessing conventions with RQ1 and RQ2; share held-out row IDs or a split manifest.
- [ ] Decide and personally justify model configurations, target metrics, timing methodology, and validation strategy.
- [ ] Run the group-approved setup, preserve exact code version, environment, seeds, and results.
- [ ] Check that generated metrics and complexity measures are correct and comparable.
- [ ] Write your own comparative analysis of predictive performance, runtime, model complexity and interpretability.
- [ ] Log all AI help in the contributions/disclosure section.

## Result placeholders

| Model | Validation metric(s) | Fit time | Predict time | Size | Complexity notes | Interpretability notes |
|---|---|---|---|---|---|---|
| Decision Tree | [your output] | [your output] | [your output] | [your output] | [inspect] | [your writing] |
| k-NN | [your output] | [your output] | [your output] | [your output] | [inspect] | [your writing] |
| Random Forest | [your output] | [your output] | [your output] | [your output] | [inspect] | [your writing] |
| Majority baseline | [your output] | [your output] | [your output] | [your output] | — | [your writing] |
| Random baseline | [your output] | [your output] | [your output] | [your output] | — | [your writing] |


## Integration with RQ2 (Nov 2026)

RQ3 now uses `src.project_split.development_and_holdout` to match the uploaded RQ2 script's **drop missing / drop duplicate / last 15%** test split. The original RQ3 random/stratified holdout was not the same as the group's documented procedure. This change affects all development-validation results; the 15% holdout is still not scored.

`experiments/rq3/smoke_config.json` has an optional `discretization_method` field. Leave it `null` to compare original numeric features, or set it to `equal_width`, `equal_depth`, or `kmeans` for the corresponding RQ2 three-bin representation. In each case, bin cut points are fitted inside the training-only pipeline to avoid validation leakage.

Do not treat smoke-test metrics or configurations as final experiment findings. Coordinate the final hyperparameters and development-validation strategy with RQ1.

## Earlier RQ3 provisional run (December 2026)

Kenneth's RQ2 section selects 1D k-means with 8 bins. Annette's RQ1 Table 4 supplies the 3-fold CV configuration for each classifier. The reproducible candidate configuration is `configs/rq3_threefold_provisional.json`; this is **provisional until the team confirms which validation strategy to carry into RQ3**.

Run from the repository root with the instructor's Adult data in `data/adult.data`:

```bash
python -m experiments.rq3.run_part2 --data data/adult.data --selection configs/rq3_threefold_provisional.json --out results/part2/rq3
```

Produces a five-method test metrics CSV, a train-vs-test accuracy PNG, a ROC curve PNG, a model complexity JSON, and a comparison table in Markdown. The code uses fixed seeds for stochastic classifiers. Random Forest uses four CPU workers; measured runtimes depend on hardware. The team must verify the implementation/results and write its own interpretation. No raw dataset or experiment outputs are committed to GitHub.

## Confirmed RQ3 validation strategy — 3-fold CV

The team has selected **three-fold cross-validation** as the RQ1 strategy to carry into the final RQ3 comparison. The selections match Annette's RQ1 Table 4, using Kenneth's selected RQ2 representation (**1D k-means, 8 bins**). For a named final configuration, use `configs/rq3_threefold_final.json` rather than the earlier provisional file. The model parameters and feature representation are unchanged, so the previously generated full RQ3 measurements remain applicable.

```bash
python -m experiments.rq3.run_part2 \
  --data data/adult.data \
  --selection configs/rq3_threefold_final.json \
  --out results/part2/rq3
```

The full five-model measurements, table, train-versus-test accuracy chart, ROC chart, complexity evidence, and reproduction code are in the [RQ3 final 3-fold CV review package](https://drive.google.com/file/d/11TDeUJgoKZm4ruZHhAVoWiBtej-OAwLv/view).

The group Google Doc now contains the measured RQ3 figures and table. Responses to the interpretive questions (c)–(f) remain for the student to write and justify. This update changes only RQ3 documentation and a new configuration file; RQ1 and RQ2 files are untouched.
