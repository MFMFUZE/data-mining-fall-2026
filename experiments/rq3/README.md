# RQ3 — Final Model Performance Comparison

**Owner:** Daniel Bencomo  
**Course:** CAP 5771, Principles of Data Mining, Fall 2026

The RQ3 task compares Decision Tree, k-NN and Random Forest with majority-class and random-prediction baselines on test metrics, runtime, model complexity and interpretability. RQ3 has a **completed full experiment**. The `compare.py` harness is retained for technical smoke tests and should not be confused with final model evaluation.

## Final settings and reproducibility

- Chosen validation strategy: **3-fold cross-validation**, using Annette's RQ1 Table 4 selections.
- Chosen representation: **1D k-means discretization, 8 bins**, based on Kenneth's RQ2 comparison.
- Decision Tree: maximum depth 10, all features, entropy.
- k-NN: 25 neighbors, Euclidean metric, inverse-square weights.
- Random Forest: 300 estimators, depth 20, `max_features=sqrt`, 4 CPU workers.
- Clean dataset: 30,096 rows; full development train: 25,582; held-out test: 4,514 (last 15% of cleaned rows, no reshuffle).

Run from the project root:

```bash
python -m pip install -r requirements.txt
python -m experiments.rq3.run_part2 --data data/adult.data --selection configs/rq3_threefold_final.json --out results/part2/rq3
```

The full model evaluation fits all preprocessing and all three learned classifiers using development rows only, then scores the reserved test set. It does **not** choose hyperparameters using the final test score.

## Included results

| Output file | Description |
|---|---|
| `results/part2/rq3/rq3_five_model_comparison.csv` | Five models: accuracy, precision, recall, F1 (`>50K`), ROC-AUC, training and prediction timing, train/test accuracy, serialized size |
| `results/part2/rq3/rq3_accuracy_comparison.png` | Train-versus-test accuracy chart |
| `results/part2/rq3/rq3_roc_curves.png` | ROC curves |
| `results/part2/rq3/rq3_metrics_table.png` | Metrics table for the report |
| `results/part2/rq3/rq3_complexity.json` | Decision-tree nodes/leaves/depth, k-NN stored examples and encoded features, Random Forest tree count and nodes |
| `results/part2/rq3/rq3_run_metadata.json` | Experiment settings and row counts; `smoke=false` |

The measured run used an unshuffled last-15% test partition, as in the team's Part 1 workflow. Serialization counts are for whole fitted pipelines, not working-memory/RAM use. CPU timing is hardware-dependent. Model performance conclusions and tradeoffs are written in the group report, not computed as part of this README.

## Technical smoke check (optional, not a final experiment)

```bash
python -m experiments.rq3.compare --config experiments/rq3/smoke_config.json --data data/adult.data --smoke
```

Smoke mode uses reduced development rows; its scores must **not** be reported as test performance. The `configs/team_selection_TEMPLATE.json` file is not an actual RQ1 selection. Use `configs/rq3_threefold_final.json` for final reproducibility.

## Verification and academic integrity

The code package's automated tests have passed (`python -m pytest -q`, six tests in the reviewed working copy). The Google Doc includes RQ3 answers (c)–(f), using the recorded experimental metrics. The student and teammates remain responsible for checking all scientific claims, including selection bias arising from the assignment's repeated use of test scores, and for accurate course-required AI-use disclosure. No AI-written discussion should be submitted as a substitute for student reasoning.

[Full project runbook](../../PART2_README.md) · [Group report](https://docs.google.com/document/d/1Vu4EA3jQ-uCuMI-zkmookbP7Sr8KUZKKxVM3mdD3HPk/edit)
