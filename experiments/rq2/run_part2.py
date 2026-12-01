"""RQ2: produce the 10x4 table required by Deliverable 2 (Sec. 4).

This script produces measurements; students must independently interpret them.
All bin boundaries are learned from DEVELOPMENT data, never from TEST.
Note: The assignment explicitly requests test F1 for all 10 versions; using
that same test to select a winner weakens its status as an untouched holdout.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from src.data_io import load_adult
from src.project_split import development_and_holdout
from experiments.rq2.discretize_3bins import METHODS
from experiments.rq3.compare import make_pipeline


def run(data_file: str, output_directory: str, smoke=False):
    development, test = development_and_holdout(load_adult(data_file))
    if smoke:
        development = development.sample(n=min(350, len(development)), random_state=42)
        test = test.sample(n=min(140, len(test)), random_state=42)
    x_train, y_train = development.drop(columns='income'), development.income
    x_test, y_test = test.drop(columns='income'), test.income
    versions = [(None, None)] + [(method, k) for method in ('equal_width','equal_depth','kmeans') for k in (3,5,8)]
    rows, bins = [], []
    for method, k in versions:
        label = 'original' if method is None else f'{method}_{k}bins'
        row = {'dataset': label, 'method': method or 'original', 'bins': k if k else 0}
        for model_name, classifier in (
            ('decision_tree', DecisionTreeClassifier(random_state=42)),
            ('knn', KNeighborsClassifier()),
        ):
            model = make_pipeline(x_train, classifier, discretization_method=method, n_bins=k or 3)
            begin = time.perf_counter()
            model.fit(x_train, y_train)
            row[f'{model_name}_fit_seconds'] = round(time.perf_counter() - begin, 5)
            row[f'{model_name}_train_f1'] = f1_score(y_train, model.predict(x_train), pos_label='>50K', zero_division=0)
            row[f'{model_name}_test_f1'] = f1_score(y_test, model.predict(x_test), pos_label='>50K', zero_division=0)
            # Both classifiers use exactly the same bin transform and training rows.
            if method and model_name == 'decision_tree':
                cut_points = model.named_steps['discretize'].cut_points_
                for feature, edges in cut_points.items():
                    edges = list(map(float, edges))
                    bounds = [float('-inf')] + edges + [float('inf')]
                    for j in range(len(bounds)-1):
                        bins.append({'dataset': label, 'feature': feature, 'bin': j,
                                     'lower_exclusive': '-inf' if j == 0 else bounds[j],
                                     'upper_inclusive': 'inf' if j == len(bounds)-2 else bounds[j+1]})
        rows.append(row)
        print(f'{label:19s} DT train/test={row["decision_tree_train_f1"]:.3f}/{row["decision_tree_test_f1"]:.3f}  '
              f'k-NN train/test={row["knn_train_f1"]:.3f}/{row["knn_test_f1"]:.3f}', flush=True)
    out = Path(output_directory); out.mkdir(parents=True,exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / 'rq2_results.csv', index=False)
    pd.DataFrame(bins).to_csv(out / 'rq2_bin_ranges.csv', index=False)
    keys = ['decision_tree_train_f1','decision_tree_test_f1','knn_train_f1','knn_test_f1']
    labeled = frame[['dataset']+keys].copy()
    bests = {key: labeled[key].max() for key in keys}
    markdown = ['# RQ2 — Code-generated F1 results',
                'F1 is the binary F1 for the `>50K` class. The top value(s) in each column are **bold**. Results require team interpretation.',
                '| Dataset | DT train F1 | DT test F1 | k-NN train F1 | k-NN test F1 |',
                '|:--|--:|--:|--:|--:|']
    for _,r in labeled.iterrows():
        vals=[]
        for key in keys:
            v=f'{r[key]:.4f}'
            vals.append(f'**{v}**' if abs(r[key]-bests[key])<1e-12 else v)
        markdown.append('| '+str(r['dataset'])+' | '+' | '.join(vals)+' |')
    (out/'rq2_results_table.md').write_text('\n'.join(markdown)+'\n',encoding='utf-8')
    fig,ax=plt.subplots(figsize=(13,5.5),layout='constrained')
    for key in keys:
        ax.plot(frame['dataset'], frame[key], marker='o',label=key.replace('_',' '))
    ax.set(title='RQ2: Classifier F1 by feature representation',xlabel='Dataset variant',ylabel='F1 (>50K)')
    ax.tick_params(axis='x',labelrotation=50)
    ax.legend(loc='best'); ax.grid(alpha=.25)
    fig.savefig(out/'rq2_f1_comparison.png',dpi=150)
    plt.close(fig)
    (out/'rq2_metadata.json').write_text(json.dumps({'dataset_rows_development':len(development),
       'dataset_rows_test':len(test),'positive_class':'>50K','smoke':smoke,
       'repeated_test_scoring_required_by_assignment':True,
       'notes':'Do not use the reserved test scores as a tuning criterion without discussing potential test-set selection bias.'},indent=2),encoding='utf-8')
    return frame


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',required=True)
    parser.add_argument('--out',default='results/part2/rq2')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    run(args.data,args.out,args.smoke)
