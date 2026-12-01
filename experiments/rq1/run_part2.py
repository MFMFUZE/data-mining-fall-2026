"""RQ1: holdout, three repeated holdouts, or stratified 3-fold CV.

For every combination, report mean training, validation and test F1 as asked
by the assignment. Select settings *only* using validation F1. The repeated
use of the reserved test scores is prescribed by the handout but should be
acknowledged as a limitation; never use those scores to choose candidates.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.data_io import load_adult
from src.project_split import development_and_holdout
from experiments.rq1.hyperparameter_grid import CLASSIFIERS, configurations
from experiments.rq3.compare import make_pipeline


def jsonable_params(params):
    """Convert Python custom neighbor-weight callable to a portable JSON label."""
    result = {}
    for k,v in params.items():
        result[k] = v.__name__ if callable(v) else v
    return result


def folds_for(strategy, x, y):
    if strategy == 'holdout':
        a,b = train_test_split(range(len(y)),test_size=.2,stratify=y,random_state=0)
        yield (a,b)
    elif strategy == 'repeated_holdout':
        for seed in (0,1,2):
            a,b=train_test_split(range(len(y)),test_size=.2,stratify=y,random_state=seed)
            yield (a,b)
    elif strategy == 'three_fold_cv':
        yield from StratifiedKFold(n_splits=3,shuffle=True,random_state=0).split(x,y)
    else:
        raise ValueError('Unknown strategy')


def run(data_file, output_directory, strategy, representation, bins=None, smoke=False):
    if representation not in ('original','equal_width','equal_depth','kmeans'):
        raise ValueError('Pick RQ2 representation: original/equal_width/equal_depth/kmeans')
    if representation != 'original' and bins not in (3,5,8):
        raise ValueError('Select 3, 5 or 8 bins')
    method = None if representation == 'original' else representation
    dev, test=development_and_holdout(load_adult(data_file))
    if smoke:
        dev=dev.sample(n=min(540,len(dev)),random_state=15)
        test=test.sample(n=min(120,len(test)),random_state=15)
    x=dev.drop(columns='income').reset_index(drop=True)
    y=dev.income.reset_index(drop=True)
    xt=test.drop(columns='income');yt=test.income
    splits=list(folds_for(strategy,x,y))
    out=Path(output_directory);out.mkdir(parents=True,exist_ok=True)
    selection={}
    for model_name,klass in CLASSIFIERS.items():
        rows=[]
        settings=list(configurations(model_name))
        if smoke:settings=settings[:1]
        for config_id,params in enumerate(settings,1):
            metrics=[]
            for ti,vi in splits:
                x_train,y_train=x.iloc[ti],y.iloc[ti]
                x_valid,y_valid=x.iloc[vi],y.iloc[vi]
                m=make_pipeline(x_train,klass(**params),discretization_method=method,n_bins=bins or 3)
                m.fit(x_train,y_train)
                pred_train=m.predict(x_train)
                pred_valid=m.predict(x_valid)
                pred_test=m.predict(xt)
                metrics.append({'train_f1':f1_score(y_train,pred_train,pos_label='>50K',zero_division=0),
                                'validation_f1':f1_score(y_valid,pred_valid,pos_label='>50K',zero_division=0),
                                'test_f1':f1_score(yt,pred_test,pos_label='>50K',zero_division=0)})
            row={'combination_id':config_id,**jsonable_params(params)}
            for field in ('train_f1','validation_f1','test_f1'):
                row[field]=sum(m[field] for m in metrics)/len(metrics)
            rows.append(row)
        table=pd.DataFrame(rows).sort_values('combination_id')
        table.to_csv(out/f'rq1_{strategy}_{model_name}.csv',index=False)
        # Companion Markdown table with the best *validation* score highlighted.
        cols=list(table.columns)
        lines=[f'# RQ1: {model_name} — {strategy}',
               'All rows are measured by this script; **bold** highlights the maximum validation F1.',
               '| ' + ' | '.join(cols) + ' |',
               '|' + '|'.join([':--']+['--:']*(len(cols)-1)) + '|']
        best_valid=table['validation_f1'].max()
        for _, r in table.iterrows():
            cells=[]
            for col in cols:
                value=r[col]
                label=f'{value:.4f}' if col.endswith('_f1') else str(value)
                if col=='validation_f1' and abs(value-best_valid)<1e-12:
                    label='**'+label+'**'
                cells.append(label)
            lines.append('| ' + ' | '.join(cells) + ' |')
        (out/f'rq1_{strategy}_{model_name}.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        # The selection below deliberately consults validation F1 only.
        best=table.sort_values(['validation_f1','combination_id'],ascending=[False,True]).iloc[0]
        params={k:best[k] for k in jsonable_params(settings[0])}
        # pandas converts None to NaN when a column includes both numeric/str and None.
        params=jsonable_params(settings[int(best.combination_id)-1])
        selection[model_name]=params
        print(f'{strategy}: {model_name} winner #{int(best.combination_id)} '+
              f'validation F1={best.validation_f1:.4f}',flush=True)
    selected={'selection_strategy':strategy,
              'representation':{'method':method,'bins':bins if method is not None else None},
              'selected_parameters':selection,
              'notice':'SMOKE ONLY: DO NOT REPORT AS FINAL' if smoke else 'Selected using validation F1 only'}
    (out/f'rq1_{strategy}_selection.json').write_text(json.dumps(selected,indent=2),encoding='utf-8')
    return selected


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True)
    p.add_argument('--out',default='results/part2/rq1')
    p.add_argument('--strategy',required=True,choices=('holdout','repeated_holdout','three_fold_cv'))
    p.add_argument('--representation',required=True,choices=('original','equal_width','equal_depth','kmeans'))
    p.add_argument('--bins',type=int,choices=(3,5,8),default=None)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    run(args.data,args.out,args.strategy,args.representation,args.bins,args.smoke)
