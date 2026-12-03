"""RQ3: compare two baselines and three classifiers after RQ1 selection.

This produces code-derived measurements/figures. The group supplies the selected
feature representation and hyperparameters; this script does not choose them.
It scores the reserved test set as explicitly required in Deliverable 2.
"""
import argparse
import io
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

from src.data_io import load_adult
from src.project_split import development_and_holdout
from experiments.rq1.hyperparameter_grid import inverse_square_weights
from experiments.rq3.compare import make_pipeline, complexity

MODEL_TYPES = {'decision_tree':DecisionTreeClassifier, 'knn':KNeighborsClassifier, 'random_forest':RandomForestClassifier}


def load_selection(config_file):
    config = json.loads(Path(config_file).read_text(encoding='utf-8'))
    if config.get('selection_strategy') not in {'holdout','repeated_holdout','three_fold_cv'}:
        raise ValueError('Select a RQ1 strategy: holdout, repeated_holdout, three_fold_cv')
    representation = config.get('representation', {})
    method = representation.get('method')
    if method not in {None, 'equal_width','equal_depth','kmeans'}:
        raise ValueError('RQ2 method must be null, equal_width, equal_depth, or kmeans')
    bins = representation.get('bins')
    if method is not None and (type(bins) is not int or bins not in {3,5,8}):
        raise ValueError('Select 3, 5 or 8 bins from RQ2')
    selected = config.get('selected_parameters', {})
    if set(selected) != set(MODEL_TYPES):
        raise ValueError('Selected settings from RQ1 required for DT, k-NN, and RF')
    if any(not isinstance(value,dict) or not value for value in selected.values()):
        raise ValueError('Model configurations may not be empty; provide RQ1-selected parameters')
    for name,settings in selected.items():
        if name == 'knn' and settings.get('weights') == 'inverse_square_weights':
            settings['weights'] = inverse_square_weights
        MODEL_TYPES[name](**settings)
    return config


def metrics(y, predicted, probability):
    binary = (y == '>50K').astype(int)
    return {'accuracy':accuracy_score(y,predicted),
            'precision':precision_score(y,predicted,pos_label='>50K',zero_division=0),
            'recall':recall_score(y,predicted,pos_label='>50K',zero_division=0),
            'f1_score':f1_score(y,predicted,pos_label='>50K',zero_division=0),
            'roc_auc':roc_auc_score(binary,probability)}


def run(data_file, config_file, output_directory, smoke=False):
    config = load_selection(config_file)
    dev, test = development_and_holdout(load_adult(data_file))
    if smoke:
        dev = dev.sample(n=min(450,len(dev)),random_state=12)
        test = test.sample(n=min(150,len(test)),random_state=12)
    x_train,y_train = dev.drop(columns='income'),dev.income
    x_test,y_test = test.drop(columns='income'),test.income
    representation = config['representation']; method=representation.get('method')
    bins=representation.get('bins') or 3
    chosen=config['selected_parameters']
    estimators={
        'majority_baseline':DummyClassifier(strategy='most_frequent'),
        'random_baseline':DummyClassifier(strategy='stratified', random_state=42),
    }
    estimators.update({name: make_pipeline(x_train,MODEL_TYPES[name](**params),method,bins)
                      for name,params in chosen.items()})
    results=[]; details={}; roc_data=[]
    for name,model in estimators.items():
        if name == 'decision_tree':
            # A fixed seed improves reproducibility; this is not a tuned grid parameter.
            model.named_steps['model'].set_params(random_state=42)
        elif name == 'random_forest':
            # A fixed seed and four CPU workers; worker count affects timing.
            model.named_steps['model'].set_params(n_jobs=4, random_state=42)
        t0=time.perf_counter(); model.fit(x_train,y_train); fit_seconds=time.perf_counter()-t0
        t0=time.perf_counter(); test_pred=model.predict(x_test); test_seconds=time.perf_counter()-t0
        train_pred=model.predict(x_train)
        probabilities=model.predict_proba(x_test)
        classes=list(model.classes_)
        positive_index=classes.index('>50K')
        prob=probabilities[:,positive_index]
        row={'method':name,**metrics(y_test,test_pred,prob),
             'train_accuracy':accuracy_score(y_train,train_pred),
             'test_accuracy':accuracy_score(y_test,test_pred),
             'training_seconds':fit_seconds,'test_prediction_seconds':test_seconds,
             'runtime_seconds':fit_seconds+test_seconds}
        obj=io.BytesIO(); joblib.dump(model,obj,compress=0)
        row['serialized_bytes']=obj.tell()
        results.append(row); details[name]=complexity(model)
        fpr,tpr,_=roc_curve((y_test=='>50K').astype(int),prob)
        roc_data.append((name,fpr,tpr,row['roc_auc']))
        print(name, f'test F1={row["f1_score"]:.3f}',f'AUC={row["roc_auc"]:.3f}',flush=True)
    frame=pd.DataFrame(results)
    out=Path(output_directory);out.mkdir(parents=True,exist_ok=True)
    frame.to_csv(out/'rq3_five_model_comparison.csv',index=False)
    (out/'rq3_complexity.json').write_text(json.dumps(details,indent=2),encoding='utf-8')
    meta={'selection_strategy':config['selection_strategy'],
          'representation':config['representation'],
          'positive_class':'>50K',
          'development_rows':len(dev),'test_rows':len(test),'smoke':smoke,
          'warning':'Smoke-run metrics are not final results' if smoke else 'Final RQ3 test evaluation'}
    (out/'rq3_run_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(11,5),layout='constrained')
    x=np.arange(len(frame));w=.35
    ax.bar(x-w/2,frame.train_accuracy,width=w,label='Development / training accuracy')
    ax.bar(x+w/2,frame.test_accuracy,width=w,label='Reserved test accuracy')
    ax.set(xticks=x,xticklabels=frame.method,ylabel='Accuracy',ylim=(0,1),
           title='RQ3: Training vs reserved-test accuracy')
    ax.tick_params(axis='x',labelrotation=24);ax.legend();ax.grid(axis='y',alpha=.2)
    fig.savefig(out/'rq3_accuracy_comparison.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,6),layout='constrained')
    for name,fpr,tpr,auc in roc_data:
        ax.plot(fpr,tpr,label=f'{name} (AUC {auc:.3f})')
    ax.plot([0,1],[0,1],'--',label='Chance reference')
    ax.set(xlabel='False positive rate',ylabel='True positive rate',title='RQ3: ROC comparison',xlim=(0,1),ylim=(0,1))
    ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.savefig(out/'rq3_roc_curves.png',dpi=160);plt.close(fig)
    headings=['method','accuracy','precision','recall','f1_score','roc_auc','runtime_seconds']
    best={c:frame[c].max() if c != 'runtime_seconds' else frame[c].min() for c in headings[1:]}
    lines=['# RQ3 — Five-model code-generated comparison','Best values per metric are **bold**; runtime is lower-is-better. Decide interpretation as a team.',
            '| '+ ' | '.join(headings) +' |','|'+'|'.join([':--']+['--:']*6)+'|']
    for _,row in frame.iterrows():
        vals=[str(row.method)]
        for c in headings[1:]:
            v=f'{row[c]:.4f}'
            if abs(row[c]-best[c])<1e-12: v='**'+v+'**'
            vals.append(v)
        lines.append('| '+' | '.join(vals)+' |')
    (out/'rq3_comparison_table.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return frame


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True)
    ap.add_argument('--selection',required=True,help='Team-approved RQ1 selected configurations JSON')
    ap.add_argument('--out',default='results/part2/rq3')
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args();run(args.data,args.selection,args.out,args.smoke)
