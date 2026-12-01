"""Integration checks with synthetic rows, not the instructor's final dataset."""
import pandas as pd
import numpy as np
import pytest

from src.data_io import COLUMN_NAMES
from experiments.rq2.run_part2 import run as run_rq2
from experiments.rq1.run_part2 import run as run_rq1
from experiments.rq3.run_part2 import run as run_rq3,load_selection


def synthetic_data(tmp_path, n=230):
    rng=np.random.default_rng(18)
    x=pd.DataFrame({
        'age':rng.integers(18,65,n),'workclass':['Private']*n,
        'fnlwgt':rng.integers(20000,400000,n),
        'education':rng.choice(['HS-grad','Bachelors'],n),
        'education_num':rng.integers(9,15,n),'marital_status':['Never-married']*n,
        'occupation':['Tech-support']*n,'relationship':['Not-in-family']*n,
        'race':['White']*n,'sex':rng.choice(['Female','Male'],n),
        'capital_gain':rng.integers(0,3000,n),'capital_loss':rng.integers(0,1000,n),
        'hours_per_week':rng.integers(20,60,n),'native_country':['United-States']*n,
        'income':['>50K' if (i % 4==0) else '<=50K' for i in range(n)]
    })[COLUMN_NAMES]
    path=tmp_path/'adult.data';x.to_csv(path,index=False,header=False)
    return path


def test_rq2_generates_ten_rows_and_ranges(tmp_path):
    path=synthetic_data(tmp_path)
    out=tmp_path/'rq2'
    table=run_rq2(path,out,smoke=True)
    assert len(table)==10
    assert {'decision_tree_train_f1','decision_tree_test_f1','knn_train_f1','knn_test_f1'} <= set(table.columns)
    assert table['decision_tree_test_f1'].between(0,1).all()
    assert (out/'rq2_bin_ranges.csv').is_file()
    assert (out/'rq2_f1_comparison.png').is_file()


@pytest.mark.parametrize('strategy',['holdout','repeated_holdout','three_fold_cv'])
def test_rq1_to_rq3_settings_valid(tmp_path,strategy):
    path=synthetic_data(tmp_path)
    out=tmp_path/strategy
    selected=run_rq1(path,out,strategy,'original',smoke=True)
    assert set(selected['selected_parameters'])=={'decision_tree','knn','random_forest'}
    selection_path=out/f'rq1_{strategy}_selection.json'
    assert load_selection(selection_path)['selection_strategy']==strategy


def test_rq3_generates_five_models_and_figures(tmp_path):
    path=synthetic_data(tmp_path)
    selected=run_rq1(path,tmp_path/'rq1','holdout','original',smoke=True)
    selection=tmp_path/'rq1'/'rq1_holdout_selection.json'
    result=run_rq3(path,selection,tmp_path/'rq3',smoke=True)
    assert len(result)==5
    assert result['roc_auc'].between(0,1).all()
    assert result['f1_score'].between(0,1).all()
    assert (tmp_path/'rq3'/'rq3_accuracy_comparison.png').is_file()
    assert (tmp_path/'rq3'/'rq3_roc_curves.png').is_file()
