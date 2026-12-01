"""Mechanical dataset inventory for Deliverable 2 report, not interpretation."""
import argparse
import json
from pathlib import Path
import pandas as pd
from src.data_io import load_adult
from src.project_split import development_and_holdout


def run(source, output):
    data=load_adult(source)
    dev,test=development_and_holdout(data)
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    records=[]
    for split,frame in [('development',dev),('test',test)]:
        for feature in frame:
            column=frame[feature]
            row={'split':split,'feature':feature,'dtype':str(column.dtype),
                 'rows':len(column),'n_unique':int(column.nunique()),'missing':int(column.isna().sum())}
            if pd.api.types.is_numeric_dtype(column):
                row.update({'mean':float(column.mean()),'median':float(column.median()),
                            'std':float(column.std()),'minimum':float(column.min()),
                            'maximum':float(column.max())})
            else:
                row.update({'top_category':str(column.mode().iloc[0]),
                            'top_count':int(column.value_counts().iloc[0])})
            records.append(row)
    pd.DataFrame(records).to_csv(out/'dataset_attribute_summary.csv',index=False)
    pd.DataFrame([{'split':label,'income':cls,'count':int(count),'share':count/len(frame)}
                  for label,frame in [('development',dev),('test',test)]
                  for cls,count in frame['income'].value_counts().items()]).to_csv(out/'dataset_class_distribution.csv',index=False)
    info={'raw_rows':len(data),'missing_row_count':int(data.isna().any(axis=1).sum()),
          'duplicates_in_raw':int(data.duplicated().sum()),'duplicates_after_missing_row_removal':int(data.dropna().duplicated().sum()),
          'clean_rows':len(dev)+len(test),'development_rows':len(dev),'test_rows':len(test),
          'split_rule':'Last rounded 15 percent of cleaned records; no additional shuffle'}
    (out/'dataset_counts.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(info)
    return info

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',required=True);parser.add_argument('--out',default='results/part2/dataset')
    args=parser.parse_args();run(args.data,args.out)
