from __future__ import annotations
import pandas as pd
import numpy as np

SENTINELS = {-1, -999, 999, 9999, -9999}

def _max_constant_run(frame: pd.DataFrame, column: str, group_column: str = 'location'):
    """Find the longest same-reading run after date sorting, within each hall group."""
    best = {'rows': 0, 'start_date': None, 'end_date': None, 'value': None, 'group': None}
    work = frame.copy()
    work['date'] = pd.to_datetime(work['date'])
    for group, part in work.groupby(group_column, dropna=False):
        part = part.sort_values(['date', 'record_id']).reset_index(drop=True)
        run_id = part[column].ne(part[column].shift()).cumsum()
        for _, run in part.groupby(run_id):
            span = (run['date'].max() - run['date'].min()).days
            if len(run) >= 5 and span >= 14 and len(run) > best['rows']:
                best = {'rows': int(len(run)), 'start_date': run['date'].min().date().isoformat(),
                        'end_date': run['date'].max().date().isoformat(), 'value': run[column].iloc[0], 'group': group}
    return best

def audit_data(train: pd.DataFrame, holdout: pd.DataFrame):
    numeric = train.select_dtypes(include=np.number).columns.tolist()
    sentinel_hits = {}
    for col in numeric:
        hits = train[col].isin(SENTINELS)
        if hits.any(): sentinel_hits[col] = {'value_counts': train.loc[hits, col].value_counts().to_dict(), 'count': int(hits.sum())}
    stuck = {}
    for col in numeric:
        if col in {'record_id', 'occupancy_pct'}: continue
        run = _max_constant_run(train, col)
        if run['rows']: stuck[col] = run
    clean_language = train['language'].map(_normalize_language)
    return {
        'leaking_columns': sorted(set(train.columns) - set(holdout.columns) - {'occupancy_pct', 'record_id', 'date'}),
        'duplicate_extra_rows': int(train.duplicated().sum()),
        'target_typos_10x_count': int((train['occupancy_pct'] > 100).sum()),
        'sentinel_hits': sentinel_hits,
        'stuck_sensor_runs': stuck,
        'language_raw_levels': int(train['language'].nunique(dropna=False)),
        'language_true_levels': int(clean_language.nunique(dropna=False)),
        'language_counts': train['language'].value_counts(dropna=False).to_dict(),
        'location_price_summary': train.groupby('location')['ticket_price_rs'].agg(['min', 'median', 'max']).to_dict('index'),
        'mall_price_rows_needing_unit_conversion': int(((train['location'] == 'Mall') & (train['ticket_price_rs'] > 1000)).sum()),
    }

def _normalize_language(value):
    if pd.isna(value): return 'unknown'
    s = str(value).strip().lower().replace('.', '')
    return {'eng':'english', 'hin':'hindi', 'reg':'regional'}.get(s, s)

def main():
    import json
    train = pd.read_csv('data/raw/train.csv')
    holdout = pd.read_csv('data/raw/holdout_features.csv')
    print(json.dumps(audit_data(train, holdout), indent=2, default=str))

if __name__ == '__main__': main()
