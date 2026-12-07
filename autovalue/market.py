"""Descriptive market summaries and transparent comparable-vehicle retrieval."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

PRICE = 'price_inr'


def market_summary(df, min_count=10):
    return (df.groupby(['brand', 'year'], as_index=False)[PRICE]
            .agg(n='size', median='median', p25=lambda x: x.quantile(.25),
                 p75=lambda x: x.quantile(.75))
            .query('n >= @min_count').reset_index(drop=True))


def comparables(reference, vehicle, k=5, exclude_group=None):
    """Rank same-brand records by specification distance, never by target price.

    Weights/scales are engineering choices, not tuned against test labels.
    Prefer exact variant when at least k distinct candidate groups exist.
    """
    if k < 1:
        raise ValueError('k must be positive')
    candidates = reference.loc[reference.brand.eq(vehicle['brand'])].copy()
    if exclude_group is not None:
        candidates = candidates[candidates.group_id.ne(exclude_group)]
    if candidates.empty:
        return candidates.assign(distance=pd.Series(dtype=float), match_scope=pd.Series(dtype=str))
    exact = candidates[candidates.name.eq(vehicle['name'])]
    scope = 'same variant' if exact.group_id.nunique() >= k else 'same brand'
    if scope == 'same variant':
        candidates = exact.copy()
    distance = pd.Series(0., index=candidates.index)
    for col, scale, weight in [('year', 5, 2), ('km_driven', 50000, 2),
                               ('engine_cc', 500, 1), ('power_bhp', 50, 1), ('seats', 2, .5)]:
        value = vehicle.get(col)
        if pd.notna(value):
            distance += weight * ((candidates[col] - float(value)).abs() / scale).clip(upper=3).fillna(1.)
    for col, weight in [('name', 3), ('fuel', 1), ('transmission', 1), ('owner', .5)]:
        value = vehicle.get(col)
        if pd.notna(value) and value != 'unknown':
            distance += weight * candidates[col].ne(value).astype(float)
    candidates['distance'] = distance
    candidates['match_scope'] = scope
    # Stable tie-breaking without target values; one row per heuristic vehicle group.
    return (candidates.sort_values(['distance', 'group_id'], kind='stable')
            .drop_duplicates('group_id').head(k).reset_index(drop=True))


def run(df, output):
    output.mkdir(parents=True, exist_ok=True)
    market_summary(df).to_csv(output/'market_by_brand_year.csv', index=False)
    (df.groupby('brand')[PRICE].agg(n='size', median='median', p25=lambda x:x.quantile(.25),
        p75=lambda x:x.quantile(.75)).query('n >= 10').sort_values('n', ascending=False)
        .to_csv(output/'market_by_brand.csv'))
    (df.groupby(['fuel','transmission'])[PRICE].agg(n='size',median='median')
        .query('n >= 10').to_csv(output/'market_by_fuel_transmission.csv'))


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=Path('data/processed/cars.csv')); p.add_argument('--output',type=Path,default=Path('artifacts/market')); a=p.parse_args()
    run(pd.read_csv(a.data,dtype={'group_id':str}),a.output)
