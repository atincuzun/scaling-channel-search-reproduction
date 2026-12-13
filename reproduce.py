"""Reproduce the companion paper from the archived one-epoch evaluations."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'scripts'))
from analysis_paper_figs import paper_plots
from measure import OUTPUT, cycle_results, extract

DATA = ROOT / 'data'


def load():
    ledger = pd.read_csv(DATA / 'inventory.csv').rename(columns={'attempt':'bid'})
    if ledger.duplicated(['cycle','bid']).any() or ledger.groupby('cycle').size().to_dict() != {f'A{i}':250 for i in range(9)}:
        raise ValueError('Expected 250 unique records per cycle')
    valid = ledger.has_eval_info.eq(1) & ledger.has_1json.eq(1) & ledger.dataset.eq('cifar-100')
    ledger['status'] = np.select([ledger.error.eq('ERRFILE'), valid, ledger.has_eval_info.eq(1)],
                                 ['code_error','strict_cifar100','other_dataset'], 'no_output')
    accounting = pd.crosstab(ledger.cycle, ledger.status)
    accounting['attempts'] = accounting.sum(axis=1)
    accounting['validity_pct'] = 100 * accounting.strict_cifar100 / accounting.attempts
    accounting.to_csv(OUTPUT / 'accounting.csv')
    complete = accounting.drop('A8')
    complete.to_csv(OUTPUT / 'rrpr_cycle_accounting.csv')
    cohort = ledger[ledger.status.eq('strict_cifar100') & ledger.cycle.ne('A8')]
    data = pd.read_csv(DATA / 'proposals.csv').merge(cohort[['cycle','bid','accuracy']],
                on=['cycle','bid'],how='outer', validate='one_to_one')
    if len(data) != 462 or not data.acc.eq(data.accuracy).all():
        raise ValueError('Strict cohort mismatch')
    data['cycle_idx'] = data.cycle.str[1:].astype(int)
    data['candidate_idx'] = data.bid.str[1:].astype(int)
    data = data.sort_values(['cycle_idx','candidate_idx']).reset_index(drop=True)
    records = []
    for row in data.itertuples():
        path = DATA / 'models' / row.cycle / row.bid
        record = json.loads((path/'1.json').read_text())[0]
        args = json.loads((path/'eval_info.json').read_text())['eval_args']
        if record['accuracy'] != row.acc or args['dataset'] != 'cifar-100' or record['duration'] <= 0:
            raise ValueError(f'Bad record: {path}')
        prm = args['prm'] | json.loads((path/'proposal.json').read_text())
        records.append(dict(path=str(path), prm_json=json.dumps(prm), seconds=record['duration']/1e9))
    return pd.concat([data, pd.DataFrame(records)], axis=1), complete.reset_index()


def tables(data):
    scores = data.groupby('cycle').acc
    summary = scores.agg(['count','mean','sem','median','max'])
    for q in (25,75,90):
        summary[f'q{q}'] = scores.quantile(q/100)
    for k in (5,10):
        summary[f'top{k}_mean'] = scores.apply(lambda s:s.nlargest(k).mean())
    summary['cummax'] = summary['max'].cummax()
    summary.to_csv(OUTPUT/'rrpr_cycle_accuracy.csv')
    trends = []
    for name in ['mean','median','q90','max','top5_mean','top10_mean']:
        fit = stats.linregress(range(8), summary[name])
        trends.append(dict(metric=name,slope=fit.slope,p=fit.pvalue))
    pd.DataFrame(trends).to_csv(OUTPUT/'trend_tests.csv',index=False)
    cols = ['cycle','bid','acc','depth','params','channels']
    data[cols].to_csv(OUTPUT/'rrpr_strict_cifar100.csv',index=False)
    data.nlargest(8,'acc')[cols].to_csv(OUTPUT/'top_models.csv',index=False)
    data['width_group'] = data.channels.map(lambda s:'mixed' if any(w & (w-1) for w in map(int,s.split())) else 'powers')
    data.groupby('width_group').acc.agg(['count','mean','max']).to_csv(OUTPUT/'width_groups.csv')
    winners = data.sort_values('acc',ascending=False).drop_duplicates(['depth','width_group'])
    winners = winners.sort_values(['depth','width_group'])[cols+['width_group']]
    winners.to_csv(OUTPUT/'depth_winners.csv',index=False)
    print(winners.to_string(index=False))
    if not np.isclose(data.acc.max(),.3676) or data.width_group.eq('mixed').sum()!=193:
        raise ValueError('Unexpected best score or width classification')
    cycle_results(data)
    return summary.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract',action='store_true',help='Execute archived model definitions on CPU and verify the feature analysis')
    parser.add_argument('--figure-dir', type=Path, default=OUTPUT/'figs', help='Destination for the eight PDF figures')
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    args.figure_dir.mkdir(parents=True,exist_ok=True)
    data, counts = load()
    summary = tables(data)
    reference = DATA/'reference'
    if args.extract:
        extract(data)
        for path in reference.glob('*.csv'):
            pd.testing.assert_frame_equal(pd.read_csv(path),pd.read_csv(OUTPUT/path.name),
                                          check_exact=False,rtol=1e-5,atol=1e-7)
        print('Dynamic results agree with the archived reference tables.')
    paper_plots.render(OUTPUT if args.extract else reference, args.figure_dir, data, counts, summary, OUTPUT)
    print(f'Verified: 2000 attempts, 462 CIFAR-100 results. Tables: results/. Figures: {args.figure_dir}')


if __name__ == '__main__':
    main()
