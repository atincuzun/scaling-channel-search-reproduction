"""CPU reconstruction and matched budgets."""
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / 'results'
CAPS = (1, 2, 5, 10, 20, 50)


def cycle_results(data):
    times, budgets = [], []
    for cycle, sub in data.groupby('cycle'):
        t = sub.seconds
        times.append(dict(cycle=cycle, n=len(t), median_s=t.median(), total_s=t.sum(),
                          hours=t.sum()/3600, q25_s=t.quantile(.25), q75_s=t.quantile(.75)))
        for cap in CAPS:
            eligible = sub[sub.params <= cap * 1_000_000]
            best = eligible.acc.max()
            winners = eligible[eligible.acc == best]
            budgets.append(dict(cycle=cycle, cap_m=cap, n=len(eligible), best=best,
                                winners=' '.join(winners.bid), params=winners.params.min()))
    pd.DataFrame(times).to_csv(OUTPUT / 'timing.csv', index=False)
    pd.DataFrame(budgets).to_csv(OUTPUT / 'budgets.csv', index=False)
    print(pd.DataFrame(times).to_string(index=False))
    print('Hours:', data.seconds.sum()/3600, 'quartiles (s):', data.seconds.quantile([.25,.5,.75]).tolist())
    widths = data.channels.str.split().explode().astype(int)
    print('Widths:', len(widths), 'unique:', widths.nunique(), 'non-powers of two:', ((widths & (widths-1)) != 0).mean())
    print('Size quartiles:', data.params.quantile([.25,.5,.75]).tolist())


def extract(data):
    import torch
    from analysis_paper_figs import dynamic_network_features as hooks
    from analysis_paper_figs import analyze_dynamic_features as analysis
    from analysis_paper_figs import confound_audit as audit

    torch.set_num_threads(2)
    torch.manual_seed(17)
    networks, layers, structures = [], [], []
    data = data.assign(strict_cifar100=True, outcome='strict CIFAR-100', error_category='')
    for i, row in enumerate(data.itertuples(index=False)):
        features, trace = hooks.extract_one(row, i)
        if not features['dynamic_ok']:
            raise ValueError(f"{row.cycle}/{row.bid}: {features['dynamic_error']}")
        networks.append(features)
        layers.extend(trace)
        # Match convolution geometry and pooling without conditioning on widths.
        geometry = tuple((item['type'], item.get('kernel_h'), item.get('kernel_w'),
                          item.get('stride_h'), item.get('stride_w'),
                          tuple(item['out_shape'].strip('()').split(',')[-2:]))
                         for item in trace if item['type'] == 'Conv2d' or 'Pool' in item['type'])
        structures.append(str(geometry))
    net = pd.DataFrame(networks)
    counts = net[['cycle','bid','acc','all_depth','all_channels','total_params']].rename(columns={'total_params':'params'})
    counts.to_csv(OUTPUT / 'widths.csv', index=False)
    if not counts.params.eq(data.params).all() or not counts.all_channels.eq(data.channels).all():
        raise ValueError('CPU network measurements differ from the submitted proposal table')
    print('Verified archived widths and parameter counts:', len(net), flush=True)
    layers = pd.DataFrame(layers)
    resolved = analysis.build_resolution_features(net, layers)
    frame = audit.combine_features(data, resolved, layers)
    matched_rows = data[['cycle','bid','depth','params','acc','width_group']].copy()
    matched_rows['geometry'] = structures
    keys = ['depth','geometry','eval_batch','eval_lr','eval_momentum','eval_transform',
            'code_uses_nesterov','code_uses_dropout','code_uses_weight_decay']
    matched_rows = matched_rows.merge(frame[['cycle','bid']+keys[2:]], on=['cycle','bid'],validate='one_to_one')
    both = matched_rows.groupby(keys,dropna=False).width_group.transform('nunique') == 2
    paired = matched_rows[both].sort_values('acc',ascending=False).drop_duplicates(keys+['width_group'])
    paired.sort_values(keys).to_csv(OUTPUT/'matched_structure.csv',index=False)
    print('Structural groups containing both width classes:',len(paired)//2)
    summary, corr = analysis.resolution_summaries(resolved)
    matched = analysis.matched_budget_analysis(resolved)
    partial = audit.partial_correlation_table(frame)
    groups = audit.group_differences(frame)
    ranks = audit.predictive_cv(frame)
    metrics, _, predictions = analysis.predictive_model(resolved, importance_scores=False)
    for name, result in {
        'resolution': summary, 'correlations': corr, 'quartiles': matched,
        'predictions': predictions, 'validation': pd.DataFrame(metrics['metrics']),
        'partial': partial, 'deciles': groups, 'ranks': ranks,
    }.items():
        result.to_csv(OUTPUT / f'{name}.csv', index=False)
