"""Publication plots at the manuscript's 12.2 cm text width."""
import matplotlib
matplotlib.use('pdf')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

INK, BLUE, ORANGE, GRID = '#193246', '#00669A', '#B64B17', '#D9E1E6'
CAPTION = 9
STYLE = {
    'text.usetex': True, 'text.latex.preamble': r'\usepackage[T1]{fontenc}',
    'font.family': 'serif', 'font.serif': ['Computer Modern Roman'],
    'font.size': CAPTION, 'axes.titlesize': CAPTION, 'axes.titleweight': 'normal',
    'xtick.labelsize': CAPTION, 'ytick.labelsize': CAPTION, 'axes.labelsize': CAPTION,
    'axes.titlelocation': 'left', 'axes.labelcolor': INK, 'text.color': INK,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.spines.left': True, 'axes.spines.bottom': True,
    'axes.edgecolor': INK, 'axes.linewidth': .75, 'axes.axisbelow': True, 'axes.grid': True,
    'axes.grid.axis': 'y', 'grid.color': GRID, 'grid.linewidth': .5,
    'xtick.color': INK, 'ytick.color': INK, 'xtick.major.size': 2, 'ytick.major.size': 2,
    'legend.frameon': False, 'legend.fontsize': CAPTION, 'legend.handlelength': 1.2,
    'legend.columnspacing': 1,
}


def accounting(counts):
    fig, ax = plt.subplots(figsize=(4.8, 2.12), layout='constrained')
    total = np.zeros(len(counts))
    for key, label, color in [('strict_cifar100', 'CIFAR-100', '#3f8f5f'), ('other_dataset', 'Other dataset', '#f0c36d'),
                              ('code_error', 'Code/error', '#b5413c'), ('no_output', 'No output', '#9aa3b2')]:
        ax.bar(counts.cycle, counts[key], bottom=total, color=color, label=label, edgecolor='white', linewidth=.5)
        total += counts[key].to_numpy()
    for i, rate in enumerate(counts.validity_pct):
        ax.text(i, total[i] + 6, rf'{rate:.1f}\%', ha='center')
    ax.set(xlabel='Generation cycle', ylabel='Generated candidates', ylim=(0,285))
    ax.set_yticks(range(0, 251, 50))
    ax.set_title('Candidate accounting by complete cycle', loc='center', pad=3)
    fig.legend(loc='outside upper center', ncols=4, handletextpad=.4)
    return fig


def accuracy(cycles):
    fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.48), layout='constrained')
    x = np.arange(len(cycles))
    mean = cycles['mean'].to_numpy()
    ci = (1.96 * cycles['sem']).to_numpy()
    a.fill_between(x, cycles.q25.to_numpy(), cycles.q75.to_numpy(), color='#dce7f3', label='IQR')
    a.fill_between(x, mean-ci, mean+ci, color='#bfd2e7', label=r'95\% CI')
    a.plot(x, mean, 'o-', color='#3165a6', ms=3, lw=1.1, label='Mean')
    a.plot(x, cycles['median'], '--', color='#536273', lw=.95, label='Median')
    a.plot(x, cycles.top5_mean, 's-', color='#df8921', ms=3, lw=1.1, label='Top-5 mean')
    a.set(ylim=(.16,.325), ylabel='One-epoch accuracy', yticks=[.16,.20,.24,.28,.32])
    b.plot(x, cycles['max'], 'o-', color='#9aa5b4', ms=3, lw=.95, label='Best in cycle')
    b.step(x, cycles['max'].cummax(), where='mid', color='#bd3935', lw=1.25, label='Cumulative best')
    b.scatter(x, cycles['max'].cummax(), color='#bd3935', s=10, zorder=3)
    b.axhline(.311, ls='--', color='#6b7280', lw=.85, label='Prior best 0.311')
    b.set(ylim=(.285,.38), ylabel='Best accuracy')
    for ax, title, cols in [(a,'A. Accuracy and upper tail',2), (b,'B. Cumulative best',1)]:
        ax.set_xticks(x, cycles.cycle)
        ax.set_xlabel('Generation cycle')
        ax.set_title(title, pad=42, loc='center')
        ax.legend(loc='lower center', bbox_to_anchor=(.5,1.01), ncols=cols,
                  borderaxespad=0, handletextpad=.35, labelspacing=.24, columnspacing=.7)
    return fig


def frontier(widths):
    fig, ax = plt.subplots(figsize=(4.8, 2.28), layout='constrained')
    colors = ['#21466C','#457AB2','#6F9FC8','#9BC3DD','#E3BF6D','#DB902E','#BC572A','#8E302C']
    for (cycle, rows), color in zip(widths.groupby('cycle'), colors, strict=True):
        ax.scatter(rows.params/1e6, rows.acc, color=color, s=10, alpha=.7, linewidths=0, label=cycle)
    best = widths.groupby('params').acc.max().sort_index()
    front = best[best.cummax().diff().fillna(1) > 0]
    ax.plot(front.index/1e6, front, 'o-', color=INK, lw=1.2, ms=3, label='Frontier')
    for name, shift in [('A0/B134',(-36,6)), ('A6/B102',(-42,1)), ('A6/B190',(5,2))]:
        cycle, bid = name.split('/')
        row = widths[(widths.cycle == cycle) & (widths.bid == bid)].iloc[0]
        ax.annotate(name, (row.params/1e6, row.acc), xytext=shift, textcoords='offset points')
    ax.set_xscale('log')
    ax.set_xticks([.001,.01,.1,1,10,100], ['0.001','0.01','0.1','1','10','100'])
    ax.set(xlabel='Parameters (millions, log scale)', ylabel='One-epoch accuracy', ylim=(0,.41))
    ax.legend(loc='upper left', ncols=3, handletextpad=.2)
    return fig


def profiles(widths):
    counts = widths.all_depth.value_counts()
    depths = sorted(counts[counts >= 10].index)
    fig, axes = plt.subplots(2, 3, figsize=(4.8, 3.35), sharey=True, layout='constrained')
    for ax, depth in zip(axes.flat, depths, strict=True):
        rows = widths[widths.all_depth == depth]
        top = rows.sort_values('acc', ascending=False).head(10)
        bottom = rows.sort_values('acc').head(10)
        x = np.arange(1, depth+1)
        for rows, label, color, weight in [(bottom, 'Lower accuracy', ORANGE, .43),
                                           (top, 'Higher accuracy', '#007555', .63)]:
            for i, channels in enumerate(rows.values_list):
                ax.plot(x, channels, lw=weight, alpha=.68, color=color,
                        label=label if i == 0 else None)
        ax.set_yscale('log', base=2)
        ax.set_yticks([4, 16, 64, 256, 1024, 4096], ['4','16','64','256','1024','4096'])
        ax.tick_params(labelleft=True,pad=1.5)
        ax.set_xticks([1, depth//2, depth])
        ax.set_title(f'{depth} layers', loc='center', pad=3)
        ax.set_xlabel('Layer index', labelpad=1.5)
        ax.set_ylabel(r'\# Output channels', labelpad=1.5)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc='outside upper center', ncols=2)
    return fig


def layer_stats(widths, source):
    rows = []
    for pos in range(widths.all_depth.max()):
        group = widths[widths.all_depth > pos]
        if len(group) < 10:
            break
        w = group.values_list.str[pos].to_numpy(dtype=int)
        rho = stats.spearmanr(w, group.acc).statistic if len(set(w)) > 2 else np.nan
        rows.append((pos+1, len(w), ((w & (w-1)) != 0).mean(), rho))
    table = pd.DataFrame(rows, columns=['layer', 'n', 'nonpow2', 'rho'])
    table.to_csv(source / 'layers.csv', index=False)
    fig, (a,b) = plt.subplots(1, 2, figsize=(4.8, 1.82), layout='constrained')
    a.set_title('A   Non-power-of-two widths')
    a.bar(table.layer, table.nonpow2*100, color=BLUE, width=.72)
    a.set_ylabel(r'Models (\%)')
    b.set_title('B   Width and accuracy')
    b.axhline(0, color=INK, lw=.65)
    b.plot(table.layer, table.rho, 'o-', color=BLUE, ms=3.5, lw=1.1)
    b.set_ylabel('Spearman correlation')
    for ax in (a,b):
        ax.set_xticks([1,4,7,10,13,15])
        ax.set_xlim(.4, 15.6)
        ax.set_xlabel('Convolutional layer index')
    return fig


def resolution(summary, corr):
    fig, (a,b) = plt.subplots(1, 2, figsize=(4.8, 2.35), width_ratios=[1.12,1], layout='constrained')
    a.set_title('A   Parameter allocation')
    res = ['32x32','16x16','8x8','4x4']
    y = np.arange(4)[::-1]
    groups = summary.set_index('group').loc[['all','top_decile','bottom_decile','efficient_high_acc']]
    bottom = np.zeros(4)
    positions = [0, .9, 2, 3.35]
    colors = ['#96C4DC','#E3B558','#34876A','#625F98','#B74B38','#89949F']
    for r, color in zip(res+['2x2','other'], colors):
        values = groups[f'primary_{r}_param_share_mean'].to_numpy()*100
        a.bar(positions, values, bottom=bottom, color=color, edgecolor='white', linewidth=.4,
              label=r.replace('x', r'$\times$'))
        bottom += values
    a.set_xticks(positions, ['All','Top\n10\\%','Bottom\n10\\%','Efficient'])
    a.set(ylim=(0,100), xlabel='Model group', ylabel=r'Mean parameter share (\%)')
    a.legend(loc='lower center', bbox_to_anchor=(.5,1), ncols=3, borderaxespad=0,
             handletextpad=.25, handlelength=.85, columnspacing=.65)
    b.set_title('B   Association with accuracy')
    b.axvline(0, color=INK, lw=.65)
    rho = corr.set_index('feature').spearman_rho
    for metric, marker, color, label in [('param_share','D',INK,'Share'), ('mean_channels','^',ORANGE,'Width')]:
        offset = .1 if metric == 'param_share' else -.1
        b.plot([rho[f'primary_{r}_{metric}'] for r in res], y+offset, marker, ms=5, color=color, label=label)
    b.set(xlabel='Spearman correlation', ylabel='Output resolution')
    b.set_yticks(y, [r.replace('x', r'$\times$') for r in res])
    b.set_ylim(-.45, 3.45)
    b.legend(loc='lower center', bbox_to_anchor=(.5,1), ncols=2, borderaxespad=0, handletextpad=.2)
    for ax in (a,b):
        ax.set_title(ax.get_title(loc='left'), pad=33)
    return fig


def predictions(quartiles, pred):
    fig, (a,b) = plt.subplots(1, 2, figsize=(4.8, 2.05), layout='constrained')
    match = quartiles[(quartiles.bin_type=='param_bin') &
                      (quartiles.feature=='primary_lowres_param_share')].sort_values('bin')
    y = np.arange(4)[::-1]
    a.hlines(y, 100*match.low_mean_acc, 100*match.high_mean_acc, color='#8F9DA8', lw=1.6)
    a.plot(100*match.low_mean_acc, y, 's', color=ORANGE, ms=5, label='Lower')
    a.plot(100*match.high_mean_acc, y, 'o', color=BLUE, ms=5, label='Higher')
    a.set_yticks(y, ['Q1','Q2','Q3','Q4'])
    a.set_ylim(-.5,4.2)
    a.set_title('A   Low-resolution share')
    a.set(xlabel=r'Mean accuracy (\%)', ylabel='Parameter quartile')
    a.legend(loc='upper center', ncols=2, handletextpad=.25)
    b.set_title('B   Five-fold prediction')
    b.scatter(pred.acc*100, pred.pred_acc*100, color=BLUE, s=6, alpha=.5, linewidths=0)
    b.plot([0,40],[0,40], '--', lw=.9, color=ORANGE)
    b.set(xlim=(0,40), ylim=(0,40), xlabel=r'Observed accuracy (\%)', ylabel=r'Predicted accuracy (\%)')
    return fig


def matrix(ax, array, cols, title, *, shaded=False):
    ax.set_title(title, pad=5)
    ax.grid(False)
    ax.set_axis_off()
    widths = [.27,.12,.21,.16,.24] if shaded else [.44,.32,.24]
    cells = ax.table(cellText=array, colLabels=cols, colWidths=widths, cellLoc='center', bbox=[0,0,1,1])
    cells.auto_set_font_size(False)
    cells.set_fontsize(CAPTION)
    for (i,j), cell in cells.get_celld().items():
        cell.set_edgecolor('white')
        if i == 0:
            cell.set_facecolor(INK)
            cell.set_text_props(color='white', text=r'\textbf{' + cols[j] + '}')
        elif j == 0:
            cell.set_facecolor('#E8EEF2')
            cell.set_text_props(ha='left')
        elif shaded:
            v = float(array[i-1][j])
            cell.set_facecolor(plt.cm.Blues(min(.95,.08+1.6*v)) if v>=0 else '#FBE2CA')
            cell.set_text_props(color='white' if v>.3 else INK)
        else:
            cell.set_facecolor('#F3F6F8')


def controls(partial, ranks, deciles):
    fig = plt.figure(figsize=(4.8, 3.05), layout='constrained')
    grid = fig.add_gridspec(2,2, width_ratios=[.92,1.14], height_ratios=[1,1.15])
    a, b, c = fig.add_subplot(grid[0,:]), fig.add_subplot(grid[1,0]), fig.add_subplot(grid[1,1])
    features = ['primary_lowres_param_share','all_middle_over_early','primary_late_over_early','all_nonpow2_frac']
    labels = ['Low-res. share','Middle / early','Late / early','Non-power-of-two']
    sets = ['none_raw_spearman','size_cycle','full_nonchannel_eval_code','full_plus_post_training_diagnostics']
    values = partial.pivot(index='feature', columns='control_set', values='partial_spearman_rho').loc[features,sets]
    table = [[label, *(f'{x:.3f}' for x in row)] for label,row in zip(labels, values.to_numpy())]
    matrix(a, table, ['Feature','Raw','Size + cycle','Full','+ Diagnostics'], 'A   Rank correlation with accuracy', shaded=True)
    order = ['size_cycle_nonchannel_eval_code','nonchannel_eval_code_plus_channel','channel_only']
    rho = ranks.set_index('feature_set').loc[order,'spearman_rho']
    b.set_title('B   Rank prediction')
    bars = b.bar([0,1,2],rho,width=.63,color=[INK, BLUE, ORANGE])
    b.bar_label(bars, fmt='%.3f', padding=2)
    b.set_xticks([0,1,2], ['Controls','Both','Channel'])
    b.set(xlabel='Feature set', ylabel='Spearman correlation')
    b.set_ylim(0,.84)
    b.set_yticks([0,.4,.8])
    fields = features[:2]+['code_uses_nesterov','code_uses_weight_decay','code_uses_dropout']
    vals = deciles.set_index('feature').loc[fields,['bottom_mean','top_mean']]
    labels = labels[:2]+['Nesterov','Weight decay','Dropout']
    table = [[label, *(f'{x:.2f}' for x in row)] for label,row in zip(labels, vals.to_numpy())]
    matrix(c, table, ['Mean','Bottom','Top'], 'C   Accuracy deciles')
    return fig


def render(source, out, sample, counts, summary, results):
    def read(name):
        return pd.read_csv(source / f'{name}.csv')

    widths = sample.rename(columns={'channels':'all_channels', 'depth':'all_depth'})
    widths['values_list'] = widths.all_channels.map(lambda s: list(map(int, s.split())))
    with plt.rc_context(STYLE):
        figures = [
            ('fig1_accounting', accounting(counts)),
            ('fig2_accuracy_frontier', accuracy(summary)),
            ('fig3_frontier', frontier(widths)),
            ('fig4_profiles', profiles(widths)),
            ('fig5_layers', layer_stats(widths, results)),
            ('fig6_resolution', resolution(read('resolution'), read('correlations'))),
            ('fig7_prediction', predictions(read('quartiles'), read('predictions'))),
            ('fig8_controls', controls(read('partial'), read('ranks'), read('deciles'))),
        ]
        for name, fig in figures:
            fig.canvas.draw()
            for ax in fig.axes:
                if not ax.axison:  # Table panels in Fig. 8 have column headings instead.
                    continue
                for axis, edge in [(ax.xaxis,'bottom'), (ax.yaxis,'left')]:
                    if not (axis.label.get_text() and axis.label.get_visible() and axis.get_ticklabels()
                            and ax.spines[edge].get_visible() and ax.spines[edge].get_linewidth() > 0):
                        raise ValueError(f'{name}: missing {edge} axis or labels')
            fig.savefig(out / f'{name}.pdf', metadata={'CreationDate': None})
            plt.close(fig)
