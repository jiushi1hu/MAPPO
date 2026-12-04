"""Plot periodic evaluator command frequencies from an action-distribution CSV."""
import argparse
import csv
from pathlib import Path


RESERVOIRS = ('WDD', 'BHT', 'XLD', 'XJB', 'THR')
ALGORITHM, RIDGE_COLOR = 'MAPPO', '#3678bb'
COLUMNS = ('seed', 'training_round', 'reservoir_id', 'action_bin', 'normalized_action',
           'action_count', 'probability', 'evaluation_status')


def write_distributions(path, histories):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        for history in histories:
            for record in history:
                for reservoir, counts in zip(record['reservoir_ids'], record['policy_action_counts']):
                    total = sum(counts)
                    for index, count in enumerate(counts):
                        writer.writerow((record['seed'], record['evaluation_round'], reservoir,
                                         index, index/(len(counts)-1), count,
                                         count/total if total else '', record['status']))


def figure_paths(stem, seeds):
    return [stem.parent / f'{stem.stem}_action_distribution_seed{seed}.{ext}'
            for seed in seeds for ext in ('pdf', 'png')]


def plot_distributions(path, stem):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    import numpy as np

    groups = {}
    statuses = {}
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            seed, update = int(row['seed']), int(row['training_round'])
            key = seed, update, row['reservoir_id']
            bins = groups.setdefault(key, {})
            index = int(row['action_bin'])
            if index in bins:
                raise ValueError(f'Duplicate action bin {index} for {key}')
            bins[index] = float(row['probability']) if row['probability'] else np.nan
            statuses[seed, update] = row['evaluation_status']
    if not groups:
        raise ValueError('CSV contains no evaluation action distributions')
    n = len(next(iter(groups.values())))
    grid = set(range(n))
    if n < 2 or any(bins.keys() != grid for bins in groups.values()):
        raise ValueError('All distributions must use the same complete categorical grid')
    centers = np.linspace(0., 1., n)
    # Gaussian density of the empirical bin masses, reflected at 0 and 1.
    # Bandwidth is in normalized-action units and is fixed across all runs.
    x = np.linspace(0., 1., 401)
    bandwidth = .018
    offset = x[None, :]
    kernels = sum(np.exp(-.5*((offset-m[:, None])/bandwidth)**2)
                  for m in (centers, -centers, 2.-centers))
    kernels /= bandwidth*np.sqrt(2.*np.pi)
    seeds = sorted({seed for seed, _ in statuses})
    paths = figure_paths(stem, seeds)
    for output in paths:
        if output.exists():
            raise FileExistsError(output)
    stem.parent.mkdir(parents=True, exist_ok=True)
    rounds = sorted({update for _, update in statuses})
    gain = .14  # Round units per unit of probability density.
    headroom = gain*2./(bandwidth*np.sqrt(2.*np.pi))
    for seed in seeds:
        fig, axes = plt.subplots(5, 1, sharex=True, sharey=True, figsize=(4.8, 8.8))
        fig.subplots_adjust(left=.20, right=.975, bottom=.075, top=.945, hspace=.13)
        try:
            for ax, reservoir in zip(axes, RESERVOIRS):
                for update in rounds:
                    if (seed, update) not in statuses:
                        continue
                    bins = groups[seed, update, reservoir]
                    probabilities = np.array([bins[i] for i in range(n)])
                    if np.isnan(probabilities).all():
                        continue
                    partial = statuses[seed, update] != 'ok'
                    ridge = update - gain*np.sum(probabilities[:, None]*kernels, axis=0)
                    depth = (update-rounds[0])/max(1, rounds[-1]-rounds[0])
                    ax.fill_between(x, ridge, update, color=RIDGE_COLOR, alpha=.11, linewidth=0)
                    ax.plot(x, ridge, color=RIDGE_COLOR, linewidth=.52,
                            alpha=.24+.54*depth, linestyle='--' if partial else '-')
                ax.set(xlim=(0, 1), ylim=(rounds[-1]+.4, rounds[0]-headroom))
                locator = MaxNLocator(integer=True, nbins=5)
                ticks = locator.tick_values(rounds[0], rounds[-1])
                ax.set_yticks(ticks[(ticks >= rounds[0]) & (ticks <= rounds[-1])])
                ax.set_xticks([0., .2, .4, .6, .8, 1.])
                ax.set_ylabel(f'{reservoir}\nEvaluation round', fontfamily='serif', fontsize=9)
                for side in ('top', 'right'):
                    ax.spines[side].set_visible(False)
                for side in ('left', 'bottom'):
                    ax.spines[side].set_linewidth(.65)
                ax.tick_params(length=2.5, width=.6, pad=2, labelsize=8)
                for label in ax.get_xticklabels()+ax.get_yticklabels():
                    label.set_fontfamily('serif')
            axes[-1].set_xlabel('Normalized original action', fontfamily='serif', fontsize=11)
            title = f'{ALGORITHM} · Seed {seed}'
            if any(s != 'ok' for (k, _), s in statuses.items() if k == seed):
                title += '  (dashed: incomplete)'
            fig.suptitle(title, x=.585, y=.98, color=RIDGE_COLOR, fontfamily='serif',
                         fontsize=13, fontweight='bold')
            for output in figure_paths(stem, [seed]):
                with output.open('xb') as stream:
                    fig.savefig(stream, format=output.suffix[1:], dpi=600)
        finally:
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', required=True, type=Path)
    parser.add_argument('--output-stem', required=True, type=Path)
    args = parser.parse_args()
    plot_distributions(args.csv, args.output_stem)


if __name__ == '__main__':
    main()
