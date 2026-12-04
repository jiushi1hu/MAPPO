"""Plot per-round action correction diagnostics without replaying a policy."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path


RESERVOIRS = ('WDD','BHT','XLD','XJB','THR')
PANELS = (
    ('Action violations (%)', (('actual_action_violation_rate','Actual'),
                               ('unavoidable_action_violation_rate','Unavoidable'))),
    ('Correction direction (%)', (('upward_correction_rate','Upward'),('downward_correction_rate','Downward'))),
    ('Reachable range (%)', (('reachable_range_fraction','Reachable span'),('collapsed_rate','Collapsed days'))),
    ('Mean signed daily reward', (('local_generation','Local power'),('ecological_penalty','Ecology'),
        ('guaranteed_output_penalty','Guaranteed output'),('correction_penalty','Correction'),
        ('global_generation','System power'),('global_navigation_penalty','System navigation'))),
)


def plot(summary, stem):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    by_seed = defaultdict(lambda: defaultdict(list))
    with summary.open(encoding='utf-8',newline='') as stream:
        for row in csv.DictReader(stream):
            by_seed[int(row['seed'])][row['reservoir_id']].append(row)
    stem.parent.mkdir(parents=True,exist_ok=True)
    for seed, reservoirs in by_seed.items():
        fig, axes = plt.subplots(4, 5, figsize=(17,10), sharex=True, sharey='row',
                                 constrained_layout=True)
        try:
            for col, reservoir in enumerate(RESERVOIRS):
                rows = sorted(reservoirs[reservoir],key=lambda row:int(row['training_round']))
                x = [int(row['training_round']) for row in rows]
                for i, (label, series) in enumerate(PANELS):
                    ax = axes[i,col]
                    for key, legend in series:
                        # Incomplete windows remain in the CSV; comparison curves use full windows.
                        y = [float(row[key])*(100 if i < 3 else 1)
                             if row[key] and row['evaluation_status']=='ok' else float('nan') for row in rows]
                        ax.plot(x,y,label=legend,linewidth=1,marker='.',markersize=2)
                    if i < 3:
                        ax.set_ylim(-2,102)
                    if col == 0:
                        ax.set_ylabel(label)
                    if col == 4:
                        ax.legend(loc='upper left',bbox_to_anchor=(1,1),fontsize=8)
                axes[0,col].set_title(reservoir)
                axes[-1,col].set_xlabel('Training round')
            fig.suptitle(f'Action correction diagnostics · Seed {seed}')
            path = stem.with_name(stem.stem+'_correction_seed'+str(seed)+'.png')
            with path.open('xb') as stream:
                fig.savefig(stream,format='png',dpi=180)
        finally:
            plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary',required=True,type=Path)
    parser.add_argument('--output-stem',required=True,type=Path)
    args = parser.parse_args()
    plot(args.summary,args.output_stem)
