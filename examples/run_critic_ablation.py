"""Run the three paired cascade critic modes and compare their recorded outcomes."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import statistics
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
MODES = ('global', 'shared_v_per_a', 'per_reservoir')
SEEDS = (10, 20, 30, 40, 50)
UPDATES = 100
VALIDATION = [2020, 2021, 2022, 2023, 2024]
HELD_OUT = [1998, 1999, 1970, 1997, 2006]


def launch(directory, mode, args):
    directory.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, '-B', str(ROOT/'examples/train_cascade.py'),
               '--critic_mode', mode, '--seeds', *map(str, SEEDS),
               '--episodes', '600', '--episode-days', '1825', '--parallel-envs', '6',
               '--gamma', '0.99', '--gae-lambda', '0.95', '--advantage-normalization', 'all_rows',
               '--action-distribution', 'categorical', '--action-bins', '100',
               '--flow-normalization', 'release_capacity', '--flow-observation-scale', '5',
               '--window-sampling', 'coverage_balanced', '--diagnostics', '--save-checkpoints',
               '--checkpoint-interval', '1', '--episode-log', str(directory/'training.jsonl'),
               '--plot-output', str(directory/'curves'), '--plot-python', args.plot_python]
    if args.trajectory_diagnostics:
        command.append('--trajectory-diagnostics')
    subprocess.run(command, cwd=ROOT, check=True)


def endpoints(row, validation):
    def field(periodic, final):
        return row[periodic if validation else final]

    values = dict(discounted_system_return=row['system_return'],
                  undiscounted_system_return=field('undiscounted_system_evaluator_return', 'undiscounted_system_reward'),
                  discounted_mean_mixed_return=statistics.mean(field('mixed_evaluator_returns', 'episode_mixed_rewards')),
                  generation_TWh=row['hydropower_generation_TWh'],
                  net_storage_change_m3=row['net_storage_change_m3'])
    for term, integral in (('ecological_flow', 'deficit_volume_m3'),
                           ('guaranteed_output', 'deficit_energy_mwh'),
                           ('navigation_flow', 'deficit_volume_m3')):
        service = row['service_shortfalls'][term]
        values[term+'_violation_rate'] = service['reservoir_day_rate']
        values[term+'_'+integral] = service[integral]
    return values


def unique(mapping, key, value):
    if key in mapping:
        raise ValueError(f'Duplicate record for {key}')
    mapping[key] = value


def read_arm(directory, mode):
    config = complete = None
    initial, windows, validation, final, final_initial = {}, {}, {}, {}, {}
    with (directory/'training.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            kind, seed = row.get('record_type'), row.get('seed')
            if kind == 'run_configuration':
                if config is not None:
                    raise ValueError('Repeated configuration')
                config = row
            elif kind == 'initial_policy':
                unique(initial, seed, (row['actor_sha256'], row['critic_sha256']))
            elif kind == 'training_update':
                unique(windows, (seed, row['update']), row['source_years_by_episode'])
            elif kind == 'periodic_evaluation':
                metrics = endpoints(row['windows'][0], True) if row['status'] == 'ok' else None
                unique(validation, (seed, row['evaluation_round']), metrics)
            elif kind == 'final_evaluation_sequence':
                if not row['completed'] or row['policy_update'] != UPDATES or row['source_years'] != HELD_OUT:
                    raise ValueError(f'{mode} seed {seed}: incomplete or unexpected held-out evaluation')
                unique(final, seed, endpoints(row, False))
                final_initial[seed] = row['initial_storage_m3']
            elif kind == 'run_complete':
                if complete is not None:
                    raise ValueError('Repeated completion record')
                complete = row
    if (not config or not complete or config['run_id'] != complete['run_id']
            or complete['updates_per_seed'] != [UPDATES]*len(SEEDS)
            or complete['seeds'] != list(SEEDS) or set(initial) != set(SEEDS) or set(final) != set(SEEDS)
            or set(windows) != set(itertools.product(SEEDS, range(1, UPDATES+1)))
            or set(validation) != set(itertools.product(SEEDS, range(UPDATES+1)))):
        raise ValueError(f'{mode}: incomplete or unexpected experiment grid')
    settings = config['config']
    if (settings['algo'].pop('critic_mode') != mode or config['validation_source_years'] != VALIDATION
            or config['evaluation_source_years'] != HELD_OUT):
        raise ValueError(f'{mode}: incorrect mode or year split')
    expected = {
        'algo': dict(gamma=.99, gae_lambda=.95, advantage_normalization='all_rows',
                     use_gae=True, share_param=True, ppo_epoch=10, critic_epoch=10,
                     actor_num_mini_batch=6, critic_num_mini_batch=6, clip_param=.2, entropy_coef=.01),
        'model': dict(action_bins=100, action_distribution='categorical', lr=.0005, critic_lr=.0005),
        'train': dict(episode_length=1825, n_rollout_threads=6, use_valuenorm=True),
        'experiment': dict(episodes=600, seeds=list(SEEDS), window_sampling='coverage_balanced',
                           diagnostics=True, save_checkpoints=True, checkpoint_interval=1),
        'physics': dict(flow_normalization='release_capacity', flow_observation_scale=5,
                        critic_remaining_horizon=False, partial_episode_bootstrap=False)}
    for section, fields in expected.items():
        actual = config['physical_config'] if section == 'physics' else settings[section]
        for field, value in fields.items():
            if actual.get(field) != value:
                raise ValueError(f'{mode}: {section}.{field} differs from the paired protocol')
    objective = config['learning_objective']
    value_channels = list(range(5)) if mode == 'per_reservoir' else [0]*5
    source = {'global': 'common_system', 'shared_v_per_a': 'shared_v_per_a', 'per_reservoir': 'individual_mixed'}
    if (objective['actor_value_channels'] != value_channels
            or objective['advantage_source'] != source[mode]
            or config['actor_architecture']['critic_output_dim'] != max(value_channels)+1):
        raise ValueError(f'{mode}: incorrect learning layout')
    pairing = dict(settings=settings, physics=config['physical_config'], inputs=config['data_hashes'],
                   sources=config['source_code_hashes'], plans=config['training_window_sampling'],
                   validation=config['periodic_evaluation']['windows'], final_initial=final_initial,
                   actors={seed: initial[seed][0] for seed in SEEDS}, windows=windows,
                   round_zero={seed: validation[seed, 0] for seed in SEEDS})
    if any(value is None for value in pairing['round_zero'].values()):
        raise ValueError(f'{mode}: failed initial validation')
    summaries = {}
    for seed in SEEDS:
        late = [validation[seed, update] for update in range(UPDATES-19, UPDATES+1)]
        for metric, value in final[seed].items():
            summaries[seed, 'held_out_final', metric] = value
            series = [row[metric] for row in late if row is not None and row[metric] is not None]
            summaries[seed, 'validation_last20_mean', metric] = statistics.mean(series) if len(series) == 20 else None
            summaries[seed, 'validation_last20_sd', metric] = statistics.stdev(series) if len(series) == 20 else None
        summaries[seed, 'validation_last20', 'failed_rounds'] = late.count(None)
    return pairing, initial, summaries


def compare(directory):
    results = {mode: read_arm(directory/mode, mode) for mode in MODES}
    base, scalar_initial, _ = results['global']
    for mode in MODES[1:]:
        pairing, initial, _ = results[mode]
        for key in base:
            if pairing[key] != base[key]:
                raise ValueError(f'{mode}: pairing mismatch in {key}')
        if mode == 'shared_v_per_a' and initial != scalar_initial:
            raise ValueError('The two scalar critic arms have different initial weights')
    writer = csv.writer(sys.stdout)
    pairs = list(itertools.combinations(MODES, 2))
    writer.writerow(['seed', 'endpoint', 'metric', *MODES, *[b+' minus '+a for a, b in pairs]])
    grouped = {}
    for key in sorted(results['global'][2]):
        values = {mode: results[mode][2][key] for mode in MODES}
        differences = [None if values[a] is None or values[b] is None else values[b]-values[a] for a, b in pairs]
        columns = [*values.values(), *differences]
        writer.writerow([*key, *columns])
        grouped.setdefault(key[1:], []).append(columns)
    for endpoint, rows in sorted(grouped.items()):
        for label, aggregate in [('seed_mean', statistics.mean), ('seed_sample_sd', statistics.stdev)]:
            writer.writerow([label, *endpoint, *[aggregate(column) if None not in column else None
                                                 for column in zip(*rows)]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--compare-only', action='store_true', help='Read the three completed logs and print paired CSV')
    parser.add_argument('--plot-python', default=sys.executable)
    parser.add_argument('--trajectory-diagnostics', action='store_true', help='Also save daily training rows for all arms')
    args = parser.parse_args()
    directory = args.output_dir.resolve()
    if not args.compare_only:
        directory.mkdir(parents=True, exist_ok=False)
        for mode in MODES:
            launch(directory/mode, mode, args)
    compare(directory)


if __name__ == '__main__':
    main()
