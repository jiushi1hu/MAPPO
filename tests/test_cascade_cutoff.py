import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from gym.spaces import Box

from examples.train_cascade import ROOT, load_configuration
from harl.common.buffers.on_policy_critic_buffer_ep import OnPolicyCriticBufferEP
from harl.common.valuenorm import ValueNorm
from harl.envs.cascade_reservoir.cascade_reservoir_env import actor_observations_from_components
from harl.envs.cascade_reservoir.checkpoint import load_checkpoint, save_checkpoint
from harl.envs.cascade_reservoir.data_loader import CascadeData
from harl.envs.cascade_reservoir.diagnostics import before_update
from harl.envs.cascade_reservoir.episodes import episode_environment, training_windows
from harl.envs.cascade_reservoir.learning_signal import learning_signal_report
from harl.envs.cascade_reservoir.trajectory_diagnostics import TrajectoryDiagnosticsWriter
from harl.runners.cascade_mappo_runner import CascadeMAPPORunner


class CascadeCutoffTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        args, cls.physical = load_configuration()
        cls.data = CascadeData(ROOT/'data/cascade_reservoir_new', cls.physical, args['experiment'])

    def test_shared_minibatch_preserves_joint_transitions(self):
        from gym.spaces import Discrete
        from types import SimpleNamespace
        from harl.algorithms.actors.shared_mappo import joint_shared_actor_batch
        from harl.common.buffers.on_policy_actor_buffer import OnPolicyActorBuffer

        args, _ = load_configuration()
        algo, train = args['algo'], args['train']
        self.assertEqual(train['episode_length']*train['n_rollout_threads'], 10950)
        self.assertEqual((algo['actor_num_mini_batch'], algo['critic_num_mini_batch']), (6, 6))
        self.assertEqual((algo['ppo_epoch'], algo['critic_epoch']), (10, 10))
        core = SimpleNamespace(obs_space=Box(-100., 100., (1,), dtype=np.float32), act_space=Discrete(5))
        buffers, advantages = [], []
        for agent in range(5):
            buffer = OnPolicyActorBuffer(dict(episode_length=3, n_rollout_threads=4), core.obs_space, core.act_space)
            ids = np.arange(12).reshape(3, 4, 1)*5 + agent
            buffer.obs[:-1] = ids
            buffer.action_log_probs[:] = -ids
            buffers.append(buffer)
            advantages.append(ids)
        joint, adv = joint_shared_actor_batch(core, buffers, advantages, 5, advantages_normalized=True)
        for _ in range(2):
            visited = []
            for obs, _, _, _, old_logp, targets, _ in joint.feed_forward_generator_actor(adv, 6):
                ids = obs.reshape(2, 5)
                np.testing.assert_array_equal(ids, ids[:, :1]+np.arange(5))
                np.testing.assert_array_equal(old_logp, -obs)
                np.testing.assert_array_equal(targets, obs)
                visited.extend(ids[:, 0]//5)
            np.testing.assert_array_equal(sorted(visited), np.arange(12))

    def test_release_capacity_normalization(self):
        from copy import copy

        data = copy(self.data)
        data.inflow_forecast = np.array([data.release_cap * np.arange(2., 7.)])
        data.external = np.array([data.release_cap * .5])
        releases = data.release_cap[None, :] * .25
        zeros = np.zeros_like(releases)
        realized = np.array([[-.25, .125, .5, 1., 1.25]])
        args = (data, None, data.vmin[None, :], releases, zeros, realized, zeros, zeros, [0])
        baseline = actor_observations_from_components(*args)
        np.testing.assert_allclose(baseline[0, :, 2],
                                   ((data.inflow_forecast-data.flow_mean)/data.flow_std)[0], rtol=1e-6)
        scaled = actor_observations_from_components(*args, flow_observation_scale=2.,
                                                    flow_normalization='release_capacity')[0]
        inflows = data.external[0].copy()
        inflows[1:] += releases[0, :-1]
        np.testing.assert_allclose(scaled[:, 1], 2.*inflows/data.release_cap)
        np.testing.assert_array_equal(scaled[:, 2], 2.*np.arange(2., 7.))
        np.testing.assert_array_equal(scaled[:, 10], np.full(5, .5))
        np.testing.assert_array_equal(scaled[:, 15], np.r_[0., scaled[:-1, 10]])
        np.testing.assert_array_equal(scaled[:, 16], np.r_[0., scaled[:-1, 2]])
        np.testing.assert_array_equal(scaled[:, 13], realized[0])
        other = np.ones(22, dtype=bool)
        other[[1, 2, 10, 15, 16]] = False
        np.testing.assert_array_equal(scaled[:, other], baseline[0][:, other])
        env = episode_environment(self.data, dict(self.physical, flow_normalization='release_capacity'), [1965], 3)
        env.reset()
        np.testing.assert_allclose(env.actor_observations()[:, 2],
                                   env.data.inflow_forecast[0]/env.data.release_cap, rtol=1e-6)
        np.testing.assert_array_equal(env.state()[:110], env.actor_observations().ravel())

    def test_bounded_flow_references_and_realized_action_tails(self):
        from copy import copy
        data = copy(self.data)
        train = np.isin(data.years, data.training_years)
        np.testing.assert_array_equal(data.forecast_reference,
            np.maximum(1., data.inflow_forecast[train].max(axis=0)))
        np.testing.assert_array_equal(data.inflow_reference,
            np.maximum(1., data.external[train].max(axis=0) + np.r_[0., data.release_cap[:-1]]))
        ratios = np.array([[0., .5, 1., 2., 4.]])
        data.inflow_forecast = ratios * data.forecast_reference
        data.external = ratios * data.inflow_reference
        zeros = np.zeros_like(ratios)
        realized = np.array([[-2., -1., .5, 2., 3.]])
        args = (data, None, data.vmin[None], zeros, zeros, realized, zeros, zeros, [0])
        obs = actor_observations_from_components(*args, observation_normalization='bounded')[0]
        np.testing.assert_allclose(obs[:, 1], [0., .45, .9, .99, .9+.3/(3.+1./9.)])
        np.testing.assert_array_equal(obs[:, 1], obs[:, 2])
        np.testing.assert_array_equal(obs[1:, 16], obs[:-1, 2])
        np.testing.assert_allclose(obs[:, 13], [ .1/17, .1/9, .5, 1.-.1/9, 1.-.1/17])
        np.testing.assert_array_equal(actor_observations_from_components(*args),
            actor_observations_from_components(*args, observation_normalization='original'))

    def test_bounded_spaces_clipping_accounting_and_bootstrap(self):
        config = dict(self.physical, observation_normalization='bounded', critic_remaining_horizon=True)
        env = episode_environment(self.data, config, [1965], 1, training_cutoff=True)
        reference = episode_environment(self.data, config, [1965], 2)
        # Deliberately exceed one feature's capacity without altering dispatch inputs.
        env.previous_power[0] = 2. * env.data.power_cap[0]
        obs = env.actor_observations()
        self.assertEqual(obs[0, 12], 1.)
        for space, row in zip(env.observation_space, obs):
            self.assertTrue(space.contains(row))
        np.testing.assert_array_equal(env.state()[:110], obs.ravel())
        actions = np.full(5, 49)
        _, shared, *_ = env.step(actions)
        successor, *_ = reference.step(actions)
        np.testing.assert_array_equal(shared[0, :110], successor.ravel())
        self.assertTrue(env.share_observation_space[0].contains(shared[0]))
        log = env.observation_clipping_log()['observation_clipping']
        self.assertEqual((log['decision_days'], log['counts'][0][12], log['rates'][0][12]), (1, 1, 1.))
        env.reset()
        self.assertIsNone(env.observation_clipping_log()['observation_clipping']['rates'])

    def test_forecast_zscore_uses_training_issues_for_both_neighbors(self):
        data = self.data
        train = np.isin(data.years, data.training_years)
        training_forecasts = data.inflow_forecast[train]
        np.testing.assert_allclose(data.forecast_mean, training_forecasts.mean(axis=0))
        np.testing.assert_allclose(data.forecast_std, training_forecasts.std(axis=0))
        config = dict(self.physical, flow_observation_scale=3.)
        for year in (data.validation_years[0], data.evaluation_years[0]):
            env = episode_environment(data, dict(config, flow_normalization='forecast_zscore'), [year], 3)
            obs = env.actor_observations()
            expected = (env.data.inflow_forecast[0]-data.forecast_mean)/data.forecast_std
            np.testing.assert_allclose(obs[:, 2], expected, rtol=1e-6)
            np.testing.assert_array_equal(obs[:, 16], np.r_[0., obs[:-1, 2]])
            baseline = episode_environment(data, dict(config, flow_normalization='baseline'), [year], 3)
            others = np.ones(22, dtype=bool)
            others[[2, 16]] = False
            np.testing.assert_array_equal(obs[:, others], baseline.actor_observations()[:, others])

    def test_annual_evaluation_reconciles_across_source_year_join(self):
        from harl.envs.cascade_reservoir.evaluation import evaluate_policy
        actor = Mock(args={'action_bins': 100})
        actor.act.return_value = np.array([49])
        rewards = []
        result = evaluate_policy([actor]*5, self.data, dict(self.physical, flow_normalization='forecast_zscore'),
            seed=1, episode=0, training_steps=0, gamma=.995, source_years=[1998, 1970], episode_days=366,
            transition_observer=lambda row: rewards.append(row['system_reward']))
        first, second = result['annual_metrics']
        self.assertEqual([(y['source_year'], y['days']) for y in (first, second)], [(1998, 365), (1970, 1)])
        np.testing.assert_allclose(first['final_storage_m3'], second['initial_storage_m3'])
        self.assertAlmostEqual(first['undiscounted_system_return'], sum(rewards[:-1]))
        self.assertAlmostEqual(second['undiscounted_system_return'], rewards[-1])
        self.assertAlmostEqual(result['system_return'], sum(.995**i*r for i, r in enumerate(rewards)))
        self.assertAlmostEqual(first['generation_TWh']+second['generation_TWh'], result['energy_TWh'])

    def test_independent_options_and_physical_successor(self):
        actions = np.arange(5)*15
        reference = episode_environment(self.data, self.physical, [1965], 4)
        np.testing.assert_array_equal(reference.actor_observations()[:, 13], np.zeros(5))
        states = [reference.state()]
        for t in range(3):
            obs, *_ = reference.step(actions+t)
            np.testing.assert_allclose(obs[:, 7], (actions+t)/(reference.action_bins-1))
            np.testing.assert_allclose(obs[:, 13], reference.last_transition['realized_action'])
            states.append(reference.state())
        reference.reset()
        np.testing.assert_array_equal(reference.actor_observations()[:, 13], np.zeros(5))
        for horizon in (False, True):
            for bootstrap in (False, True):
                config = dict(self.physical, critic_remaining_horizon=horizon,
                              partial_episode_bootstrap=bootstrap)
                env = episode_environment(self.data, config, [1965], 3, training_cutoff=bootstrap)
                for t in range(3):
                    state = env.state()
                    self.assertEqual(state.shape, (110+int(horizon),))
                    np.testing.assert_array_equal(state[:110], states[t])
                    np.testing.assert_array_equal(env.actor_observations().ravel(), states[t])
                    if horizon:
                        self.assertAlmostEqual(state[-1], (3-t)/3)
                    obs, shared, _, done, infos, _ = env.step(actions+t)
                self.assertTrue(done.all())
                self.assertFalse(obs.any())
                self.assertEqual(infos[0]['terminated'], not bootstrap)
                self.assertEqual(infos[0]['truncated'], bootstrap)
                np.testing.assert_array_equal(shared[0,:110], states[3] if bootstrap else np.zeros(110))
                if horizon:
                    self.assertEqual(shared[0,-1], 0.)

    def test_split_isolation(self):
        self.assertTrue(set(training_windows(self.data, require_successor=True)) <= set(training_windows(self.data)))
        for year in range(self.data.start_year, self.data.end_year+1):
            first, stop = self.data.indices(year, year)
            self.assertEqual(stop-first, 365)
            self.assertFalse(any((d.month, d.day) == (2, 29) for d in self.data.dates[first:stop]))
        for years, days in (([1969], 365), ([1970], 3), ([1965, 1967], 366), ([2024], 365)):
            with self.assertRaisesRegex(ValueError, 'training successor'):
                episode_environment(self.data, self.physical, years, days, training_cutoff=True)

    def test_trace_masks_and_value_units(self):
        norm = ValueNorm(1)
        norm.update(np.array([[8.], [12.]], dtype=np.float32))
        ones = np.ones((2, 1), dtype=np.float32)
        for gae in (False, True):
            args = dict(episode_length=3, n_rollout_threads=2, gamma=.5, gae_lambda=.8,
                        use_gae=gae, use_proper_time_limits=True)
            cb = OnPolicyCriticBufferEP(args, Box(-1., 1., (1,), dtype=np.float32))
            for t in range(3):
                # An earlier reset tests that later rewards/advantages cannot cross it.
                mask = ones if t == 1 else 0*ones
                cb.insert(ones, 0*ones, ones, mask, ones,
                          truncated=np.array([[t == 2], [False]]))
            cb.compute_returns(ones, norm)  # V=10; normalized successor 1 means V'=12.
            np.testing.assert_array_equal(cb.bootstrap_masks[-1,:,0], [1, 0])
            np.testing.assert_array_equal(cb.masks[-1,:,0], [0, 0])
            np.testing.assert_allclose(cb.returns[-2,:,0], [7., 1.])
            np.testing.assert_allclose(cb.returns[1,:,0], [4.8, 2.4] if gae else [4.5, 1.5], atol=1e-6)
            np.testing.assert_allclose(cb.returns[0,:,0], [1., 1.])

    def test_worker_diagnostics_and_checkpoint(self):
        self._check_worker_diagnostics_and_checkpoint('per_reservoir')

    def test_shared_value_individual_gae(self):
        self._check_worker_diagnostics_and_checkpoint('shared_v_per_a')

    def test_system_value_shared_gae(self):
        self._check_worker_diagnostics_and_checkpoint('global')

    def _check_worker_diagnostics_and_checkpoint(self, mode):
        args, physical = load_configuration()
        args['algo']['critic_mode'] = mode
        physical.update(partial_episode_bootstrap=True, critic_remaining_horizon=True)
        if mode == 'shared_v_per_a':
            physical['flow_normalization'] = 'forecast_zscore'
        if mode == 'per_reservoir':
            physical['observation_normalization'] = 'bounded'
            args['model']['hidden_layer_norm'] = False
        args['train'].update(episode_length=4, n_rollout_threads=1)
        args['algo'].update(actor_num_mini_batch=2, critic_num_mini_batch=2)
        args['experiment'].update(episodes=1, window_sampling='uniform')
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        trace = Path(directory.name)/'trajectory.csv'
        writer = TrajectoryDiagnosticsWriter(trace)
        writer.__enter__()
        self.addCleanup(writer.close)
        runner = CascadeMAPPORunner(self.data, physical, args, 1, trajectory_log=writer)
        self.addCleanup(runner.close)
        runner.collect_batch(1)
        cb = runner.critic_buffer
        self.assertEqual(cb.share_obs.shape, (5, 1, 111))
        before = before_update(runner)
        report = learning_signal_report(runner, before, before['prediction'])
        self.assertEqual(report['final_truncated'], [True])
        np.testing.assert_allclose(before['mc'][-1], cb.rewards[-1])
        np.testing.assert_allclose(cb.returns[-2], cb.rewards[-1]+cb.gamma*before['next_prediction'][-1], atol=1e-6)
        writer.write_batch(runner, before)
        with trace.open() as stream:
            rows = list(csv.DictReader(stream))
        shared = mode != 'per_reservoir'
        self.assertEqual(cb.rewards.shape, (4, 1, 1 if shared else 5))
        expected = np.zeros((4, 5))
        for t in reversed(range(4)):
            for i, row in enumerate(rows[5*t:5*t+5]):
                channel = 0 if shared else i
                self.assertEqual(int(row['value_channel']), channel)
                command = int(row['sampled_action_index'])
                self.assertEqual(command, int(runner.actor_buffer[i].actions[t,0,0]))
                self.assertEqual(runner.actor_buffer[i].active_masks[t,0,0], 1.)
                self.assertAlmostEqual(float(row['sampled_action_log_probability']),
                                       runner.actor_buffer[i].action_log_probs[t,0,0], places=5)
                lo, hi = float(row['mapping_min_m3s']), float(row['mapping_max_m3s'])
                a = command/(runner.action_bins-1)
                self.assertAlmostEqual(float(row['target_release_m3s']), lo+a*(hi-lo))
                realized = (float(row['release_m3s'])-lo)/(hi-lo)
                self.assertAlmostEqual(float(row['realized_action']), realized)
                self.assertAlmostEqual(float(row['correction_penalty']), -max(0., abs(realized-a)-.03))
                self.assertEqual(report['actors'][i]['advantage_channel'], 0 if mode == 'global' else i)
                reward = float(row['system_reward'] if mode == 'global' else row['mixed_reward'])
                critic_reward = float(row['system_reward']) if shared else reward
                self.assertAlmostEqual(critic_reward, cb.rewards[t,0,channel], places=5)
                delta = reward + cb.gamma*before['next_prediction'][t,0,channel] - before['prediction'][t,0,channel]
                expected[t,i] = delta
                if t < 3:
                    expected[t,i] += cb.gamma * cb.gae_lambda * expected[t+1,i]
                self.assertAlmostEqual(float(row['td_residual']), delta, places=5)
                self.assertAlmostEqual(float(row['raw_advantage']), expected[t,i], places=5)
        self.assertEqual(float(rows[-1]['next_state_mask']), 0.)
        self.assertEqual(float(rows[-1]['bootstrap_mask']), 1.)
        if mode == 'shared_v_per_a':
            self.assertGreater(np.ptp(expected[0]), 0.)
            normalized = (expected-expected.mean(axis=0))/(expected.std(axis=0)+1e-5)
            with patch.object(runner.actor[0].core, 'share_param_train', return_value={}) as actor_update, \
                    patch.object(runner.critic, 'train') as critic_update:
                runner.train()
            actor_update.assert_called_once()
            for i, advantage in enumerate(actor_update.call_args.args[1]):
                np.testing.assert_allclose(advantage[:,0,0], normalized[:,i], atol=2e-5)
            critic_update.assert_called_once_with(cb, runner.value_normalizer, update_normalizer_once=True)
        path = Path(directory.name)/'fixture.pt'
        runner.update_count = 1  # Serialization fixture; no optimization.
        save_checkpoint(runner, path)
        policy = load_checkpoint(path)
        self.assertIs(policy.metadata['settings']['algorithm']['model']['hidden_layer_norm'],
                      args['model']['hidden_layer_norm'])
        replay = policy.replay(runner.batch_source_years[0])
        self.assertTrue(replay['final_truncated'])
        if mode == 'per_reservoir':
            self.assertEqual(replay['feature_normalization']['mode'], 'bounded')
            self.assertEqual(replay['observation_clipping']['decision_days'], 4)
        capture = Mock(spec=['write'])
        self.assertFalse(policy.replay([1970], writer=capture)['final_truncated'])
        if shared:
            for call in capture.write.call_args_list[-5:]:
                row = call.args[0]
                self.assertEqual(row['value_channel'], 0)
                reward = row['system_reward'] if mode == 'global' else row['mixed_reward']
                self.assertAlmostEqual(row['learning_reward'], reward)
                self.assertAlmostEqual(row['replay_gae_advantage'], reward-row['value'])
