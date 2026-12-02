import csv
import tempfile
import unittest
from pathlib import Path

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

    def test_release_capacity_normalization(self):
        from copy import copy

        data = copy(self.data)
        data.inflow_forecast = np.array([data.release_cap * np.arange(2., 7.)])
        data.external = np.array([data.release_cap * .5])
        releases = data.release_cap[None, :] * .25
        zeros = np.zeros_like(releases)
        args = (data, None, data.vmin[None, :], releases, zeros, zeros, zeros, [0])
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
        np.testing.assert_array_equal(scaled[:, 14], np.r_[0., scaled[:-1, 10]])
        np.testing.assert_array_equal(scaled[:, 15], np.r_[0., scaled[:-1, 2]])
        other = np.ones(22, dtype=bool)
        other[[1, 2, 10, 14, 15]] = False
        np.testing.assert_array_equal(scaled[:, other], baseline[0][:, other])
        env = episode_environment(self.data, dict(self.physical, flow_normalization='release_capacity'), [1965], 3)
        env.reset()
        np.testing.assert_allclose(env.actor_observations()[:, 2],
                                   env.data.inflow_forecast[0]/env.data.release_cap, rtol=1e-6)
        np.testing.assert_array_equal(env.state()[:110], env.actor_observations().ravel())

    def test_independent_options_and_physical_successor(self):
        actions = np.arange(5)*15
        reference = episode_environment(self.data, self.physical, [1965], 4)
        states = [reference.state()]
        for t in range(3):
            reference.step(actions+t)
            states.append(reference.state())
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
        self.assertEqual(training_windows(self.data), training_windows(self.data, require_successor=True))
        for years, days in (([1969], 365), ([1970], 3), ([1965, 1967], 366), ([2024], 366)):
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
        args, physical = load_configuration()
        physical.update(partial_episode_bootstrap=True, critic_remaining_horizon=True)
        args['train'].update(episode_length=4, n_rollout_threads=1)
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
        for i, row in enumerate(rows[-5:]):
            self.assertEqual(int(row['value_channel']), i)
            self.assertAlmostEqual(float(row['mixed_reward']), cb.rewards[-1,0,i], places=5)
            self.assertAlmostEqual(float(row['raw_advantage']),
                                   float(cb.returns[-2,0,i]-before['prediction'][-1,0,i]), places=5)
        last = rows[-1]
        self.assertEqual(float(last['next_state_mask']), 0.)
        self.assertEqual(float(last['bootstrap_mask']), 1.)
        self.assertAlmostEqual(float(last['td_residual']),
                               float(cb.returns[-2,0,-1]-before['prediction'][-1,0,-1]), places=5)
        path = Path(directory.name)/'fixture.pt'
        runner.update_count = 1  # Serialization fixture; no optimization.
        save_checkpoint(runner, path)
        policy = load_checkpoint(path)
        self.assertTrue(policy.replay(runner.batch_source_years[0])['final_truncated'])
        self.assertFalse(policy.replay([1970])['final_truncated'])
