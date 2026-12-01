import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from harl.envs.cascade_reservoir.data_loader import _load_thresholds
from harl.envs.cascade_reservoir.periodic_evaluation import _violation_metrics
from harl.envs.cascade_reservoir.reward import EpisodeRewardMetrics, OperationReward, reward_settings
from harl.envs.cascade_reservoir.training_metrics import step_record


class NavigationFlowTest(unittest.TestCase):
    def test_threshold_file_is_keyed_by_reservoir(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'navigation-flow.csv'
            rows = 'reservoir_idx,navigation_flow_m3s\nTHR,6500\nXLD,0\nXJB,1800\nWDD,0\nBHT,0\n'
            path.write_text(rows)
            np.testing.assert_array_equal(_load_thresholds(path, 'reservoir_idx', 'navigation_flow_m3s'),
                                          [0, 0, 0, 1800, 6500])
            path.write_text(rows.replace('XJB', 'XLD'))
            with self.assertRaises(ValueError):
                _load_thresholds(path, 'reservoir_idx', 'navigation_flow_m3s')

    def test_reward_and_active_day_accounting(self):
        data = SimpleNamespace(power_cap=np.ones(5), guaranteed_output_mw=np.ones(5),
                               service_requirements=SimpleNamespace(ecological_flow_m3s=np.ones(5)),
                               navigation_flow_m3s=np.array([0., 0., 0., 1800., 6500.]))
        def transition(weight):
            settings = reward_settings({'reward_penalties': {'enabled': True, 'navigation_flow_weight': weight}})
            row = dict(date='2000-01-01', release=np.array([1., 1., 1., 900., 6500.]),
                       power=np.ones(5), energy=np.full(5, 24.), reward=1.)
            with np.errstate(divide='raise', invalid='raise'):
                OperationReward(data, settings).apply(row)
            return row

        day = transition(2.)
        reference = transition(0.)
        self.assertEqual(day['reward_penalty_components'],
                         dict(navigation_flow=.5, ecological_flow=0., guaranteed_output=0.))
        np.testing.assert_allclose(reference['mixed_rewards']-day['mixed_rewards'], [0, 0, 0, .5, 0])
        self.assertAlmostEqual(reference['system_reward']-day['system_reward'], .5)
        metrics = EpisodeRewardMetrics(.5)
        for row in (day, reference):
            metrics.update(row)
        summary = metrics.shortfall_summary()
        navigation = summary['navigation_flow']
        self.assertEqual(navigation['by_reservoir_days'], [0, 0, 0, 2, 0])
        self.assertEqual(navigation['by_reservoir_violation_rate'], [None, None, None, 1., 0.])
        self.assertEqual(_violation_metrics(summary)['navigation_flow_violation_rate'], .5)
        self.assertEqual(navigation['deficit_volume_m3'], 2*900*86400)
        daily = step_record(day, seed=1, episode=1, episode_step=1, phase='evaluation', training_steps=0)
        self.assertEqual(daily['navigation_flow_deficit_m3'], 900*86400)
        data.navigation_flow_m3s = np.zeros(5)
        inactive = EpisodeRewardMetrics(1.)
        inactive.update(transition(2.))
        self.assertIsNone(inactive.shortfall_summary()['navigation_flow']['reservoir_day_rate'])
