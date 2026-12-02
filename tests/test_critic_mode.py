import unittest
from types import SimpleNamespace

import numpy as np

from harl.common.advantages import learning_objective, rollout_advantages


class CriticModeTest(unittest.TestCase):
    def test_channel_mapping_and_active_normalization(self):
        self.assertEqual(learning_objective({})['actor_value_channels'], list(range(5)))
        self.assertEqual(learning_objective({'critic_mode': 'global'})['actor_value_channels'], [0]*5)
        settings = {'critic_mode': 'per_reservoir'}
        self.assertEqual(learning_objective(settings)['actor_value_channels'], list(range(5)))
        raw = np.arange(15, dtype=np.float32).reshape(3, 1, 5)
        buffers = [SimpleNamespace(active_masks=np.ones((4, 1, 1))) for _ in range(5)]
        buffers[0].active_masks[0] = 0
        buffers[1].active_masks[:] = 0
        normalized = rollout_advantages(raw, 'active_rows', buffers)
        np.testing.assert_allclose(normalized[:, 0, 0], [-3, -1, 1], atol=2e-5)
        np.testing.assert_array_equal(normalized[:, 0, 1], 0)
        all_rows = rollout_advantages(raw, 'all_rows', buffers)
        np.testing.assert_allclose(normalized[..., 2:], all_rows[..., 2:])
        np.testing.assert_array_equal(rollout_advantages(raw, 'none', buffers), raw)
