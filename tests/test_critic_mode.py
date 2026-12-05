import unittest
from types import SimpleNamespace

import numpy as np
from gym.spaces import Box, Discrete
from torch import nn

from examples.train_cascade import load_configuration
from harl.common.advantages import learning_objective, rollout_advantages, shared_value_advantages
from harl.envs.cascade_reservoir.cascade_reservoir_env import ACTOR_OBSERVATION_SIZE, critic_state_size
from harl.models.policy_models.stochastic_policy import StochasticPolicy
from harl.models.value_function_models.v_net import VNet


class CriticModeTest(unittest.TestCase):
    def test_channel_mapping_and_active_normalization(self):
        self.assertEqual(learning_objective({})['advantage_source'], 'individual_mixed')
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

    def test_hidden_layer_norm_for_each_critic_mode(self):
        config, physical = load_configuration()
        args = {**config['model'], **config['algo']}
        self.assertIs(args['hidden_layer_norm'], True)
        self.assertTrue(args['share_param'])
        self.assertTrue(config['train']['use_valuenorm'])
        self.assertFalse(args['use_feature_normalization'])
        state_size = critic_state_size(remaining_horizon=physical['critic_remaining_horizon'])
        self.assertEqual((ACTOR_OBSERVATION_SIZE, args['action_bins'], state_size), (22, 100, 110))
        local = Box(-np.inf, np.inf, (22,), dtype=np.float32)
        central = Box(-np.inf, np.inf, (110,), dtype=np.float32)
        for mode, outputs in [('global', 1), ('shared_v_per_a', 1), ('per_reservoir', 5)]:
            for enabled in (False, True):
                with self.subTest(mode=mode, hidden_layer_norm=enabled):
                    args.update(critic_mode=mode, hidden_layer_norm=enabled)
                    args['critic_output_dim'] = 1 + max(learning_objective(args)['actor_value_channels'])
                    self.assertEqual(args['critic_output_dim'], outputs)
                    actor = StochasticPolicy(args, local, Discrete(100))
                    critic = VNet(args, central)
                    for model, width, dense_count in ((actor, 100, 134308),
                            (critic, outputs, 114497 if outputs == 1 else 115525)):
                        self.assertEqual([m.out_features for m in model.modules() if isinstance(m, nn.Linear)],
                                         [64, 128, 256, 256, width])
                        self.assertEqual([m.normalized_shape for m in model.modules() if isinstance(m, nn.LayerNorm)],
                                         [(64,), (128,), (256,), (256,)] if enabled else [])
                        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad),
                                         dense_count + (1408 if enabled else 0))

    def test_shared_value_gae_keeps_lanes_and_rewards_separate(self):
        rewards = np.arange(20, dtype=np.float32).reshape(2, 2, 5)
        values = np.array([[1, 4], [2, 8], [3, 9]], dtype=np.float32)[..., None]
        masks = np.ones_like(values)
        masks[-1] = 0
        buffer = SimpleNamespace(rewards=np.zeros((2, 2, 1)), masks=masks, bootstrap_masks=masks,
                                 gamma=.5, gae_lambda=.8, use_gae=True, use_proper_time_limits=False)
        actual = shared_value_advantages(rewards, values, buffer)
        for lane in range(2):
            for reservoir in range(5):
                final = rewards[1, lane, reservoir]-values[1, lane, 0]
                first = rewards[0, lane, reservoir]+.5*values[1, lane, 0]-values[0, lane, 0]+.4*final
                np.testing.assert_allclose(actual[:, lane, reservoir], [first, final], atol=1e-6)
        with self.assertRaises(ValueError):
            shared_value_advantages(buffer.rewards, values, buffer)
