"""MAPPO advantage preprocessing shared by the optimizer and its diagnostics."""
import numpy as np


NORMALIZATION_LABELS = {
    'all_rows': 'per_reservoir_over_common_rollout_rows',
    'active_rows': 'per_reservoir_over_controllable_rows',
    'none': 'none',
}


def advantage_mode(settings, *, legacy_all_rows=False):
    """Read the explicit mode or resolve a historical boolean setting."""
    mode = settings.get('advantage_normalization')
    if 'advantage_normalization' not in settings:
        return 'all_rows' if settings.get('normalize_shared_advantages', legacy_all_rows) else 'active_rows'
    if mode not in NORMALIZATION_LABELS:
        raise ValueError('advantage_normalization must be all_rows, active_rows, or none')
    return mode


def all_row_advantages(raw):
    """Use separate rollout moments for each final-axis value channel."""
    return (raw - raw.mean(axis=(0, 1), keepdims=True)) / (raw.std(axis=(0, 1), keepdims=True) + 1e-5)


def active_row_advantages(raw, mask):
    """Use controllable rows for one reservoir's moments."""
    selected = raw[mask > 0]
    if not selected.size:
        return np.zeros_like(raw)
    return (raw - selected.mean()) / (selected.std() + 1e-5)


SYSTEM_NORMALIZATION_LABELS = {
    'all_rows': 'system_over_all_rollout_rows',
    'active_rows': 'system_over_any_controllable_reservoir_rows',
    'none': 'none',
}


def system_advantages(raw, mode, buffers):
    """Prepare one scalar advantage per transition before pooling actor lanes."""
    if raw.ndim != 3 or raw.shape[-1] != 1:
        raise ValueError('Expected scalar system advantages with shape (days, lanes, 1)')
    if mode == 'all_rows':
        return all_row_advantages(raw)
    if mode == 'active_rows':
        active = np.logical_or.reduce([b.active_masks[:-1] > 0 for b in buffers])
        return active_row_advantages(raw, active)
    return raw


def learning_objective(settings):
    mode = settings.get('critic_mode', 'global')
    if mode not in ('global', 'per_reservoir'):
        raise ValueError('critic_mode must be global or per_reservoir')
    if mode == 'global':
        return dict(advantage_source='common_system', critic_reward_layout='system_reward',
                    reward_formula='0.5 * sum(local rewards) + 0.5 * global generation reward',
                    actor_value_channels=[0]*5, normalization=SYSTEM_NORMALIZATION_LABELS[advantage_mode(settings)])
    return dict(advantage_source='individual_mixed', critic_reward_layout='mixed_by_reservoir',
                reward_formula='0.5 * own local reward + 0.5 * global generation reward',
                actor_value_channels=list(range(5)), normalization=NORMALIZATION_LABELS[advantage_mode(settings)])


def rollout_advantages(raw, mode, buffers):
    """Normalize each critic channel before pooling reservoir decisions for PPO."""
    if raw.shape[-1] == 1:
        return system_advantages(raw, mode, buffers)
    if raw.ndim != 3 or raw.shape[-1] != len(buffers):
        raise ValueError('Expected one reward channel per reservoir')
    if mode == 'active_rows':
        return np.concatenate([active_row_advantages(raw[..., i:i+1], buffer.active_masks[:-1])
                               for i, buffer in enumerate(buffers)], axis=-1)
    return all_row_advantages(raw) if mode == 'all_rows' else raw
