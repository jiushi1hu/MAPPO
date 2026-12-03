"""MAPPO updates on a common, frozen cascade rollout."""
from harl.common.advantages import advantage_mode, rollout_advantages, shared_value_advantages
from harl.runners.on_policy_base_runner import OnPolicyBaseRunner


class OnPolicyMARunner(OnPolicyBaseRunner):
    """Update shared or independent MAPPO policies."""

    def raw_actor_advantages(self):
        if self.shared_v_per_a:
            values = self.critic_buffer.value_preds
            if self.value_normalizer is not None:
                values = self.value_normalizer.denormalize(values)
            return shared_value_advantages(self.actor_rewards, values, self.critic_buffer)
        if self.value_normalizer is not None:
            advantages = self.critic_buffer.returns[:-1] - self.value_normalizer.denormalize(
                self.critic_buffer.value_preds[:-1])
        else:
            advantages = self.critic_buffer.returns[:-1] - self.critic_buffer.value_preds[:-1]
        return advantages

    def train(self):
        """Pool the configured per-actor signals, then fit the separate critic targets."""
        advantages = rollout_advantages(self.raw_actor_advantages(), advantage_mode(self.algo_args['algo']), self.actor_buffer)
        actor_advantages = [advantages[..., channel:channel+1] for channel in self.actor_advantage_channels]
        options = {'diagnostics': True} if getattr(self, 'diagnostics_enabled', False) else {}

        actor_train_infos = []
        if self.algo_args['algo'].get('share_param', False):
            core = getattr(self.actor[0], 'core', None)
            if core is None or any(getattr(actor, 'core', None) is not core for actor in self.actor):
                raise ValueError('Shared MAPPO requires agent views of one common policy core')
            # All five reservoir views enter ONE joint dataset and ONE
            # optimizer lifecycle. Do not call each agent view's train method.
            shared_info = core.share_param_train(self.actor_buffer, actor_advantages,
                                                self.num_agents, 'EP', advantages_normalized=True, **options)
            # Existing logs expect five actor rows. These are repeated shared
            # update statistics, not five separate optimizer-step counts.
            actor_train_infos = [dict(shared_info, shared_actor=1.,
                shared_actor_group_size=float(self.num_agents), shared_actor_info_repeated=1.)
                for _ in range(self.num_agents)]
        else:
            # Retain the independent low-level MAPPO variant for existing
            # callers; every optimizer still uses frozen rollout probabilities.
            for agent_id in range(self.num_agents):
                info = self.actor[agent_id].train(self.actor_buffer[agent_id],
                                                actor_advantages[agent_id], 'EP', advantages_normalized=True, **options)
                actor_train_infos.append(info)

        # Rollout advantages and actor updates use the rollout's original moments.
        # Update each value channel once from all rollout returns, then
        # retain that scale for every critic epoch and minibatch.
        critic_train_info = self.critic.train(
            self.critic_buffer, self.value_normalizer, update_normalizer_once=True
        )
        return actor_train_infos, critic_train_info
