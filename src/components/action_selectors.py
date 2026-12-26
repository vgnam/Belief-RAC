import torch as th
from torch.distributions import Categorical

from src.components.epsilon_schedules import DecayThenFlatSchedule


class MultinomialActionSelector:
    """Sample from the policy while training, act greedily at test time (IPPO)."""

    def __init__(self, args):
        self.schedule = DecayThenFlatSchedule(
            args.epsilon_start, args.epsilon_finish, args.epsilon_anneal_time,
            decay="linear",
        )
        self.epsilon = self.schedule.eval(0)
        self.test_greedy = getattr(args, "test_greedy", True)

    def select_action(self, agent_inputs, avail_actions, t_env, test_mode=False):
        masked_policies = agent_inputs.clone()
        masked_policies[avail_actions == 0.0] = 0.0
        self.epsilon = self.schedule.eval(t_env)

        if test_mode and self.test_greedy:
            return masked_policies.max(dim=2)[1]
        return Categorical(masked_policies).sample().long()


class EpsilonGreedyActionSelector:
    """Epsilon-greedy selection over Q-values (IQL, RAC, Belief-RAC)."""

    def __init__(self, args):
        self.schedule = DecayThenFlatSchedule(
            args.epsilon_start, args.epsilon_finish, args.epsilon_anneal_time,
            decay="linear",
        )
        self.epsilon = self.schedule.eval(0)

    def select_action(self, agent_inputs, avail_actions, t_env, test_mode=False):
        self.epsilon = 0.0 if test_mode else self.schedule.eval(t_env)

        masked_q_values = agent_inputs.clone()
        masked_q_values[avail_actions == 0.0] = -float("inf")

        random_numbers = th.rand_like(agent_inputs[:, :, 0])
        pick_random = (random_numbers < self.epsilon).long()
        random_actions = Categorical(avail_actions.float()).sample().long()
        greedy_actions = masked_q_values.max(dim=2)[1]
        return pick_random * random_actions + (1 - pick_random) * greedy_actions


REGISTRY = {
    "multinomial": MultinomialActionSelector,
    "epsilon_greedy": EpsilonGreedyActionSelector,
}
