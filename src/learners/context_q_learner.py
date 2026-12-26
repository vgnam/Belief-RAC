import copy

import numpy as np
import torch as th
import torch.nn.functional as F
from torch.distributions import Categorical, kl_divergence
from torch.optim import RMSprop

from src.components.episode_buffer import EpisodeBatch


class ContextQLearner:
    """Learner of RAC and Belief-RAC.

    Both train a context-conditioned Q-function with double Q-learning, and a
    local Q-function that is regularized towards the aggregated context values.
    RAC takes the context from the episodic return. Belief-RAC samples it from
    the online belief, which is trained jointly (Eqs. 7 and 8 of the paper);
    the TD target at step t uses the context inferred at step t+1.
    """

    def __init__(self, mac, scheme, logger, args):
        self.args = args
        self.mac = mac
        self.logger = logger

        self.params = list(mac.parameters())

        self.last_target_update_episode = 0
        self.last_target_update_t = 0
        self.target_update_interval_steps = getattr(
            args, "target_update_interval_steps", None
        )
        if self.target_update_interval_steps is not None:
            self.target_update_interval_steps = int(
                self.target_update_interval_steps
            )
            if self.target_update_interval_steps <= 0:
                raise ValueError(
                    "target_update_interval_steps must be positive, got "
                    f"{self.target_update_interval_steps}."
                )

        self.target_mac = copy.deepcopy(mac)

        # RAC splits [G_min, G_max] into K equal-width slots; the slot of the
        # episodic return is the context of every transition of that episode.
        if args.mate_return_min >= args.mate_return_max:
            raise ValueError("mate_return_min must be smaller than mate_return_max.")
        self.return_bins = np.linspace(
            args.mate_return_min, args.mate_return_max, num=args.n_contexts + 1
        )

        self.optimiser = RMSprop(params=self.params, lr=args.lr, alpha=args.optim_alpha, eps=args.optim_eps)

        self.log_stats_t = -self.args.learner_log_interval - 1

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int):
        # Get the relevant quantities
        rewards = batch["reward"][:, :-1]
        actions = batch["actions"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()
        mask = batch["filled"][:, :-1].float()
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        avail_actions = batch["avail_actions"]

        # RAC context: one-hot slot of the episodic return
        episode_returns = th.sum(batch["reward"], dim=1)  # (bs, 1)
        return_slots = np.digitize(
            episode_returns.squeeze(-1).cpu().numpy(), bins=self.return_bins
        ) - 1
        return_slots = np.clip(return_slots, 0, self.args.n_contexts - 1)

        belief_outputs = None
        belief_losses = None
        teacher_diagnostics = None
        if bool(getattr(self.args, "use_context_belief", False)):
            belief_outputs = self.mac.infer_context_sequence(batch)
            contexts = F.gumbel_softmax(
                belief_outputs["logits"],
                tau=self.args.belief_gumbel_tau,
                hard=True,
                dim=-1,
            )
            belief_losses = self.mac.context_dynamics_loss(
                batch,
                belief_outputs["belief"],
                mask,
                context_assignments=contexts,
            )
        else:
            contexts = F.one_hot(
                th.as_tensor(return_slots, device=batch.device).long(),
                num_classes=self.args.n_contexts,
            ).float()
            contexts = contexts.view(batch.batch_size, 1, 1, -1).expand(
                -1, batch.max_seq_length, self.args.n_agents, -1
            )

        # Calculate estimated Q-Values
        self.mac.init_hidden(batch.batch_size)
        self.mac.init_twin_hidden(batch.batch_size)
        mac_out, twin_mac_out = self.mac.train_forward_sequence(
            batch, contexts
        )

        # Evaluate every context, aggregate the values, and distill them into the
        # local Q-function. The aggregated values are a detached teacher.
        self.mac.init_twin_counter_hidden(batch.batch_size)
        with th.no_grad():
            counterfactual_twin_mac_out = self.mac.counterfactual_sequence(batch)
        # (bs, max_seq_length, n_agents, n_contexts, n_actions)
        counterfactual_twin_mac_out = counterfactual_twin_mac_out[:, :-1].permute(0, 1, 2, 4, 3)    # (bs, max_seq_length-1, n_agents, n_actions, n_contexts)
        if belief_outputs is not None:
            teacher_context_q, teacher_diagnostics = self.mac.aggregate_context_q(
                counterfactual_twin_mac_out,
                belief_outputs["belief"][:, :-1],
                belief_outputs["shift"][:, :-1],
            )
        else:
            teacher_context_q = counterfactual_twin_mac_out.max(dim=-1)[0]

        # RAC's distillation: KL between the softmax action distributions
        mac_q_dist = Categorical(logits=mac_out[:, :-1])
        teacher_mac_q_dist = Categorical(logits=teacher_context_q.clone().detach())
        kl_constraint = kl_divergence(mac_q_dist, teacher_mac_q_dist)  # (bs, max_seq_length-1, n_agents)
        kl_mask = mask.clone().expand_as(kl_constraint)
        masked_kl_constraint = kl_constraint * kl_mask
        kl_loss = masked_kl_constraint.sum() / kl_mask.sum()

        # Pick the Q-Values for the actions taken by each agent
        chosen_action_qvals = th.gather(mac_out[:, :-1], dim=3, index=actions).squeeze(3)  # Remove the last dim
        chosen_twin_action_qvals = th.gather(twin_mac_out[:, :-1], dim=3, index=actions).squeeze(3)

        # Calculate the Q-Values necessary for the target
        self.target_mac.init_hidden(batch.batch_size)
        self.target_mac.init_twin_hidden(batch.batch_size)
        # Target networks are never optimized. Avoiding their autograd graph is
        # important for 500-step Entity-GRU episodes.
        with th.no_grad():
            target_mac_out, target_twin_mac_out = (
                self.target_mac.train_forward_sequence(
                    batch, contexts.detach()
                )
            )

        # We don't need the first timestep's Q-value for TD targets.
        target_mac_out = target_mac_out[:, 1:]
        target_twin_mac_out = target_twin_mac_out[:, 1:]

        # Mask out unavailable actions
        target_mac_out[avail_actions[:, 1:] == 0] = -9999999  # From OG deepmarl
        target_twin_mac_out[avail_actions[:, 1:] == 0] = -9999999  # From OG deepmarl

        # Max over target Q-Values
        if self.args.double_q:
            # Get actions that maximise live Q (for double q-learning)
            mac_out_detach = mac_out.clone().detach()
            mac_out_detach[avail_actions == 0] = -9999999
            cur_max_actions = mac_out_detach[:, 1:].max(dim=3, keepdim=True)[1]
            target_max_qvals = th.gather(target_mac_out, 3, cur_max_actions).squeeze(3)

            twin_mac_out_detach = twin_mac_out.clone().detach()
            twin_mac_out_detach[avail_actions == 0] = -9999999
            twin_cur_max_actions = twin_mac_out_detach[:, 1:].max(dim=3, keepdim=True)[1]
            target_twin_max_qvals = th.gather(target_twin_mac_out, 3, twin_cur_max_actions).squeeze(3)
        else:
            target_max_qvals = target_mac_out.max(dim=3)[0]
            target_twin_max_qvals = target_twin_mac_out.max(dim=3)[0]

        # Calculate 1-step Q-Learning targets
        rewards = rewards.expand(-1, -1, self.args.n_agents)       # (bs, max_seq_length-1, n_agents)
        targets = rewards + self.args.gamma * (1 - terminated) * target_max_qvals
        twin_targets = rewards + self.args.gamma * (1 - terminated) * target_twin_max_qvals

        # Td-error
        td_error = (chosen_action_qvals - targets.detach())
        twin_td_error = (chosen_twin_action_qvals - twin_targets.detach())

        mask = mask.expand_as(twin_td_error)

        # 0-out the targets that came from padded data
        masked_td_error = td_error * mask
        masked_twin_td_error = twin_td_error * mask

        # Normal L2 loss, take mean over actual data
        td_loss = (masked_td_error ** 2).sum() / mask.sum()
        twin_td_loss = (masked_twin_td_error ** 2).sum() / mask.sum()

        loss = twin_td_loss + td_loss + self.args.kl_weight * kl_loss
        if belief_losses is not None:
            loss = loss + self.args.belief_loss_weight * belief_losses["loss"]

        # Optimise
        self.optimiser.zero_grad()
        loss.backward()
        grad_norm = th.nn.utils.clip_grad_norm_(self.params, self.args.grad_norm_clip)
        self.optimiser.step()

        if self.target_update_interval_steps is not None:
            if t_env - self.last_target_update_t >= self.target_update_interval_steps:
                self._update_targets()
                self.last_target_update_t = t_env
        elif (episode_num - self.last_target_update_episode) / self.args.target_update_interval >= 1.0:
            self._update_targets()
            self.last_target_update_episode = episode_num

        if t_env - self.log_stats_t >= self.args.learner_log_interval:
            self.logger.log_stat("td_loss", td_loss.item(), t_env)
            self.logger.log_stat("kl_loss", (self.args.kl_weight * kl_loss).item(), t_env)
            self.logger.log_stat("twin_td_loss", twin_td_loss.item(), t_env)

            mask_elems = mask.sum()
            valid_twin_td_errors = twin_td_error.detach().abs()[mask.bool()]
            self.logger.log_stat(
                "twin_td_error_abs",
                valid_twin_td_errors.mean().item(),
                t_env,
            )
            self.logger.log_stat(
                "twin_td_error_max",
                valid_twin_td_errors.max().item(),
                t_env,
            )
            self.logger.log_stat(
                "twin_td_error_p95",
                th.quantile(valid_twin_td_errors.float(), 0.95).item(),
                t_env,
            )
            self.logger.log_stat(
                "twin_q_taken_mean",
                ((chosen_twin_action_qvals.detach() * mask).sum() / mask_elems).item(),
                t_env,
            )
            self.logger.log_stat(
                "twin_target_mean",
                ((twin_targets.detach() * mask).sum() / mask_elems).item(),
                t_env,
            )

            terminal_flags = terminated.expand_as(twin_td_error)
            terminal_mask = mask * terminal_flags
            nonterminal_mask = mask * (1.0 - terminal_flags)
            squared_twin_td_error = twin_td_error.detach().pow(2)
            terminal_elems = terminal_mask.sum()
            if terminal_elems.item() > 0:
                self.logger.log_stat(
                    "twin_loss_terminal",
                    (
                        (squared_twin_td_error * terminal_mask).sum()
                        / terminal_elems
                    ).item(),
                    t_env,
                )
            nonterminal_elems = nonterminal_mask.sum()
            if nonterminal_elems.item() > 0:
                self.logger.log_stat(
                    "twin_loss_nonterminal",
                    (
                        (squared_twin_td_error * nonterminal_mask).sum()
                        / nonterminal_elems
                    ).item(),
                    t_env,
                )

            teacher_entropy = teacher_mac_q_dist.entropy().detach()
            self.logger.log_stat(
                "kl_teacher_entropy",
                ((teacher_entropy * kl_mask).sum() / kl_mask.sum()).item(),
                t_env,
            )

            if belief_losses is not None:
                belief_mask = mask
                belief_mask_elems = belief_mask.sum().clamp_min(1.0)
                shift = belief_outputs["shift"][:, :-1]
                self.logger.log_stat(
                    "context_belief_loss",
                    belief_losses["loss"].item(),
                    t_env,
                )
                self.logger.log_stat(
                    "context_reconstruction_loss",
                    belief_losses["reconstruction"].item(),
                    t_env,
                )
                self.logger.log_stat(
                    "context_prior_kl",
                    belief_losses["prior_kl"].item(),
                    t_env,
                )
                self.logger.log_stat(
                    "context_balance_kl",
                    belief_losses["balance_kl"].item(),
                    t_env,
                )
                self.logger.log_stat(
                    "context_uncertainty_mean",
                    belief_losses["entropy"].item(),
                    t_env,
                )
                self.logger.log_stat(
                    "context_shift_mean",
                    ((shift * belief_mask).sum() / belief_mask_elems).item(),
                    t_env,
                )
                valid_shift = shift[belief_mask.bool()]
                self.logger.log_stat(
                    "context_shift_max",
                    valid_shift.max().item(),
                    t_env,
                )

                optimism_weight = teacher_diagnostics["optimism_weight"]
                self.logger.log_stat(
                    "context_optimism_weight",
                    (
                        (optimism_weight * belief_mask).sum()
                        / belief_mask_elems
                    ).item(),
                    t_env,
                )
                action_mask = belief_mask.unsqueeze(-1)
                action_mask_elems = (
                    action_mask.sum() * self.args.n_actions
                ).clamp_min(1.0)
                posterior_q = teacher_diagnostics["posterior_mean"]
                optimistic_q = teacher_diagnostics["optimistic_max"]
                self.logger.log_stat(
                    "context_posterior_q_mean",
                    ((posterior_q * action_mask).sum() / action_mask_elems).item(),
                    t_env,
                )
                self.logger.log_stat(
                    "context_optimistic_q_mean",
                    ((optimistic_q * action_mask).sum() / action_mask_elems).item(),
                    t_env,
                )
                self.logger.log_stat(
                    "context_optimism_gap",
                    (
                        ((optimistic_q - posterior_q) * action_mask).sum()
                        / action_mask_elems
                    ).item(),
                    t_env,
                )

                belief = belief_outputs["belief"][:, :-1]
                agent_belief_mask = belief_mask.unsqueeze(-1)
                belief_slot_mass = (
                    belief * agent_belief_mask
                ).sum(dim=(0, 1, 2)) / belief_mask_elems
                for slot, mass in enumerate(belief_slot_mass):
                    self.logger.log_stat(
                        f"belief_slot_{slot}_mass",
                        mass.item(),
                        t_env,
                    )

            self.logger.log_stat("episode_returns_min", episode_returns.min().item(), t_env)
            self.logger.log_stat("episode_returns_max", episode_returns.max().item(), t_env)
            slot_counts = np.bincount(
                return_slots, minlength=self.args.n_contexts
            )
            slot_fractions = slot_counts / max(1, return_slots.size)
            for slot, fraction in enumerate(slot_fractions):
                self.logger.log_stat(
                    f"return_slot_{slot}_fraction", float(fraction), t_env
                )

            self.logger.log_stat("grad_norm", grad_norm, t_env)
            self.log_stats_t = t_env

    def _update_targets(self):
        self.target_mac.load_state(self.mac)
        self.logger.console_logger.info("Updated target network")

    def cuda(self):
        self.mac.cuda()
        self.target_mac.cuda()

    def save_models(self, path):
        self.mac.save_models(path)
        th.save(self.optimiser.state_dict(), "{}/opt.th".format(path))

    def load_models(self, path):
        self.mac.load_models(path)
        self.target_mac.load_models(path)
        self.optimiser.load_state_dict(
            th.load("{}/opt.th".format(path), map_location="cpu")
        )
