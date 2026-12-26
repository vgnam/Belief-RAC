from src.modules.agents import REGISTRY as agent_REGISTRY
from src.modules.context_belief import (
    ContextBeliefModel,
    posterior_optimistic_q,
)
from src.components.action_selectors import REGISTRY as action_REGISTRY
import torch as th


class ContextMAC:
    """Controller of RAC and Belief-RAC; parameters are shared between agents.

    It holds two networks: a local Q-function ``agent`` and a Q-function
    ``twin_agent`` conditioned on a context. RAC acts with the local Q-function.
    Belief-RAC acts with the context-conditioned one, aggregated under the
    online belief (Eq. 6 of the paper).
    """

    def __init__(self, scheme, groups, args):
        self.n_agents = args.n_agents
        self.n_contexts = args.n_contexts
        self.args = args
        self.use_context_belief = bool(
            getattr(args, "use_context_belief", False)
        )
        input_shape = self._get_input_shape(scheme)
        self._build_agents(input_shape)
        self.input_shape = input_shape
        self.agent_output_type = args.agent_output_type

        self.context_model = None
        if self.use_context_belief:
            self.context_model = ContextBeliefModel(
                scheme["obs"]["vshape"],
                args.n_actions,
                args.n_agents,
                args,
            )
            if not (
                0.0 <= args.belief_optimism_min <= args.belief_optimism_max <= 1.0
            ):
                raise ValueError(
                    "Expected 0 <= belief_optimism_min <= belief_optimism_max <= 1."
                )

        self.action_selector = action_REGISTRY[args.action_selector](args)

        self.hidden_states = None
        self.twin_hidden_states = None
        self.twin_counter_hidden_states = None
        self.belief_hidden_states = None
        self.context_beliefs = None
        self.last_belief_diagnostics = None

    def select_actions(self, ep_batch, t_ep, t_env, bs=slice(None), test_mode=False):
        # Only select actions for the selected batch elements in bs
        avail_actions = ep_batch["avail_actions"][:, t_ep]
        agent_outputs = self.forward(ep_batch, t_ep, test_mode=test_mode)
        chosen_actions = self.action_selector.select_action(agent_outputs[bs], avail_actions[bs], t_env, test_mode=test_mode)
        return chosen_actions

    def forward(self, ep_batch, t, test_mode=False):
        agent_inputs = self._build_inputs(ep_batch, t)
        agent_outs, self.hidden_states = self.agent(agent_inputs, self.hidden_states)

        if self.use_context_belief:
            belief, shift = self._online_belief_step(ep_batch, t)
            indices = th.eye(
                self.n_contexts,
                device=ep_batch.device,
            ).view(1, 1, self.n_contexts, self.n_contexts)
            indices = indices.expand(
                ep_batch.batch_size,
                self.n_agents,
                -1,
                -1,
            )
            context_q = self.counter_forward(ep_batch, indices, t=t)
            # (batch, agents, actions, contexts)
            context_q = context_q.permute(0, 1, 3, 2)
            decision_q, diagnostics = self.aggregate_context_q(
                context_q,
                belief,
                shift,
            )
            self.last_belief_diagnostics = {
                key: value.detach() for key, value in diagnostics.items()
            }
            self.last_belief_diagnostics["shift"] = shift.detach()
            return decision_q

        return agent_outs.view(ep_batch.batch_size, self.n_agents, -1)

    def train_forward(self, ep_batch, contexts, t):
        agent_inputs = self._build_inputs(ep_batch, t)
        agent_outs, self.hidden_states = self.agent(agent_inputs, self.hidden_states)
        twin_agent_outs, self.twin_hidden_states = self.twin_agent(agent_inputs, contexts, self.twin_hidden_states)

        return agent_outs.view(ep_batch.batch_size, self.n_agents, -1), \
            twin_agent_outs.view(ep_batch.batch_size, self.n_agents, -1)

    def train_forward_sequence(self, ep_batch, contexts):
        """Evaluate main and context-conditioned twin Q over a replay episode."""
        if not (
            hasattr(self.agent, "forward_sequence")
            and hasattr(self.twin_agent, "forward_sequence")
        ):
            agent_outputs = []
            twin_outputs = []
            for timestep in range(ep_batch.max_seq_length):
                agent_q, twin_q = self.train_forward(
                    ep_batch, contexts[:, timestep], t=timestep
                )
                agent_outputs.append(agent_q)
                twin_outputs.append(twin_q)
            return th.stack(agent_outputs, dim=1), th.stack(twin_outputs, dim=1)

        inputs = self._build_sequence_inputs(ep_batch)
        agent_outputs, self.hidden_states = self.agent.forward_sequence(
            inputs, self.hidden_states
        )
        twin_outputs, self.twin_hidden_states = self.twin_agent.forward_sequence(
            inputs, contexts, self.twin_hidden_states
        )
        return agent_outputs, twin_outputs

    def counter_forward(self, ep_batch, contexts, t):
        # contexts.shape=(bs, n_agents, n_contexts, n_contexts)
        agent_inputs = self._build_inputs(ep_batch, t)      # (bs*n_agents, input_shape)
        if hasattr(self.twin_agent, "counterfactual_step"):
            twin_outputs, self.twin_counter_hidden_states = (
                self.twin_agent.counterfactual_step(
                    agent_inputs, self.twin_counter_hidden_states
                )
            )
            return twin_outputs.view(
                ep_batch.batch_size,
                self.n_agents,
                self.n_contexts,
                -1,
            )

        agent_inputs_rep = agent_inputs.unsqueeze(dim=1).expand(-1, self.n_contexts, -1)
        agent_inputs_rep = agent_inputs_rep.reshape(-1, self.input_shape)   # (bs*n_agents*n_contexts, input_shape)
        contexts = contexts.reshape(-1, self.n_contexts)  # (bs*n_agents*n_contexts, n_contexts)
        twin_counter_agent_outs, self.twin_counter_hidden_states = self.twin_agent(agent_inputs_rep, contexts, self.twin_counter_hidden_states)

        return twin_counter_agent_outs.view(ep_batch.batch_size, self.n_agents, self.n_contexts, -1)

    def counterfactual_sequence(self, ep_batch):
        """Return Q-values for every context over a complete replay episode."""
        if hasattr(self.twin_agent, "counterfactual_sequence"):
            inputs = self._build_sequence_inputs(ep_batch)
            outputs, self.twin_counter_hidden_states = (
                self.twin_agent.counterfactual_sequence(
                    inputs, self.twin_counter_hidden_states
                )
            )
            return outputs

        identity = th.eye(
            self.n_contexts, device=ep_batch.device
        ).view(1, 1, self.n_contexts, self.n_contexts)
        identity = identity.expand(
            ep_batch.batch_size, self.n_agents, -1, -1
        )
        outputs = []
        for timestep in range(ep_batch.max_seq_length):
            outputs.append(self.counter_forward(ep_batch, identity, timestep))
        return th.stack(outputs, dim=1)

    def init_hidden(self, batch_size):
        self.hidden_states = self.agent.init_hidden().unsqueeze(0).expand(batch_size, self.n_agents, -1)  # bav
        if self.use_context_belief:
            self.init_twin_counter_hidden(batch_size)
            (
                self.belief_hidden_states,
                self.context_beliefs,
            ) = self.context_model.initial_state(batch_size, self.args.device)
            self.last_belief_diagnostics = None

    def init_twin_hidden(self, batch_size):
        self.twin_hidden_states = self.twin_agent.init_hidden().unsqueeze(0).expand(batch_size, self.n_agents, -1)  # bav

    def init_twin_counter_hidden(self, batch_size):
        hidden_agents = self.n_agents
        if not bool(
            getattr(
                self.twin_agent,
                "context_independent_recurrent_core",
                False,
            )
        ):
            hidden_agents *= self.n_contexts
        self.twin_counter_hidden_states = (
            self.twin_agent.init_hidden()
            .unsqueeze(0)
            .expand(batch_size, hidden_agents, -1)
        )

    def parameters(self):
        parameters = list(self.agent.parameters()) + list(self.twin_agent.parameters())
        if self.context_model is not None:
            parameters += list(self.context_model.parameters())
        return parameters

    def load_state(self, other_mac):
        self.agent.load_state_dict(other_mac.agent.state_dict())
        self.twin_agent.load_state_dict(other_mac.twin_agent.state_dict())
        if self.context_model is not None:
            self.context_model.load_state_dict(other_mac.context_model.state_dict())

    def cuda(self):
        self.agent.to(self.args.device)
        self.twin_agent.to(self.args.device)
        if self.context_model is not None:
            self.context_model.to(self.args.device)

    def save_models(self, path):
        th.save(self.agent.state_dict(), "{}/agent.th".format(path))
        th.save(self.twin_agent.state_dict(), "{}/twin_agent.th".format(path))
        if self.context_model is not None:
            th.save(
                self.context_model.state_dict(),
                "{}/context_belief.th".format(path),
            )

    def load_models(self, path):
        self.agent.load_state_dict(th.load("{}/agent.th".format(path), map_location=lambda storage, loc: storage))
        self.twin_agent.load_state_dict(th.load("{}/twin_agent.th".format(path), map_location=lambda storage, loc: storage))
        if self.context_model is not None:
            self.context_model.load_state_dict(
                th.load(
                    "{}/context_belief.th".format(path),
                    map_location=lambda storage, loc: storage,
                )
            )

    def infer_context_sequence(self, batch):
        if self.context_model is None:
            raise RuntimeError("Context belief is not enabled for this controller.")
        return self.context_model.infer_sequence(batch)

    def context_dynamics_loss(
        self,
        batch,
        beliefs,
        transition_mask,
        context_assignments,
    ):
        if self.context_model is None:
            raise RuntimeError("Context belief is not enabled for this controller.")
        return self.context_model.dynamics_loss(
            batch,
            beliefs,
            transition_mask,
            self.args,
            context_assignments=context_assignments,
        )

    def aggregate_context_q(self, context_q, belief, shift=None):
        return posterior_optimistic_q(
            context_q,
            belief,
            context_shift=shift,
            optimism_min=self.args.belief_optimism_min,
            optimism_max=self.args.belief_optimism_max,
        )

    def _online_belief_step(self, ep_batch, t):
        if self.belief_hidden_states is None or self.context_beliefs is None:
            (
                self.belief_hidden_states,
                self.context_beliefs,
            ) = self.context_model.initial_state(
                ep_batch.batch_size,
                ep_batch.device,
            )

        if t == 0:
            previous_action = th.zeros_like(ep_batch["actions_onehot"][:, t])
            previous_reward = th.zeros_like(ep_batch["reward"][:, t])
        else:
            previous_action = ep_batch["actions_onehot"][:, t - 1]
            previous_reward = ep_batch["reward"][:, t - 1]

        observation = ep_batch["obs"][:, t].reshape(
            ep_batch.batch_size,
            self.n_agents,
            -1,
        )
        (
            belief,
            _,
            self.belief_hidden_states,
            _,
            shift,
        ) = self.context_model.filter_step(
            observation,
            previous_action,
            previous_reward,
            self.belief_hidden_states,
            self.context_beliefs,
        )
        self.context_beliefs = belief
        return belief, shift

    def _build_agents(self, input_shape):
        self.agent = agent_REGISTRY[self.args.agent](input_shape, self.args)
        self.twin_agent = agent_REGISTRY[self.args.twin_agent](input_shape, self.args)

    def _build_inputs(self, batch, t):
        # Assumes homogenous agents with flat observations.
        # Other MACs might want to e.g. delegate building inputs to each agent
        bs = batch.batch_size
        inputs = []
        inputs.append(batch["obs"][:, t])  # b1av
        if self.args.obs_last_action:
            if t == 0:
                inputs.append(th.zeros_like(batch["actions_onehot"][:, t]))
            else:
                inputs.append(batch["actions_onehot"][:, t-1])
        if self.args.obs_agent_id:
            inputs.append(th.eye(self.n_agents, device=batch.device).unsqueeze(0).expand(bs, -1, -1))

        inputs = th.cat([x.reshape(bs*self.n_agents, -1) for x in inputs], dim=1)
        return inputs

    def _build_sequence_inputs(self, batch):
        batch_size = batch.batch_size
        time_steps = batch.max_seq_length
        inputs = [batch["obs"]]
        if self.args.obs_last_action:
            previous_actions = th.cat(
                [
                    th.zeros_like(batch["actions_onehot"][:, :1]),
                    batch["actions_onehot"][:, :-1],
                ],
                dim=1,
            )
            inputs.append(previous_actions)
        if self.args.obs_agent_id:
            agent_ids = th.eye(self.n_agents, device=batch.device)
            agent_ids = agent_ids.view(1, 1, self.n_agents, self.n_agents)
            inputs.append(
                agent_ids.expand(batch_size, time_steps, -1, -1)
            )
        return th.cat(inputs, dim=-1)

    def _get_input_shape(self, scheme):
        input_shape = scheme["obs"]["vshape"]
        if self.args.obs_last_action:
            input_shape += scheme["actions_onehot"]["vshape"][0]
        if self.args.obs_agent_id:
            input_shape += self.n_agents

        return input_shape
