from .context_q_learner import ContextQLearner
from .ippo_learner import IPPOLearner
from .q_learner import QLearner

REGISTRY = {
    "q_learner": QLearner,
    "context_q_learner": ContextQLearner,
    "ippo_learner": IPPOLearner,
}
