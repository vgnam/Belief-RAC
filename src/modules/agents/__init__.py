from .mate_entity_gru_agent import MateEntityGRUAgent, MateEntityGRUTwinAgent
from .rnn_agent import RNNAgent

REGISTRY = {
    "rnn": RNNAgent,
    "mate_entity_gru": MateEntityGRUAgent,
    "mate_entity_gru_twin": MateEntityGRUTwinAgent,
}
