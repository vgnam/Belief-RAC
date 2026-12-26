from .basic_controller import BasicMAC
from .context_controller import ContextMAC

REGISTRY = {
    "basic_mac": BasicMAC,
    "context_mac": ContextMAC,
}
