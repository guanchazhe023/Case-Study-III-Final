"""Cell ownership only. All cross-satellite routes are live Engine state."""
from types import SimpleNamespace


def private_paths(executor, *, requests=False):
    """Send placement and policy to a private worker, never a network snapshot."""
    comm = executor.comm
    host = getattr(getattr(comm, "network", None), "host", None)
    net = getattr(host, "net", None)
    from astermind.engine.state.device_network import DeviceNetworkState
    if (type(net) is not DeviceNetworkState or not hasattr(comm, "shared_bandwidth")
            or getattr(host, "controller", None) is not None
            or getattr(net.spec, "faults", ())
            or getattr(getattr(net.physical, "spec", None), "faults", ())
            or net.active_faults or net.failed_device_links or net.disabled_device_links):
        return None
    return tuple(executor.placements.values()), comm.policy


class CellNetwork:
    """Only operations spanning satellites are released to the Engine."""
    request_mode = False

    def __init__(self, config):
        self.placements, self.policy = config
        self.cell_id = self.placements[0].cell_id
        self.owners = {p.gpu_device_id: p.satellite_id for p in self.placements}
        self.network = SimpleNamespace()

    def external(self, op):
        return len({self.owners[device] for device in op.participants}) > 1
