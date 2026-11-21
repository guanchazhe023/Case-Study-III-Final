"""Adjust only the original RPC's fixed Cell startup preflight at epoch zero."""

from pathlib import Path


def main():
    rpc = Path(__file__).with_name("frame24_rpc.py")
    script = rpc.read_text(encoding="utf-8")
    original = "  for t in (offset,offset+60,horizon):\n"
    preflight = """  initial = net.link_at(e['link_id'], offset)
  ready_at = float(initial['ready_s'])
  first_arrival = float(os.environ['ASTER_DAY_FIRST_ARRIVAL_S'])
  if offset != 0 or initial['state'] not in {'SETTING_UP', 'UP'} or not offset <= ready_at <= first_arrival:
   raise ValueError(f"Cell bridge unavailable before first request: {e['link_id']}")
  from math import nextafter
  last_operating_time = nextafter(horizon, offset) if horizon == float(index['environment_times'][-1]) else horizon
  if horizon == float(index['environment_times'][-1]):
   for first, second in ((e['endpoint_a'],e['endpoint_b']),(e['endpoint_b'],e['endpoint_a'])):
    if net.directional_attributes(e, first, second, horizon)['bandwidth_bps'] != 0:
     raise ValueError(f"Expected the terminal snapshot sentinel on {e['link_id']}")
  for t in (ready_at,offset+60,last_operating_time):
"""
    if script.count(original) != 1:
        raise ValueError("Original Network preflight source has changed")
    script = script.replace(original, preflight, 1)
    script = script.replace("cell_ring_validated_times=[offset,offset+60,horizon]",
                            "cell_ring_validated_times=[ready_at,offset+60,last_operating_time],"
                            "cell_ring_ready_s=ready_at,first_workload_arrival_s=first_arrival,"
                            "terminal_capacity_sentinel_validated=horizon==float(index['environment_times'][-1])", 1)
    exec(compile(script, str(rpc), "exec"), {"__file__": str(rpc), "__name__": "__main__"})


if __name__ == "__main__":
    main()
