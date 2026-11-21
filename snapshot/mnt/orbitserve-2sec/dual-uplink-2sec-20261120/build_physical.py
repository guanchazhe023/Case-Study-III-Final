import inspect, json, sys
from pathlib import Path

base = Path('/root/pr20-network-eval-1794847439/tmp/offline-bounded-memory-20261114')
sys.path.insert(0, str(base))
from astermind.builder.physical import snapshot_store
from astermind.builder.physical.network import run_network_experiment

source = inspect.getsource(snapshot_store.write_store)
needle = '            from astermind.common import atomic_output\n'
assert source.count(needle) == 1
exec(compile(source.replace(needle, ''), '<snapshot-store-scope-fix>', 'exec'), snapshot_store.__dict__)
if __name__ == '__main__':
    config_path, output = map(Path, sys.argv[1:])
    config = json.loads(config_path.read_text())
    assert all(p['setup_time_s'] == 2 for p in config['network']['link_profiles'].values())
    from astermind.engine.state import physical_dataset
    source = inspect.getsource(physical_dataset.write_physical_state)
    guard = "if fast_fixed and len(metadata['events'])>600000:"
    assert source.count(guard) == 1
    source = source.replace(guard, "if len(metadata['events'])>600000:")
    exec(compile(source, "<chunked-allocation-metadata>", "exec"), physical_dataset.__dict__)
    result = run_network_experiment(config, output, _workers=2, export_mode='core', progress=lambda message: print(message, flush=True))
    print('COMPLETE', result['checks'], flush=True)
