"""Install the pinned upstream route solver in an isolated experiment process."""
from pathlib import Path
import hashlib,importlib.util
COMMIT='f0e3170910d99ac139ea88e40b3a0dff5decbd16'
BLOB='38d320cadc87d258efe8573be38d08a18bbd710d'
def install():
    path=Path(__file__).parent/'routing_vendor/routing.py'
    content=path.read_bytes()
    assert hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()==BLOB
    spec=importlib.util.spec_from_file_location('pinned_routing_policies',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    import astermind.engine.policies.routing as active
    previous=active.route_transfer
    active.route_transfer=module.route_transfer
    return previous,dict(commit=COMMIT,blob_sha1=BLOB,file_sha256=hashlib.sha256(content).hexdigest(),source='guanchazhe023/OrbitServe feature/comm-routing-policies-20261113',integration='process-local route_transfer replacement; NetworkState.transfer unchanged')
