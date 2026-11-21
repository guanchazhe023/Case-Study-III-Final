"""Isolated state preparation: one native metadata-read compatibility context."""
import ast,hashlib
from pathlib import Path
BASE=Path(__file__).resolve().parent
DEFAULT_CODEC='/root/pr20-network-eval-1794847439/tmp/offline-bounded-memory-20261114/astermind/engine/state/metadata_chunks.py'
def transform(source):
    old="    p.add_argument('--code-root',type=Path,required=True)"
    new=old+f"\n    p.add_argument('--metadata-codec',type=Path,default=Path({DEFAULT_CODEC!r}))"
    seam="    net=NetworkState(trace,spec,concrete['ground_ingresses'],physical_state=db)"
    replacement="    from physical_metadata_read_compat import compatible_reader\n    with compatible_reader(a.code_root,a.metadata_codec) as metadata_read_compat:\n        net=NetworkState(trace,spec,concrete['ground_ingresses'],physical_state=db)"
    for a,b in ((old,new),(seam,replacement),('native_sources=files,write_store_compat=write_store_compat,','native_sources=files,write_store_compat=write_store_compat,metadata_read_compat=metadata_read_compat,')):
        if source.count(a)!=1:raise ValueError('state compatibility seam differs')
        source=source.replace(a,b)
    ast.parse(source);return source
def main():
    source=(BASE/'prepare_dual_state.py').read_text(encoding='utf-8-sig')
    transformed=transform(source)
    scope=dict(__name__='__isolated_chunked_state__',__file__=str(__file__))
    exec(compile(transformed,str(__file__),'exec'),scope);scope['main']()
if __name__=='__main__':main()
