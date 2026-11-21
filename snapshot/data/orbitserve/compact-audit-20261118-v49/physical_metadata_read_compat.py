"""Private-process native chunk decoder injection; original reader restored."""
from contextlib import contextmanager,closing
import hashlib,importlib.util,inspect,sqlite3
from pathlib import Path
READER_SHA='7e2755ed73b8e559945302fabb00a696c03bb94215ede45762db31189ea53f91'
CODEC_SHA='73d4134adbfeb377a45d5579fc888401838e2586f193510d1dae72dc62d39d9c'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

@contextmanager
def compatible_reader(code_root,codec_path):
    from astermind.engine.state.physical_dataset import PhysicalAttributes
    reader_path=Path(inspect.getfile(PhysicalAttributes)).resolve();codec_path=Path(codec_path).resolve()
    if Path(code_root).resolve() not in reader_path.parents or sha(reader_path)!=READER_SHA:
        raise ValueError('reader source path/SHA differs')
    if sha(codec_path)!=CODEC_SHA:raise ValueError('native metadata codec SHA differs')
    spec=importlib.util.spec_from_file_location('_isolated_native_chunk_reader',codec_path)
    mc=importlib.util.module_from_spec(spec);spec.loader.exec_module(mc)
    original=PhysicalAttributes.__init__
    def init(self,path,*,_metadata=None):
        if _metadata is None:
            p=Path(path).resolve()
            with closing(sqlite3.connect(p.as_uri()+'?mode=ro&immutable=1',uri=True)) as db:_metadata=mc.read(db)
        return original(self,path,_metadata=_metadata)
    PhysicalAttributes.__init__=init
    try:yield dict(reader_path=str(reader_path),reader_sha256=READER_SHA,codec_path=str(codec_path),codec_sha256=CODEC_SHA,
                   changed='Supply original PhysicalAttributes _metadata via native codec; all original reader logic retained')
    finally:PhysicalAttributes.__init__=original
