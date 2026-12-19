"""Opt-in, disposable Linux copy only. Leave the checkout untouched."""
from pathlib import Path
p=Path("astermind/engine/compute/upstream/src/serving/backend/vllm_scheduler_process.py")
if Path(".git").exists() or not Path("profile_case.py").exists() or not Path("astermind").is_dir():
    raise SystemExit("Use a separate git archive, as described in README")
s=p.read_text()
if "_fig9_infos" in s:
    raise SystemExit("Already installed")
def insert_after(marker,addition):
    global s
    if s.count(marker)!=1:
        raise RuntimeError(marker)
    s=s.replace(marker,marker+addition)

insert_after('    RPC feedback uses explicit synthetic length-only tokens for simulation.\n    """\n','''
    # Process-local immutable metadata only. vLLM checks its module hash
    # again on read. No native scheduler or allocation is shared.
    _fig9_infos = {}
    _fig9_primed = False
''')
insert_after('        temporary = tempfile.TemporaryDirectory(prefix="midlayer-vllm030-model-")\n        model_root = Path(temporary.name)\n','''        prime = os.getenv("FIG9_REUSE_INFO") == "1" and session_storage
        if prime:
            key = (source_root, python_executable, startup_model)
            metadata = model_root / "cache/modelinfos/vllm-models-kimi_k3-KimiK3ForConditionalGeneration.json"
            raw = self._fig9_infos.get(key)
            if raw is not None:
                metadata.parent.mkdir(parents=True, exist_ok=True)
                metadata.write_bytes(raw)
                self._fig9_primed = True
''')
insert_after('            self._startup_model_sha256 = startup_model\n','''            if prime and metadata.is_file():
                self._fig9_infos.setdefault(key, metadata.read_bytes())
''')
p.write_text(s)
