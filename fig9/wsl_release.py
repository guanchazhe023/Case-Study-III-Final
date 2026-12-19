"""Adapt only a disposable git archive to AsterMind Desktop's git-free vLLM release."""
from pathlib import Path
p=Path("astermind/engine/compute/upstream/src/serving/backend/vllm_scheduler_process.py")
assert not Path(".git").exists() and Path("profile_case.py").exists()
s=p.read_text()
i=s.index("    commit = subprocess.check_output(",s.index("def vllm030_source_identity("))
j=s.index("    spec = importlib.util.find_spec",i)
validation='''    import hashlib
    manifest = json.loads((source_root / "release-identity.json").read_text())
    commit, tag = manifest["commit"], manifest["tag"]
    if commit != VLLM030_SOURCE_COMMIT or tag != "v0.30.0":
        raise RuntimeError("wrong vLLM release")
    for name, digest in manifest["files"].items():
        if hashlib.sha256((source_root / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"vLLM release hash mismatch {name}")
    if _package_python_manifest(source_root / "vllm")[1] != _VLLM030_ALLOCATOR_PACKAGE_MANIFEST_SHA256:
        raise RuntimeError("vLLM package differs from pinned binding")
'''
if "_PACKAGED_RELEASE = False" in s:
    from textwrap import indent
    validation = ("    if _case_release is not None:\n"
                  "        _case_release.check(source_root)\n"
                  "        commit, tag = VLLM030_SOURCE_COMMIT, 'v0.30.0'\n"
                  "    else:\n" + indent(validation, "    "))
p.write_text((s[:i]+validation+s[j:]).replace("_PACKAGED_RELEASE = False", "_PACKAGED_RELEASE = True"))
