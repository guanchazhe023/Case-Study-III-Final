import os, hashlib, json, sys
from pathlib import Path


def weights(policy, w):
    if not (0 <= w <= 1) or policy != "aware" and w:
        raise ValueError("只有 aware 可设置能源权重")
    return dict(
        zip(
            ("forwarding", "load", "energy", "continuity"),
            {
                "aware": (0, 0.9 * (1 - w), w, 0.1 * (1 - w)),
                "near": (1, 0, 0, 0),
                "rr": (0, 1, 0, 0),
                "load": (0, 1, 0, 0),
                "kv": (0, 0, 0, 1),
            }[policy],
        )
    )


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tree(root):
    files = {
        p.relative_to(root).as_posix(): digest(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and "__pycache__" not in p.parts
        and p.suffix not in (".pyc", ".pyo")
    }
    if not files:
        raise ValueError(f"empty directory {root}")
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def dependencies():
    return {
        "python": sys.version.split()[0],
        "engine": tree(Path("gx_engines/bc204ff74271c4af5b3949883bf2c3250bf1cb0ff2e841fa033db742d3c84f18/astermind")),
        "vllm": tree(Path(os.environ["ORBITServe_VLLM030_SOURCE"]) / "vllm"),
        **{
            k: digest(Path(k))
            for k in (
                "../inputs/kimi-k3-8-1-2-1.json",
                "n19-dawn-dusk.npy",
                "hbm19/plane/positions.npy",
            )
        },
    }
