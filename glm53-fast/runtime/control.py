"""One release, one replay entry point. Run from score_profile on Linux."""

import argparse, json, os, subprocess, sys, math, re
from pathlib import Path
from settings import digest, tree, weights, dependencies

ROOT = Path(__file__).resolve().parent


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(server=False):
    check(__debug__, "禁止用 -O 关闭仿真断言")
    lock = ROOT.parent / "release.json"
    version = digest(lock)
    files = json.loads(lock.read_bytes())
    observed = {p.name: digest(p) for p in ROOT.iterdir() if p.is_file()}
    check(
        not any(p.is_dir() and p.name != "__pycache__" for p in ROOT.iterdir()),
        "运行目录混入其他模块",
    )
    check(files == observed, "代码、查表或配置已改变，请重新冻结版本")
    check(
        json.loads((ROOT / "gxrates.json").read_bytes())["version"] == "shared-core-tiles-v1",
        "计时表错误",
    )
    if server:
        expected = json.loads((ROOT / "dependencies.json").read_bytes())
        check(dependencies() == expected, "服务器引擎、vLLM、模板或轨道文件不一致")
        check(ROOT.parent.name == version, "启动目录与版本号不一致")
    return version


def spec(mode, policy, wh, panel, w):
    check(mode in ("regular", "kv-off", "kv-on", "energy"), "场景错误")
    check(mode not in ("kv-off", "kv-on") or policy == "aware", "迁移对照固定 aware")
    if mode == "energy":
        check(
            all(x and math.isfinite(x) and x > 0 for x in (wh, panel)),
            "按单星指定 Wh 和 W",
        )
    else:
        check(wh is None and panel is None and w == 0, "常规与迁移组不接受能源参数")
    return dict(
        mode=mode, policy=policy, wh=wh, panel=panel, w=w, weights=weights(policy, w)
    )


def validate(row, version):
    check(
        row["build"] == version
        and row["calibration"] == "shared-core-tiles-v1"
        and row["model"] == "glm-5.3",
        "旧版或查表不一致",
    )
    config = row["config"]
    mode = config["mode"]
    check(
        config
        == spec(mode, config["policy"], config["wh"], config["panel"], config["w"]),
        "策略配置不一致",
    )
    check(
        row["weights"] == config["weights"] and row["policy"] == config["policy"],
        "权重不一致",
    )
    check(
        row["energy"] == ("limited" if mode == "energy" else "off")
        and row["migration"] == ("on" if mode == "kv-on" else "off"),
        "开关错误",
    )
    check(
        row["layout"] == ("plane128" if mode == "energy" else "dawn-dusk"), "轨道错误"
    )
    check(
        row["completed"] + row["failed"] + row["rejected"] == row["n"]
        and 0 <= row["good"] <= row["completed"],
        "请求未结清",
    )
    check(
        row["workers"] == 4
        and row["positions"] == 128
        and row["block"] == 64
        and row["link_j"] == 0,
        "运行配置不一致",
    )
    check(
        row["scope"] in ("trial", "day")
        and (row["scope"] != "day" or row["window_s"] == 86400),
        "窗口错误",
    )


def audit(paths, version):
    seen = set()
    inputs = {}
    scopes = set()
    supply = {}
    for path in paths:
        row = json.loads(Path(path).read_bytes())
        validate(row, version)
        scopes.add(row["scope"])
        check(len(scopes) == 1, "短测与全天不能混用")
        window = row["window"]
        fingerprint = (
            row["trace_digest"],
            row["input_sha"],
            row["n"],
            row["start"],
            row["window_s"],
        )
        check(inputs.setdefault(window, fingerprint) == fingerprint, "同档请求输入不同")
        if row["scope"] == "day" and row["config"]["mode"] == "energy":
            power = (row["config"]["wh"], row["config"]["panel"])
            check(
                supply.setdefault(window, power) == power,
                "同档能源对照的电池或发电功率不同",
            )
        case = (window, json.dumps(row["config"], sort_keys=True))
        check(case not in seen, "重复实验")
        seen.add(case)
    print("核验通过", len(seen), "组", version)


def run(a, version):
    config = spec(a.mode, a.policy, a.wh, a.panel, a.w)
    check(re.fullmatch("[sw][1-5]", a.window), "负载档错误")
    source = Path(a.trial or "h19full").resolve()
    folder = source / a.window
    index = json.loads((folder / "index.json").read_bytes())
    check(
        a.trial
        or (
            index["window_s"] == 86400
            and index.get("begin", 0) == 0
            and index["factor"] == int(a.window[1])
            and index["workload"]
            .lower()
            .startswith("share" if a.window[0] == "s" else "wild")
        ),
        "正式实验的时段或负载档错误",
    )
    trace = tree(folder)
    result = Path("gx_results") / version / ("trial" if a.trial else "day") / a.name
    check(re.fullmatch("[A-Za-z0-9_-]+", a.name), "无效任务名")
    result.mkdir(parents=True, exist_ok=False)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            (
                "GX",
                "H19_",
                "N19_",
                "X19_",
                "M19_",
                "P3_",
                "ORBITSERVE_MIDLAYER",
                "ORBITServe_MIDLAYER",
            )
        )
    }
    env.update(
        PYTHONPATH=os.pathsep.join(
            [
                str(ROOT),
                str(Path("gx_engines/bc204ff74271c4af5b3949883bf2c3250bf1cb0ff2e841fa033db742d3c84f18").resolve()),
                env["ORBITServe_VLLM030_SOURCE"],
            ]
        ),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        PYTHONHASHSEED="0",
        CAP="8192",
        CELL_HOP_US="0",
        VLLM_TARGET_DEVICE="cpu",
        VLLM_PLUGINS="",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_CACHE_ROOT=str(Path("kbprofilecache").resolve()),
        W41_TEST_INLINE="1",
        P3_PARTIAL_KV="1",
        VLLM_LOGGING_LEVEL="ERROR",
        H19_CHECK_EVERY="4096",
        H19_FAST="0",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        GX_RELEASE=version,
        GX_TABLE_SHA=digest(ROOT / "gxrates.json"),
        GXOPT="steady",
        GXCHECK=str(int(bool(a.trial))),
        GX_WEIGHT=str(a.w),
        GX_WH=str(a.wh),
        GX_PANEL=str(a.panel),
        M19_ENERGY="limited" if a.mode == "energy" else "off",
        X19_MODE="on" if a.mode == "kv-on" else "off",
    )
    if a.trial:
        env["H19_SOURCE"] = str(source)
    meta = dict(
        config=config,
        trace_digest=trace,
        scope="trial" if a.trial else "day",
        build=version,
    )
    (result / "run.json").write_text(json.dumps(meta, indent=2))
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-u",
            str(ROOT / "replay.py"),
            str(result / "raw"),
            a.policy,
            a.window,
            "4",
            str(index["window_s"]),
        ],
        env=env,
        check=True,
    )
    check(verify(True) == version and tree(folder) == trace, "运行中版本或输入发生改变")
    row = json.loads((result / "raw.summary").read_bytes())
    check(
        row["build"] == version
        and row["n"] == index["n"]
        and row["input_sha"] == index["sha"],
        "运行标识错误",
    )
    row.update(meta)
    validate(row, version)
    tmp = result / "pending"
    tmp.write_text(json.dumps(row, indent=2, allow_nan=False))
    tmp.rename(result / "verified.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    sub.add_parser("preflight")
    sub.add_parser("audit").add_argument("paths", nargs="+")
    p = sub.add_parser("run")
    for k in ("name", "window", "mode", "policy"):
        p.add_argument(k)
    p.add_argument("--trial")
    p.add_argument("--wh", type=float)
    p.add_argument("--panel", type=float)
    p.add_argument("--w", type=float, default=0.0)
    args = parser.parse_args()
    v = verify(args.cmd in ("preflight", "run"))
    if args.cmd == "audit":
        audit(args.paths, v)
    elif args.cmd == "run":
        run(args, v)
    else:
        print(v)
