"""Check equivalence within each network mode, then report online work."""
import json
from pathlib import Path


def read(name):
    data = json.loads(Path(name + ".json").read_text(encoding="utf-8"))
    assert data["status"] == "completed" and data["completed"] == data["requests"] == 2
    assert data["received"] == data["expected"] == 4
    assert not data["args"]["cache"] and "estimate_cache" not in data["summary"]
    assert data["summary"]["counts"]["batches"] == 4
    assert data["args"]["cells"] == 1 and data["args"]["short"]
    assert not data["args"]["optical"]
    assert data["args"]["shared"] == name.startswith("shared")
    assert data["args"]["no_compact"] == (name == "shared_full")
    assert data["args"]["placement"] == ("engine" if name.endswith("engine") else "cell")
    return data


print("case online_s main_cpu_s timeline_events external_admissions")
for group, runs in (("isolated", ("engine", "cell")), ("shared", ("engine", "full", "cell"))):
    base = read(group + "_engine")
    for run in runs:
        name = group + "_" + run
        result = read(name)
        for key in ("config_sha256", "trace_sha256"):
            assert result[key] == base[key], (name, key)
        for key in ("requests", "decisions", "transfers", "compute_completions"):
            assert result["hashes"][key] == base["hashes"][key], (name, key)
        if group == "shared":
            for key in ("external_sha256", "external_admissions", "link_allocations", "peak_active_flows"):
                assert result[key] == base[key], (name, key)
        else:
            assert result["hashes"]["communication_events"] == base["hashes"]["communication_events"]
        summary = result["summary"]
        for key in ("tokens", "scheduler_hit_tokens", "content_hit_tokens", "peak_kv_bytes"):
            assert summary[key] == base["summary"][key], (name, key)
        print(name, round(result["wall"], 5), round(result["main_cpu"], 5),
              summary["omitted_rows"]["event_log"], result.get("external_admissions", "-"))

