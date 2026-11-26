"""Run the archived Case Study III replay with an H200-derived KV budget."""

import json
from pathlib import Path

import run_session_fixed as replay


HBM_BYTES = 141_000_000_000
RUNTIME_RESERVE_BYTES = 16 * 2**30
TOKENS_PER_BLOCK = 16
GEOMETRY = Path(__file__).with_name("explicit-hbm-kv-geometry.json")


def capacity():
    stages = []
    for stage in json.loads(GEOMETRY.read_text())["stages"]:
        free = HBM_BYTES - RUNTIME_RESERVE_BYTES - stage["max_weight"]
        stages.append({**stage, "kv_budget_bytes": free,
                       "max_blocks": free // stage["kv_block_bytes"]})
    blocks = min(stage["max_blocks"] for stage in stages)
    if blocks < 2:
        raise ValueError("The HBM budget cannot fit the minimum scheduler KV pool")
    return {
        "hbm_capacity_bytes_per_gpu": HBM_BYTES,
        "activation_and_runtime_reserve_bytes_per_gpu": RUNTIME_RESERVE_BYTES,
        "tokens_per_block": TOKENS_PER_BLOCK,
        "num_kv_blocks": blocks,
        "usable_kv_token_slots": (blocks - 1) * TOKENS_PER_BLOCK,
        "stages": stages,
    }


def verify_pool(plane, sizing):
    scheduler = plane.scheduler
    blocks = sizing["num_kv_blocks"]
    pool = scheduler.kv_cache_manager.block_pool
    if pool.num_gpu_blocks != blocks:
        raise ValueError(f"Scheduler pool has {pool.num_gpu_blocks} blocks, expected {blocks}")
    ranks = scheduler.orbitserve_capacity["rank_geometry"]
    if sorted(row["rank"] for row in ranks) != list(range(32)):
        raise ValueError("Expected 32 distinct TP8 x PP4 ranks")
    for stage in sizing["stages"]:
        stage_ranks = [row for row in ranks
                       if [row["layer_start"], row["layer_end"]] == stage["layers"]]
        if len(stage_ranks) != stage["ranks"]:
            raise ValueError(f"Changed rank layout for layers {stage['layers']}")
        for row in stage_ranks:
            if (row["weight"] != stage["max_weight"]
                    or row["kv_block_bytes"] != stage["kv_block_bytes"]
                    or row["kv"] != blocks * row["kv_block_bytes"]
                    or row["weight"] + row["kv"] + RUNTIME_RESERVE_BYTES > HBM_BYTES):
                raise ValueError(f"KV capacity does not match deployed rank geometry: {row}")


def main():
    sizing = capacity()
    original_prepare = replay.prepare

    def prepare(*args, **kwargs):
        source, *remaining = original_prepare(*args, **kwargs)
        source = replay.replace(
            source,
            "  plane=make('glm-5.2',max_batched_tokens=16384);install_kv(plane);install_hash(plane)",
            "  plane=make('glm-5.2',max_batched_tokens=16384,"
            f"num_kv_blocks={sizing['num_kv_blocks']})\n"
            "  from hbm_replay import verify_pool\n"
            f"  sizing={sizing!r}\n"
            "  verify_pool(plane,sizing)\n"
            "  result['hbm_kv_pool']=sizing\n"
            "  result.setdefault('hbm_kv_verified_cells',[]).append(cid)\n"
            "  print('KV_POOL_READY',cid,sizing['num_kv_blocks'],flush=True)\n"
            "  install_kv(plane);install_hash(plane)",
        )
        return source, *remaining

    replay.prepare = prepare
    replay.main()


if __name__ == "__main__":
    main()
