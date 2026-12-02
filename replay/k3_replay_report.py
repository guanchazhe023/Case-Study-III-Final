"""Summarize an observed Final replay's clock, throughput and memory boundaries."""

import argparse
import json
from pathlib import Path


def summarize(result, memory):
    journals = result.get("journals", {})

    def count(name):
        return journals.get(name, {}).get("count", 0)

    startup = result.get("initialization_wall_s")
    online = result.get("online_wall_s")
    total = result.get("wall_s")
    simulated = result.get("sim_end_s")
    cell_results = result.get("cells", {})
    batches = sum(cell["completed_steps"] for cell in cell_results.values())
    offers = result.get("sampling", {}).get("selected_count")
    arrivals = count("arrivals")
    unobserved = result.get("unobserved_arrivals")
    estimator = {kind: sum(cell.get("estimator_wall_s", {}).get(kind, 0.)
                           for cell in cell_results.values())
                 for kind in ("compute", "communication")}
    return dict(
        status=result["status"], error=result.get("error"), policy=result["policy"],
        scheduler_cleanup_error=result.get("scheduler_cleanup_error"),
        scheduler_host=result.get("cell_startup", {}).get("scheduler_host"),
        simulation_s=simulated, target_arrivals_s=result["arrival_cutoff_s"],
        observation_end_s=result["horizon_s"],
        fraction_of_day_observed=(min(simulated, result["arrival_cutoff_s"])/result["arrival_cutoff_s"]
                                  if simulated is not None else None),
        requests=dict(offered=offers, arrived=arrivals, unobserved=unobserved,
                      admitted=count("submits"), gateway_completed=count("gateway_completed"),
                      observed_censored=count("right_censored"), rejected_input=count("input_rejected")),
        batches=batches, scheduled_batches=count("batches"),
        cells_censored_during_batch=result.get("cells_censored_during_batch", []),
        scheduled_token_counts=result.get("batch_metrics"),
        wall=dict(replay_s=total, process_s=memory.get("wall_s"), initialization_s=startup, online_s=online,
                  other_s=(total-online-startup if None not in (total, online, startup) else None),
                  scheduler=result.get("scheduler_host_s"), network_s=result.get("network_online_wall_s"),
                  estimator_s=estimator,
                  online_ms_per_batch=online*1000/batches if batches and online is not None else None),
        memory=dict(peak_pss_kib=memory.get("peak_pss_kib"), peak_rss_kib=memory.get("peak_rss_kib"),
                    sampling_s=memory.get("sample_interval_s"), samples=memory.get("samples")),
        process_exit=memory.get("exit_code"), trace_sha256=result.get("sampling", {}).get("trace_sha256"),
        routing=result.get("network", {}).get("offline_manifest"),
        max_requests_per_cell=result.get("asp_deployment", {}).get("scheduler", {}).get("max_requests"),
        arrival_storage=result.get("arrival_storage"), history_storage=result.get("history_storage"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(json.loads(args.result.read_text()), json.loads(args.memory.read_text()))
    args.output.write_text(json.dumps(report, indent=2)+'\n', encoding="utf-8")


if __name__ == "__main__":
    main()
