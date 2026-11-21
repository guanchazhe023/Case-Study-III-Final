import argparse
import json
import os
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path

from astermind.builder.config import SimulationConfig


def json_default(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def main():
    parser = argparse.ArgumentParser(
        description="OrbitServe / Cell / M-L / physical communication"
    )
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--midlayer-root", type=Path)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    error = None
    config = SimulationConfig.load(args.scenario)
    if args.validate:
        topology = config.topology()
        result = {
            "valid": True,
            "cells": [c.id for c in config.cells],
            "devices": list(topology.devices),
            "links": len(topology.links),
            "execution_checked": False,
        }
    else:
        from astermind.engine.simulation import Simulation

        try:
            simulation = Simulation(config, midlayer_root=args.midlayer_root)
        except Exception as caught:  # noqa: BLE001 - CLI persists initialization diagnostics
            error = caught
            result = {
                "schema_version": 1,
                "status": "failed",
                "phase": "initialization",
                "error_type": type(caught).__name__,
                "error": str(caught),
                "configuration": config.model_dump(),
            }
        else:
            with simulation:
                try:
                    result = simulation.run()
                except Exception as caught:  # noqa: BLE001 - CLI persists execution diagnostics
                    error = caught
                    result = {
                        "schema_version": 1,
                        "status": "failed",
                        "error_type": type(caught).__name__,
                        "error": str(caught),
                        "configuration": config.model_dump(),
                        "requests": simulation.state,
                        "transfers": simulation.executor.transfer_events,
                        "batches": [row for executor in simulation.executors.values() for row in executor.records],
                        "communication_events": simulation.network.communication_policy.trace,
                        "migrations": simulation.migrations.records,
                        "network": simulation.network.snapshot(),
                    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=json_default),
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(f"Wrote {args.output}")
    if error is not None:
        parser.exit(1, f"Simulation failed: {type(error).__name__}: {error}\n")
    if result.get("status") == "completed_with_failures":
        parser.exit(1, "Simulation completed with failed requests; inspect output.\n")


if __name__ == "__main__":
    main()
