# PFLlib: Personalized Federated Learning Algorithm Library
# Copyright (C) 2021  Jianqing Zhang

# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License along
# with this program; if not, write to the Free Software Foundation, Inc.,
# 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
# Adapted for standalone ProLoRA on 2026-12-29. See PROVENANCE.md.

"""Command-line entry point. No data loading or training occurs on import."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch

from .data import DATASETS, load_subjects
from .model import HARCNN
from .server import Protocol, Server


def parse_args() -> argparse.Namespace:
    defaults = Protocol()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--data-root", required=True, type=Path, help="Parent of har/ or pamap/")
    p.add_argument("--output", required=True, type=Path, help="New directory, one per run")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--rank", type=int, default=defaults.rank)
    p.add_argument("--rounds", type=int, default=defaults.rounds)
    p.add_argument("--local-epochs", type=int, default=defaults.local_epochs)
    p.add_argument("--batch-size", type=int, default=defaults.batch_size)
    p.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    p.add_argument("--participation", type=float, default=defaults.participation)
    p.add_argument("--weighting", choices=("uniform", "samples"), default=defaults.weighting)
    p.add_argument("--seed", type=int, default=defaults.seed)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Protocol(
        rank=args.rank, rounds=args.rounds, local_epochs=args.local_epochs,
        batch_size=args.batch_size, learning_rate=args.learning_rate,
        participation=args.participation, weighting=args.weighting, seed=args.seed,
    )
    spec = DATASETS[args.dataset]
    if cfg.rank > spec.classes:
        raise ValueError(f"Rank exceeds final output dimension of {spec.classes}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu.")
    if args.output.exists():
        raise FileExistsError(f"Run directory already exists: {args.output}")

    torch.manual_seed(cfg.seed)
    subjects = load_subjects(args.data_root, args.dataset)
    model = HARCNN(spec.hidden, spec.classes).to(args.device)
    server = Server(model, subjects, cfg)
    settings = {
        "algorithm": "ProLoRA",
        "protocol": asdict(cfg),
        "dataset": args.dataset,
        "subjects": [{"train": len(s.train), "test": len(s.test)} for s in subjects],
        "device": args.device,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "config.json").open("x") as f:
        json.dump(settings, f, indent=2, allow_nan=False)
    with (args.output / "rounds.jsonl").open("x") as f:
        initial = {"round": 0, "participants": [], "upload_tensor_bytes": 0,
                   "personalized": None, "global": server.global_scores()}
        print(json.dumps(initial, allow_nan=False), file=f, flush=True)
        for _ in range(cfg.rounds):
            started = perf_counter()
            record = server.step()
            record["round_seconds_including_evaluation"] = perf_counter() - started
            print(json.dumps(record, allow_nan=False), file=f, flush=True)
            print(f"round {server.round}/{cfg.rounds}  "
                  f"global {record['global']['micro_accuracy']:.4f}  "
                  f"personalized {record['personalized']['micro_accuracy']:.4f}", flush=True)
    torch.save(server.model.cpu().state_dict(), args.output / "global.pt")


if __name__ == "__main__":
    main()
