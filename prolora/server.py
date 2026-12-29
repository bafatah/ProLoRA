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

"""Synchronous federation with full-rank broadcasts and factored uploads."""

import copy
from dataclasses import dataclass
import math
import random

import torch

from .client import Score, Upload, evaluate, train_client
from .data import Subject
from .model import HARCNN


@dataclass(frozen=True)
class Protocol:
    rank: int = 2
    rounds: int = 70
    local_epochs: int = 1
    batch_size: int = 10
    learning_rate: float = 0.005
    participation: float = 1.0
    weighting: str = "uniform"
    seed: int = 1

    def __post_init__(self):
        if min(self.rank, self.rounds, self.local_epochs, self.batch_size) < 1:
            raise ValueError("Rank, round, epoch and batch counts must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive")
        if not 0 < self.participation <= 1:
            raise ValueError("Participation must lie in (0, 1]")
        if self.weighting not in {"uniform", "samples"}:
            raise ValueError("Weight clients uniformly or by training samples")
        if not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be an unsigned 32-bit integer")


@torch.no_grad()
def aggregate(snapshot: HARCNN, updates: list[Upload], weighting: str = "uniform") -> HARCNN:
    """Average effective client models. Never multiply separately averaged factors."""
    if not updates or any(u.train_count <= 0 for u in updates):
        raise ValueError("Expected nonempty client updates")
    if weighting not in {"uniform", "samples"}:
        raise ValueError("Unknown aggregation rule")
    masses = [u.train_count if weighting == "samples" else 1 for u in updates]
    total = sum(masses)
    merged = copy.deepcopy(snapshot)
    params = dict(merged.named_parameters())
    conv = {k for k in params if k.startswith(("conv1.", "conv2."))}
    heads = {k for k in params if k.startswith("fc.") and k.endswith(".weight")}
    for name in conv:
        params[name].zero_()
    for upload, mass in zip(updates, masses):
        if upload.convolutions.keys() != conv or upload.factors.keys() != heads:
            raise ValueError("Client update does not match the broadcast model")
        weight = mass / total
        for name, value in upload.convolutions.items():
            if value.shape != params[name].shape:
                raise ValueError(f"Unexpected shape for {name}")
            params[name].add_(value, alpha=weight)
        # nn.Linear stores [out, in]. Add (L @ R).T to W0 exactly once
        # per client, weighted by its share of this round. Biases stay frozen.
        for name, (left, right) in upload.factors.items():
            params[name].addmm_(right.T, left.T, alpha=weight)
    if not all(torch.isfinite(p).all() for p in params.values()):
        raise FloatingPointError("Non-finite aggregated parameter")
    return merged


def summarize(scores: dict[int, Score]) -> dict:
    return {
        "micro_accuracy": sum(s.correct for s in scores.values()) / sum(s.count for s in scores.values()),
        "macro_accuracy": sum(s.accuracy for s in scores.values()) / len(scores),
        "clients": {
            i: {"correct": s.correct, "count": s.count, "accuracy": s.accuracy}
            for i, s in scores.items()
        },
    }


class Server:
    def __init__(self, model: HARCNN, subjects: list[Subject], protocol: Protocol):
        if not subjects:
            raise ValueError("Expected at least one subject")
        self.model = model
        self.subjects = subjects
        self.cfg = protocol
        self.round = 0

    def global_scores(self) -> dict:
        return summarize({
            i: evaluate(self.model, subject.test, self.cfg.batch_size)
            for i, subject in enumerate(self.subjects)
        })

    def step(self) -> dict:
        cfg = self.cfg
        if self.round >= cfg.rounds:
            raise RuntimeError("The configured rounds are complete")
        number = self.round + 1
        n = len(self.subjects)
        count = max(1, int(n * cfg.participation))
        participants = sorted(random.Random(cfg.seed + number).sample(range(n), count))
        uploads = []
        local_scores = {}
        for i in participants:
            upload, local_scores[i] = train_client(
                self.model, self.subjects[i],
                rank=cfg.rank,
                epochs=cfg.local_epochs,
                learning_rate=cfg.learning_rate,
                batch_size=cfg.batch_size,
                seed=cfg.seed + number * n + i,
            )
            uploads.append(upload)
        self.model = aggregate(self.model, uploads, cfg.weighting)
        self.round = number
        return {
            "round": number,
            "participants": participants,
            "upload_tensor_bytes": sum(u.payload_bytes for u in uploads),
            "personalized": summarize(local_scores),
            "global": self.global_scores(),
        }
