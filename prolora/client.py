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

"""One participating subject, from the round snapshot to a compact upload."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from .data import Subject
from .model import HARCNN, ProLoRALinear


@dataclass(frozen=True)
class Score:
    correct: int
    count: int

    @property
    def accuracy(self) -> float:
        return self.correct / self.count


@dataclass(frozen=True)
class Upload:
    convolutions: dict[str, Tensor]
    factors: dict[str, tuple[Tensor, Tensor]]
    train_count: int

    @property
    def payload_bytes(self) -> int:
        tensors = [*self.convolutions.values()]
        for pair in self.factors.values():
            tensors.extend(pair)
        return sum(x.numel() * x.element_size() for x in tensors)


@torch.no_grad()
def export_update(local: HARCNN, train_count: int) -> Upload:
    conv = {
        name: param.detach().clone()
        for name, param in local.named_parameters()
        if name.startswith(("conv1.", "conv2."))
    }
    factors = {
        f"{name}.weight": layer.factors()
        for name, layer in local.named_modules()
        if isinstance(layer, ProLoRALinear)
    }
    if len(factors) != 3:
        raise ValueError("Expected one adapter per fully connected layer")
    return Upload(conv, factors, train_count)


@torch.no_grad()
def evaluate(model: HARCNN, test: TensorDataset, batch_size: int) -> Score:
    model.eval()
    device = next(model.parameters()).device
    correct = 0
    for x, y in DataLoader(test, batch_size=batch_size, shuffle=False):
        logits = model(x.to(device))
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite prediction")
        correct += (logits.argmax(dim=1) == y.to(device)).sum().item()
    return Score(correct, len(test))


def train_client(
    snapshot: HARCNN,
    subject: Subject,
    *,
    rank: int,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    seed: int,
) -> tuple[Upload, Score]:
    # Adapter initialization and minibatch ordering are independent of client order.
    device = next(snapshot.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    local = snapshot.for_client(rank, generator=generator)
    local.train()
    parameters = [p for p in local.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    loader = DataLoader(
        subject.train,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        drop_last=False,
    )
    for _ in range(epochs):
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(local(x.to(device)), y.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite local loss")
            loss.backward()
            # A repeated singular value can make SVD derivatives undefined.
            # Check the norm without clipping or silently skipping a step.
            nn.utils.clip_grad_norm_(parameters, float("inf"), error_if_nonfinite=True)
            optimizer.step()

    personalized = evaluate(local, subject.test, batch_size)
    return export_update(local, len(subject.train)), personalized
