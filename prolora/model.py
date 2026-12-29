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

"""Full-rank server model and the local adaptation in Eqs. 5–7."""

import copy
import math

import torch
from torch import Tensor, nn


def _orient_columns(vectors: Tensor) -> Tensor:
    """Fix the SVD sign ambiguity using the largest entry in each column."""
    indices = vectors.detach().abs().argmax(dim=0, keepdim=True)
    signs = vectors.detach().gather(0, indices).sign()
    return vectors * signs


class ProLoRALinear(nn.Module):
    """Train A and B locally while keeping the entire received linear layer fixed."""

    def __init__(
        self, base: nn.Linear, rank: int = 2, *, generator: torch.Generator | None = None
    ):
        super().__init__()
        d, k = base.in_features, base.out_features
        if not 1 <= rank <= min(d, k):
            raise ValueError(f"Invalid rank {rank} for a {d} by {k} update")
        self.base = base.requires_grad_(False)
        self.A = nn.Parameter(base.weight.new_empty(d, rank))
        self.B = nn.Parameter(base.weight.new_empty(rank, k))
        # Kaiming assumes y = x @ weight.T. Here both matrices multiply on the right.
        for factor in (self.A, self.B):
            nn.init.kaiming_normal_(
                factor.T, mode="fan_in", nonlinearity="relu", generator=generator
            )
        self.normalizer = d + k + math.sqrt(d + k)

    def factors(self) -> tuple[Tensor, Tensor]:
        """Return the normalized [in, r] and [r, out] factors of Eq. 7."""
        ua, sa, _ = torch.linalg.svd(self.A, full_matrices=False)
        _, sb, vhb = torch.linalg.svd(self.B, full_matrices=False)
        # PyTorch returns Vh with right singular vectors already stored as rows.
        left = _orient_columns(ua) * sa
        right = sb[:, None] * _orient_columns(vhb.T).T
        return left / self.normalizer, right

    def forward(self, x: Tensor) -> Tensor:
        left, right = self.factors()
        return self.base(x) + (x @ left) @ right


# PFLlib HARCNN, originally based on
# https://github.com/jindongwang/Deep-learning-activity-recognition/blob/master/pytorch/network.py
class HARCNN(nn.Module):
    """PFLlib's two convolutional blocks and three-layer classifier."""

    def __init__(self, dim_hidden: int, num_classes: int):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(9, 32, kernel_size=(1, 9)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(1, 9)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=2),
        )
        self.fc = nn.Sequential(
            nn.Linear(dim_hidden, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        features = self.conv2(self.conv1(x))
        return self.fc(torch.flatten(features, 1))

    def for_client(self, rank: int, *, generator: torch.Generator | None = None) -> "HARCNN":
        """Start each client from the same round snapshot. Never nest adapters."""
        local = copy.deepcopy(self)
        for index in (0, 2, 4):
            layer = local.fc[index]
            if not isinstance(layer, nn.Linear):
                raise TypeError("Expected a full-rank global classifier")
            local.fc[index] = ProLoRALinear(layer, rank, generator=generator)
        return local
