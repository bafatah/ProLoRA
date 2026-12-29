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

"""Use the existing subject splits, with separate files for training and evaluation."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset


@dataclass(frozen=True)
class DatasetSpec:
    clients: int
    classes: int
    shape: tuple[int, int, int]
    hidden: int


DATASETS = {
    "har": DatasetSpec(30, 6, (9, 1, 128), 1664),
    "pamap": DatasetSpec(9, 12, (9, 3, 256), 3712),
}


def read_split(path: Path, spec: DatasetSpec) -> TensorDataset:
    """Read a numeric split without deserializing Python objects."""
    with np.load(path, allow_pickle=False) as arrays:
        if not {"x", "y"}.issubset(arrays.files):
            raise ValueError(f"{path}: expected numeric x and y arrays")
        x, y = arrays["x"], arrays["y"]

    if x.ndim != 4 or x.shape[1:] != spec.shape:
        raise ValueError(f"{path}: expected [N, {spec.shape}], got {x.shape}")
    y = y.reshape(-1)
    if len(x) == 0 or len(y) != len(x) or y.dtype.kind not in "iu":
        raise ValueError(f"{path}: missing samples or invalid labels")
    if y.min() < 0 or y.max() >= spec.classes:
        raise ValueError(f"{path}: class index outside [0, {spec.classes})")
    if x.dtype.kind not in "fiu":
        raise ValueError(f"{path}: non-numeric input")
    x = np.asarray(x, dtype=np.float32, order="C")
    if not np.isfinite(x).all():
        raise ValueError(f"{path}: non-finite input")
    return TensorDataset(torch.from_numpy(x), torch.from_numpy(y.astype(np.int64)))


@dataclass(frozen=True)
class Subject:
    train: TensorDataset
    test: TensorDataset


def load_subjects(root: Path, dataset: str) -> list[Subject]:
    spec = DATASETS[dataset]
    folder = root / dataset
    subjects = []
    for i in range(spec.clients):
        train = read_split(folder / "train" / f"{i}.npz", spec)
        test = read_split(folder / "test" / f"{i}.npz", spec)
        if len(train) != (3 * (len(train) + len(test))) // 4:
            raise ValueError(f"Client {i}: expected a 75/25 split rounded down for training")
        subjects.append(Subject(train, test))
    return subjects
