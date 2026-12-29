"""Synthetic tests for the paper equations, client isolation and aggregation."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset

from prolora.client import Score, export_update
from prolora.data import DATASETS, Subject, read_split
from prolora.model import HARCNN, ProLoRALinear
from prolora.server import Protocol, Server, aggregate, summarize


class ProLoRATests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_equation_7_rectangular_update_and_gradients(self):
        # Distinct singular values and known directions make this independent of
        # the choice of SVD backend. Both discarded orthogonal factors are nontrivial.
        layer = ProLoRALinear(nn.Linear(4, 3), rank=2).double()
        with torch.no_grad():
            layer.A.copy_(torch.tensor([[0., 3.], [2., 0.], [0., 0.], [0., 0.]]))
            layer.B.copy_(torch.tensor([[0., 1., 0.], [0., 0., 5.]]))
        delta = torch.zeros(4, 3, dtype=torch.float64)
        delta[0, 2], delta[1, 1] = 15., 2.
        x = torch.eye(4, dtype=torch.float64)
        actual = layer(x)
        torch.testing.assert_close(actual, layer.base(x) + delta / (7 + math.sqrt(7)))
        actual.sum().backward()
        for param in (layer.A, layer.B):
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.norm().item(), 0)
        self.assertIsNone(layer.base.weight.grad)
        self.assertIsNone(layer.base.bias.grad)

    def test_shapes_and_trainable_parameters(self):
        for name, spec in DATASETS.items():
            with self.subTest(dataset=name):
                global_model = HARCNN(spec.hidden, spec.classes)
                local = global_model.for_client(2)
                self.assertIsInstance(global_model.fc[0], nn.Linear)
                for i in (0, 2, 4):
                    layer = local.fc[i]
                    self.assertEqual(layer.A.shape[1], 2)
                    self.assertEqual(layer.B.shape[0], 2)
                    self.assertTrue(layer.A.requires_grad and layer.B.requires_grad)
                    self.assertFalse(any(p.requires_grad for p in layer.base.parameters()))
                self.assertTrue(local.conv1[0].weight.requires_grad)
                self.assertTrue(local.conv2[0].weight.requires_grad)
                self.assertEqual(local(torch.zeros(2, *spec.shape)).shape, (2, spec.classes))
                with self.assertRaises(TypeError):
                    local.for_client(2)

    def test_uploaded_products_are_averaged_after_multiplication(self):
        snapshot = HARCNN(1664, 6)
        a, b = snapshot.for_client(2), snapshot.for_client(2)
        with torch.no_grad():
            a.conv1[0].bias.fill_(2)
            b.conv1[0].bias.fill_(6)
        updates = [export_update(a, 1), export_update(b, 3)]
        key = "fc.4.weight"
        before = snapshot.fc[4].weight.detach().clone()
        da, db = [u.factors[key][0] @ u.factors[key][1] for u in updates]
        for mode, weight in (("uniform", 0.5), ("samples", 0.25)):
            merged = aggregate(snapshot, updates, mode)
            expected = before + (weight * da + (1 - weight) * db).T
            torch.testing.assert_close(merged.fc[4].weight, expected)
            torch.testing.assert_close(merged.fc[4].bias, snapshot.fc[4].bias)
            expected_bias = torch.full_like(merged.conv1[0].bias, 6 - 4 * weight)
            torch.testing.assert_close(merged.conv1[0].bias, expected_bias)
        torch.testing.assert_close(snapshot.fc[4].weight, before)
        self.assertNotIn("fc.4.bias", updates[0].convolutions)
        self.assertEqual(len(updates[0].factors), 3)

    def test_partial_round_scores_cover_different_populations(self):
        data = TensorDataset(torch.randn(4, 9, 1, 128), torch.arange(4))
        subjects = [Subject(data, data) for _ in range(2)]
        server = Server(HARCNN(1664, 6), subjects, Protocol(rounds=1, participation=0.5))
        record = server.step()
        self.assertEqual(record["round"], 1)
        self.assertEqual(set(record["personalized"]["clients"]), set(record["participants"]))
        self.assertEqual(len(record["personalized"]["clients"]), 1)
        self.assertEqual(len(record["global"]["clients"]), 2)
        with self.assertRaises(RuntimeError):
            server.step()

    def test_accuracies_come_from_counts(self):
        scores = summarize({0: Score(1, 1), 1: Score(0, 3)})
        self.assertEqual(scores["micro_accuracy"], 0.25)
        self.assertEqual(scores["macro_accuracy"], 0.5)

    def test_data_validation_and_object_array_rejection(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "har" / "train" / "0.npz"
            path.parent.mkdir(parents=True)
            x = np.zeros((2, 9, 1, 128), dtype=np.float32)
            np.savez(path, x=x, y=[0, 5])
            self.assertEqual(len(read_split(path, DATASETS["har"])), 2)
            np.savez(path, x=x, y=[0, 6])
            with self.assertRaises(ValueError):
                read_split(path, DATASETS["har"])
            np.savez(path, data={"x": x, "y": [0, 5]})
            with self.assertRaisesRegex(ValueError, "expected numeric x and y arrays"):
                read_split(path, DATASETS["har"])


if __name__ == "__main__":
    unittest.main()
