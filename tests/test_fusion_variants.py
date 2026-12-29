"""
Checks that the fusion variants really use both branches.

    python -m unittest discover -s tests -v

Runs on CPU with random weights; needs no dataset, checkpoint or download.
"""
import os
import sys
import unittest
from unittest import mock

import torch
import torchvision.models as tv_models

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cgle import MODELS

_resnet50 = tv_models.resnet50


def build(name):
    """Seeded model in eval mode, without downloading the ImageNet weights."""
    torch.manual_seed(0)
    with mock.patch("cgle.blocks.models.resnet50", lambda pretrained=True: _resnet50(weights=None)):
        return MODELS[name]().eval()


def images():
    return torch.randn(2, 3, 256, 224, generator=torch.Generator().manual_seed(1))


def output_change(model, branch):
    """Largest logit change when the output of one branch is replaced by noise."""
    x = images()
    with torch.no_grad():
        before = model(x)
        handle = getattr(model, branch).register_forward_hook(lambda m, i, out: torch.randn_like(out))
        after = model(x)
        handle.remove()
    return (before - after).abs().max().item()


class BranchInfluence(unittest.TestCase):
    def test_both_branches_change_the_output(self):
        for name in ("cgle_tokens", "cgle_residual", "fusion_no_ca"):
            model = build(name)
            for branch in ("cnn_se_model", "backbone"):
                with self.subTest(model=name, branch=branch):
                    self.assertGreater(output_change(model, branch), 1e-4)

    def test_original_model_ignores_the_local_branch(self):
        """Documents why the variants exist; `cgle` is kept as released."""
        self.assertEqual(output_change(build("cgle"), "cnn_se_model"), 0.0)


class Gradients(unittest.TestCase):
    def assert_all_trained(self, model, prefixes):
        torch.nn.functional.cross_entropy(model(images()), torch.tensor([0, 1])).backward()
        for name, p in model.named_parameters():
            if name.startswith(prefixes):
                with self.subTest(parameter=name):
                    self.assertIsNotNone(p.grad)
                    self.assertGreater(p.grad.abs().max().item(), 0.0)

    def test_tokens(self):
        self.assert_all_trained(build("cgle_tokens"), (
            "cnn_se_model.", "cross_attention.", "local_pos", "global_pos", "fusion_norm."))

    def test_residual(self):
        # query_proj / key_proj are excluded: with one key their gradient is always 0.
        self.assert_all_trained(build("cgle_residual"), ("cnn_se_model.", "local_proj.", "fusion_norm."))


class AttentionWeights(unittest.TestCase):
    def setUp(self):
        self.model = build("cgle_tokens")
        with torch.no_grad():
            self.logits, self.weights = self.model(images(), return_attention=True)

    def test_shape_and_normalisation(self):
        self.assertEqual(tuple(self.logits.shape), (2, 15))
        self.assertEqual(tuple(self.weights.shape), (2, 8, 4, 64))
        torch.testing.assert_close(self.weights.sum(-1), torch.ones(2, 8, 4))

    def test_not_uniform(self):
        self.assertGreater((self.weights - 1 / 64).abs().max().item(), 1e-4)

    def test_strips_attend_differently(self):
        self.assertGreater((self.weights[:, :, 0] - self.weights[:, :, 1]).abs().max().item(), 1e-5)

    def test_returning_weights_does_not_change_logits(self):
        with torch.no_grad():
            torch.testing.assert_close(self.model(images()), self.logits)


class ClassifierHead(unittest.TestCase):
    def test_same_head_as_global_only(self):
        def shapes(name):
            return [tuple(p.shape) for p in build(name).classifier.parameters()]
        for name in ("cgle_tokens", "cgle_residual"):
            self.assertEqual(shapes(name), shapes("global_only"))


if __name__ == "__main__":
    unittest.main()
