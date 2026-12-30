"""
Checks for severity-aware classification.  python -m unittest tests.test_severity -v
CPU, random weights, no dataset or download needed (manifest checks run only if it exists).
"""
import csv
import os
import random
import sys
import unittest
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score, f1_score

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "severity"))
import build_review_set
import score_review
from severity import metrics
from severity.data import (MixedSampler, PadToSquare, coarsen, external_rows, only_finding, read_manifest,
                           split_rows)
from severity.frames import clean_frame, find_box
from severity.labels import (CLASS15, CLASS15_MATRIX, CLASS15_NAMES, LABEL_SETS, LEAF_INDEX, LEAVES, apply_policy,
                             label_mask)
from severity.model import OrdinalHead, SeverityModel, set_loss
from severity.pop_ord import PopOrdLoss

MANIFEST = os.path.join(ROOT, "data", "severity", "manifest.csv")


class Labels(unittest.TestCase):
    def test_classes_partition_the_leaves(self):
        self.assertEqual(CLASS15_NAMES, sorted(CLASS15_NAMES))
        self.assertEqual(len(CLASS15), 15)
        self.assertTrue((CLASS15_MATRIX.sum(0) == 1).all())

    def test_policies(self):
        self.assertEqual(apply_policy("uc-1-2", "set"), "uc-1-2")
        self.assertIsNone(apply_policy("uc-1-2", "drop"))
        self.assertEqual([apply_policy(x, "force") for x in ("uc-0-1", "uc-1-2", "uc-2-3")], ["uc-1", "uc-2", "uc-3"])
        self.assertEqual(apply_policy("uc-2", "drop"), "uc-2")
        self.assertIsNone(apply_policy("esophagitis-ungraded", "force"))

    def test_mask(self):
        got = {LEAVES[i] for i in label_mask("uc-1-2").nonzero()[:, 0].tolist()}
        self.assertEqual(got, {("uc", "mayo-1"), ("uc", "mayo-2")})


class Loss(unittest.TestCase):
    def setUp(self):
        self.logits = torch.randn(6, len(LEAVES), generator=torch.Generator().manual_seed(0), dtype=torch.double)
        self.logp = self.logits.log_softmax(1)

    def test_exact_label_is_cross_entropy(self):
        y = torch.tensor([0, 3, 5, 8, 11, 16])
        mask = torch.nn.functional.one_hot(y, len(LEAVES)).bool()
        want = torch.nn.functional.cross_entropy(self.logits, y)
        self.assertAlmostEqual(set_loss(self.logp, mask).item(), want.item(), places=5)

    def test_set_label_uses_total_probability(self):
        mask = label_mask("uc-1-2")[None].repeat(6, 1)
        i, j = LEAF_INDEX[("uc", "mayo-1")], LEAF_INDEX[("uc", "mayo-2")]
        want = -(self.logp.exp()[:, i] + self.logp.exp()[:, j]).log().mean()
        self.assertAlmostEqual(set_loss(self.logp, mask).item(), want.item(), places=5)

    def test_empty_set_is_refused(self):
        with self.assertRaises(ValueError):
            set_loss(self.logp, torch.zeros(6, len(LEAVES), dtype=torch.bool))


class Model(unittest.TestCase):
    x = torch.randn(4, 3, 64, 64, generator=torch.Generator().manual_seed(1))
    sources = ("hyperkvasir", "limuc", "gastrovision", "limuc")

    def test_probabilities_sum_to_one(self):
        for head in ("ordinal", "nominal"):
            for uc in ("shared", "per_source"):
                with self.subTest(head=head, uc=uc), torch.no_grad():
                    m = SeverityModel(grade_head=head, uc_heads=uc, pretrained=False).eval()
                    torch.testing.assert_close(m(self.x, self.sources).exp().sum(1), torch.ones(4))

    def test_ordinal_head(self):
        h = OrdinalHead(1, 4)
        with torch.no_grad():
            h.score.weight.fill_(1.0), h.score.bias.zero_()
            t = h.thresholds()
            self.assertTrue((t[1:] > t[:-1]).all())
            x = torch.linspace(-30, 30, 61)[:, None]
            logp = h(x)
            torch.testing.assert_close(logp.exp().sum(1), torch.ones(61))
            grade = logp.argmax(1)
            self.assertTrue((grade[1:] >= grade[:-1]).all())
            self.assertEqual((grade[0].item(), grade[-1].item()), (0, 3))
            cdf = torch.sigmoid(t[None] - x[25:36])
            torch.testing.assert_close(logp[25:36].exp().cumsum(1)[:, :3], cdf)

    def test_ordinal_gradients_stay_finite_far_from_the_thresholds(self):
        h = OrdinalHead(1, 4)
        x = torch.tensor([[-80.0], [80.0]], requires_grad=True)
        h(x).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in h.parameters()))

    def test_per_source_heads_learn_only_from_their_source(self):
        m = SeverityModel(grade_head="nominal", uc_heads="per_source", pretrained=False)
        set_loss(m(self.x, ("limuc",) * 4), label_mask("uc-2")[None].repeat(4, 1)).backward()
        self.assertGreater(m.grades["uc_limuc"].fc.weight.grad.abs().max().item(), 0)
        g = m.grades["uc_hyperkvasir"].fc.weight.grad
        self.assertTrue(g is None or g.abs().max().item() == 0)

    def test_set_label_learns_from_exact_neighbours(self):
        """Half the images say only 2-3; exact labels elsewhere should still split them."""
        torch.manual_seed(0)
        z = torch.linspace(-3, 3, 400)[:, None]
        grade = torch.bucketize(z[:, 0], torch.tensor([-1.5, 0.0, 1.5]))
        blurred = torch.arange(400) % 2 == 0
        masks = torch.nn.functional.one_hot(grade, 4).bool()
        masks[blurred & (grade >= 2)] = torch.tensor([False, False, True, True])
        head = OrdinalHead(1, 4)
        opt = torch.optim.Adam(head.parameters(), 0.05)
        for _ in range(400):
            opt.zero_grad(), set_loss(head(z), masks).backward(), opt.step()
        hard = blurred & (grade >= 2)
        self.assertGreater((head(z).argmax(1) == grade)[hard].float().mean().item(), 0.9)


class PopOrd(unittest.TestCase):
    """Comparison method from OCP-PLL. It was also checked against the original code (commit 64a9724)."""
    LABELS = sorted(LABEL_SETS)

    def setUp(self):
        self.masks = torch.stack([label_mask(c) for c in self.LABELS])
        self.index = torch.arange(len(self.masks))

    def test_grade_order_adds_nothing_at_the_start_for_our_label_sets(self):
        self.assertLessEqual(self.masks.sum(1).max(), 2)
        uniform = self.masks / self.masks.sum(1, keepdim=True)
        for sigma in (0.5, 1.0, 1.5):
            self.assertTrue(torch.allclose(PopOrdLoss(self.masks, sigma).confidence, uniform))
        three = torch.tensor([[True, True, True, False]])  # with three grades the order does matter
        self.assertGreater(PopOrdLoss(three).confidence[0, 1], 0.34)

    def test_gradient_equals_set_loss_when_confidences_are_current(self):
        torch.manual_seed(0)
        z = torch.randn(self.masks.shape, requires_grad=True)
        pop = PopOrdLoss(self.masks)
        pop.update(z.log_softmax(1), self.index)
        a, = torch.autograd.grad(pop(z.log_softmax(1), self.index), z)
        b, = torch.autograd.grad(set_loss(z.log_softmax(1), self.masks), z)
        self.assertTrue(torch.allclose(a, b, atol=1e-6))

    def test_unlikely_grade_is_removed_after_warmup(self):
        pop = PopOrdLoss(torch.tensor([[True, True, False], [True, True, False]]), warmup=10)
        logp = torch.tensor([[0.0, -12.0, 0.0], [0.0, -1.0, 0.0]]).log_softmax(1)
        for epoch in range(11):
            self.assertEqual(pop.allowed.sum(), 4)
            pop.update(logp, torch.arange(2))
            pop.end_of_epoch(epoch)
        self.assertEqual(pop.allowed.tolist(), [[1, 0, 0], [1, 1, 0]])
        self.assertTrue(torch.isfinite(pop(torch.tensor([[-1.0, float("-inf"), -1.0]]), torch.tensor([0]))))

    def test_ocp_ranges(self):
        # Fig. 1C of the paper: scores 1.00 0.98 0.90 0.55 0.90, threshold 0.95 -> grades 2 to 4
        p = np.array([[0.02, 0.08, 0.15, 0.55, 0.20]])
        np.testing.assert_allclose(metrics._ring_scores(p), [[1.0, 0.98, 0.90, 0.55, 0.90]])
        self.assertEqual([int(x[0]) for x in metrics.grade_ranges(p, 0.95, "ocp")], [2, 4])


class Metrics(unittest.TestCase):
    def test_against_sklearn(self):
        rng = np.random.default_rng(0)
        y, p = rng.integers(0, 4, 500), rng.integers(0, 4, 500)
        self.assertAlmostEqual(metrics.qwk(y, p, 4), cohen_kappa_score(y, p, weights="quadratic"))
        self.assertAlmostEqual(metrics.macro_f1(y, p, 4), f1_score(y, p, average="macro"))

    def test_bootstrap(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 4, 300)
        bad = np.where(rng.random(300) < 0.5, (y + 1) % 4, y)
        f = lambda a, b: metrics.macro_f1(a, b, 4)
        self.assertEqual(metrics.paired_bootstrap(f, y, bad, bad, np.arange(300), 50), (0, 0, 0))
        d, lo, hi = metrics.paired_bootstrap(f, y, y, bad, np.arange(300) // 3, 200)
        self.assertTrue(0 < lo < d < hi)

    def test_grade_ranges_cover_and_are_contiguous(self):
        rng = np.random.default_rng(0)
        p = rng.dirichlet(np.ones(4) * 0.7, 6000)
        y = np.array([rng.choice(4, p=q) for q in p])  # calibrated by construction
        t = metrics.calibrate_ranges(p[:3000], y[:3000], 0.1)
        lo, hi = metrics.grade_ranges(p[3000:], t)
        top = p[3000:].argmax(1)
        self.assertTrue(((lo <= top) & (top <= hi)).all())
        self.assertGreater(((lo <= y[3000:]) & (y[3000:] <= hi)).mean(), 0.88)
        self.assertLess((hi - lo + 1).mean(), 4)

    def test_referral(self):
        r = metrics.referral_report(np.array([True, True, False, True]), np.array([.9, .8, .3, .7]), 0.5)
        self.assertEqual((r["referred"], r["error_kept"], r["error_all"], r["errors_referred"]), (0.25, 0, 0.25, 1))


class Frames(unittest.TestCase):
    @staticmethod
    def frame(box=None, colour=(18, 163, 135)):
        from PIL import Image
        im = Image.new("RGB", (400, 300))
        im.paste((190, 90, 70), (40, 20, 380, 290))
        if box:
            im.paste(colour, box)
        return im

    def test_green_box_is_removed_and_border_cropped(self):
        im = self.frame((40, 200, 150, 290))
        got = find_box(im)
        self.assertTrue(got[0] <= 40 and got[1] <= 200 and got[2] >= 150 and got[3] >= 290)
        self.assertTrue(got[2] < 170 and got[1] > 180)
        out = clean_frame(im)
        self.assertIsNone(find_box(out))
        self.assertTrue(abs(out.width - 340) <= 6 and abs(out.height - 270) <= 6)

    def test_tissue_is_left_alone(self):
        self.assertIsNone(find_box(self.frame()))
        self.assertIsNone(find_box(self.frame((60, 60, 300, 250), (60, 95, 120))))  # blue dye
        from PIL import Image
        self.assertEqual(clean_frame(Image.new("RGB", (100, 80), (5, 5, 5))).size, (100, 80))


class Data(unittest.TestCase):
    def test_pad_keeps_aspect_ratio(self):
        from PIL import Image
        im = PadToSquare()(Image.new("RGB", (100, 60), (255, 255, 255)))
        self.assertEqual(im.size, (100, 100))
        a = np.asarray(im)[:, 50, 0]
        self.assertEqual((a[:20].max(), a[20:80].min(), a[80:].max()), (0, 255, 0))

    def test_coarsening_is_per_patient(self):
        rows = [{"source": "limuc", "group": f"p{i // 5}", "label": f"uc-{i % 4}"} for i in range(2000)]
        self.assertEqual([coarsen(r, 0.0) for r in rows], rows)
        self.assertTrue(all(coarsen(r, 1.0)["label"] in ("uc-0-1", "uc-2-3") for r in rows))
        blurred = defaultdict(set)
        for r in rows:
            blurred[r["group"]].add(coarsen(r, 0.5) != r)
        self.assertTrue(all(len(v) == 1 for v in blurred.values()))
        self.assertAlmostEqual(np.mean([v == {True} for v in blurred.values()]), 0.5, delta=0.1)
        hk = {"source": "hyperkvasir", "group": "g", "label": "uc-2"}
        self.assertEqual(coarsen(hk, 1.0), hk)

    def test_sampler(self):
        rows = [{"source": "hyperkvasir", "label": "polyps"}] * 100
        rows += [{"source": "limuc", "label": "uc-0"}] * 270 + [{"source": "limuc", "label": "uc-3"}] * 90
        s = MixedSampler(rows, 0.5)
        a, b = list(s), list(s)
        s.set_epoch(1)
        self.assertEqual(a, b)
        self.assertNotEqual(a, list(s))
        self.assertEqual((len(a), len(set(a)), len(s)), (150, 150, 150))
        self.assertTrue(set(range(100)) <= set(a))
        self.assertTrue(15 <= sum(i >= 370 for i in a) <= 35)  # about half, though only a quarter of LIMUC


@unittest.skipUnless(os.path.exists(MANIFEST), "manifest not built")
class Manifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_manifest(MANIFEST)

    def test_no_group_crosses_parts(self):
        everything = ("hyperkvasir", "limuc", "gastrovision")
        outside = {r["group"] for r in external_rows(self.rows)}
        tested = []
        for k in range(5):
            s = split_rows(self.rows, k, everything)
            g = {p: {r["group"] for r in v} for p, v in s.items()}
            self.assertFalse(g["train"] & g["val"] or g["train"] & g["test"] or g["val"] & g["test"])
            self.assertFalse(outside & (g["train"] | g["val"] | g["test"]))
            self.assertEqual({r["source"] for r in s["test"]}, {"hyperkvasir"})
            self.assertEqual({r["class15"] for r in s["test"]}, set(CLASS15))
            tested += [r["path"] for r in s["test"]]
        self.assertEqual(len(tested), 10553)
        self.assertEqual(len(set(tested)), 10553)

    def test_single_scale_model_sees_the_same_uc_images(self):
        parts = split_rows(self.rows, 0, ("hyperkvasir", "limuc"), "set", 0.8)
        uc = only_finding(parts["train"], "uc")
        n = int(sum(r["source"] == "hyperkvasir" for r in parts["train"]) * 0.5)
        drawn = [[rows[i]["path"] for i in MixedSampler(rows, n_extra=k)] for rows, k in ((parts["train"], None), (uc, n))]
        paths = {r["path"] for r in uc}
        self.assertEqual({p for p in drawn[0] if p in paths}, set(drawn[1]))

    def test_labels_match_the_original_classes(self):
        for r in self.rows:
            self.assertIn(r["label"], LABEL_SETS)
            if r["source"] == "hyperkvasir" and r["label"] != "uc-1-2":
                self.assertTrue(set(LABEL_SETS[r["label"]]) <= set(CLASS15[r["class15"]]))


@unittest.skipUnless(os.path.exists(MANIFEST), "manifest not built")
class Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(ROOT, "data", "severity", "test_predictions.csv"), newline="") as fh:
            predictions = {r["filename"]: r for r in csv.DictReader(fh)}
        cls.make = staticmethod(lambda: build_review_set.arrange(*(lambda rng: (
            build_review_set.select(read_manifest(MANIFEST), predictions, rng), rng))(random.Random(0))))
        cls.order = cls.make()

    def test_selection(self):
        first = [r for r in self.order if not r["repeat_of"]]
        self.assertEqual(len({r["group"] for r in first}), len(first))  # no near-duplicates among the images
        self.assertTrue(all(r["wrong"] >= 2 for r in first if r["reason"] == "hard"))
        self.assertTrue(all(r["wrong"] == 0 for r in first if r["reason"] == "clear"))
        self.assertEqual([r["path"] for r in self.order], [r["path"] for r in self.make()])  # reproducible

    def test_repeats_are_far_apart(self):
        at = {r["id"]: i for i, r in enumerate(self.order)}
        repeats = [r for r in self.order if r["repeat_of"]]
        self.assertEqual(len(repeats), 10)
        for r in repeats:
            self.assertEqual(r["path"], self.order[at[r["repeat_of"]]]["path"])
            self.assertGreaterEqual(at[r["id"]] - at[r["repeat_of"]], build_review_set.MIN_GAP)

    def test_judge(self):
        def j(label, best, also="", quality="adequate"):
            r = score_review.judge({"label": label}, {"best": best, "also": also, "quality": quality})
            return r["graded"], r["agree"], r["reasonable"], r["several"]
        self.assertEqual(j("uc-1", "mayo-1"), (True, True, True, False))
        self.assertEqual(j("uc-1", "mayo-2", "mayo-1"), (True, False, True, True))
        self.assertEqual(j("uc-1-2", "mayo-2"), (True, True, True, False))
        self.assertEqual(j("esophagitis-b-d", "la-c", "la-b"), (True, True, True, False))  # one grade in the dataset
        self.assertEqual(j("dyed-lifted-polyps", "both"), (True, False, True, True))
        self.assertEqual(j("uc-1", "cannot-tell", "mayo-1"), (False,) * 4)
        self.assertEqual(j("uc-1", "mayo-1", quality="poor"), (False,) * 4)


if __name__ == "__main__":
    unittest.main()
