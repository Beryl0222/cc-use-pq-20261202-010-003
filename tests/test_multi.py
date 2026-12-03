import itertools
import math
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from lakewarp import Settings, Transect
from lakewarp.artifacts import MultiArtifact, MultiJob, load, replay_multi, save_multi
from lakewarp.contracts import InvalidInput, WorkspaceLimit
from lakewarp.corridor import corridor
from lakewarp.multi import ShiftHypothesis, multi_align, union_corridor
from lakewarp.synthetic import winter
from lakewarp.transport import Transport

from test_kernel import scan


def grid_scan(label, distances, values, channels=("a", "b")):
    n = len(distances)
    data = np.broadcast_to(np.asarray(values, dtype=float), (n, len(channels))).copy()
    return scan(label, distances, data, channels=channels)


class HypothesisContractTest(unittest.TestCase):
    def setUp(self):
        self.left = grid_scan("前", [0, 2, 4], [1.0, 1.0])
        self.right = grid_scan("后", [1, 3, 5], [1.0, 1.0])

    def test_rejects_bad_prior_sets_and_duplicates(self):
        good = (ShiftHypothesis("a", 1.0, 0.5), ShiftHypothesis("b", -1.0, 0.5))
        self.assertEqual(multi_align(self.left, self.right, good).status, "aligned")
        bad_total = (ShiftHypothesis("a", 1.0, 0.6), ShiftHypothesis("b", -1.0, 0.5))
        with self.assertRaises(InvalidInput):
            multi_align(self.left, self.right, bad_total)
        zero_prior = (ShiftHypothesis("a", 1.0, 0.0), ShiftHypothesis("b", -1.0, 1.0))
        with self.assertRaises(InvalidInput):
            multi_align(self.left, self.right, zero_prior)
        dup_label = (ShiftHypothesis("a", 1.0, 0.5), ShiftHypothesis("a", -1.0, 0.5))
        with self.assertRaises(InvalidInput):
            multi_align(self.left, self.right, dup_label)
        dup_shift = (ShiftHypothesis("a", 1.0, 0.5), ShiftHypothesis("b", 1.0, 0.5))
        with self.assertRaises(InvalidInput):
            multi_align(self.left, self.right, dup_shift)
        with self.assertRaises(InvalidInput):
            multi_align(self.left, self.right, ())
        with self.assertRaises(InvalidInput):
            ShiftHypothesis.from_json({"label": "x", "shift": 0})

    def test_all_unreachable_keeps_every_hypothesis_checkable(self):
        hyps = (ShiftHypothesis("远正", 900.0, 0.5), ShiftHypothesis("远负", -900.0, 0.5))
        out = multi_align(self.left, self.right, hyps, settings=Settings(radius=5))
        self.assertEqual(out.status, "unreachable")
        self.assertEqual(out.reason, "all-hypotheses-unreachable")
        np.testing.assert_array_equal(out.weights, [0.0, 0.0])
        self.assertTrue(np.all(out.joint_posterior == 0.0))
        for outcome, hypothesis in zip(out.outcomes, hyps, strict=True):
            self.assertEqual(outcome.label, hypothesis.label)
            self.assertEqual(outcome.shift, hypothesis.shift)
            self.assertEqual(outcome.status, "unreachable")
            self.assertEqual(outcome.reason, "physical-corridor")
            self.assertEqual(outcome.weight, 0.0)
            self.assertIsNone(outcome.posterior)
            self.assertIsNone(outcome.left_gradient)

    def test_partial_failure_does_not_inflate_remaining_prior(self):
        hyps = (ShiftHypothesis("可达", 1.0, 0.7), ShiftHypothesis("不可达", 900.0, 0.3))
        out = multi_align(self.left, self.right, hyps, settings=Settings(radius=5))
        self.assertEqual(out.status, "aligned")
        np.testing.assert_allclose(out.weights, [1.0, 0.0])
        dead = out.outcomes[1]
        self.assertEqual(dead.reason, "physical-corridor")
        # 不可达假设扩展出的并集格点必须保持零质量。
        dense = out.band.restore(out.joint_posterior)
        live_band = out.outcomes[0].band
        for i in range(out.band.left_count):
            for j in range(out.band.right_count):
                if not live_band.span(i).contains(j):
                    self.assertEqual(dense[i, j], 0.0)


class RouteCountDebiasTest(unittest.TestCase):
    def setUp(self):
        n = 14
        self.x = np.linspace(0, 60, n)
        self.xb = self.x + 7.0
        ones = np.ones((n, 2))
        self.left = grid_scan("前", self.x, [1.0, 1.0])
        self.right = grid_scan("后", self.xb, [1.0, 1.0])
        self.cfg = Settings(radius=12, temperature=0.5, min_weight=0.5,
                            position_cost=0.0, missing_cost=0.0)

    def test_constant_emissions_recover_prior_despite_more_routes(self):
        hyps = (ShiftHypothesis("窄", 7.0, 0.3), ShiftHypothesis("宽", -2.0, 0.7))
        out = multi_align(self.left, self.right, hyps, settings=self.cfg)
        self.assertTrue(all(o.status == "aligned" for o in out.outcomes))
        # 两个假设合法路线数量不同，但发射完全相同，去偏后权重应精确等于先验。
        self.assertNotEqual(out.outcomes[0].band.cells, out.outcomes[1].band.cells)
        np.testing.assert_allclose(out.weights, [0.3, 0.7], atol=1e-10)
        for outcome in out.outcomes:
            self.assertAlmostEqual(outcome.log_partition, outcome.reference_partition, places=10)
        # 朴素（不做 Z0 去偏）权重会被路线数量带偏。
        raw = np.array([math.log(h.prior) + o.log_partition
                        for h, o in zip(hyps, out.outcomes)])
        naive = np.exp(raw - raw.max())
        naive /= naive.sum()
        self.assertFalse(np.allclose(naive, [0.3, 0.7]))

    def test_discriminating_features_select_true_shift(self):
        rng = np.random.default_rng(11)
        fa = np.column_stack([np.sin(self.x / 4), np.cos(self.x / 5)])
        fb = fa + rng.normal(0, 0.01, fa.shape)
        left = scan("前", self.x, fa, channels=("a", "b"))
        right = scan("后", self.xb, fb, channels=("a", "b"))
        hyps = (ShiftHypothesis("真", 7.0, 0.5), ShiftHypothesis("假", -2.0, 0.5))
        out = multi_align(left, right, hyps,
                          settings=replace(self.cfg, position_cost=0.15, temperature=0.3))
        self.assertGreater(out.weights[0], 0.95)
        self.assertAlmostEqual(out.weights.sum(), 1.0, places=12)

    def test_missing_band_threshold_route_is_documented(self):
        # 端部缺测使一个假设缺少共同波段门槛下的合法路线。
        n = len(self.x)
        fa = np.ones((n, 2))
        fb = np.ones((n, 2))
        va = np.ones((n, 2), bool)
        vb = np.ones((n, 2), bool)
        va[1, :] = False  # 整行缺测，任何以该行配对的格点都达不到共同权重门槛
        left = Transect("前", ("a", "b"), self.x, fa, va)
        right = Transect("后", ("a", "b"), self.xb, fb, vb)
        hyps = (ShiftHypothesis("h", 7.0, 1.0),)
        out = multi_align(left, right, hyps, settings=replace(self.cfg, min_weight=0.9))
        self.assertEqual(out.outcomes[0].status, "unreachable")
        self.assertIn(out.outcomes[0].reason, ("missing-route", "missing-endpoint"))
        self.assertEqual(out.weights[0], 0.0)


class JointPosteriorTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        n = 16
        self.n = n
        x = np.linspace(0, 70, n)
        xb = x + 6.0
        fa = np.column_stack([np.sin(x / 5), np.cos(x / 6), 0.5 + 0.1 * np.sin(x / 3)])
        fb = fa + rng.normal(0, 0.02, fa.shape)
        valid = np.ones((n, 3), bool)
        valid[4, 1] = False
        valid[10, 0] = False
        self.left = Transect("前", ("a", "b", "c"), x, fa, valid)
        self.right = Transect("后", ("a", "b", "c"), xb, fb, valid.copy())
        self.hyps = (ShiftHypothesis("h1", 6.0, 0.45), ShiftHypothesis("h2", -3.0, 0.55))
        self.cfg = Settings(radius=10, temperature=0.55, min_weight=0.5, gradient=True)

    def test_joint_mass_is_weighted_sum_not_a_merged_path(self):
        out = multi_align(self.left, self.right, self.hyps, settings=self.cfg)
        self.assertEqual(out.status, "aligned")
        # 联合后验 = 各假设打包后验按校正权重加总到并集廊道。
        rebuilt = np.zeros(out.band.cells)
        for index, outcome in enumerate(out.outcomes):
            band = outcome.band
            for span in band:
                target = out.band.span(span.row)
                begin = span.start - target.start
                rebuilt[target.offset + begin:target.offset + begin + span.width] += (
                    out.weights[index] * outcome.posterior[span.bucket])
        np.testing.assert_allclose(out.joint_posterior, rebuilt, rtol=1e-12, atol=1e-13)
        # 每个格点概率不超过一，但同一前期行可被互斥假设多次访问，行和可大于一。
        self.assertLessEqual(out.joint_posterior.max(), 1.0 + 1e-12)
        row_mass = np.array([
            out.joint_posterior[out.band.span(i).bucket].sum() for i in range(self.n)])
        self.assertTrue(np.any(row_mass > 1.0))

    def test_overlapping_cells_add_mass_from_exclusive_hypotheses(self):
        out = multi_align(self.left, self.right, self.hyps, settings=self.cfg)
        # 找到两个假设廊道都覆盖的某个格点，确认其联合值是两条质量之和而非二选一。
        found = False
        for i in range(self.n):
            s0, s1 = (out.outcomes[k].band.span(i) for k in range(2))
            common = range(max(s0.start, s1.start), min(s0.end, s1.end))
            for j in common:
                target = out.band.span(i)
                joint_index = target.offset + j - target.start
                pieces = []
                for k, outcome in enumerate(out.outcomes):
                    span = outcome.band.span(i)
                    pieces.append(out.weights[k] *
                                  outcome.posterior[span.offset + j - span.start])
                if sum(pieces) > 0:
                    self.assertAlmostEqual(float(out.joint_posterior[joint_index]),
                                           float(sum(pieces)), places=12)
                    found = True
            if found:
                break
        self.assertTrue(found)

    def test_single_hypothesis_matches_classic_alignment(self):
        from lakewarp import align

        one = (ShiftHypothesis("only", 6.0, 1.0),)
        multi = multi_align(self.left, self.right, one, settings=self.cfg)
        classic = align(self.left, self.right, settings=replace(self.cfg, shift=6.0))
        np.testing.assert_allclose(
            multi.band.restore(multi.joint_posterior),
            classic.band.restore(classic.posterior), rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(multi.left_gradient, classic.left_gradient,
                                   rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(multi.right_gradient, classic.right_gradient,
                                   rtol=1e-12, atol=1e-13)
        self.assertAlmostEqual(multi.energy, classic.energy, places=10)
        np.testing.assert_allclose(multi.weights, [1.0])

    def test_global_energy_gradients_match_finite_differences(self):
        base = multi_align(self.left, self.right, self.hyps, settings=self.cfg)
        h = 1e-6

        def energy(features_l, features_r):
            l = Transect("前", self.left.channels, self.left.metres, features_l, self.left.valid)
            r = Transect("后", self.right.channels, self.right.metres, features_r, self.right.valid)
            return multi_align(l, r, self.hyps,
                               settings=replace(self.cfg, gradient=False)).energy

        worst = 0.0
        for i in range(self.n):
            for k in range(3):
                if not self.left.valid[i, k]:
                    self.assertEqual(base.left_gradient[i, k], 0.0)
                    continue
                up = self.left.features.copy(); up[i, k] += h
                dn = self.left.features.copy(); dn[i, k] -= h
                numerical = (energy(up, self.right.features) -
                             energy(dn, self.right.features)) / (2 * h)
                worst = max(worst, abs(numerical - base.left_gradient[i, k]))
        self.assertLess(worst, 2e-7)
        worst_r = 0.0
        for j in range(self.n):
            for k in range(3):
                if not self.right.valid[j, k]:
                    continue
                up = self.right.features.copy(); up[j, k] += h
                dn = self.right.features.copy(); dn[j, k] -= h
                numerical = (energy(self.left.features, up) -
                             energy(self.left.features, dn)) / (2 * h)
                worst_r = max(worst_r, abs(numerical - base.right_gradient[j, k]))
        self.assertLess(worst_r, 2e-7)


class JointTransportTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        n = 18
        self.n = n
        x = np.linspace(0, 80, n)
        xb = x + 5.0
        fa = np.column_stack([np.sin(x / 6), np.cos(x / 7)])
        fb = fa + rng.normal(0, 0.03, fa.shape)
        self.left = Transect("前", ("a", "b"), x, fa, np.ones((n, 2), bool))
        self.right = Transect("后", ("a", "b"), xb, fb, np.ones((n, 2), bool))
        self.hyps = (ShiftHypothesis("h1", 5.0, 0.5), ShiftHypothesis("h2", -2.0, 0.5))
        self.cfg = Settings(radius=9, temperature=0.5, min_weight=0.4)

    def test_projection_pools_mass_before_quality_threshold(self):
        out = multi_align(self.left, self.right, self.hyps, settings=self.cfg)
        caster = Transport.from_multi_alignment(out)
        signal = np.arange(self.n, dtype=float)[:, None]
        mask = np.ones((self.n, 1), bool)
        mask[6, 0] = False
        projected = caster.project(signal, mask, minimum_fraction=0.65)
        # 行质量等于各假设权重乘该行后验和，阈值在加总后的共同质量上判定。
        expected_mass = np.zeros(self.n)
        for k, outcome in enumerate(out.outcomes):
            band = outcome.band
            for i in range(self.n):
                expected_mass[i] += out.weights[k] * outcome.posterior[band.span(i).bucket].sum()
        np.testing.assert_allclose(projected.total_mass, expected_mass, rtol=1e-12)
        self.assertTrue(np.all(projected.total_mass > 0))

    def test_joint_adjoint_dot_product_identity(self):
        out = multi_align(self.left, self.right, self.hyps, settings=self.cfg)
        caster = Transport.from_multi_alignment(out)
        rng = np.random.default_rng(0)
        signal = rng.normal(0, 1, (self.n, 2))
        mask = np.ones((self.n, 2), bool)
        mask[3, 1] = False
        projected = caster.project(signal, mask)
        upstream = rng.normal(0, 1, projected.values.shape)
        adjoint = caster.adjoint(upstream, mask)
        lhs = float(np.sum(upstream * projected.values))
        rhs = float(np.sum(adjoint * np.where(mask, signal, 0)))
        self.assertAlmostEqual(lhs, rhs, places=9)


class MultiMemoryTest(unittest.TestCase):
    def test_checkpoint_preserves_global_posterior_without_dropping_hypothesis(self):
        rng = np.random.default_rng(3)
        n = 260
        x = np.linspace(0, 1100, n)
        xb = x + 11.0
        fa = np.column_stack([np.sin(x / 21), np.cos(x / 26), 0.4 + 0.2 * np.sin(x / 14)])
        fb = fa + rng.normal(0, 0.03, fa.shape)
        left = Transect("前", ("a", "b", "c"), x, fa, np.ones((n, 3), bool))
        right = Transect("后", ("a", "b", "c"), xb, fb, np.ones((n, 3), bool))
        hyps = (ShiftHypothesis("宽带", 11.0, 0.6), ShiftHypothesis("窄带", -5.0, 0.4))
        base = Settings(radius=28, temperature=0.8, min_weight=0.5, gradient=True)
        full = multi_align(left, right, hyps, settings=replace(base, strategy="full"))
        tight = int(min(o.plan.peak_bytes for o in full.outcomes) * 0.92)
        cp = multi_align(left, right, hyps, settings=replace(base, memory=tight))
        self.assertEqual(len(cp.outcomes), 2)
        self.assertTrue(all(o.plan.strategy == "checkpoint" for o in cp.outcomes))
        self.assertTrue(all(o.status == "aligned" for o in cp.outcomes))
        np.testing.assert_allclose(cp.weights, full.weights, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(cp.joint_posterior, full.joint_posterior,
                                   rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(cp.left_gradient, full.left_gradient,
                                   rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(cp.right_gradient, full.right_gradient,
                                   rtol=1e-12, atol=1e-13)
        self.assertTrue(all(c.plan.examined_forward > f.plan.examined_forward
                            for f, c in zip(full.outcomes, cp.outcomes)))

    def test_union_table_over_budget_fails_before_computation(self):
        left = grid_scan("前", [0, 2, 4], [1.0, 1.0])
        right = grid_scan("后", [1, 3, 5], [1.0, 1.0])
        hyps = (ShiftHypothesis("a", 1.0, 0.5), ShiftHypothesis("b", -1.0, 0.5))
        with self.assertRaises(WorkspaceLimit):
            multi_align(left, right, hyps, settings=Settings(memory=1024))


class MultiArtifactTest(unittest.TestCase):
    def setUp(self):
        import tempfile

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        scene = winter(count=28)
        self.scene = scene
        self.hypotheses = (ShiftHypothesis("候选1", scene.samples[0].shift, 0.5),
                           ShiftHypothesis("候选2", scene.samples[0].shift - 20, 0.25),
                           ShiftHypothesis("候选3", scene.samples[0].shift + 20, 0.25))
        self.job = MultiJob(scene.anchor, scene.samples[0].scan, self.hypotheses,
                            scene.calibration, replace(scene.preferences, gradient=True))

    def test_save_load_replay_roundtrip(self):
        answer = self.job.run()
        target = self.path / "multi.npz"
        digest = save_multi(target, self.job, answer)
        loaded = load(target)
        self.assertIsInstance(loaded, MultiArtifact)
        self.assertEqual(loaded.digest, digest)
        self.assertEqual(len(loaded.job.hypotheses), 3)
        np.testing.assert_allclose(loaded.matrices["hypothesis_weight"], answer.weights)
        np.testing.assert_array_equal(loaded.matrices["posterior"], answer.joint_posterior)
        np.testing.assert_array_equal(loaded.matrices["left_gradient"], answer.left_gradient)
        self.assertEqual(loaded.cell(0, 0), 1.0)
        self.assertAlmostEqual(loaded.hypothesis_weight("候选1"), answer.weights[0])
        report = replay_multi(loaded)
        self.assertTrue(report["consistent"])
        self.assertEqual(report["changed_arrays"], [])
        self.assertTrue(report["summary_match"])

    def test_replay_detects_tampered_weights(self):
        answer = self.job.run()
        target = self.path / "multi.npz"
        save_multi(target, self.job, answer)
        import zipfile

        from lakewarp.artifacts import checksum, decode, encode
        with zipfile.ZipFile(target) as archive:
            entries = {name: archive.read(name) for name in archive.namelist()}
        manifest = __import__("json").loads(entries["manifest.json"])
        manifest["summary"]["hypotheses"][0]["weight"] = 0.999999
        manifest.pop("digest")
        manifest["digest"] = checksum(encode(manifest))
        tampered = self.path / "tampered.npz"
        with zipfile.ZipFile(tampered, "w") as archive:
            for name, blob in entries.items():
                archive.writestr(name, encode(manifest) if name == "manifest.json" else blob)
        report = replay_multi(load(tampered))
        self.assertFalse(report["consistent"])
        self.assertFalse(report["summary_match"])

    def test_job_json_roundtrip_preserves_observations_and_hypotheses(self):
        again = MultiJob.from_json(self.job.to_json())
        self.assertEqual(again.left.to_json(), self.job.left.to_json())
        self.assertEqual(again.right.to_json(), self.job.right.to_json())
        self.assertEqual([(h.label, h.shift, h.prior) for h in again.hypotheses],
                         [(h.label, h.shift, h.prior) for h in self.job.hypotheses])
        np.testing.assert_array_equal(again.run().weights, self.job.run().weights)

    def test_unreachable_hypothesis_artifact_replays(self):
        hyps = (ShiftHypothesis("可达", self.hypotheses[0].shift, 0.5),
                ShiftHypothesis("不可达", 900.0, 0.5))
        job = MultiJob(self.job.left, self.job.right, hyps, self.job.calibration,
                       replace(self.job.settings, gradient=False))
        answer = job.run()
        target = self.path / "mixed.npz"
        save_multi(target, job, answer)
        report = replay_multi(load(target))
        self.assertTrue(report["consistent"])
        loaded = load(target)
        self.assertEqual(loaded.hypothesis_weight("不可达"), 0.0)


if __name__ == "__main__":
    unittest.main()
