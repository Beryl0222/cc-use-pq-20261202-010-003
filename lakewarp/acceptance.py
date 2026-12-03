"""离线合成观测的完整验收，从标定到投影和续拟合。"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .alignment import align
from .artifacts import Job, MultiJob, encode, load, replay, replay_multi, save, save_multi
from .batch import Pair, align_batch
from .diagnostics import Direction, check_adjoint, conservation
from .fieldcheck import evaluate
from .events import Window, crossing_probability
from .learning import Training, read_state, train, write_state
from .multi import ShiftHypothesis, multi_align
from .sensitivity import Adjustment, directional
from .synthetic import fit_document, winter
from .transport import Transport, transition


def _flat_transect(scan):
    """所有有效特征置为同一常数，制造完全无区分力的发射代价。"""
    from lakewarp.contracts import Transect

    features = np.ones(scan.features.shape)
    return Transect(scan.station, scan.channels, scan.metres, features,
                    np.ones(scan.features.shape, dtype=bool))


def main() -> None:
    sample = winter(count=36)
    right = sample.samples[0].scan
    contract = sample.preferences
    first = Job(sample.anchor, right, sample.calibration, contract)
    second = replace(first, settings=replace(contract, strategy="checkpoint"))
    standard, replayed = first.run(), second.run()
    assert standard.energy is not None and replayed.energy is not None
    assert standard.plan is not None and replayed.plan is not None
    assert (standard.plan.strategy, replayed.plan.strategy) == ("full", "checkpoint")
    assert standard.energy == replayed.energy
    assert np.array_equal(standard.posterior, replayed.posterior)
    assert np.array_equal(standard.left_gradient, replayed.left_gradient)
    assert np.array_equal(standard.right_gradient, replayed.right_gradient)
    assert standard.path == replayed.path
    assert max(conservation(standard)["errors"].values()) < 1e-9
    assert standard.posterior is not None
    side = np.where(sample.anchor.valid, 0.02, 0.0)
    perturbation = Direction(side, np.zeros(right.features.shape))
    assert check_adjoint(sample.anchor, right, sample.calibration, contract, perturbation)["absolute_error"] < 1e-6
    adjustment = Adjustment(temperature=0.1, position_cost=0.2, step_left=-0.1)
    assert directional(sample.anchor, right, sample.calibration, contract, adjustment)["error"] < 1e-6
    scores = evaluate(sample.labels, sample.anchor, right, standard)
    assert scores["coverage"] == 1 and 0 <= scores["score"] <= 1
    windows = (Window("端点", 0, 1, right.metres[0], right.metres[0]),)
    assert crossing_probability(sample.anchor, right, sample.calibration, contract, windows)[0]["hit_probability"] == 1
    caster = Transport.from_alignment(standard)
    projected = caster.project(sample.score, sample.available)
    left_c = np.ones_like(projected.values)
    adjoint = caster.adjoint(left_c, sample.available)
    assert np.isclose(float(np.sum(projected.values)), float(np.sum(adjoint * sample.score)))
    boundaries = transition(sample.anchor.metres, projected.values[:, 0], projected.mask[:, 0])
    assert boundaries

    # 多偏移假设：互斥候选联合对齐、路线数量去偏、联合占用投影与制品重算。
    true_shift = sample.samples[0].shift
    hypotheses = (
        ShiftHypothesis("定位候选1", true_shift, 0.5),
        ShiftHypothesis("定位候选2", true_shift - 20, 0.25),
        ShiftHypothesis("定位候选3", true_shift + 20, 0.25),
    )
    multi_job = MultiJob(sample.anchor, right, hypotheses, sample.calibration,
                         replace(contract, gradient=True))
    joint = multi_job.run()
    assert joint.status == "aligned" and len(joint.outcomes) == 3
    assert abs(float(joint.weights.sum()) - 1.0) < 1e-12
    # 真实位移候选获得最高校正权重。
    assert joint.outcomes[0].weight == max(joint.weights)
    # 无区分力时权重回到先验：位置代价归零、特征相同。
    flat_hypotheses = (ShiftHypothesis("等权1", true_shift, 0.3),
                       ShiftHypothesis("等权2", true_shift - 8, 0.7))
    flat = multi_align(
        _flat_transect(sample.anchor), _flat_transect(right), flat_hypotheses,
        sample.calibration, replace(contract, position_cost=0.0, missing_cost=0.0))
    assert np.allclose(flat.weights, [0.3, 0.7], atol=1e-9)
    joint_caster = Transport.from_multi_alignment(joint)
    joint_projection = joint_caster.project(sample.score, sample.available)
    joint_adjoint = joint_caster.adjoint(np.ones_like(joint_projection.values), sample.available)
    assert np.isclose(float(np.sum(joint_projection.values)),
                      float(np.sum(joint_adjoint * sample.score)))

    pairs = tuple(Pair(entry.scan.station, sample.anchor, entry.scan,
                       replace(contract, shift=entry.shift)) for entry in sample.samples)
    plan, answer = align_batch(pairs, sample.calibration, budget=90_000, workers=3)
    assert len(answer) == 3 and all(row.status == "aligned" for row in answer.values())
    assert all(wave.peak <= plan.budget for wave in plan.waves)
    with TemporaryDirectory(prefix="lakewarp-") as folder:
        place = Path(folder)
        artifact = place / "aligned.npz"
        original = save(artifact, second, replayed)
        actual = load(artifact)
        assert original == actual.digest and replay(actual)["consistent"]
        assert actual.cell(0, 0) == 1
        multi_artifact = place / "multi.npz"
        multi_digest = save_multi(multi_artifact, multi_job, joint)
        assert load(multi_artifact).digest == multi_digest
        assert replay_multi(load(multi_artifact))["consistent"]
        train_input = fit_document(sample)
        train_input["options"] = {"iterations": 2}
        training = Training.from_json(train_input)
        after = train(training)
        state = place / "fit.json"
        write_state(state, after)
        final = train(training, read_state(state, training))
        assert len(final.rounds) == 2 and final.rounds[-1].steps[0].loss < after.rounds[-1].steps[-1].loss
        assert np.array_equal(final.profile.valid, sample.anchor.valid)
    print(encode({"aligned": len(answer), "posterior": "equal", "gradient": "checked",
                  "anchors": len(scores["rows"]), "boundaries": len(boundaries),
                  "multi_hypotheses": len(joint.outcomes), "multi_weights": joint.weights.tolist(),
                  "training_rounds": 2, "artifact": "replayed"}).decode())


if __name__ == "__main__":
    main()
