"""互斥离散偏移假设的联合对齐。

一次调用接收若干互斥的定位偏移假设。每个假设按自己的物理候选（半径与
位移）和共同波段门槛形成独立廊道与路径族，假设之间不允许切换偏移。先验
总量固定为一；没有合法路径的假设保留可核对的标签、位移与原因，校正后权
重为零，且不向联合占用或梯度贡献任何质量。

路线数量去偏：在同一张合法格点图上额外计算零发射配分函数 Z0（步子代价
与合法掩码固定）。特征完全无区分力时 log Z - log Z0 不随廊道几何变化，
后验只剩先验，几何半径或端部缺测带来的更多合法路线不会冒充更常见的位
移。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import log

import numpy as np

from .alignment import ForwardTape
from .calibration import Calibration, Prepared, prepare
from .contracts import Settings, Transect, WorkspaceLimit, exact_keys, name, real, require
from .corridor import Corridor, corridor
from .cost import FeatureAdjoint, LocalCosts
from .messages import NO_PATH, backward, forward, probability
from .workspace import Plan, choose

MAX_HYPOTHESES = 64


@dataclass(frozen=True, slots=True)
class ShiftHypothesis:
    label: str
    shift: float
    prior: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "label", name(self.label, "偏移假设标签"))
        object.__setattr__(self, "shift", real(self.shift, "偏移假设 shift", -2e8, 2e8))
        object.__setattr__(self, "prior", real(self.prior, "偏移假设先验", 0.0, 1.0))

    @classmethod
    def from_json(cls, raw: object) -> "ShiftHypothesis":
        data = exact_keys(raw, {"label", "shift", "prior"})
        return cls(data["label"], data["shift"], data["prior"])

    def to_json(self) -> dict:
        return {"label": self.label, "shift": self.shift, "prior": self.prior}


def _validate_hypotheses(hypotheses: tuple[ShiftHypothesis, ...]) -> tuple[ShiftHypothesis, ...]:
    require(isinstance(hypotheses, (tuple, list)) and not isinstance(hypotheses, ShiftHypothesis),
            "须提供偏移假设列表")
    items = tuple(hypotheses)
    require(1 <= len(items) <= MAX_HYPOTHESES, f"一次须给出 1 至 {MAX_HYPOTHESES} 个偏移假设")
    require(all(isinstance(item, ShiftHypothesis) for item in items), "偏移假设类型不符")
    require(len({item.label for item in items}) == len(items), "偏移假设标签重复")
    require(len({round(item.shift, 12) for item in items}) == len(items), "偏移假设位移重复")
    require(all(item.prior > 0.0 for item in items), "偏移先验须为正数，零先验假设应从输入移除")
    total = float(sum(item.prior for item in items))
    require(abs(total - 1.0) <= 1e-9, f"偏移假设先验总量须为一，当前为 {total}")
    return items


def union_corridor(bands: tuple[Corridor, ...], right_count: int) -> Corridor:
    """把各假设廊道合并到共享原始 (前期行, 后期列) 坐标上。"""
    require(bands, "并集廊道至少需要一个假设")
    starts = np.minimum.reduce([band.starts for band in bands])
    ends = np.maximum.reduce([band.ends for band in bands])
    offsets = np.empty(len(starts) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(ends - starts, dtype=np.int64, out=offsets[1:])
    return Corridor(starts, ends, offsets, right_count)


@dataclass(slots=True, eq=False)
class HypothesisOutcome:
    label: str
    shift: float
    prior: float
    status: str
    reason: str | None
    band: Corridor | None
    plan: Plan | None
    energy: float | None
    log_partition: float | None
    reference_partition: float | None
    score: float
    weight: float
    posterior: np.ndarray | None = None
    left_gradient: np.ndarray | None = None
    right_gradient: np.ndarray | None = None
    evaluated_cells: int = 0
    passes: int = 0


@dataclass(slots=True, eq=False)
class MultiAlignment:
    status: str
    hypotheses: tuple[ShiftHypothesis, ...]
    band: Corridor
    outcomes: tuple[HypothesisOutcome, ...]
    weights: np.ndarray
    joint_posterior: np.ndarray | None
    left_gradient: np.ndarray | None
    right_gradient: np.ndarray | None
    energy: float | None
    plans: tuple[Plan | None, ...]
    union_bytes: int
    temperature: float
    reason: str | None = None

    @property
    def posterior(self) -> np.ndarray | None:
        return self.joint_posterior

    def result(self) -> dict:
        rows = []
        for outcome in self.outcomes:
            rows.append({
                "label": outcome.label, "shift": outcome.shift, "prior": outcome.prior,
                "status": outcome.status, "reason": outcome.reason,
                "weight": outcome.weight, "energy": outcome.energy,
                "log_partition": None if outcome.log_partition is None
                else -outcome.log_partition * self.temperature,
                "reference_partition": None if outcome.reference_partition is None
                else -outcome.reference_partition * self.temperature,
                "geometry": None if outcome.band is None else outcome.band.geometry(),
                "workspace": None if outcome.plan is None else outcome.plan.document(),
                "evaluated_cells": outcome.evaluated_cells, "evaluated_rows": outcome.passes,
            })
        return {
            "status": self.status, "reason": self.reason,
            "energy": self.energy, "geometry": self.band.geometry(),
            "union_bytes": self.union_bytes,
            "workspace": [None if plan is None else plan.document() for plan in self.plans],
            "hypotheses": rows,
        }


@dataclass(slots=True)
class _ForwardRun:
    band: Corridor
    costs: LocalCosts
    plan: Plan
    tape: ForwardTape
    logz: float
    reference: float


def _forward_hypothesis(left: Prepared, right: Prepared, settings: Settings) -> _ForwardRun | HypothesisOutcome:
    band = corridor(left.source, right.source, settings)
    if not band.contains_endpoints() or np.any(band.starts == band.ends):
        return HypothesisOutcome("", 0.0, 0.0, "unreachable", "physical-corridor", band, None,
                                 None, None, None, 0.0, 0.0)
    costs = LocalCosts(left, right, settings)
    plan = choose(band, settings, costs.channels, len(left.source.channels), len(right.source.channels))
    tape = ForwardTape(band, plan)
    # 互斥假设之间不存在单一 Viterbi 路径；多假设只保留路径族分布，不回溯确定路径。
    previous = ref_row = None
    final = band.right_count - 1
    for span in band:
        cell = costs.row(span)
        energy = -cell.values / settings.temperature
        previous, _ = forward(span, energy, previous, settings)
        if np.all(np.isneginf(previous.values)):
            return HypothesisOutcome("", 0.0, 0.0, "unreachable", "missing-route", band, plan,
                                     None, None, None, 0.0, 0.0,
                                     evaluated_cells=costs.examined, passes=costs.calls)
        # 零发射参考 DP：合法格点（有限发射）能量取零，步子代价、掩码与端点不变。
        legal = np.isfinite(energy)
        reference_energy = np.zeros(span.width)
        reference_energy[~legal] = NO_PATH
        ref_row, _ = forward(span, reference_energy, ref_row, settings)
        tape.remember(span.row, previous)
    assert previous is not None and ref_row is not None
    logz = previous.at(final)
    reference = ref_row.at(final)
    if logz == NO_PATH:
        return HypothesisOutcome("", 0.0, 0.0, "unreachable", "missing-endpoint", band, plan,
                                 None, None, None, 0.0, 0.0,
                                 evaluated_cells=costs.examined, passes=costs.calls)
    return _ForwardRun(band, costs, plan, tape, logz, reference)


def _backward_hypothesis(run: _ForwardRun, settings: Settings) -> tuple[np.ndarray, np.ndarray | None,
                                                                        np.ndarray | None]:
    band, costs = run.band, run.costs
    posterior = np.zeros(band.cells) if settings.posterior else None
    adjoint = FeatureAdjoint(costs) if settings.gradient else None
    after = None
    for i, f in run.tape.rows(costs):
        span = band.span(i)
        local = costs.row(span, derivative=settings.gradient)
        suffix, same = backward(span, -local.values / settings.temperature, after, band, settings)
        probabilities = probability(f, suffix, run.logz)
        if i == 0:
            probabilities[0] = 1.0
        if i == band.left_count - 1:
            probabilities[-1] = 1.0
        if posterior is not None:
            posterior[span.bucket] = probabilities
        if adjoint is not None:
            assert local.derivative is not None
            adjoint.add(span, probabilities, local.derivative)
        after = same
    left_gradient = right_gradient = None
    if adjoint is not None:
        left_gradient, right_gradient = adjoint.finish()
    return posterior, left_gradient, right_gradient


def _scatter(joint: np.ndarray, union: Corridor, band: Corridor, posterior: np.ndarray,
             weight: float) -> None:
    for span in band:
        target = union.span(span.row)
        begin = span.start - target.start
        joint[target.offset + begin:target.offset + begin + span.width] += weight * posterior[span.bucket]


def multi_align(left: Transect, right: Transect, hypotheses: tuple[ShiftHypothesis, ...],
                calibration: Calibration | None = None,
                settings: Settings | None = None) -> MultiAlignment:
    require(isinstance(left, Transect) and isinstance(right, Transect), "须提供两次已校验的观测")
    items = _validate_hypotheses(hypotheses)
    config = settings or Settings()
    calibration = calibration or Calibration.identity(tuple(dict.fromkeys((*left.channels, *right.channels))))
    prepared_left, prepared_right = prepare(left, calibration), prepare(right, calibration)

    bands = tuple(corridor(left, right, _with_shift(config, item.shift)) for item in items)
    union = union_corridor(bands, right.count)
    # 并集输出表是多假设唯一额外的常驻分配；放不下则在任何计算前失败，
    # 绝不通过删除低权重有效假设来迁就预算。
    union_bytes = 8 * union.cells * (1 + config.gradient)
    if config.gradient:
        union_bytes += 8 * ((left.count * len(left.channels)) + (right.count * len(right.channels)))
    if union_bytes > config.memory:
        raise WorkspaceLimit(f"联合占用与梯度表需要 {union_bytes} 字节，预算 {config.memory}")

    outcomes: list[HypothesisOutcome] = []
    runs: list[_ForwardRun] = []
    for item, band in zip(items, bands, strict=True):
        run = _forward_hypothesis(prepared_left, prepared_right, _with_shift(config, item.shift))
        if isinstance(run, HypothesisOutcome):
            run.label, run.shift, run.prior = item.label, item.shift, item.prior
            outcomes.append(run)
            runs.append(None)  # type: ignore[arg-type]
            continue
        runs.append(run)
        outcomes.append(HypothesisOutcome(
            item.label, item.shift, item.prior, "aligned", None, run.band, run.plan,
            -run.logz * config.temperature, run.logz, run.reference, 0.0, 0.0,
            evaluated_cells=run.costs.examined, passes=run.costs.calls))
    reachable = [index for index, run in enumerate(runs) if run is not None]
    weights = np.zeros(len(items), dtype=np.float64)
    joint_posterior = np.zeros(union.cells) if config.posterior else None
    left_gradient = np.zeros_like(prepared_left.values) if config.gradient else None
    right_gradient = np.zeros_like(prepared_right.values) if config.gradient else None
    energy = None
    if reachable:
        log_prior = np.array([log(items[index].prior) for index in reachable])
        logz = np.array([runs[index].logz for index in reachable])
        logz0 = np.array([runs[index].reference for index in reachable])
        scores = log_prior + logz - logz0
        stable = scores - np.max(scores)
        corrected = np.exp(stable)
        corrected /= corrected.sum()
        for position, index in enumerate(reachable):
            weights[index] = float(corrected[position])
            outcomes[index].score = float(scores[position])
            outcomes[index].weight = float(corrected[position])
        # 全局自由能：含先验与零发射参考的 log-sum-exp，对特征可微。
        # E = -T[log Σ_k exp(log prior_k + log Z_k - log Z0_k) + log Σ_k exp(log Z0_k)]
        def _logsumexp(values: np.ndarray) -> float:
            peak = float(np.max(values))
            return peak + float(np.log(np.exp(values - peak).sum()))

        energy = -config.temperature * (_logsumexp(log_prior + logz - logz0)
                                        + _logsumexp(logz0))
        for index, weight in zip(reachable, corrected, strict=True):
            run = runs[index]
            # rolling 计划只保留滚动前向行，无法回放；权重仅由前向配分函数决定，
            # 后占用与梯度在调用者未请求时本来就不需要。
            if not config.needs_backward:
                continue
            posterior, grad_left, grad_right = _backward_hypothesis(run, config)
            if posterior is not None:
                outcomes[index].posterior = posterior
                assert joint_posterior is not None
                _scatter(joint_posterior, union, run.band, posterior, float(weight))
            if grad_left is not None and grad_right is not None:
                outcomes[index].left_gradient = grad_left
                outcomes[index].right_gradient = grad_right
                assert left_gradient is not None and right_gradient is not None
                left_gradient += weight * grad_left
                right_gradient += weight * grad_right
    if config.gradient:
        assert left_gradient is not None and right_gradient is not None
        left_gradient = prepared_left.scatter(left_gradient)
        right_gradient = prepared_right.scatter(right_gradient)
    status = "aligned" if reachable else "unreachable"
    reason = None if reachable else "all-hypotheses-unreachable"
    result = MultiAlignment(status, items, union, tuple(outcomes), weights, joint_posterior,
                            left_gradient, right_gradient, energy,
                            tuple(outcome.plan for outcome in outcomes), union_bytes,
                            config.temperature, reason)
    return result


def _with_shift(settings: Settings, shift: float) -> Settings:
    return replace(settings, shift=shift)
