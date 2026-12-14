"""精确 p 值的正确性测试。

这些用例针对一次真实回归：早期实现按「总跨度 / n_bins」确定量化分辨率，
导致单列偏移量被截断，最高分落在网格之外，于是完美位点的 p 值被算成
1e-16 量级 —— 而背景均匀时它的正确值是 0.25^L。该错误使 scan 在
Bonferroni 校正下永远检不出任何命中。

关键不变量：
1. 完美匹配的 p 值应等于 0.25^L（背景均匀时该 k-mer 的出现概率）
2. p 值随得分单调不增
3. p 值不为 0（下限仅用于避免取对数出错）
4. 得分落在网格范围内时，映射不应被截断到端点
"""

from __future__ import annotations

import numpy as np
import pytest

from motifscope.motifs.database import MotifDatabase
from motifscope.motifs.exact_pvalue import (
    DEFAULT_N_BINS,
    P_FLOOR,
    _quantize,
    exact_pvalues,
    exact_score_pmf,
    score_to_index,
)
from motifscope.motifs.pwm import PWM, DEFAULT_BACKGROUND


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    cache = tmp_path_factory.mktemp("motifcache")
    return MotifDatabase.load_default(cache_dir=cache, allow_network=False)


# ---------------------------------------------------------------- 基本性质
def test_pmf_sums_to_one(db):
    m = next(iter(db))
    grid, pmf = exact_score_pmf(m)
    assert len(grid) == len(pmf)
    assert np.isclose(pmf.sum(), 1.0)


def test_pmf_mean_matches_expectation(db):
    """卷积分布的均值应等于各列期望得分之和。"""
    m = next(iter(db))
    grid, pmf = exact_score_pmf(m)
    mean_conv = float(np.sum(grid * pmf))
    mean_theory = float((m.pwm() * 0.25).sum())
    assert abs(mean_conv - mean_theory) < 0.05


def test_quantize_offsets_within_grid():
    """每列偏移不超过 n_bins，且最高分偏移必然在网格内。"""
    counts = np.array([
        [10, 0, 0, 10, 0, 0],
        [0, 10, 0, 0, 10, 0],
        [0, 0, 10, 0, 0, 10],
        [0, 0, 0, 0, 0, 0.001],
    ], dtype=float)
    m = PWM(matrix_id="T", name="T", counts=counts)
    offsets, max_off, step, w_min = _quantize(m, DEFAULT_BACKGROUND, 20000)
    assert max_off <= 20000
    # 最高分的总偏移必须落在网格长度之内
    total_max_off = int(offsets.max(axis=0).sum())
    grid, pmf = exact_score_pmf(m)
    assert total_max_off < len(pmf), "最高分偏移超出网格，p 值会被截断"


# ------------------------------------------------------- 物理下界（回归测试）
@pytest.mark.parametrize("mid", ["MA0004.1", "MA0098.1", "MA0037.3", "MA0144.1", "MA0139.1"])
def test_perfect_site_pvalue_matches_physical_bound(db, mid):
    """完美匹配位点的 p 值应等于 0.25^L（背景均匀）。

    这是本次修复要守住的回归点：早期版本给出 1e-16，比正确值小十几个数量级，
    会使 Bonferroni 校正下的检验完全失去意义。
    """
    m = db[mid]
    best = float(m.scan(m.consensus)[0])
    p = float(exact_pvalues([best], m)[0])
    expected = 0.25 ** m.length
    assert p >= expected * 0.5, f"{m.name}: p={p:.3e} 明显小于物理下界 {expected:.3e}"
    assert p <= expected * 3.0, f"{m.name}: p={p:.3e} 明显大于物理下界 {expected:.3e}"


def test_pvalue_never_zero(db):
    m = db["MA0139.1"]
    best = float(m.scan(m.consensus)[0]) + 1000.0  # 超出范围的极高分
    assert exact_pvalues([best], m)[0] >= P_FLOOR


def test_pvalue_monotone_decreasing(db):
    m = db["MA0139.1"]
    pwm = m.pwm()
    lo = float(pwm.min(axis=0).sum())
    hi = float(pwm.max(axis=0).sum())
    scores = np.linspace(lo, hi, 12)
    ps = exact_pvalues(scores, m)
    assert np.all(np.diff(ps) <= 1e-12), f"p 值非单调: {ps}"


def test_pvalue_in_valid_range(db):
    m = next(iter(db))
    scores = np.linspace(m.pwm().min(axis=0).sum(), m.pwm().max(axis=0).sum(), 20)
    ps = exact_pvalues(scores, m)
    assert np.all((ps > 0) & (ps <= 1.0))


def test_lowest_score_has_high_pvalue(db):
    m = db["MA0139.1"]
    worst = float(m.pwm().min(axis=0).sum())
    assert exact_pvalues([worst], m)[0] > 0.9


# ---------------------------------------------------------- 映射与一致性
def test_score_to_index_maps_extremes_inside():
    """超出上下界的得分应被夹到两端，不产生越界下标。"""
    idx = score_to_index([1e9, -1e9], w_min=0.0, step=0.01, n=1000)
    assert idx[0] == 999
    assert idx[1] == 0


def test_exact_pvalue_agrees_with_empirical_order(db):
    """精确 p 值与经验 p 值量级应一致（相关性检验）。

    经验分布分辨率有限（约 1/n），故只要求同向且量级相近。
    """
    from motifscope.motifs.pwm import empirical_pvalue, null_score_distribution

    m = db["MA0098.1"]  # 短基序，尾部不至于太极端
    null = null_score_distribution(m, seq_len=200, n_seqs=4000, seed=0)
    probes = np.quantile(null, [0.5, 0.9, 0.99])
    pe = exact_pvalues(probes, m)
    em = empirical_pvalue(probes, null)
    # 精确值不应比经验值大一个数量级以上，也不应小两个数量级以上
    assert np.all(pe < em * 10 + 1e-6)
    assert np.all(pe > em * 0.01 - 1e-12)


def test_n_bins_affects_resolution_not_correctness(db):
    """不同分箱数下，完美位点 p 值应稳定在同一量级。"""
    m = db["MA0144.1"]
    best = float(m.scan(m.consensus)[0])
    ps = [float(exact_pvalues([best], m, n_bins=nb)[0]) for nb in (5000, 20000, 60000)]
    assert all(p > 0 for p in ps)
    # 相对差异不超过一个数量级
    assert max(ps) / max(min(ps), 1e-300) < 10.0, f"p 值随分箱剧烈变化: {ps}"


def test_bonferroni_can_detect_strong_site(db):
    """CTCF 这类强信号在 Bonferroni 校正后应仍然可检出。

    这是端到端的行为断言：如果 p 值被错误地压到 1/n_bins，
    下面这个不等式将永远不成立，scan 也就永远返回 0 个命中。
    """
    m = db["MA0139.1"]
    site = "TGGCCACCAGGGGGCGCTA"
    score = float(m.scan(site)[0])
    p = float(exact_pvalues([score], m)[0])
    # 假设 19 条基序 × 200 bp × 2 链 ≈ 7600 次检验
    alpha = 0.01 / 7600
    assert p < alpha, f"p={p:.3e} 无法通过 Bonferroni 阈值 {alpha:.3e}"
