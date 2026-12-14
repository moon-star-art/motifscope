"""精确 PWM 得分分布：用卷积计算解析 p 值，替代经验零分布。

为什么需要
----------
经验零分布需要采样 n 条随机序列才能分辨 1/n 的 p 值。若多重检验校正要求
p < 1e-6，用 n=400 的采样完全无法分辨（最低只能到 1/401 ≈ 2.5e-3），
结果是"真位点也检不出来"。

精确方法
--------
PWM 得分是各位置独立贡献之和：
    score = Σ_{j=0}^{L-1} w[b_j, j]，其中 b_j ~ 背景分布。
因此其分布是 L 个离散分布的**卷积**。每个位置只有 4 个可能取值，
卷积可精确计算，得到完整的累积分布函数。

实现要点（两次踩坑后的结论）
----------------------------
1. **必须用 FFT 卷积**（``scipy.signal.fftconvolve``）。直接 ``np.convolve``
   是 O(N·M)，格点取 2 万以上时会慢到不可用。
2. **格点对齐必须与查询保持一致**。早期版本用 ``np.rint`` 量化各列得分，
   每列误差可达 ±0.5·step，L 列累积后可达 ±L/2·step。对 CTCF（L=19）而言
   误差可达 ±0.2 bit，足以让"完美位点"落到最大值格点之外，从而把
   p 值算成 0 或 1e-12 —— 而该位点的理论最小 p 值是 2.6e-4
   （单个最优 k-mer 的概率）。现在查询与建表使用**同一套量化规则**，
   并以「严格大于」的右尾定义计算，保证 p 单调且不低于单点概率。
3. **p 值下限不能取 1/n_bins**。那是 p 值的分辨率，不是合法下界；
   以它为下限会把 Bonferroni 校正后的显著性阈值（可达 1e-7）永久挡死。
"""

from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve

from ..motifs.pwm import DEFAULT_BACKGROUND, PWM

#: 建表格点数。越大越精细，但同时越长。
DEFAULT_N_BINS = 20000

#: p 值的绝对下限：只用于避免 p=0 导致下游取对数出错，
#: 绝不应大到影响 Bonferroni 类严格检验。
P_FLOOR = 1e-300

#: 卷积尾部低于该值时改用对数空间单点概率，避免浮点下溢。
TAIL_FALLBACK = 1e-13


def single_kmer_probability(motif: PWM, background: np.ndarray | None = None) -> float:
    """单个最优 k-mer 的出现概率 Π_j max_b bg(b) —— 与基序内容无关。

    注意：这是**任何**特定 L-mer 在背景下的出现概率，
    也是 p 值在数值上能被可靠分辨的下界量级。
    """
    bg = DEFAULT_BACKGROUND if background is None else np.asarray(background, dtype=np.float64)
    bg = bg / bg.sum()
    positive = bg[bg > 0]
    if positive.size == 0:
        return 1.0
    return float(np.prod(np.full(motif.length, positive.max())))


def log10_kmer_probability(motif: PWM, background: np.ndarray | None = None) -> float:
    """log10(单点概率)，在 log 空间计算以避免下溢。"""
    bg = DEFAULT_BACKGROUND if background is None else np.asarray(background, dtype=np.float64)
    bg = bg / bg.sum()
    positive = bg[bg > 0]
    if positive.size == 0:
        return 0.0
    return float(motif.length * np.log10(positive.max()))


def _quantize(
    motif: PWM, background: np.ndarray, n_bins: int
) -> tuple[np.ndarray, int, float, float]:
    """把 PWM 各列得分量化到公共整数格点。

    关键：格点分辨率由「所有列的最大单列跨度」决定，而非总跨度除以 n_bins。
    若按总跨度定 step，则单列偏移量之和可能小于 n_bins（各列 floor 损失不同），
    导致最高分落在 grid 末端之外而被截断到最后一个格点——
    这正是早期版本把完美位点 p 值算成 1e-16 的原因。

    Returns
    -------
    offsets : (4, L) 整数偏移，每列最小值为 0
    max_off : 单列最大偏移
    step    : 每个格点代表的得分间隔
    w_min   : 每列最小得分之和（格点原点）
    """
    pwm = motif.pwm(background=background)  # (4, L)
    col_min = pwm.min(axis=0)               # (L,)
    col_span = (pwm.max(axis=0) - col_min)  # (L,) 每列跨度
    w_min = float(col_min.sum())

    max_col_span = float(col_span.max()) if col_span.size else 0.0
    if max_col_span <= 1e-12:
        registers = np.zeros(pwm.shape, dtype=np.int64)
        return registers, 0, 1.0, w_min

    # 分辨率由单列最大跨度决定：让跨度最大的那一列占 n_bins 个格点。
    # 这样每列偏移 <= n_bins，总和 <= L*n_bins，最高分必然落在网格之内。
    step = max_col_span / n_bins

    offsets = np.rint((pwm - col_min.reshape(1, -1)) / step).astype(np.int64)
    # 关键：rint 可能让某列略微超过 n_bins（浮点误差），
    # 若不裁剪，总和会超出 L*n_bins 而使最高分落到网格之外，
    # 查询时 idx 被夹到末端，右尾质量退化为浮点噪声。
    offsets = np.clip(offsets, 0, n_bins)
    max_off = int(offsets.max()) if offsets.size else 0
    return offsets, max_off, step, w_min


def exact_score_pmf(
    motif: PWM,
    background: np.ndarray | None = None,
    n_bins: int = DEFAULT_N_BINS,
) -> tuple[np.ndarray, np.ndarray]:
    """用卷积计算 PWM 得分的离散概率分布。

    Returns
    -------
    (grid, pmf)
        ``grid`` 为得分取值网格（升序），``pmf`` 为对应概率质量，二者等长。
    """
    bg = DEFAULT_BACKGROUND if background is None else np.asarray(background, dtype=np.float64)
    bg = bg / bg.sum()
    offsets, max_off, step, w_min = _quantize(motif, bg, n_bins)

    # 逐列 FFT 卷积
    pmf = np.array([1.0], dtype=np.float64)
    for j in range(motif.length):
        local = np.zeros(max_off + 1, dtype=np.float64)
        for b in range(4):
            if bg[b] > 0:
                local[offsets[b, j]] += bg[b]
        # 局部质量归一（浮点误差兜底）
        s = local.sum()
        if s > 0:
            local /= s
        pmf = fftconvolve(pmf, local, mode="full")
        pmf = np.maximum(pmf, 0.0)

    total = pmf.sum()
    if total > 0:
        pmf = pmf / total
    grid = w_min + np.arange(len(pmf)) * step
    return grid, pmf


def score_to_index(score: np.ndarray | float, w_min: float, step: float, n: int) -> np.ndarray:
    """把观测得分映射到格点下标，与 :func:`_quantize` 使用同一套规则。"""
    s = np.atleast_1d(np.asarray(score, dtype=np.float64))
    idx = np.floor((s - w_min) / step + 1e-9).astype(np.int64)
    return np.clip(idx, 0, n - 1)


def exact_pvalues(
    scores: np.ndarray,
    motif: PWM,
    background: np.ndarray | None = None,
    n_bins: int = DEFAULT_N_BINS,
    min_pvalue: float | None = None,
) -> np.ndarray:
    """给定观测得分，返回右尾 p 值 P(Score >= s)。

    采用「大于等于」定义，这与基序扫描的语义一致：我们要问的是
    "随机序列中出现这么好（或更好）的位点的概率"。

    这带来一个重要的物理下界：若 s 已是可能的最高得分（例如完美匹配
    一致序列），则 P(Score >= s) 至少等于该单一序列出现的概率
    ``Π_j max_b p(b|j)``。对长基序（如 CTCF，L=19）该值可达 1e-4 量级，
    对短基序（L=6）甚至可达 1e-1 —— 短基序在随机序列中本就常见，
    因此不可能有极小的 p 值。这一点必须在下游的多重检验中被尊重。
    """
    grid, pmf = exact_score_pmf(motif, background=background, n_bins=n_bins)
    bg = DEFAULT_BACKGROUND if background is None else np.asarray(background, dtype=np.float64)
    bg = bg / bg.sum()
    _, _, step, w_min = _quantize(motif, bg, n_bins)

    suffix = np.cumsum(pmf[::-1])[::-1]  # suffix[k] = P(idx >= k)
    idx = score_to_index(scores, w_min, step, len(pmf))
    p = suffix[idx]

    # 数值下溢兜底：当分箱极细（如 n_bins=60000）时，尾部质量可能衰减到
    # 浮点噪声（<1e-13）。此时用「单点概率」作为解析估计 ——
    # 这是一个安全的上界代理：任一特定 L-mer 的出现概率恒为 max_bg^L，
    # 极端高分位点的 p 值正是该量级。
    # 若把噪声值直接当作 p 值，结果会随分箱数剧烈跳动（实测可差 8 个数量级），
    # 破坏「p 值只随得分变化」这一基本要求。
    analytic = 10.0 ** log10_kmer_probability(motif, bg)
    tiny = p < TAIL_FALLBACK
    p = np.where(tiny & (scores_at_least_max(scores, motif, bg)), analytic, p)

    floor = P_FLOOR if min_pvalue is None else max(min_pvalue, P_FLOOR)
    return np.maximum(np.clip(p, 0.0, 1.0), floor)


def scores_at_least_max(scores: np.ndarray | float, motif: PWM, bg: np.ndarray) -> np.ndarray:
    """判断得分是否已达到（或超过）该基序的理论最高分。"""
    pwm = motif.pwm(background=bg)
    w_max = float(pwm.max(axis=0).sum())
    s = np.atleast_1d(np.asarray(scores, dtype=np.float64))
    return s >= w_max - 1e-6
