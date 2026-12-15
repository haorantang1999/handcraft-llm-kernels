"""T3-04 · 投机采样（Speculative Decoding）无损接受/拒绝准则与残差重采样 —— 空白手撕模板。

请在完全不使用 AI 补全的情况下完成实现。只允许修改本文件。

背景
----
投机解码用一个小 draft 模型先自回归猜 K 个 token，再让大 target 模型一次并行
verify 这 K 个位置：逐位置按概率比决定接受/拒绝，首次拒绝时从"修正残差分布"
重采样替换该位置并截断，全部接受则额外白送 1 个 bonus token（单步最多 K+1 个）。
严格按下面的公式实现时，最终 token 分布与大模型单独解码 **逐 token 严格一致**
（无损加速，不是近似采样）。

维度契约
--------
    speculative_verify_step(draft_tokens, draft_probs, target_probs, uniform_rands, generator=None)
        draft_tokens:  [K]        torch.int64，draft 模型猜出的 K 个 token id
        draft_probs:   [K, V]     浮点，draft 模型在每个位置上的 next-token 分布（行和为 1）
        target_probs:  [K+1, V]   浮点，大模型分布：
                                  前 K 行 target_probs[0..K-1] 对应草稿的 K 个位置；
                                  最后一行 target_probs[K] 是第 K+1 个位置的分布（bonus token 用）
        uniform_rands: [K]        浮点，每个位置的接受判定随机数 u_i ∈ [0, 1)
        generator:     Optional[torch.Generator]，残差重采样与 bonus 采样使用的 RNG
        返回:          list[int]，长度 ∈ [1, K+1]

算法定义（严格按此实现，判题会逐元素比对 token id）
--------------------------------------------------
    对 i = 0 .. K-1 依次处理：
        a_i = min(1, target_probs[i, x_i] / draft_probs[i, x_i])   # x_i = draft_tokens[i]
        if uniform_rands[i] < a_i:      # 严格小于
            接受 x_i，继续处理下一个位置
        else:                           # 首次拒绝
            p_res = normalize( clamp_min(target_probs[i] - draft_probs[i], 0) )
            x'_i  ~ p_res               # 用 torch.multinomial(x, 1, generator=generator)
            return [x_0, ..., x_{i-1}, x'_i]        # 截断：长度 = i + 1
    若 K 个全部被接受：
        x_bonus ~ target_probs[K]       # 用 torch.multinomial(..., generator=generator)
        return [x_0, ..., x_{K-1}, x_bonus]         # 长度 = K + 1

要求
----
1. 不得使用任何现成投机采样库；残差重采样必须用传入的 generator，保证同 seed 可复现。
2. 输出必须是 Python ``list[int]``，不是 torch.Tensor。
3. 必须支持非连续（transpose 得到）的 draft_probs / target_probs。
4. 本题无梯度（requires_grad=False），不需要构建 autograd 图。
5. 边界：u_i = 0 时若 p_target > 0 必须接受；u_i = 1 时（严格小于）必然拒绝；
   残差采样结果必须落在 {j : p_target[i,j] > p_draft[i,j]} 的支撑集内。
"""

from __future__ import annotations

import torch


def speculative_verify_step(
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
    uniform_rands: torch.Tensor,
    generator: torch.Generator | None = None,
) -> list[int]:
    """执行投机解码的单步 verify，返回本步最终接受的 token 列表。

    Args:
        draft_tokens: [K] int64，draft 模型猜出的 K 个 token。
        draft_probs: [K, V] float32/float16，draft 模型在每个位置的分布。
        target_probs: [K+1, V] float32/float16，大模型分布；第 K 行用于 bonus token。
        uniform_rands: [K] float32，接受判定随机数，取值 [0, 1)。
        generator: 残差重采样 / bonus 采样使用的 RNG。

    Returns:
        list[int]：全部接受时为 K+1 个（含 bonus）；首个拒绝发生在位置 i 时为 i+1 个。
    """
    raise NotImplementedError("T3-04: 请手写 speculative_verify_step")
