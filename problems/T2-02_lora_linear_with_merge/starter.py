"""T2-02 · LoRA 低秩适配线性层 —— 空白手撕模板。

请在完全不使用 AI 补全的情况下完成实现。只允许修改本文件。

维度契约
--------
    输入 x: [B, S, in_features]（也支持任意前导维 [*, in_features]）
    输出 y: [B, S, out_features]，dtype 与 x.dtype 严格一致

    模块必须暴露以下属性（判题探针会直接访问）：
        base     : nn.Linear(in_features, out_features, bias=False)，weight 必须冻结
        lora_A   : nn.Parameter，形状 [r, in_features]
        lora_B   : nn.Parameter，形状 [out_features, r]，必须全 0 初始化
        scaling  : Python float，等于 alpha / r
        merged   : bool 状态标志，记录当前是否已合并

数学契约
--------
    未合并前：y = base(x) + scaling · ( (x @ lora_A.T) @ lora_B.T )
    合并 merge()：W_base ← W_base + scaling · (lora_B @ lora_A)，之后 forward 只走 base 分支
    卸载 unmerge()：W_base ← W_base - scaling · (lora_B @ lora_A)，恢复到未合并状态

要求
----
1. 禁止 import / 调用 peft 及其等价封装，必须用 nn.Parameter 手写。
2. 基座权重 requires_grad 必须为 False；只有 lora_A / lora_B 参与梯度回传。
3. lora_B 必须初始化为全 0，保证 step=0 时模块输出与基座 Linear 完全一致。
4. merge() 必须幂等：已合并状态再次调用不得二次叠加权重。
5. merge 后 forward 输出与 merge 前在 1e-5 内一致；unmerge() 必须精确恢复原始权重。
6. 必须支持非连续（non-contiguous）输入张量。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """LoRA 低秩适配版 Linear（基座冻结 + 推理可合并/卸载）。"""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 8,
        alpha: float = 16.0,
    ) -> None:
        super().__init__()
        raise NotImplementedError("T2-02: 请手写 LoRALinear.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [*, in_features] -> y: [*, out_features]，dtype 与 x 一致。"""
        raise NotImplementedError("T2-02: 请手写 LoRALinear.forward")

    def merge(self) -> None:
        """把 scaling·(lora_B @ lora_A) 合并进 base.weight（幂等）。"""
        raise NotImplementedError("T2-02: 请手写 LoRALinear.merge")

    def unmerge(self) -> None:
        """把合并进去的低秩增量从 base.weight 中精确减去。"""
        raise NotImplementedError("T2-02: 请手写 LoRALinear.unmerge")
