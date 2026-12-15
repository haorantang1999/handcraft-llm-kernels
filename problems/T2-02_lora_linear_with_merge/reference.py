"""T2-02 · 官方参考实现：LoRA 低秩适配线性层（含推理期无损合并 / 卸载）。

设计要点（工业级）：
1. 基座 nn.Linear(bias=False) 的 weight.requires_grad_(False) —— 冻死预训练权重，
   优化器状态与梯度显存只花在低秩分支上。
2. lora_B 全 0、lora_A 用 kaiming 随机初始化：step 0 时 delta = 0，
   模块输出与预训练基座逐位相同，SFT/RLHF 起步不破坏基座能力。
3. scaling = alpha / r，把"改秩 r"和"改有效步长"解耦。
4. forward 用 F.linear 两次（[*, in] -> [*, r] -> [*, out]）实现低秩分支，
   merged 状态下直接走 base，避免合并后重复加增量。
5. merge / unmerge 都在 no_grad 里原地改 weight.data，且用 self.merged 做幂等保护：
   重复 merge 不得二次叠加、重复 unmerge 不得多减。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """``y = x W0^T + (alpha/r)·((x A^T) B^T)``，支持 merge / unmerge。"""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 8,
        alpha: float = 16.0,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("in_features / out_features must be positive")
        if r <= 0:
            raise ValueError("rank r must be positive")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)

        # 1) 冻结的预训练基座（无 bias，与 nn.Linear 的 [out, in] weight 布局一致）
        self.base = nn.Linear(self.in_features, self.out_features, bias=False)
        self.base.weight.requires_grad_(False)

        # 2) 低秩分支：A 随机、B 全 0（step 0 增量恒为 0）
        self.lora_A = nn.Parameter(torch.empty(self.r, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        # 3) 合并状态标志（幂等保护的核心）
        self.merged = False

    # ------------------------------------------------------------------
    def _delta_weight(self) -> torch.Tensor:
        """scaling · (lora_B @ lora_A)，形状与 nn.Linear.weight 相同 [out, in]。"""
        return torch.matmul(self.lora_B, self.lora_A) * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merged:
            # 增量已经折叠进 base.weight，绝不能再加一遍。
            return self.base(x)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return self.base(x) + lora_out

    # ------------------------------------------------------------------
    def merge(self) -> None:
        if self.merged:
            return  # 幂等：重复调用不产生任何副作用
        delta = self._delta_weight().to(self.base.weight.dtype)
        with torch.no_grad():
            self.base.weight.data.add_(delta)
        self.merged = True

    def unmerge(self) -> None:
        if not self.merged:
            return  # 未合并时是 no-op
        delta = self._delta_weight().to(self.base.weight.dtype)
        with torch.no_grad():
            self.base.weight.data.sub_(delta)
        self.merged = False
