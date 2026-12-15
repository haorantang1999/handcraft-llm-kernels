"""T2-02 · 静默 Bug 变体 1：merge() 时增量权重漏乘 alpha/r 缩放因子。

训练期 forward 走的是正确的低秩分支（带 scaling），所以 loss、梯度、step 0 恒等性
全部正常；只有 merge() 之后基座权重只加了未缩放的低秩增量，导出模型输出偏离。
当 alpha == r（scaling == 1）时完全不可见，只有 alpha != r 时暴露 —— 而工业配置
几乎总是 alpha = 2r。不报错、不告警，只在"导出合并模型"那一刻静默掉精度。

根因：merge / unmerge 里用的是 ``lora_B @ lora_A``，漏掉了 ``* self.scaling``。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 8,
        alpha: float = 16.0,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)

        self.base = nn.Linear(self.in_features, self.out_features, bias=False)
        self.base.weight.requires_grad_(False)

        self.lora_A = nn.Parameter(torch.empty(self.r, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        self.merged = False

    def _delta_weight(self) -> torch.Tensor:
        # BUG: 漏乘 self.scaling（训练分支 forward 里是乘了的，所以训练完全正常）。
        return torch.matmul(self.lora_B, self.lora_A)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merged:
            return self.base(x)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return self.base(x) + lora_out

    def merge(self) -> None:
        if self.merged:
            return
        delta = self._delta_weight().to(self.base.weight.dtype)
        with torch.no_grad():
            self.base.weight.data.add_(delta)
        self.merged = True

    def unmerge(self) -> None:
        if not self.merged:
            return
        delta = self._delta_weight().to(self.base.weight.dtype)
        with torch.no_grad():
            self.base.weight.data.sub_(delta)
        self.merged = False
