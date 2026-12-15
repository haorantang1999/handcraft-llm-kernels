"""T2-02 · 静默 Bug 变体 2：merge() 缺少 self.merged 幂等保护。

merge() 直接 add_ 低秩增量并置 merged=True，但入口处没有 ``if self.merged: return``。
第一次 merge 正确；一旦框架/调用方因为重试、checkpoint 恢复、导出流程重复触发
而第二次调用 merge()，增量被叠加两次 → W0 + 2·scaling·B A。前向依旧不报错，
只是输出偏离；unmerge() 只减一次，权重再也回不到原始状态。

根因：merge() 漏掉了 ``if self.merged: return`` 这行幂等守卫。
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
        return torch.matmul(self.lora_B, self.lora_A) * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merged:
            return self.base(x)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return self.base(x) + lora_out

    def merge(self) -> None:
        # BUG: 没有 if self.merged: return —— 重复调用会把增量叠加多次。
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
