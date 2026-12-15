"""T1-05 · ViT 纯张量 Patch Embedding 与端侧 4x Pixel Shuffle 视觉压缩器 —— 空白手撕模板。

请在完全不使用 AI 补全的情况下完成实现。只允许修改本文件。

维度契约
--------
    输入 images:       [B, C, H, W]   (H 必须能被 patch_size 整除，W 同理)
    输入 proj_weight:  [D, C*P*P]     (nn.Linear 的 [out_features, in_features] 排布)
    输入 patch_size:   P
    输入 scale_factor: s（(H//P) 与 (W//P) 必须都能被 s 整除；s=1 表示不压缩）

    输出:              [B, N_out, s*s*D]，N_out = ((H//P)*(W//P)) // (s*s)
    输出 dtype 与 proj_weight.dtype 严格一致。

    内部语义（必须逐位对齐）:
        1) patches[b, i, j] = images[b, :, i*P:(i+1)*P, j*P:(j+1)*P] 按 (c, p_h, p_w)
           row-major 展平成 C*P*P 维；token 网格 (i, j) 本身也按 row-major 顺序排列。
        2) tokens = patches @ proj_weight.T                        -> [B, N, D]
        3) 若 s > 1，则把 token 网格按 s×s 邻域聚合成一个 4D 通道的 token：
           y[b, i, j] = concat( tokens[b, s*i+0, s*j+0], tokens[b, s*i+0, s*j+1],
                                tokens[b, s*i+1, s*j+0], tokens[b, s*i+1, s*j+1] )
           输出 token 网格形状为 (H//P)//s × (W//P)//s，通道维 = s*s*D。

要求
----
1. 禁止使用 nn.Conv2d / nn.PixelUnshuffle / F.pixel_unshuffle / einops：
   必须纯靠 reshape + permute 手写切块与邻域合并。
2. 必须支持非正方形图像（H != W），patch 网格必须按 (H//P, W//P) 正确切分。
3. 必须支持非连续（transpose 后）输入张量。
4. 必须可反向传播：输出对 images 与 proj_weight 都要有有限梯度。
"""

from __future__ import annotations

import torch


def patchify_and_downsample(
    images: torch.Tensor,
    patch_size: int,
    proj_weight: torch.Tensor,
    scale_factor: int = 2,
) -> torch.Tensor:
    """ViT patch embedding + s×s pixel unshuffle 空间压缩（纯 reshape/permute）。"""
    raise NotImplementedError("T1-05: 请手写 patchify_and_downsample")
