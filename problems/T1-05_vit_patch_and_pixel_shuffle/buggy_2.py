"""T1-05 · 静默 Bug 变体 2：2x2 Pixel Unshuffle 的网格轴写反。

patchify 部分完全正确，逐位等价于参考实现；唯一缺陷在 pixel unshuffle 的邻域
网格构造上 —— reshape 时把 token 网格的 H/W 两轴尺寸取反了：

    # 正确：[B, mh, s, mw, s, D]
    tokens.reshape(B, mh, s, mw, s, D)

    # 本文件：[B, mw, s, mh, s, D]
    tokens.reshape(B, mw, s, mh, s, D)

numel 守恒（mh*s*mw*s*D == N*D），所以 reshape / permute / 最终 reshape 全部合法：
输出 token 数 N/s² 正确、通道维 s²D 正确、反向传播也正常。当且仅当 token 网格
是正方形（H//P == W//P，例如 32x32 图像 + P=4 -> 8x8 网格）时两种写法逐元素等价；
非正方形网格（例如 H=8, W=16, P=4 -> 2x4 网格）下 2x2 邻域聚合范围被静默错位，
相邻 patch 的局部空间拓扑被破坏 —— 不报错、无告警。

根因：2x2 Pixel Unshuffle 的空间下采样网格行主序 / 列主序颠倒，只在
token 网格非正方形（且 s > 1）时暴露。
"""

from __future__ import annotations

import torch


def patchify_and_downsample(
    images: torch.Tensor,
    patch_size: int,
    proj_weight: torch.Tensor,
    scale_factor: int = 2,
) -> torch.Tensor:
    if images.dim() != 4:
        raise ValueError(f"images 必须是 [B, C, H, W] 四维张量，实际 shape={tuple(images.shape)}")
    if proj_weight.dim() != 2:
        raise ValueError(f"proj_weight 必须是 [D, C*P*P] 二维张量，实际 shape={tuple(proj_weight.shape)}")

    batch, channels, height, width = images.shape
    patch = int(patch_size)
    scale = int(scale_factor)
    if patch <= 0 or scale <= 0:
        raise ValueError("patch_size 与 scale_factor 必须为正整数")
    if height % patch or width % patch:
        raise ValueError(f"H={height}, W={width} 必须能被 patch_size={patch} 整除")

    grid_h, grid_w = height // patch, width // patch
    if scale > 1 and (grid_h % scale or grid_w % scale):
        raise ValueError(f"token 网格 {grid_h}x{grid_w} 必须能被 scale_factor={scale} 整除")
    if proj_weight.shape[1] != channels * patch * patch:
        raise ValueError(
            f"proj_weight.shape[1]={proj_weight.shape[1]} 必须等于 C*P*P={channels * patch * patch}"
        )
    out_dim = int(proj_weight.shape[0])

    patches = images.reshape(batch, channels, grid_h, patch, grid_w, patch)
    patches = patches.permute(0, 2, 4, 1, 3, 5)
    patches = patches.reshape(batch, grid_h * grid_w, channels * patch * patch)

    tokens = torch.matmul(patches.to(torch.float32), proj_weight.to(torch.float32).t())
    tokens = tokens.to(dtype=proj_weight.dtype)

    if scale == 1:
        return tokens

    merged_h, merged_w = grid_h // scale, grid_w // scale
    # BUG: 邻域网格的两个空间轴尺寸取反（行主序 / 列主序颠倒）。
    #      numel 守恒所以 reshape 合法，只在 token 网格非正方形时数值错误。
    neighbourhood = tokens.reshape(batch, merged_w, scale, merged_h, scale, out_dim)
    neighbourhood = neighbourhood.permute(0, 1, 3, 2, 4, 5)
    return neighbourhood.reshape(batch, merged_w * merged_h, scale * scale * out_dim)
