"""T1-05 · 静默 Bug 变体 1：patch 切分时 H/W 网格轴写反。

代码可以正常 import、可以跑完前向，形状 / dtype 契约全部合法（输出维度完全正确）；
唯一的错误是 patchify 的 reshape 把图像 H 轴与 W 轴拆解顺序写反了：

    # 正确：[B, C, H//P, P, W//P, P]
    images.reshape(B, C, H // P, P, W // P, P)

    # 本文件：[B, C, W//P, P, H//P, P]
    images.reshape(B, C, W // P, P, H // P, P)

因为 numel 守恒（(W//P)*P*(H//P)*P == H*W），reshape 永远不会报错，输出 N 个
token、每个 token 的维度也都正确。当且仅当 **H == W** 时两种切分逐元素等价；
一旦图像非正方形（例如 H=24, W=40），token 的空间邻接关系就被静默打乱，
patch 投影矩阵看到的纹理顺序与真实图像不一致 —— 不报错、无告警、梯度照常回传。

根因：reshape 的 H/W 轴顺序写反（等价于把 [H//P, P, W//P, P] 中 P 与 W//P
的顺序对调），只在 H != W 时暴露。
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

    # BUG: H 轴与 W 轴在切分时写反。numel 守恒所以 reshape 完全合法，
    #      但 patch 的内容顺序只在 H == W 时才与 row-major 语义一致。
    patches = images.reshape(batch, channels, grid_w, patch, grid_h, patch)
    patches = patches.permute(0, 2, 4, 1, 3, 5)
    patches = patches.reshape(batch, grid_h * grid_w, channels * patch * patch)

    tokens = torch.matmul(patches.to(torch.float32), proj_weight.to(torch.float32).t())
    tokens = tokens.to(dtype=proj_weight.dtype)

    if scale == 1:
        return tokens

    merged_h, merged_w = grid_h // scale, grid_w // scale
    neighbourhood = tokens.reshape(batch, merged_h, scale, merged_w, scale, out_dim)
    neighbourhood = neighbourhood.permute(0, 1, 3, 2, 4, 5)
    return neighbourhood.reshape(batch, merged_h * merged_w, scale * scale * out_dim)
