"""T1-05 · 官方参考实现：ViT 纯张量 Patch Embedding + 端侧 2x2 Pixel Unshuffle 压缩器。

工业级设计要点
--------------
1. **纯 reshape + permute 切 patch**：不依赖任何卷积 / 内置像素重排算子。
   计算图只有一个 view（reshape 在非连续输入上会自动做一次连续化拷贝）和一次
   permute，行为在任何 PyTorch 版本 / 设备上都完全确定，便于端侧导出。
2. **展平顺序严格 row-major**：单块 patch 内部按 ``(c, p_h, p_w)`` 展平，
   与 ``nn.Linear(C*P*P, D)`` 的 ``[out, in]`` 权重排布一致，可以直接加载
   预训练投影矩阵（例如 InternVL 的 ``mlp1.0.weight``），不需要任何重排。
3. **混合精度安全**：patch 矩阵乘在 float32 中累加，计算结果再 cast 回
   ``proj_weight.dtype``，避免低精度下 588 维点积的累积误差，同时保持输出
   dtype 契约（与权重/输入一致）。
4. **2x2 Pixel Unshuffle** 把 (H//P, W//P) 的 token 网格按 s×s 邻域聚合并把
   邻域塞进通道维：邻域内的顺序严格 row-major
   ``[(2i,2j), (2i,2j+1), (2i+1,2j), (2i+1,2j+1)]``，
   与 ``nn.PixelUnshuffle`` / InternVL 官方实现完全对齐。

维度契约
--------
    images      [B, C, H, W]  (H % P == 0, W % P == 0)
    proj_weight [D, C*P*P]    (nn.Linear 的 [out_features, in_features] 排布)
    scale_factor s            (必须整除 H//P 与 W//P；s=1 时退化为不压缩)
    输出        [B, ((H//P)*(W//P))//(s*s), s*s*D]
"""

from __future__ import annotations

import torch


def patchify_and_downsample(
    images: torch.Tensor,
    patch_size: int,
    proj_weight: torch.Tensor,
    scale_factor: int = 2,
) -> torch.Tensor:
    """ViT patch embedding + s×s pixel unshuffle 空间压缩（纯 reshape/permute 实现）。

    参数
    ----
    images:      [B, C, H, W] 输入图像 batch。
    patch_size:  patch 边长 P，要求 H % P == 0 且 W % P == 0。
    proj_weight: [D, C*P*P] patch 线性投影权重（``y = patches @ proj_weight.T``）。
    scale_factor: s×s 邻域聚合因子，要求 (H//P) % s == 0 且 (W//P) % s == 0。

    返回
    ----
    [B, N_out, s*s*D]，其中 N_out = (H//P)*(W//P)//(s*s)，dtype 与 proj_weight 一致。
    """
    # ---------------- 输入契约校验（不合法直接抛 ValueError） ----------------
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
        raise ValueError(
            f"token 网格 {grid_h}x{grid_w} 必须能被 scale_factor={scale} 整除（pixel unshuffle 要求）"
        )
    if proj_weight.shape[1] != channels * patch * patch:
        raise ValueError(
            f"proj_weight.shape[1]={proj_weight.shape[1]} 必须等于 C*P*P={channels * patch * patch}"
        )
    out_dim = int(proj_weight.shape[0])

    # ---------------- 1) Patchify：严格 row-major 切块 ----------------
    # [B, C, H, W] -> [B, C, gh, P, gw, P]
    # 五个视角拆解：H = gh*P 拆成 (gh, P)，W = gw*P 拆成 (gw, P)。
    patches = images.reshape(batch, channels, grid_h, patch, grid_w, patch)
    # 把 (P, P) 挪到最后、channel 挪到 patch 内部维度之前：
    # -> [B, gh, gw, C, P, P]，于是 (C, P, P) 的展平顺序恰好是 row-major。
    patches = patches.permute(0, 2, 4, 1, 3, 5)
    patches = patches.reshape(batch, grid_h * grid_w, channels * patch * patch)

    # ---------------- 2) 线性投影（float32 累加，输出恢复原 dtype） ----------------
    tokens = torch.matmul(patches.to(torch.float32), proj_weight.to(torch.float32).t())
    tokens = tokens.to(dtype=proj_weight.dtype)

    if scale == 1:
        # 不做压缩，直接返回 [B, N, D]。
        return tokens

    # ---------------- 3) s×s Pixel Unshuffle：邻域内 row-major 合并 ----------------
    merged_h, merged_w = grid_h // scale, grid_w // scale
    # [B, mh, s, mw, s, D]：token (i, j) 位于 [i//s, i%s, j//s, j%s]
    neighbourhood = tokens.reshape(batch, merged_h, scale, merged_w, scale, out_dim)
    # 把邻域内两个空间轴挪到 channel 前面 -> [B, mh, mw, s, s, D]
    neighbourhood = neighbourhood.permute(0, 1, 3, 2, 4, 5)
    # reshape 的最后三维 (s, s, D) 做 row-major 展平就是要求的 4D 通道顺序。
    return neighbourhood.reshape(batch, merged_h * merged_w, scale * scale * out_dim)
