# T1-05 · ViT 纯张量 Patch Embedding 与端侧 VLM 4x Pixel Shuffle 视觉压缩器 · 教学讲义

> 难度 Medium / 限时 25 min / 考点 `vit`、`patch-embedding`、`pixel-shuffle`、`vision-token-compression`、`reshape-permute` / 对应场景：LLaVA、InternVL、Qwen-VL、SmolVLM 等 VLM 的视觉前端——把 `[B, C, H, W]` 图像变成可送进 LLM 的视觉 token，并在端侧把 token 数压掉 75%。

## 0. 学习目标

- 能用 `reshape + permute + reshape` 手写 ViT patchify，保证单块 patch 的展平顺序严格为 `(c, p_h, p_w)` row-major，并能证明它与 `nn.Conv2d(kernel_size=P, stride=P)` 在权重 reshape 后逐元素等价。
- 能在非正方形图像（如 $H=24, W=40, P=4$）下正确按 `(H//P, W//P)` 切分与合并，绝不交换 H/W 轴；能解释为什么 H/W 写反时 `reshape` 不会报错。
- 能推导 2×2 Pixel Unshuffle 的元素守恒 $N\cdot D=(N/4)\cdot(4D)$、邻域顺序 `[(2i,2j),(2i,2j+1),(2i+1,2j),(2i+1,2j+1)]`，以及 `scale_factor=1` 的退化行为。
- 能定位 `patchify` 轴写反与 `unshuffle` 网格轴写反两类静默 bug，说出它们各自在什么形状下“看起来完全正常”。

## 1. 题目在考什么

### 考点定位

这道题考的是**纯张量数据重排**的功力，而不是卷积 API 的记忆：

1. **ViT 的第一步**：Patch Embedding 把图像切成 $N=(H/P)(W/P)$ 个 patch，每个 patch 展平成 $C\cdot P\cdot P$ 维再做线性投影。面试官会追问展平顺序（channel 在最外层还是最内层？）、`Conv2d` 权重怎么 `reshape` 才能对上、以及 `permute` 之后的张量是否连续。
2. **VLM 的视觉 token 压缩**：LLM 侧的注意力与 KV Cache 都与视觉 token 数成正比。端侧 VLM 常用 2×2 邻域把 4 个 $D$ 维 token 拼成 1 个 $4D$ 维 token（token 数 ÷4、通道 ×4），这一步是**无参数、无损、可逆**的纯重排，却直接决定首 token 延迟和显存。
3. **“静默”的来源**：reshape 只检查元素总数，不检查语义。把 `grid_h` 与 `grid_w` 对调后 `(W//P)·P·(H//P)·P == H·W` 恒成立，形状、dtype、有限性全部合法，只有 $H\neq W$（或 token 网格非正方形）时才在数值上暴露。这类 bug 最能体现“能否用一对非正方形输入自测”的工程直觉。

### 与真实系统的对应

- **ViT（Dosovitskiy et al., 2020）**：原始实现用 `Conv2d(C, D, kernel_size=P, stride=P)` 做 patch embedding；本题把它拆成“显式 patchify + `nn.Linear(C*P*P, D)`”，数学上等价。两者权重排布的关系见第 2.2 节。
- **InternVL / InternVL 1.5**：视觉塔输出 $32\times32=1024$ 个 token，用 pixel shuffle（实际是 space-to-depth，即 PyTorch 的 `nn.PixelUnshuffle` 方向）压到 $16\times16=256$ 个 token，再经 MLP projector 映射到 LLM 维度。国内论文里常把这一步统称 “pixel shuffle”，读代码时要看它到底是往下采样（unshuffle）还是上采样（shuffle）。
- **Qwen2-VL / SmolVLM**：Qwen2-VL 用 2×2 patch merge（相邻 4 个 token 经 MLP 合并）压缩视觉 token；SmolVLM 使用 pixel shuffle 把 token 数降到四分之一，方便端侧部署。
- **LLaVA-1.5**：视觉塔（CLIP ViT-L/14）输出 576 个 1024 维 token，经 2 层 MLP projector 投到 LLM 维度；它**不压缩** token 数，所以长上下文/多图时 KV Cache 压力大——这正是 pixel unshuffle 的动机。
- **端侧 NPU**：`reshape/permute` 可被编译器映射成 DMA + 一次 GEMM，而 `Conv2d` 往往先 im2col 再 GEMM，多一份中间缓冲与 kernel launch；本题禁止 `nn.Conv2d / nn.PixelUnshuffle / F.pixel_unshuffle / einops`，正是为了考察“能否写出可被融合、行为确定的重排”。

### 在 24 题体系中的位置

- **前置**：T1-01（RMSNorm/SwiGLU，Transformer block 基础）、T1-02（2D 动态分辨率视觉 RoPE，视觉 token 网格上的位置编码）、T1-03（注意力，视觉塔内部）。
- **后续**：T1-06（多模态 projector / cross-attention：直接消费本题输出的 `[B, N, 4D]` 视觉 token）、T2-01（多轮 SFT：图像 patch 位置的 labels 置 `-100`）。
- **关联**：T0-04（动态组批与 collator，处理变分辨率图像与 padding）、T3-02/T3-03（对 patch 投影权重做 W8A8 / W4A16 量化，端侧部署的下一个瓶颈）、T4 系列（Triton 融合 kernel）。

## 2. 数学推导

### 2.1 Patchify：索引、shape 与 row-major 展平

设图像 $X\in\mathbb{R}^{B\times C\times H\times W}$，$g_h=H/P$，$g_w=W/P$，则 $N=g_h g_w$。第 $(i,j)$ 个 patch（$0\le i<g_h$，$0\le j<g_w$）为

$$
\text{patch}_{b,i,j}[c,p_h,p_w]=X[b,c,iP+p_h,jP+p_w],\qquad c\in[0,C),\ p_h,p_w\in[0,P).
$$

题目要求把单个 patch 按 $(c,p_h,p_w)$ 展平成 $C P^2$ 维向量，即

$$
\text{flat}_{b,i,j}[(cP+p_h)P+p_w]=\text{patch}_{b,i,j}[c,p_h,p_w],
$$

也就是 **channel 是最高位、patch 内先行走后列**。这恰好与 `nn.Linear(C*P*P, D)` 的输入排布一致，也与 `Conv2d` 权重 `[D, C, P, P]` 展平成 `[D, C*P*P]` 后的顺序一致。

用张量操作表达：

$$
[B,C,H,W]\xrightarrow{\text{reshape}}[B,C,g_h,P,g_w,P]
\xrightarrow{\text{permute}(0,2,4,1,3,5)}[B,g_h,g_w,C,P,P]
\xrightarrow{\text{reshape}}[B,N,CP^2].
$$

- 第一步 reshape 只把 $H$ 拆成 $(g_h,P)$、$W$ 拆成 $(g_w,P)$，**不移动数据**，所以 `[b,c,i,p_h,j,p_w]` 正好对应 $X[b,c,iP+p_h,jP+p_w]$。
- 第二步 permute 把 `(C,P,P)` 放到最后、把 `(g_h,g_w)` 提到前面；此时 `[b,i,j,c,p_h,p_w]` 最后三维按 row-major 展平就是 $(c,p_h,p_w)$ 顺序。
- 第三步 reshape 把最后三维合并成 $CP^2$，同时把 `(g_h,g_w)` 合并成 $N$，且 token 顺序是 `(i,j)` row-major：$(0,0),(0,1),\dots,(0,g_w-1),(1,0),\dots$。

### 2.2 与 `Conv2d` 的等价性证明

记卷积权重 $W_{conv}\in\mathbb{R}^{D\times C\times P\times P}$，`stride=P` 时输出位置 $(i,j)$：

$$
Y[b,i,j,d]=\sum_{c=0}^{C-1}\sum_{p_h=0}^{P-1}\sum_{p_w=0}^{P-1}W_{conv}[d,c,p_h,p_w]\cdot X[b,c,iP+p_h,jP+p_w].
$$

把 $W_{conv}$ reshape 成 $W_{lin}\in\mathbb{R}^{D\times CP^2}$、$W_{lin}[d,(cP+p_h)P+p_w]=W_{conv}[d,c,p_h,p_w]$，则上式就是

$$
Y[b,i,j,d]=\sum_{k=0}^{CP^2-1}W_{lin}[d,k]\cdot\text{flat}_{b,i,j}[k]
=\big(\text{flat}_{b,i,j}\,W_{lin}^\top\big)[d].
$$

与本题的 `tokens = patches @ proj_weight.T` 完全一致。所以 `nn.Linear` 的权重可以直接从 `Conv2d` 权重 reshape 过来（InternVL 的 `mlp1.0.weight` 就是这种 `[D, C*P*P]` 排布），不需要任何通道重排。

### 2.3 2×2 Pixel Unshuffle：元素守恒与邻域顺序

对 tokens 网格 $[B,g_h,g_w,D]$，取 $s=2$（记 $m_h=g_h/2$，$m_w=g_w/2$）。输出 token $(i,j)$（$0\le i<m_h$，$0\le j<m_w$）定义为

$$
Y[b,i,j,(a\cdot s+b)\cdot D + d] = \text{tokens}[b,\,s i+a,\,s j+b,\,d],
\qquad a,b\in\{0,1\},\ d\in[0,D),
$$

即通道块顺序为 $(a,b)=(0,0),(0,1),(1,0),(1,1)$，对应空间位置 $(2i,2j),(2i,2j+1),(2i+1,2j),(2i+1,2j+1)$——四邻域先行走后列。

- **元素守恒**：输入 $N\cdot D=g_h g_w D=(m_h s)(m_w s)D=m_h m_w s^2 D=N_{out}\cdot s^2 D$，是双射，无损可逆。
- **token 数**：$N_{out}=N/s^2$；$s=2$ 时减少 75%，通道维变成 $4D$。
- **输出网格**：$(m_h,m_w)$ 按 row-major 排成 $N_{out}$ 个 token。
- **索引映射**：输入 token 的二维坐标 $(r,q)$ 满足 $r=si+a\Rightarrow i=\lfloor r/s\rfloor,\ a=r\bmod s$，$q=sj+b\Rightarrow j=\lfloor q/s\rfloor,\ b=q\bmod s$。因此 `tokens.reshape(B, m_h, s, m_w, s, D)` 正好把 $(r,q)$ 拆成 $(i,a,j,b)$。

### 2.4 手算例子 1：4×6 图像、P=2 的 patchify

取 $B=1,C=1,H=4,W=6,P=2$，图像值为

$$
X[0,0]=\begin{bmatrix}1&2&3&4&5&6\\7&8&9&10&11&12\\13&14&15&16&17&18\\19&20&21&22&23&24\end{bmatrix}.
$$

$g_h=2,g_w=3$，6 个 token row-major 为 $(0,0),(0,1),(0,2),(1,0),(1,1),(1,2)$。用单位投影权重（$D=4$）可逐元素核对：

| token | 位置 | patch | 展平结果 |
|---|---|---|---|
| 0 | (0,0) | 行 0..1、列 0..1 | `[1, 2, 7, 8]` |
| 1 | (0,1) | 行 0..1、列 2..3 | `[3, 4, 9, 10]` |
| 2 | (0,2) | 行 0..1、列 4..5 | `[5, 6, 11, 12]` |
| 3 | (1,0) | 行 2..3、列 0..1 | `[13, 14, 19, 20]` |
| 4 | (1,1) | 行 2..3、列 2..3 | `[15, 16, 21, 22]` |
| 5 | (1,2) | 行 2..3、列 4..5 | `[17, 18, 23, 24]` |

`buggy_1` 把 reshape 写成 `(B,C,g_w,P,g_h,P)`，同一张图得到的是 `[1,2,5,6], [3,4,7,8], [9,10,13,14], [11,12,15,16], [17,18,21,22], [19,20,23,24]`：例如 token 0 把第 0 行的列 0..1 与列 4..5 拼在一起，2×2 邻域被彻底打乱。注意 token 数仍是 6、每 token 仍是 4 维、shape 仍合法。

### 2.5 手算例子 2：2×4 token 网格的 unshuffle

设 $g_h=2,g_w=4,s=2$，输入 8 个 token 排成

$$
\begin{bmatrix}t_0&t_1&t_2&t_3\\t_4&t_5&t_6&t_7\end{bmatrix}.
$$

输出网格 $(1,2)$：第 0 个输出 token 合并 $2\times2$ 邻域 $\{(0,0),(0,1),(1,0),(1,1)\}$，顺序为 $(2i+a,2j+b)$：

$$
Y_0=\operatorname{concat}(t_0,t_1,t_4,t_5),\qquad
Y_1=\operatorname{concat}(t_2,t_3,t_6,t_7).
$$

`buggy_2` 把合并网格写成 `(B,m_w,s,m_h,s,D)`，实测得到 $Y_0=[t_0,t_1,t_2,t_3]$、$Y_1=[t_4,t_5,t_6,t_7]$——把 8 个 token 顺序切成两半，而不是按 2×2 邻域合并。两者输出 shape 都是 `[1,2,4D]`、元素总数都是 8，形状层面完全看不出差别。

### 2.6 Roofline 与端侧带宽核算

以 InternVL 经典配置 $P=14,C=3,H=W=448,D=4096$、FP16 为例：

- $N=32\times32=1024$，$CP^2=3\times14\times14=588$；
- 投影 FLOPs $=2\cdot N\cdot CP^2\cdot D=2\times1024\times588\times4096\approx4.93$ GFLOP；
- 访存：图像 $3\times448\times448\times2\text{B}=1.20$ MB；权重 $4096\times588\times2\text{B}=4.82$ MB；patch 缓冲 $1024\times588\times2\text{B}=1.20$ MB（若保留 FP32 副本则 $2.41$ MB）；输出 $256\times16384\times2\text{B}=8.39$ MB。按全 FP16 缓冲合计约 $15.6$ MB，算术强度约 $4.93\times10^9/15.6\times10^6\approx316$ FLOP/Byte；若按 FP32 patch 缓冲计（$16.8$ MB）约 293 FLOP/Byte。
- A100 的 FP16 脊点约 $312/2.0\approx156$ FLOP/Byte，因此 patch 投影在 GPU 上是 Compute-bound；手机 NPU 约 $10$ TOPS / $50$ GB/s（脊点 200 FLOP/Byte），正好落在拐点附近，属于“算力与带宽都不宽裕”的关键路径。
- 2×2 Pixel Unshuffle 是 **0 FLOP 纯数据搬移**：读 8.39 MB + 写 8.39 MB = 16.78 MB；在 2 TB/s HBM 上约 $8.4\ \mu\text{s}$，在 50 GB/s LPDDR 上约 $336\ \mu\text{s}$。端侧 VLM 首 token 延迟里，真实耗时往往就花在这类“纯访存重排 + 投影”上，因此必须融合进 NPU 的 DMA + GEMM 流水线。

**视觉 token 压缩的 LLM 侧收益**（$32$ 层、$H_{kv}=8$、$D_h=128$、FP16）：每 token 每层 KV $=2\times8\times128\times2\text{B}=4$ KiB，全 32 层每 token 128 KiB；1024 token 需 $128$ MiB，压成 256 token 后只需 $32$ MiB，单图省 $96$ MiB（正好 75%）。注意力矩阵元素数从 $1024^2=1{,}048{,}576$ 降到 $256^2=65{,}536$（1/16）。注：`meta.yaml` 的 `defense_qa` 把该值写成 “131.1MB / 32.8MB / 省 98.3MB”，那是把 KiB 当 MB 的混用；按二进制应为 128 MiB / 32 MiB，按十进制为 134.2 MB / 33.6 MB。

## 3. 维度推演

### 3.1 输入输出契约（与 `meta.yaml` 的 `io_contract` 一致）

| 名称 | shape | dtype | 约束 |
|---|---|---|---|
| `images` | `[B, C, H, W]` | float32 / float16 / bfloat16 | 要求 `H % P == 0` 且 `W % P == 0`；支持 $H\neq W$ 与非连续（transpose 后） |
| `patch_size` | 标量 $P$ | int | 正整数；`H//P` 与 `W//P` 必须能被 `scale_factor` 整除 |
| `proj_weight` | `[D, C*P*P]` | 与 `images` 一致 | `nn.Linear` 的 `[out, in]` 排布；`token = patches @ proj_weight.T` |
| `scale_factor` | 标量 $s$，默认 2 | int | 正整数；$s=1$ 退化为 `[B,N,D]` |
| 输出 `y` | `[B, (H//P)*(W//P)//(s*s), s*s*D]` | **与 `proj_weight.dtype` 严格一致** | $s=2$ 时 token 数减少 75%、通道 ×4 |

注意输出 dtype 跟随 `proj_weight`（参考实现先 `patches.float() @ proj_weight.float().t()`，再 `.to(proj_weight.dtype)`）；`images` 与 `proj_weight` 在测试中 dtype 相同，但写实现时按契约以 `proj_weight.dtype` 为准。`D` 由 `proj_weight.shape[0]` 给出，不在函数参数里。

### 3.2 五个测试用例的 shape 推演

| case | `B,C,H,W` | `P` | `s` | `D` | `C*P*P` | token 网格 | `N_out` | 输出 shape |
|---|---|---|---|---|---|---|---|---|
| `normal_aligned` | 2,3,32,32 | 4 | 2 | 24 | 48 | 8×8=64 | 4×4=16 | `[2, 16, 96]` |
| `prime_shape` | 1,3,24,40 | 4 | 1 | 16 | 48 | 6×10=60 | 60 | `[1, 60, 16]` |
| `degenerate_scale2_rect` | 1,1,8,16 | 4 | 2 | 12 | 16 | 2×4=8 | 1×2=2 | `[1, 2, 48]` |
| `degenerate_zero_input` | 1,1,8,8 | 4 | 2 | 12 | 16 | 2×2=4 | 1×1=1 | `[1, 1, 48]` |
| `noncontiguous_view` | 2,2,16,24 | 4 | 2 | 12 | 32 | 4×6=24 | 2×3=6 | `[2, 6, 48]` |

### 3.3 中间张量：`normal_aligned`（`B=2,C=3,H=W=32,P=4,s=2,D=24`）

| 步骤 | 表达式 | shape | 布局说明 |
|---|---|---|---|
| 输入 | `images` | `[2, 3, 32, 32]` | 连续 |
| 切块 | `reshape(2,3,8,4,8,4)` | `[2, 3, 8, 4, 8, 4]` | 把 H 拆 `(8,4)`、W 拆 `(8,4)`，不改数据顺序 |
| 重排 | `permute(0,2,4,1,3,5)` | `[2, 8, 8, 3, 4, 4]` | 非连续视图 |
| patch 矩阵 | `reshape(2, 64, 48)` | `[2, 64, 48]` | 一次连续化拷贝，`(C,P,P)` row-major |
| 投影 | `patches32 @ proj_weight32.T`，`proj_weight` 为 `[24,48]` | `[2, 64, 24]` | FP32 累加，再 cast 到 `proj_weight.dtype` |
| 展开邻域 | `reshape(2, 4, 2, 4, 2, 24)` | `[2, 4, 2, 4, 2, 24]` | `(m_h,s,m_w,s,D)` |
| 邻域重排 | `permute(0,1,3,2,4,5)` | `[2, 4, 4, 2, 2, 24]` | `(B,m_h,m_w,s,s,D)` |
| 输出 | `reshape(2, 16, 96)` | `[2, 16, 96]` | 最后三维 `(s,s,D)` row-major 展平 |

### 3.4 非正方形与质数尺寸

- **`prime_shape`（H=24, W=40, P=4, s=1）**：$g_h=6$、$g_w=10$，网格 6×10。因为 $s=1$，切完 patch 直接返回 `[1, 60, 16]`；`reshape(B,C,6,4,10,4)` 中两个空间轴尺寸不同（6 vs 10），任何把 H/W 对调的写法都会立刻错位，而 shape 仍是 `[1,60,16]`。
- **`degenerate_scale2_rect`（H=8, W=16, P=4, s=2）**：$g_h=2$、$g_w=4$，$m_h=1$、$m_w=2$。这是检验 unshuffle 邻域顺序的最小非正方形网格（2×4），`buggy_2` 在此暴露。
- **`degenerate_zero_input`**：全 0 图像，输出必须全 0 且有限；该路径只有 reshape/permute/矩阵乘，没有除法或归一化，自然不会产生 NaN。
- **`noncontiguous_view`（H=16, W=24）**：`_build_images` 先造 `[B,C,W,H]` 再 `transpose(2,3)`，逻辑 `[B,C,H,W]` 但内存按 `(B,C,W,H)` 排；4×6 网格经 2×2 合并成 2×3。

### 3.5 连续性与 `.contiguous()`

- `permute` 只改 stride，不改数据；`patches.permute(0,2,4,1,3,5)` 后张量非连续。
- 参考实现紧接着用 `reshape(batch, grid_h*grid_w, C*P*P)`：`reshape` 在非连续输入上会自动复制成连续布局，因此不需要显式 `.contiguous()`；但**不能用 `.view()`**（会报 stride 不兼容）。如果要写出显式语义或准备导出/融合，写成 `.permute(...).contiguous().reshape(...)` 更清晰，代价是一次显式拷贝（正是 `reshape` 内部那次）。
- 输入非连续时，第一步 `images.reshape(...)` 会自动做连续化拷贝；之后所有步骤都在连续张量上进行。测试 `test_noncontiguous_input_matches_contiguous` 核对非连续与连续输入逐位一致。
- 第二步 `tokens.reshape(B,m_h,s,m_w,s,D)` 时 `tokens` 是 matmul 输出、连续；`permute` 后非连续，最后 `reshape` 再次自动连续化。整个实现只有两次必要的连续化拷贝，没有多余的 `.contiguous()`。

## 4. 参考实现逐段精讲

### 4.1 输入契约校验

```python
if images.dim() != 4: raise ValueError(...)
if proj_weight.dim() != 2: raise ValueError(...)
batch, channels, height, width = images.shape
patch, scale = int(patch_size), int(scale_factor)
if patch <= 0 or scale <= 0: raise ValueError(...)
if height % patch or width % patch: raise ValueError(...)
grid_h, grid_w = height // patch, width // patch
if scale > 1 and (grid_h % scale or grid_w % scale): raise ValueError(...)
if proj_weight.shape[1] != channels * patch * patch: raise ValueError(...)
out_dim = int(proj_weight.shape[0])
```

这一段把“形状契约”显式化：`H/W` 必须被 `P` 整除；`s>1` 时网格必须被 `s` 整除（`s=1` 不要求）；`proj_weight` 的输入维必须等于 `C*P*P`；`D` 由 `proj_weight.shape[0]` 决定。这些校验在面试里是加分项：把非法输入挡在门口，比让 reshape 在远处抛一句难以理解的错误好得多。

### 4.2 Patchify 三行

```python
patches = images.reshape(batch, channels, grid_h, patch, grid_w, patch)
patches = patches.permute(0, 2, 4, 1, 3, 5)
patches = patches.reshape(batch, grid_h * grid_w, channels * patch * patch)
```

- 第一行：把 $H$ 拆成 `(grid_h, patch)`、$W$ 拆成 `(grid_w, patch)`；因为 $H=grid_h\cdot P$，这是纯视图语义（对非连续输入会先连续化）。
- 第二行：`permute(0,2,4,1,3,5)` 把 `(B, C, gh, P, gw, P)` 变成 `(B, gh, gw, C, P, P)`。目标索引 `[b, i, j, c, ph, pw]` 对应源索引 `[b, c, i, ph, j, pw]`，也就是 `X[b, c, i*P+ph, j*P+pw]`。
- 第三行：`(gh,gw)` 合并为 $N$（row-major），`(C,P,P)` 合并为 $CP^2$（row-major，即 `(c*P+ph)*P+pw`）。

换一种写法：`images.unfold(2, P, P).unfold(3, P, P)` 会得到 `[B,C,gh,gw,P,P]`，再 `permute(0,2,3,1,4,5)` 后展平，结果相同；但 `unfold` 的实现与内存行为依赖框架，本题直接用 reshape/permute 更贴近“纯张量重排”的考点。

### 4.3 投影与 dtype 还原

```python
tokens = torch.matmul(patches.to(torch.float32), proj_weight.to(torch.float32).t())
tokens = tokens.to(dtype=proj_weight.dtype)
```

- `proj_weight` 是 `[D, CP^2]`，`patches` 是 `[B,N,CP^2]`，所以需要 `.t()` 得到 `[CP^2, D]`；`matmul` 结果的最后一维是 $D$。
- 计算在 float32 中做：$CP^2=588$ 维点积在 FP16 下累积误差明显；转 FP32 累加后再 cast 回 `proj_weight.dtype`，既保住精度又守住输出 dtype 契约。
- 这里 `.to(float32)` 会为 `patches` 和 `proj_weight` 各产生一份 FP32 副本，因此严格 roofline 还要把这两份临时副本算进去；`meta.yaml` 的硬件估算按“理想融合”只算了输入/输出/权重各一份，属于常见简化。

### 4.4 `s=1` 提前返回

```python
if scale == 1:
    return tokens
```

`scale==1` 时不做任何邻域合并，直接返回 `[B,N,D]`；这对应 `prime_shape` 用例。注意不是返回 `[B,N,D]` 再 reshape 成 `[B,N,1*D]`，虽然形状相同，但提前返回更清晰，也避免 `merged_h=grid_h` 时多做一次 permute/reshape。

### 4.5 2×2 Pixel Unshuffle 三行

```python
merged_h, merged_w = grid_h // scale, grid_w // scale
neighbourhood = tokens.reshape(batch, merged_h, scale, merged_w, scale, out_dim)
neighbourhood = neighbourhood.permute(0, 1, 3, 2, 4, 5)
return neighbourhood.reshape(batch, merged_h * merged_w, scale * scale * out_dim)
```

- 第一行：把输入 token 的二维坐标 $(r,q)$ 拆成 $(i,a,j,b)$，其中 $r=i\cdot s+a$、$q=j\cdot s+b$，即 `[B, m_h, s, m_w, s, D]`；`[b, i, a, j, b_, d]` 对应 `tokens[b, i*s+a, j*s+b_, d]`。
- 第二行：`permute(0,1,3,2,4,5)` 得到 `[B, m_h, m_w, s, s, D]`，此时 `[b,i,j,a,b_,d]` 就是空间位置 $(s i+a, s j+b)$ 的第 $d$ 维。
- 第三行：最后三维 `(s,s,D)` 按 row-major 展平，通道块顺序为 $(a,b)=(0,0),(0,1),(1,0),(1,1)$；`(m_h,m_w)` 合并成 $N_{out}$（row-major）。

### 4.6 不变量与检查点

1. **元素守恒**：`tokens.numel() == y.numel()`（$N\cdot D=N_{out}\cdot s^2 D$）；对 `normal_aligned`，$64\times24=1536=16\times96$；对 `degenerate_scale2_rect`，$8\times12=96=2\times48$。
2. **s=1 退化**：输出 `[B,N,D]`，且与 `scale=1` 的 tokens 完全相同。
3. **patch 取值不变量**：对任意 `b,i,j`，`patches[b, i*g_w+j, (c*P+ph)*P+pw] == images[b,c,i*P+ph,j*P+pw]`；`test_patchify_matches_manual_loops` 用 $H=4,W=6$、单位权重逐元素核对。
4. **邻域顺序不变量**：对 2×4 网格，输出 token 0 必须等于 `[t(0,0),t(0,1),t(1,0),t(1,1)]`（每项是 $D$ 维）；`test_pixel_unshuffle_merge_is_row_major` 用手写循环核对。
5. **零输入**：全 0 图像输出全 0，无 NaN（`test_zero_input_returns_zero`）。
6. **梯度**：`images` 与 `proj_weight` 都必须是叶子且收到有限、非零梯度（`test_gradients_flow_to_images_and_proj_weight`）；reshape/permute 的拷贝分别在反向中对应 scatter/gather，autograd 能正确处理。
7. **dtype**：输出 dtype 等于 `proj_weight.dtype`（`test_output_shape_and_dtype_contract` 测了 float32 与 bfloat16）。

## 5. 静默 Bug 复盘

### 5.1 变体 1：patch 切分的 H/W 网格轴写反

- **注入的根因**：`buggy_1.py` 把 patchify 的 reshape 写成 `images.reshape(batch, channels, grid_w, patch, grid_h, patch)`，把原本 `(gh, P, gw, P)` 的拆解顺序对调成 `(gw, P, gh, P)`。因为 $(g_w P)(g_h P)=H W$，numel 守恒，reshape/permute/后续 reshape 全程合法，输出 token 数 $N$、每个 token 的维度 $CP^2$、最终输出 shape 与 dtype 全部正确。
- **为什么静默**：两种切分只有在 $g_h=g_w$（即 $H=W$，正方形图像且 $P$ 相同）时逐元素等价。测试中 `normal_aligned`（32×32）与 `degenerate_zero_input`（8×8）都是正方形，`buggy_1` 完全通过；一旦非正方形（`prime_shape` 24×40、`degenerate_scale2_rect` 8×16、`noncontiguous_view` 16×24），patch 里混入的是错位的像素，投影后空间邻接关系被打乱，但无异常、无 NaN、梯度照常回传。
- **最小修复**：把 `grid_w` 与 `grid_h` 换回正确位置：`images.reshape(batch, channels, grid_h, patch, grid_w, patch)`。
- **测试如何抓住**：Gate 3 在 `prime_shape` 上最大绝对差 27.2604 → `NUMERICAL_FAIL`；`degenerate_scale2_rect` 差 13.5628、`noncontiguous_view` 差 23.8219；`normal_aligned` 与 `degenerate_zero_input` 通过。pytest 的 `test_patchify_matches_manual_loops` 用 $H=4,W=6,P=2$、单位权重逐元素比对，`test_zero_input_returns_zero` 则不具区分度（全 0 下两种切分都输出 0）。

### 5.2 变体 2：2×2 Pixel Unshuffle 的网格轴写反

- **注入的根因**：`buggy_2.py` 的 patchify 与投影完全正确；只在邻域合并处把 `reshape(batch, merged_h, scale, merged_w, scale, out_dim)` 写成 `reshape(batch, merged_w, scale, merged_h, scale, out_dim)`，最终 `reshape` 的 token 数也相应写成 `merged_w * merged_h`（数值相同）。numel 守恒（$m_w\cdot s\cdot m_h\cdot s\cdot D=m_h m_w s^2 D=N\cdot D$），输出 shape `[B, N/s^2, s^2D]` 与 dtype 全部正确，反向传播也正常。
- **为什么静默**：当 $m_h=m_w$（token 网格正方形，如 `normal_aligned` 的 8×8 → 4×4、`degenerate_zero_input` 的 2×2 → 1×1）时，两种 reshape 的轴尺寸相同，逐元素等价；`prime_shape` 因 $s=1$ 提前返回，根本不走合并路径，也通过。只有非正方形网格且 $s>1$（`degenerate_scale2_rect` 的 2×4、`noncontiguous_view` 的 4×6）时，2×2 邻域范围错位。
- **最小修复**：`neighbourhood = tokens.reshape(batch, merged_h, scale, merged_w, scale, out_dim)`，末行用 `merged_h * merged_w`。
- **测试如何抓住**：Gate 3 在 `degenerate_scale2_rect` 上最大绝对差 12.0357 → `NUMERICAL_FAIL`；`noncontiguous_view` 差 24.1329；`normal_aligned`、`prime_shape`、`degenerate_zero_input` 通过。pytest 的 `test_pixel_unshuffle_merge_is_row_major` 构造 $H=4,W=8,P=2$（2×4 网格）并手写邻域合并循环；`test_scale_factor_one_returns_uncompressed_tokens` 用 4×6 网格对比 s=1 与 s=2 的元素守恒（只能抓 shape/守恒，抓不到顺序，真正区分顺序靠前一个测试）。

### 5.3 Bug 复盘总表

| 变体 | 根因 | 触发条件 | 被哪个 case 抓到 | 修复方式 |
|---|---|---|---|---|
| `buggy_1.py` | patchify reshape 写成 `(g_w,P,g_h,P)`，H/W 轴对调 | $H\neq W$（$g_h\neq g_w$）；正方形图像完全不可见 | `prime_shape`（27.2604）、`degenerate_scale2_rect`（13.5628）、`noncontiguous_view`（23.8219）；`normal_aligned`、`degenerate_zero_input` 通过 | `reshape(B,C,g_h,P,g_w,P)` |
| `buggy_2.py` | unshuffle reshape 写成 `(m_w,s,m_h,s,D)`，合并网格轴对调 | $s>1$ 且 $m_h\neq m_w$；网格正方形或 $s=1$ 时不可见 | `degenerate_scale2_rect`（12.0357）、`noncontiguous_view`（24.1329）；`normal_aligned`、`prime_shape`、`degenerate_zero_input` 通过 | `reshape(B,m_h,s,m_w,s,D)`，末行 `m_h*m_w` |

> 两个变体的共同点：只交换了两个形状尺寸相同来源的轴顺序，numel 守恒使 reshape 不报错。防御手段很朴素——**任何 reshape/permute 代码都必须用一对非正方形尺寸自测**（例如 $H=24,W=40$、网格 2×4），并手算第一个 token 的前几个元素。

## 6. 面试防伪追问

### 追问 1：端侧 VLM 为什么普遍用 Pixel Shuffle（实际是 Pixel Unshuffle）把视觉 token 减 75%？相比 Q-Former 或 AvgPool 有什么优势？

**标准回答**：它是**无参数、无损、可逆**的空间-通道重排：把相邻 2×2 的 $D$ 维 token 拼成一个 $4D$ 维 token，token 数 ÷4、元素总数不变。优势有四：(1) 不引入可学习参数、无需额外预训练，可与 projector 端到端微调；(2) 不丢空间细节（AvgPool 不可逆地抹平细节；Q-Former 需要额外交叉注意力与查询向量，训练不稳定且推理多一段计算）；(3) 纯重排可在 NPU 上用 DMA 完成，代价接近零；(4) 省下 LLM 侧最贵的 KV Cache 与注意力开销，二者都与 token 数成正比。

**数字核算**（448×448、P=14 → 32×32=1024 token；32 层、$H_{kv}=8$、$D_h=128$、FP16）：

- 每 token 每层 KV $=2\times8\times128\times2\text{B}=4$ KiB；全 32 层每 token 128 KiB；
- 1024 token：$128\text{ KiB}\times1024=128$ MiB；256 token：32 MiB；单图省 96 MiB（75%）；
- 注意力矩阵元素数：$1024^2=1{,}048{,}576$ → $256^2=65{,}536$，降为 1/16。

### 追问 2：纯 `reshape+permute` 的 patchify 与 `nn.Conv2d(kernel_size=P, stride=P)` 数学上等价吗？既然等价，为什么端侧框架偏要手写？

**标准回答**：等价。`Conv2d` 权重 `[D,C,P,P]` reshape 成 `[D,C*P*P]` 后，与本题 `proj_weight` 逐元素相同；`stride=P` 时窗口不重叠，输出位置 $(i,j)$ 就是第 $i\cdot g_w+j$ 个 token。手写的工程价值：(1) `Conv2d` 在多数框架里会先 im2col 再 GEMM，多一份中间张量与 kernel launch；纯 reshape+permute 可被 NPU 编译器直接映射成 DMA + 一次 GEMM；(2) 行为完全确定、与卷积实现细节解耦，便于逐位迁移预训练权重（如 InternVL 的 `mlp1.0.weight`）。

**数字核算**（$P=14,C=3,H=W=448,D=4096$）：patch 矩阵 $=1024\times588$ 个 FP32 元素 $=1024\times588\times4\text{B}\approx2.41$ MB；`Conv2d` 的 im2col 缓冲正需要同样约 2.41 MB（每位置 588 个数）；手写版一次连续化拷贝约 2.41 MB（FP32）后直接进入 $1024\times588 @ 588\times4096$ 的 GEMM，FLOPs $=2\times1024\times588\times4096\approx4.93$ GFLOP。两者数学输出相同，手写版少一次框架级 im2col 调度，中间张量生命周期可控。

### 追问 3：2×2 Pixel Unshuffle 后通道维正好放大 4 倍，LLM 侧怎么消费这 $4D$ 维 token？为什么邻域顺序必须严格 row-major？

**标准回答**：这个 $4D$ 维 token 通常先经 projector（如 2 层 MLP，$4D\to4D'\to D_{LLM}$）整体映射，再送进 LLM，等价于“空间降采样 + 通道混合”。顺序必须固定为 `[(2i,2j),(2i,2j+1),(2i+1,2j),(2i+1,2j+1)]`，因为 projector 的输入通道按位置拼接：第 $k$ 个 $D$ 维子块对应固定子像素位置。若顺序错（如行列颠倒），4 个子像素会两两互换，等价于对图像做固定置换扰动：破坏与官方预训练 projector 权重的兼容性，并让不同分辨率/不同 batch 的语义不一致，训练出现隐性分布偏移。

**数字核算**：$1024\times4096=4{,}194{,}304$ 个元素；$256\times16384=4{,}194{,}304$，元素总数守恒（无损重排）。若邻域顺序写成列主序，则每个 $4D$ 维 token 内前 1/2 的子块被成对交换；对固定 projector 而言等价于输入整体乘一个 $4{,}194{,}304$ 维的置换矩阵 $P\neq I$，输出与参考实现全部不一致——这正是 `buggy_2` 在 2×4 网格上被抓住的原因。

### 追问 4（meta 之外）：端侧部署时，patch 投影与 pixel unshuffle 各自是 Compute-bound 还是 Memory-bound？如何融合？

**标准回答**：patch 投影是 GEMM 型，算术强度约 293~316 FLOP/Byte，在 A100 上是 Compute-bound，在手机 NPU（约 10 TOPS / 50 GB/s，脊点 200 FLOP/Byte）上处于拐点附近；2×2 unshuffle 是 0 FLOP 的纯重排，在 2 TB/s HBM 上约 8.4 μs、在 50 GB/s LPDDR 上约 336 μs，是 Memory-bound。融合思路：(1) 理想情况下把 patchify 直接作为 GEMM 的输入搬运（im2col-free），避免物化 $1024\times588$ 的 patch 缓冲；(2) 把 unshuffle 合并进 projector 的输入侧，或在写回 HBM 前完成重排（DMA 支持 strided copy 时）；(3) 避免把 unshuffle 单独做成一个往返 HBM 的 kernel。本题参考实现为了可读性保留了中间张量；生产端侧 kernel 会把“切块 + 投影 + 邻域合并 + projector”尽量串成流水线。

## 7. 常见误区与边界清单

1. **patchify 把 H/W 网格轴写反**。错误写法：`images.reshape(B,C,g_w,P,g_h,P)`；正方形图像下完全正确，非正方形下 patch 内容错位。正确写法：`reshape(B,C,g_h,P,g_w,P)`，其中 `g_h=H//P`、`g_w=W//P`。对应 edge case：$H/W$ 非正方形（如 H=24,W=40）必须按 `(H//P, W//P)` 切分，不得交换轴。
2. **单块 patch 展平顺序不是 row-major**。错误写法：把 `(C,P,P)` 顺序写成 `(P,P,C)`（例如 `permute(0,2,4,3,5,1)`）；输出 shape 完全一样，但与 `proj_weight`/`Conv2d` 权重排布不一致，数值静默错误。正确写法：`permute(0,2,4,1,3,5)`，让 `(C,P,P)` 依次为最后三维；展平索引 $(cP+p_h)P+p_w$。
3. **unshuffle 网格轴写反**。错误写法：`tokens.reshape(B,m_w,s,m_h,s,D)`；仅当 token 网格非正方形且 $s>1$ 时暴露。正确写法：`tokens.reshape(B,m_h,s,m_w,s,D)`，其中 `m_h=g_h//s`、`m_w=g_w//s`；邻域内先走 $a$ 后走 $b$ 的 row-major 顺序。
4. **忽略 `scale_factor=1` 的退化**。错误写法：无论 $s$ 都走合并逻辑，或把 $s=1$ 的输出也拼成 `[B,N,1*D]` 前多做不必要的 reshape。正确写法：$s=1$ 直接返回 `[B,N,D]`；参考实现在投影后 `if scale == 1: return tokens`。`prime_shape` 与 `test_scale_factor_one_returns_uncompressed_tokens` 核对该边界。
5. **非连续输入依赖 `.view()`**。错误写法：对 `images.transpose(2,3)` 直接 `view` 或假设连续；`permute` 之后用 `view` 也会报错。正确写法：用 `reshape`（自动在必要时连续化），或显式 `.contiguous()` 再 `reshape`；测试 `noncontiguous_view`、`test_noncontiguous_input_matches_contiguous` 核对。
6. **requires_grad 断链**。错误写法：把 `images`/`proj_weight` `.detach()`、用 NumPy 中转、或对 `patches` 做原地改写；会破坏“输出对 images 与 proj_weight 的梯度必须有限且可回传”。正确写法：全程 PyTorch 可微算子；注意 `reshape/permute` 对非连续张量的拷贝是可微的（反向是 scatter/gather）。
7. **全 0 输入产生 NaN**。本题实现无除法/归一化，理论上不会；但若为了“初始化”或“缩放”引入 `x / (x.norm()+eps)` 等操作，要加 eps。`degenerate_zero_input` 要求输出全 0 且有限。
8. **dtype 契约写反**。错误写法：返回 `images.dtype` 而不是 `proj_weight.dtype`，或把 FP32 中间结果直接返回。正确写法：`tokens.to(dtype=proj_weight.dtype)`；`test_output_shape_and_dtype_contract` 对 float32/bfloat16 核对。
9. **忘记校验整除性**。错误写法：不检查 `H%P`、`W%P`、`grid%s` 直接 reshape，报错信息晦涩或产生静默错位；参考实现会抛 `ValueError`。正确写法：先校验再计算，并要求 `proj_weight.shape[1] == C*P*P`。
10. **输出 token 顺序/通道顺序与 projector 不匹配**。合并后 token 的 row-major 顺序是 `(m_h,m_w)`，通道块顺序是 `(a,b)`；若只改其中一处（比如 token 顺序对、通道块行列颠倒），都会让预训练 projector 权重失效。写完后用单位权重的小例子手算前两个 token 核对。
11. **性能陷阱**：对超大 batch/高分辨率反复 `permute` 产生多份拷贝、或为了调试把 `patches` 物化后不释放。生产实现应考虑融合 patchify 与 GEMM、避免不必要的 `.contiguous()`；但在手撕题里优先保证语义正确与可读性。
12. **误用被禁 API**：`nn.Conv2d`、`nn.PixelUnshuffle`、`F.pixel_unshuffle`、`einops` 在本题均被禁止；即使用它们实现“等价”，也违反考点（Gate 1 静态扫描会拦截）。

## 8. 延伸与关联

### 关联题目

- **T1-06 · 多模态对齐 MLP Projector 与 Flamingo 式 tanh-Gated Cross-Attention**：直接消费本题输出的 `[B, N, 4D]` 视觉 token；T1-06 的 cross-attention 与 projector 是视觉 token 进入 LLM 的下一步。
- **T1-02 · 1D 文本 RoPE 与 2D 动态分辨率视觉 RoPE**：视觉 token 网格 $(g_h,g_w)$ 上的 2D 位置编码依赖本题算出的网格尺寸与 row-major 顺序，二者必须对齐。
- **T2-01 · 多轮对话 SFT Shift-Logits 交叉熵 Loss**：多模态 SFT 中图像 patch 位置的 labels 置 `-100`；视觉 token 数由本题的压缩率决定，直接影响序列长度与 loss 分母。
- **T0-04 · 自回归推理 Left-Padding 动态组批与 Position IDs 构造器**：不同分辨率图像产生不同 $N_{out}$，需要动态组批与 padding；与本题的“变长视觉 token 序列”直接对接。
- **T3-02 / T3-03 · 量化线性层**：端侧部署时 patch 投影与 projector 通常是量化重点；本题的 $C\cdot P^2=588$ 非对齐维度在 group-wise 量化下要特别处理。
- **T4 系列 Triton 融合 kernel**：把 patchify + GEMM 或 unshuffle + projector 融合成少访存 kernel 的工程落点。

### 推荐论文与源码

- **ViT**：Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*, 2020（patch embedding 的原始定义）。
- **InternVL**：Chen et al., *InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks*, 2023；以及 InternVL 1.5 技术报告（pixel shuffle 压缩视觉 token 的工程实践）。
- **Qwen-VL**：Bai et al., *Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond*, 2023（patch merge / 动态分辨率）。
- **LLaVA**：Liu et al., *Visual Instruction Tuning*, 2023；LLaVA-1.5（MLP projector 与 336×336 视觉输入）。
- **SmolVLM**：HuggingFace, *SmolVLM: Redefining small and efficient multimodal models*, 2024（端侧 pixel shuffle 压缩）。
- **Pixel Shuffle 原始工作**：Shi et al., *Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network*, 2016（depth-to-space；本题用的是其逆操作 space-to-depth）。
- **PyTorch 文档**：`torch.nn.PixelUnshuffle`、`torch.nn.PixelShuffle`、`torch.Tensor.reshape`、`torch.Tensor.permute`、`torch.Tensor.unfold`。

### 下一题怎么学

先不看讲义，在 `starter.py` 里独立写一遍 `patchify_and_downsample`，强制自己只用 `reshape/permute/matmul`，并用 `H=8,W=12,P=2,s=2` 这种非正方形、非 2 的幂的尺寸手算前两个输出 token。通过后再做 T1-06：把本题输出的 `[B, N, 4D]`（或未压缩的 `[B,N,D]`）送进 projector/cross-attention，理解“视觉 token 压缩”如何降低 LLM 侧 KV Cache 与 cross-attn 的显存。

## 9. 自测题

**Q1（数值核算）** 448×448 图像、P=14、C=3、D=4096，做 2×2 Pixel Unshuffle。求：(a) 压缩前后的视觉 token 数与每个 token 的通道数；(b) 输入输出元素总数是否守恒；(c) 在 32 层、$H_{kv}=8$、$D_h=128$、FP16 下，压缩前后 LLM 侧单图 KV Cache 各多少 MiB、省多少；(d) 注意力矩阵元素数变为原来的几分之几？

**Q2（找错题）** 下面代码在正方形图像上完全正确，换一张非正方形图像就报错或数值不对。请指出两处错误并修复：

```python
patches = images.reshape(batch, channels, grid_w, patch, grid_h, patch)
patches = patches.permute(0, 2, 4, 1, 3, 5).reshape(batch, grid_h * grid_w, -1)
tokens = torch.matmul(patches.float(), proj_weight.float().t()).to(proj_weight.dtype)
if scale == 1:
    return tokens
neighbourhood = tokens.reshape(batch, merged_w, scale, merged_h, scale, out_dim)
neighbourhood = neighbourhood.permute(0, 1, 3, 2, 4, 5)
return neighbourhood.reshape(batch, merged_w * merged_h, scale * scale * out_dim)
```

**Q3（手算题）** 设 token 网格为 2×4（8 个 token，记为 $t_0\dots t_7$，按 row-major 排列），`scale_factor=2`。写出正确的两个输出 token；若把合并网格两轴写反，输出又是什么？

**Q4（设计取舍）** 有人提议：“为了省显存，直接把每 2×2 邻域的 4 个视觉 token 做平均（AvgPool）得到 1 个 token，通道仍为 $D$。” 请从信息量、与预训练 projector 的兼容性、LLM 侧维度设计三方面对比 AvgPool 与 Pixel Unshuffle。

<details>
<summary>参考答案（先独立做完再看）</summary>

**A1**：(a) 压缩前 $32\times32=1024$ 个 token、每个 4096 维；压缩后 $16\times16=256$ 个 token、每个 $4\times4096=16{,}384$ 维。(b) 守恒：$1024\times4096=4{,}194{,}304$，$256\times16{,}384=4{,}194{,}304$。(c) 每 token 每层 KV $=2\times8\times128\times2\text{B}=4$ KiB，32 层每 token 128 KiB；1024 token $=128$ MiB，256 token $=32$ MiB，省 96 MiB（75%）。(d) $1024^2$ → $256^2$，元素数变为原来的 $1/16$。

**A2**：两处错误。
1. patchify 的 reshape 把 H/W 轴对调：应为 `images.reshape(batch, channels, grid_h, patch, grid_w, patch)`。
2. unshuffle 的合并网格两轴对调：应为 `tokens.reshape(batch, merged_h, scale, merged_w, scale, out_dim)`，末行 `reshape(batch, merged_h * merged_w, scale * scale * out_dim)`。
两处都因 numel 守恒而**不会在 reshape 时报错**：patchify 的 `(g_w,P,g_h,P)` 元素数仍为 $H\cdot W$；unshuffle 的 `(m_w,s,m_h,s,D)` 元素数仍为 $N\cdot D$。正方形图像（$g_h=g_w$、$m_h=m_w$）下两种写法逐元素等价，所以“正方形上完全正确”。

**A3**：正确输出（1×2 网格）：
- $Y_0=\operatorname{concat}(t_0,t_1,t_4,t_5)$，
- $Y_1=\operatorname{concat}(t_2,t_3,t_6,t_7)$。
网格轴写反（`reshape(B,m_w,s,m_h,s,D)` 且 $m_w=2,m_h=1$）时实测输出：
- $Y_0=[t_0,t_1,t_2,t_3]$，
- $Y_1=[t_4,t_5,t_6,t_7]$。
两者 shape 都是 `[1,2,4D]`、元素总数都是 8，但邻域聚合完全不同。

**A4**：
- **信息量与可逆性**：AvgPool 把 4 个 token 压成 1 个，每个通道做算术平均，不可逆、抹平局部细节（边缘/小字/纹理丢失）；Pixel Unshuffle 把 4 个 token 拼进通道，元素总数守恒、可逆，信息无损，只是交给后续 projector 做通道混合。
- **与预训练权重兼容性**：Pixel Unshuffle 的通道顺序是固定的 row-major 邻域顺序，InternVL 等预训练 projector 的第一层权重按 $4D$ 输入设计，可直接加载；AvgPool 输出仍是 $D$ 维，与 $4D$ 输入的 projector 权重形状不匹配，必须重新训练 projector。
- **LLM 侧维度设计**：AvgPool 保持通道 $D$ 不变、token 数 ÷4；Pixel Unshuffle 通道变 $4D$、token 数 ÷4，因此必须配一个 $4D\to D_{LLM}$ 的 projector（多一层通道混合）。两种方案省下的 LLM 侧 KV Cache 与注意力量相同（都与 token 数成正比），但 Pixel Unshuffle 保留了信息、兼容预训练权重，代价是 projector 输入维度更大、第一层参数量 ×4；AvgPool 更省参数但损失细节、需重训。工程上端侧 VLM 更倾向 Pixel Unshuffle（或 2×2 邻域拼通道 + 轻量 projector）。

</details>
