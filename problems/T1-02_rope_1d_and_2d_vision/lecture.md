# T1-02 · 1D 文本 RoPE 与 2D 动态分辨率视觉 RoPE · 教学讲义

> 难度：Medium ｜ 限时：30 min ｜ 考点：RoPE 频率表、rotate_half、2D/M-RoPE 轴切分、GQA、混合精度、非连续 ｜ 工程场景：Qwen2-VL 等动态分辨率 VLM 的视觉位置编码

## 0. 学习目标

- 能手写 1D RoPE：`inv_freq[j] = base^(-2j/head_dim)`、`rotate_half` 的通道配对与负号、`q*cos + rotate_half(q)*sin`，并证明旋转后点积只依赖相对位置。
- 能实现 2D 视觉 RoPE：把 `head_dim` 切成 H / W 两个独立旋转子空间、频率表切两段、视觉 token 按行主序 `s = h*W + w` 展开，并支持非正方形网格与 GQA。
- 能手工计算给定 `head_dim` / `grid_hw` / `q` 的旋转结果，推演全部中间张量形状，并说清 float16/bfloat16 下为什么必须在 float32 中构造 cos/sin 与乘加。
- 能定位两个静默 Bug：H/W 频率直接相加（二维位置被折叠成 `h + w`）、频率幂指数步长写错（`arange(0, D)` 而非 `arange(0, D, 2)`）；并能解释各自为什么在 `S=1` 时完全正确。

## 1. 题目在考什么

**考点定位。** RoPE 是现代 LLM / VLM 的默认位置编码，这道题考四层能力：**第一，1D RoPE 的数学本质**。它不是给每个位置加一个向量，而是把 $q$、$k$ 的通道两两配对做二维旋转，旋转角与绝对位置成正比；两个旋转后的向量点积只依赖位置差 $m-n$，这就是「相对位置编码」的来源。**第二，2D 视觉 RoPE 的轴分解**。图像 token 有 $(h, w)$ 两个坐标，必须把 `head_dim` 分成两个独立旋转的子空间（本题：前 $D/2$ 通道由 H 驱动、后 $D/2$ 通道由 W 驱动；频率表切两段），否则「向下走一格」与「向右走一格」无法区分。**第三，工程实现的精确性**。`rotate_half` 的负号方向、通道切分对齐、非正方形网格的行主序 `h = s // W, w = s % W`、GQA 下 q/k head 数不等时各自独立旋转、非连续输入不依赖 `.view()`、混合精度下 fp32 构造 cos/sin 再 cast 回原 dtype——每一处都是真实 kernel 的坑。**第四，与 M-RoPE 的联系**。Qwen2-VL 的 M-RoPE 把位置拆成 $(t, h, w)$ 三个轴，用 `mrope_section` 把频率通道分给三个轴；本题的 H/W 双轴切分是它的简化版。

**与真实系统的对应。** 文本侧：LLaMA、Qwen、Mistral 等都在每层注意力前对 $q$、$k$ 施加 1D RoPE，基频 `base` 常为 10000（长上下文模型会调大或配合位置插值 / YaRN）。视觉侧：Qwen2-VL 的原生动态分辨率 ViT 把图像切成 patch 网格，视觉 token 以行主序进入 LLM；它其实有**两套**位置编码：① 视觉塔内部用 **axial 2D RoPE**（H、W 两个坐标、各用 $D/4$ 个频率，拼成整维后做 `rotate_half`）；② LLM 侧对文本 + 视觉 token 统一用 **M-RoPE**（Multi-modal RoPE）：每个 token 有 $(t, h, w)$ 三个位置 id，`head_dim = 128` 时 64 对频率按 `mrope_section = [16, 24, 24]` 分给 t / h / w 三个轴；文本 token 的 $t=h=w=$ 文本位置，因此退化为标准 1D RoPE。HuggingFace `transformers` 的 `modeling_qwen2_vl.py` 中有 `get_rope_index` 计算多模态位置 id、`Qwen2VLRotaryEmbedding.recomposition_frequencies` 按 section 拼装 cos/sin；vLLM / SGLang 也有对应的 M-RoPE 实现。**本题参考实现是教学简化版**：H 用频率表前 1/4 段、W 用后 1/4 段，head_dim 直接切两半各自旋转；它与 Qwen2-VL 的视觉塔 axial RoPE（H/W 共用同一套频率、整维 `rotate_half`）以及 LLM 侧 M-RoPE（三轴 section）在「轴向分解、同轴同频配对」上一致，但频率分配细节不同——读源码时不要把三者混为一谈。本题把 t 轴与文本拼接拿掉，只保留 H/W 双轴 + 固定 base，便于手算与逐位核对。

**在 24 题体系中的位置。** 本题是 T1 第 2 题。前置：**T1-01（RMSNorm + SwiGLU）** 提供 Transformer 的基础块，**T0-04（Left-Padding 与 Position IDs）** 提供 1D 位置编号的概念；后续：**T1-03（Causal GQA）** 在注意力里直接消费本题产出的旋转后 $q/k$，且 GQA 的 head 扩展与 RoPE 的 head 独立要区分开；**T1-05（ViT Patch Embedding 与 Pixel Shuffle）** 决定视觉 token 的网格 $(H, W)$ 与行主序；**T1-06（多模态 Projector）** 决定视觉特征如何进入 LLM；**T1-04（KV Cache）** 中 Decode 的 `position_ids` 决定每一步的旋转角。关联 **T0-01**：prefix cache 命中时位置必须与缓存时的位置一致，否则 RoPE 相位对不上。

## 2. 数学推导

### 2.1 1D RoPE：配对旋转与相对位置

设 `head_dim = D`（偶数），频率表长度 $D/2$：

$$
\text{inv\_freq}[j] = \text{base}^{-2j/D},\qquad j = 0, 1, \dots, \frac{D}{2}-1.
$$

位置 $p$ 处的角度向量为 $\theta_j(p) = p \cdot \text{inv\_freq}[j]$。把 $D$ 维向量按「前后两半」配对：对 $j = 0, \dots, D/2-1$，把通道 $j$ 与通道 $j + D/2$ 组成一对，旋转矩阵为

$$
\begin{pmatrix} y_j \\ y_{j+D/2} \end{pmatrix}
= \begin{pmatrix} \cos\theta_j & -\sin\theta_j \\ \sin\theta_j & \cos\theta_j \end{pmatrix}
\begin{pmatrix} x_j \\ x_{j+D/2} \end{pmatrix}
= \begin{pmatrix} x_j \cos\theta_j - x_{j+D/2}\sin\theta_j \\ x_{j+D/2}\cos\theta_j + x_j\sin\theta_j \end{pmatrix}.
$$

这正是 `rotate_half` 的写法：若 $\operatorname{rotate\_half}(x) = \operatorname{cat}(-x_{[D/2:]}, x_{[:D/2]})$，且 $\cos$ / $\sin$ 把长度为 $D/2$ 的角向量**各复制一份**拼成长度 $D$，则

$$
\operatorname{RoPE}(x, p) = x \odot \cos(\theta(p)) + \operatorname{rotate\_half}(x) \odot \sin(\theta(p)).
$$

逐通道核对：前 $D/2$ 个通道 $y_j = x_j \cos\theta_j - x_{j+D/2}\sin\theta_j$；后 $D/2$ 个通道 $y_{j+D/2} = x_{j+D/2}\cos\theta_j + x_j\sin\theta_j$。与矩阵形式完全一致。

**相对位置性质。** 记 $R(\theta) = \begin{pmatrix}\cos\theta & -\sin\theta\\ \sin\theta & \cos\theta\end{pmatrix}$。对位置 $m$ 的 $q$ 与位置 $n$ 的 $k$，每一对通道贡献

$$
\bigl(R(m\theta_j) q^{(j)}\bigr)^\top \bigl(R(n\theta_j) k^{(j)}\bigr)
= q^{(j)\top} R(m\theta_j)^\top R(n\theta_j) k^{(j)}
= q^{(j)\top} R\bigl((n-m)\theta_j\bigr) k^{(j)}.
$$

因为旋转矩阵正交且 $R(\alpha)^\top R(\beta) = R(\beta - \alpha)$，所以注意力打分只通过 $(m-n)$ 依赖位置，这就是 RoPE 编码相对位置的方式。注意这要求 **$q$ 与 $k$ 做同样的旋转**：只旋转 $q$ 会让打分依赖绝对 $m$，破坏相对性。

**波长与频率。** 通道 $j$ 的频率为 $f_j = \text{base}^{-2j/D}$，波长为

$$
\lambda_j = \frac{2\pi}{f_j} = 2\pi \cdot \text{base}^{2j/D}.
$$

`base = 10000`、$D = 128$ 时：$j=0$ 的 $\lambda_0 = 2\pi \approx 6.28$ token，$j=63$ 的 $\lambda_{63} = 2\pi \times 10000^{126/128} \approx 54{,}410$ token。最高频通道每约 6 个 token 转一圈，负责分辨相邻位置；最低频通道要 5 万多个 token 才转一圈，负责编码长程绝对位置。多个不同波长的「尺子」组合起来，才同时具备局部顺序与长距离定位能力。

### 2.2 2D 视觉 RoPE：两个正交子空间

视觉 token 按行主序展平：$s = h \cdot W + w$，$h = s // W$，$w = s \% W$，$s = 0, \dots, H W - 1$。本题把 `head_dim` 切成两半：

- 前 $D/2$ 通道只由 H 坐标驱动，使用频率表的前 $D/4$ 项：$\text{freq}_H = \text{inv\_freq}[0 : D/4]$；
- 后 $D/2$ 通道只由 W 坐标驱动，使用频率表的后 $D/4$ 项：$\text{freq}_W = \text{inv\_freq}[D/4 : D/2]$。

两半**各自**再做一次 `rotate_half`（此时半区长度是 $D/2$，配对为 $j \leftrightarrow j + D/4$）：

$$
\operatorname{angle}_H[j] = h \cdot \text{freq}_H[j],\quad
q_H' = q_H \odot \cos_H + \operatorname{rotate\_half}(q_H) \odot \sin_H,
$$

$$
\operatorname{angle}_W[j] = w \cdot \text{freq}_W[j],\quad
q_W' = q_W \odot \cos_W + \operatorname{rotate\_half}(q_W) \odot \sin_W,
$$

$$
q' = \operatorname{cat}(q_H', q_W').
$$

其中 $\cos_H$ 是把长度 $D/4$ 的 $\cos(\operatorname{angle}_H)$ 复制一份拼成 $D/2$，与 $q_H$ 的长度对齐；$k$ 用完全相同的规则独立旋转。几何意义：H 半区的每一对通道独立做角度为 $h \cdot \text{freq}_H[j]$ 的平面旋转，只编码行坐标；W 半区只编码列坐标。于是 $(h, w)$ 与 $(w, h)$ 在两组正交通道上产生不同的相位组合，注意力可以分别感知行偏移与列偏移。

**为什么不能把 H、W 频率相加？** 若令 $\text{combined} = h + w$、用整张频率表旋转整个 `head_dim`，那么任意 $(h, w)$ 的相位只依赖标量 $h+w$：$(h=1, w=0)$ 与 $(h=0, w=1)$ 的所有通道相位完全相同，「向下走一格」与「向右走一格」不可区分。13×19 网格的 $h+w$ 只取 $0..30$ 共 **31** 个值，247 个视觉 token 被折叠到 31 个桶里，二维位置信息大幅丢失（meta 写的「32 个桶」应为 31；$H+W-1 = 13+19-1 = 31$）。这正是 `buggy_1`。

**手算例子：$D=8$、$\text{base}=10000$、`grid_hw=(2,3)`。** 频率表长度 $D/2 = 4$：

$$
\text{inv\_freq} = \bigl(10000^{0},\; 10000^{-2/8},\; 10000^{-4/8},\; 10000^{-6/8}\bigr) = (1,\; 0.1,\; 0.01,\; 0.001).
$$

切两段：$\text{freq}_H = (1, 0.1)$、$\text{freq}_W = (0.01, 0.001)$。取 $q = (1, 0, 0, 0,\; 1, 0, 0, 0)$（即 $q_0 = q_4 = 1$），考察位置 $s=5 \Rightarrow (h, w) = (1, 2)$：

- H 半区 $q_H = (1,0,0,0)$，`rotate_half`（配对 $(0,2),(1,3)$）得 $(0,0,1,0)$；$\text{angle}_H = (1\times1,\; 1\times0.1) = (1,\; 0.1)$，$\cos_H = (\cos1, \cos0.1, \cos1, \cos0.1)$，$\sin_H = (\sin1, \sin0.1, \sin1, \sin0.1)$。故 $q_H' = (\cos1, 0, \sin1, 0) \approx (0.5403, 0, 0.8415, 0)$。
- W 半区 $q_W = (1,0,0,0)$，$\text{angle}_W = (2\times0.01,\; 2\times0.001) = (0.02,\; 0.002)$，得 $q_W' = (\cos0.02, 0, \sin0.02, 0) \approx (0.9998, 0, 0.0200, 0)$。
- 合并：$q' \approx (0.5403,\; 0,\; 0.8415,\; 0,\; 0.9998,\; 0,\; 0.0200,\; 0)$。

再看 $s=1 \Rightarrow (h,w)=(0,1)$：H 半区角度全 0，故 $q_H' = q_H = (1,0,0,0)$（恒等）；W 半区 $q_W' = (\cos0.01, 0, \sin0.01, 0) \approx (0.99995, 0, 0.0100, 0)$。对比可直观看到：同一行内 $h=0$ 时 H 半区不旋转；同一行内 $w$ 变化只改 W 半区。$s=0 \Rightarrow (0,0)$ 时角度全 0，$q' = q$（逐位相等）。

**1D 文本特例 `grid_hw=(1, S)`。** 此时 $h \equiv 0$，H 半区所有角度为 0、$\cos=1,\sin=0$，前 $D/2$ 通道严格恒等；W 半区 $w=s$，使用频率表后 1/4 段 $\text{freq}_W = \text{inv\_freq}[D/4:D/2]$ 做 1D RoPE。注意：这**不是**标准 1D RoPE（标准 1D 会用全部 $D/2$ 个频率对旋转整个 $D$ 维），而是「H 恒等 + W 用低频段」的退化 2D；测试 `test_text_grid_keeps_height_half_identity` 与 `test_text_grid_matches_manual_1d_rope` 正是按这个定义验证的。真实 Qwen2-VL 的 M-RoPE 处理文本的方式不同：文本 token 的 $t=h=w=p$，三个 section 都用同一位置，因此全部 64 对频率都旋转，等价于标准 1D RoPE——这是本题简化版与 M-RoPE 的关键差异（见追问 1 与自测题 Q4）。

### 2.3 频率表写错的后果（复核 meta 与 manifest）

`buggy_2` 把指数写成 `arange(0, head_dim) / head_dim`（长度 $D$、指数 $j/D$），而不是 `arange(0, head_dim, 2) / head_dim`（长度 $D/2$、指数 $2j/D$）。切开 H/W 后，每个通道拿到的是 $\text{base}^{-j/D}$ 而非 $\text{base}^{-2j/D}$。需要纠正 meta / manifest 中「波长约为正确值的 2 倍」「高频分量错误衰减」的说法：**实际方向相反**——指数密度减半意味着指数绝对值变小，$\text{base}^{-j/D} > \text{base}^{-2j/D}$，即**频率偏高、波长偏短**，被丢掉的是低频长波通道，而不是高频衰减。以 $D=128$、`base=10000` 为例：

| 通道 | 正确频率 $\text{base}^{-2j/128}$ | 正确波长 $\lambda$ | buggy 频率 $\text{base}^{-j/128}$ | buggy 波长 | 缩短倍数 |
|---|---|---|---|---|---|
| H 轴 $j=0$ | $1$ | $6.28$ | $1$ | $6.28$ | 1× |
| H 轴 $j=31$（H 最慢） | $0.01155$ | $544.1$ | $0.1075$ | $58.47$ | 9.3× |
| W 轴 $j=32$（W 最快） | $0.01$ | $628.3$ | $0.1$ | $62.83$ | 10× |
| W 轴 $j=63$（W 最慢） | $1.155\times10^{-4}$ | $54{,}410$ | $0.01075$ | $584.7$ | 93× |

也就是说：正确实现里 H 轴覆盖波长 6.28~544、W 轴覆盖 628~54,410，两段拼起来是完整的 4 个数量级；buggy 实现里 H 覆盖 6.28~58.5、W 覆盖 62.8~585，整张表只覆盖约 2 个数量级，长波频段完全缺失。由于 $w$ 的增减在高频通道上产生 10 倍于正确的相位变化，误差在 $s=1$ 就已经出现（实测 `normal_8x8_gqa` 第一个坏点在 `(b=0, h=0, s=1, d=16)`，正是 W 半区第一个通道；$D=32$ 时 W 轴 $j=8$ 的正确频率 $10000^{-0.5}=0.01$，buggy 为 $10000^{-0.25}=0.1$，恰好 10 倍）。所以 meta 说「位置 0 附近几乎无差异」只在 $s=0$ 精确成立；位置 1 起误差就已显著，只是随位置与通道增大而累积。

## 3. 维度推演

**接口契约（与 `meta.yaml` 的 `io_contract` 一致）：**

| 对象 | 形状 / 类型 | 约束 |
|---|---|---|
| `q` | `[B, H_q, S, D]`，$S = H \times W$，dtype 为 `float32 / float16 / bfloat16` | 支持非连续（transpose 后）张量；$D$ 必须是 4 的倍数 |
| `k` | `[B, H_kv, S, D]`，`H_kv` 可与 `H_q` 不同（GQA），dtype 与 `q` 相同 | 序列位置与 `q` 逐点对齐（同一网格） |
| `grid_hw` | `tuple[int, int] = (H, W)` | 均为正；$H \times W = S$；非正方形（13×19）必须正确 |
| `base` | 标量 float，默认 `10000.0` | 必须 $> 0$ |
| 输出 `(q_rot, k_rot)` | 形状与 `q` / `k` 完全一致 | dtype 与输入严格一致（低精度输入不得返回 float32） |

**中间张量形状表（以 `normal_8x8_gqa`：$B=2, H_q=8, H_{kv}=2, S=64, D=32$ 为例）：**

| 中间量 | 形状 | 说明 |
|---|---|---|
| `flat` | `[64]` | `arange(S)`，long |
| `pos_h` / `pos_w` | `[64]` | `flat // W`、`flat % W`，转 float32 |
| `inv_freq` | `[16]` | $D/2$ 个频率 |
| `freq_h` / `freq_w` | `[8]` / `[8]` | `quarter = D//4 = 8`；`inv_freq[:8]`、`inv_freq[8:16]` |
| `angles_h` / `angles_w` | `[64, 8]` | `pos.unsqueeze(-1) * freq.unsqueeze(0)` |
| `cos_h` / `sin_h` | `[1, 1, 64, 16]` | 角度 cos 复制一份拼成 $D/2 = 16$，再扩两维广播 |
| `cos_w` / `sin_w` | `[1, 1, 64, 16]` | 同上 |
| `t32[..., :16]` / `t32[..., 16:]` | `[B, H, 64, 16]` | H / W 半区（`t` 为 q 或 k） |
| `out_h` / `out_w` | `[B, H, 64, 16]` | 各自 `rotate_axis` 后的结果 |
| `cat(out_h, out_w)` | `[B, H, 64, 32]` | 拼回 `head_dim`，再 `.to(dtype)` |

**不同用例的形状走查：**

| 用例 | $B$ | $H_q$ | $H_{kv}$ | grid $(H,W)$ | $S=H\cdot W$ | $D$ | `quarter` | `inv_freq` 长度 |
|---|---|---|---|---|---|---|---|---|
| `normal_8x8_gqa` | 2 | 8 | 2 | (8, 8) | 64 | 32 | 8 | 16 |
| `prime_13x19` | 1 | 8 | 2 | (13, 19) | 247 | 32 | 8 | 16 |
| `degenerate_single_token` | 2 | 4 | 1 | (1, 1) | 1 | 16 | 4 | 8 |
| `degenerate_1d_text` | 1 | 4 | 4 | (1, 24) | 24 | 16 | 4 | 8 |
| `noncontiguous_view` | 2 | 8 | 2 | (5, 7) | 35 | 16 | 4 | 8 |

**非正方形网格 `prime_13x19`**：$S=247$ 是质数，$h = s // 19 \in [0, 12]$，$w = s \% 19 \in [0, 18]$。检查几个边界：$s=18 \Rightarrow (0, 18)$；$s=19 \Rightarrow (1, 0)$；$s=246 \Rightarrow (12, 18)$。若错误地用 $H=13$ 取模（`s // 13`, `s % 13`），$s=13$ 会得到 $(1, 0)$ 而正确是 $(0, 13)$，$s=19$ 会得到 $(1, 6)$ 而正确是 $(1, 0)$——整个网格错位。`prime_13x19` 就是专门抓这个。注意 $S=247$ 也顺便验证了「序列长度不是 2 的幂」时 `arange` 与广播仍然正确。

**GQA 的 head 独立**：`q` 有 $H_q=8$ 个头，`k` 有 $H_{kv}=2$ 个头；cos/sin 形状是 `[1, 1, S, d_half]`，在 head 维上广播。**RoPE 不做也不该做 KV head 扩展**：每个 q head 与每个 k head 各自按其通道旋转，head 之间互不干扰；把 $k$ 从 2 头扩展成 8 头是注意力阶段（T1-03 的 `repeat_interleave`）的事，不是 RoPE 的事。`test_gqa_head_counts_are_independent` 用「单 head 单独旋转 == 整批中对应 head」验证了独立性与无串扰。

**非连续输入 `noncontiguous_view`**：测试先造 `[B, S, H, D]`（$B=2, S=35, H_q=8, H_{kv}=2, D=16$），再 `transpose(1, 2)` 得到 `[2, 8, 35, 16]` 与 `[2, 2, 35, 16]` 的非连续视图（实测 stride 分别为 `(4480, 16, 128, 1)` 与 `(4480, 16, 128, 1)` 形态），再 `.requires_grad_(True)`。参考实现全程只用「切片索引 + 逐元素乘 + `torch.cat`」：`t32[..., :d_half]`、`t32[..., d_half:]` 在非连续视图上按逻辑形状工作，`torch.cat` 输出连续张量，**没有任何 `.view()`**。因此不需要 `.contiguous()`；若你为了「保险」先 `.view()` 反而会在非连续输入上抛 `RuntimeError`（`.view()` 要求兼容 stride），或换成 `.reshape()` 触发一次不必要的拷贝。测试 `test_noncontiguous_input_matches_contiguous` 用 `rtol=0, atol=0` 比较非连续与连续输入的结果，说明在 fp32 下两条路径逐位相同。

**dtype 流**：`t`（fp16/bf16）→ `t32 = t.to(float32)` → `pos`/`inv_freq` 均 fp32 → `angles`/`cos`/`sin` fp32 → `out = x*cos + rotate*sin` fp32 → `cat` → `.to(dtype)`。输出 dtype 与输入严格一致；`k` 会被 `.to(q.device)` 对齐设备。**为什么不能全程 fp16**：见进阶追问——角度在 fp16 下会舍入甚至溢出。

## 4. 参考实现逐段精讲

`reference.py` 共 122 行，函数链为：`_freq_table` → `_cos_sin` → `_rotate_half` → `_rotate_axis` → `_rope_2d` → `apply_2d_rope`。

**① `_freq_table`（`reference.py:29-32`）。**

```python
exponent = torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)
return 1.0 / torch.pow(torch.tensor(float(base), dtype=torch.float32), exponent)
```

`arange(0, head_dim, 2)` 产生 $0, 2, 4, \dots, D-2$ 共 $D/2$ 项，除以 $D$ 得 $2j/D$；用 `1.0 / pow(base, exponent)` 得到 $\text{base}^{-2j/D}$。全程 float32：`base` 用 `torch.tensor(float(base), dtype=torch.float32)` 构造，避免 Python float 与 tensor 混算时的类型提升问题。`buggy_2` 就是漏了步长 `2`。

**② `_cos_sin`（`reference.py:35-43`）。**

```python
angles = pos.to(torch.float32).unsqueeze(-1) * inv_freq.unsqueeze(0)  # [S, d_freq]
cos = torch.cat((torch.cos(angles), torch.cos(angles)), dim=-1)       # [S, 2*d_freq]
sin = torch.cat((torch.sin(angles), torch.sin(angles)), dim=-1)
return cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)
```

这里传入的 `inv_freq` 是**某个轴**的频率段（长度 $D/4$），所以 `angles` 形状 `[S, D/4]`；`cat` 复制一份得到 `[S, D/2]`，正好与 `q_H` 的通道数 $D/2$ 对齐，也让配对 $(j, j+D/4)$ 的两个通道拿到同一个 $\cos\theta_j$。最后 `unsqueeze(0).unsqueeze(0)` 变成 `[1, 1, S, D/2]`，在 batch 与 head 维广播。注意这里 `pos` 是 `[S]` 的 float32 向量，`unsqueeze(-1)` 后是 `[S,1]`，与 `[1,D/4]` 相乘得到 `[S,D/4]`。

**③ `_rotate_half` 与 `_rotate_axis`（`reference.py:46-54`）。**

```python
def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

def _rotate_axis(x, cos, sin):
    return x * cos + _rotate_half(x) * sin
```

`_rotate_half` 对任意偶数长度向量：取后半段取负放前面、前半段原样放后面。当它作用在长度为 $D/2$ 的 $q_H$ 上时，`half = D/4`，配对为 $(j, j+D/4)$——与 `_cos_sin` 复制出的 $\cos$ 严格对齐。两个细节：① 负号必须加在「后半段挪到前面」的那一半上，写成 `cat(-x[..., :half], x[..., half:])` 会变成对角缩放而非旋转（自测题 Q2）；② `_rotate_axis` 的两个乘法都是逐元素，要求 `x`、`cos`、`sin` 最右维长度一致；若把 `cos` 少复制一次（长度 $D/4$），广播会直接报错。

**④ `_rope_2d`（`reference.py:57-75`）。**

```python
dtype = t.dtype
t32 = t.to(torch.float32)
quarter = head_dim // 4
freq_h = inv_freq[:quarter]
freq_w = inv_freq[quarter : 2 * quarter]
cos_h, sin_h = _cos_sin(pos_h, freq_h)
cos_w, sin_w = _cos_sin(pos_w, freq_w)
d_half = head_dim // 2
out_h = _rotate_axis(t32[..., :d_half], cos_h, sin_h)
out_w = _rotate_axis(t32[..., d_half:], cos_w, sin_w)
return torch.cat((out_h, out_w), dim=-1).to(dtype)
```

先保存 `dtype` 并把整个张量提到 fp32；`quarter = head_dim // 4` 是每轴的频率个数；`freq_h` 取前 1/4、`freq_w` 取第二个 1/4；`d_half = head_dim // 2` 是每轴占用的通道数；H 半区用 `t32[..., :d_half]`，W 半区用 `t32[..., d_half:]`，各自旋转后 `cat` 回 `head_dim`，最后 `.to(dtype)`。**这段把「head_dim 切成两个独立子空间 + 两轴频率各用一半」写得非常直白**：H 半区只依赖 `pos_h`（由 `h` 决定），W 半区只依赖 `pos_w`（由 `w` 决定），两者互不广播、互不污染。`buggy_1` 在这里换成「`combined = pos_h + pos_w` → 整张 `inv_freq` 旋转整个 `head_dim`」，就破坏了轴独立性。

**⑤ `apply_2d_rope`（`reference.py:78-122`）。**

- 入参校验（`reference.py:89-112`）：`q`/`k` 必须是 tensor（否则 `TypeError`）；必须 4D；`base > 0`；`grid_h > 0, grid_w > 0`；`k` 与 `q` 的 `S`、`head_dim`、batch 必须一致；`head_dim % 4 == 0`（两个轴 × 每个轴再 `rotate_half`，所以需要 4 的倍数）；`grid_h * grid_w == S`。所有非法情况都显式抛 `ValueError`，而不是静默广播出错误形状。注意它**不要求** `H_q == H_kv`。
- 位置构造（`reference.py:114-117`）：

```python
flat = torch.arange(seq_len, dtype=torch.long, device=q.device)
pos_h = (flat // grid_w).to(torch.float32)
pos_w = (flat % grid_w).to(torch.float32)
```

行主序展开：`s // W` 是行、`s % W` 是列。这 3 行是整个「动态分辨率」的核心：不管网格是 8×8、13×19 还是 5×7，只要 $S = HW$，位置就按同一公式展开；分辨率变化不需要改频率表或权重。
- 频率与旋转（`reference.py:119-121`）：`inv_freq = _freq_table(head_dim, float(base)).to(device=q.device, dtype=torch.float32)`；`q_rot = _rope_2d(q, ...)`；`k_rot = _rope_2d(k.to(q.device), ...)`。`k` 先对齐到 `q.device`，其余规则与 `q` 完全相同。

**不变量 / 检查点：**

1. **形状与 dtype**：`q_rot.shape == q.shape`、`k_rot.shape == k.shape`、dtype 与各自输入一致、全部有限（`post_check` 检查）；`H_q` 与 `H_kv` 不要求相等。
2. **单位位置恒等**：`grid_hw=(1,1)` 时所有角度为 0，`cos=1, sin=0`，输出必须**逐位**等于输入（`post_check` 对 `degenerate_single_token` 用 `torch.equal` 检查；pytest `test_single_position_is_identity` 用 `atol=0`）。
3. **轴独立**：同一行（相同 $h$、不同 $w$）的 token，前 $D/2$ 通道输出必须相同；同一列（相同 $w$、不同 $h$）的 token，后 $D/2$ 通道输出必须相同；不同 $h$ 的 H 半区必须不同。`test_axes_are_independent` 逐条断言。
4. **1D 文本特例**：`grid_hw=(1, S)` 时前 $D/2$ 通道严格恒等；后 $D/2$ 通道等于「用 `freq_w` 做 1D RoPE」的手算结果（`test_text_grid_matches_manual_1d_rope`）。
5. **范数守恒**：旋转是正交变换，逐 (b, h, s) 向量满足 $\|q_{\text{rot}}\|_2 = \|q\|_2$（fp32 下到 1e-5 量级；fp16 下受舍入影响更松）。这是一个不依赖参考实现的强检查点：把 `out_h`、`out_w` 的旋转矩阵写错负号或重复缩放时，泛型随机输入上的范数会不守恒（注意：若错误恰好是「两半各自对角缩放」且两半能量相等，范数可能碰巧守恒，因此范数检查要配随机输入与逐元素比对，不能只靠它）。
6. **head 独立与 GQA**：`q_rot[:, 5:6]` 应等于对 `q[:, 5:6]` 单独调用 `apply_2d_rope` 的结果（`test_gqa_head_counts_are_independent`）；`k` 的 2 个头同理。
7. **非连续一致性**：`noncontig` 与 `noncontig.contiguous()` 的输出逐位相同；实现不使用 `.view()`。
8. **梯度**：`q`、`k` 的梯度都存在、有限且非零（`test_gradients_flow_back_to_q_and_k`）；因为 cos/sin 是常数（不参与梯度），$\partial q_{\text{rot}}/\partial q$ 是逐对旋转矩阵，梯度只是把上游梯度做**反向旋转** $R(-\theta)$，所以 $\|g_q\| = \|g_{q_{\text{rot}}}\|$ 且不会出现梯度爆炸/消失。

## 5. 静默 Bug 复盘

| 变体 | 根因 | 触发条件 | 被哪个 case 抓到 | 判定 | 修复方式 |
|---|---|---|---|---|---|
| `buggy_1.py` | 把 H、W 坐标直接相加成标量 `combined = pos_h + pos_w`，再用整张 `inv_freq` 对**整个** `head_dim` 做 1D `rotate_half`；二维位置被折叠成 $h+w$，两轴相位互相污染 | 网格中存在非零 $h$ 或 $w$；`grid_hw=(1,1)`（$S=1$）时角度全 0，仍逐位正确 | `normal_8x8_gqa`（`max_abs_diff ≈ 6.66`，首个坏点 `(0,0,1,0)`） | `NUMERICAL_FAIL`（Gate 3） | 按轴切分：H 用 `inv_freq[:D/4]` 与 `pos_h` 旋转前 $D/2$ 通道；W 用 `inv_freq[D/4:D/2]` 与 `pos_w` 旋转后 $D/2$ 通道 |
| `buggy_2.py` | `_freq_table` 写成了 `arange(0, head_dim) / head_dim`（步长 1、长度 $D$、指数 $j/D$），比正确指数 $2j/D$ 少一半；频率整体偏高、长波通道丢失 | 任意 $s \ge 1$ 的位置都会出现相位偏差；$S=1$（角度为 0）时正确 | `normal_8x8_gqa`（`max_abs_diff ≈ 5.57`，首个坏点 `(0,0,1,16)`，即 W 半区第一个通道） | `NUMERICAL_FAIL`（Gate 3） | 把 `arange(0, head_dim)` 改成 `arange(0, head_dim, 2)` |

**为什么它们是「静默」的。**

- `buggy_1`：形状、dtype、有限性全部合法，不抛异常；`degenerate_single_token`（`grid=(1,1)`，位置全 0）与参考实现逐位一致（`post_check` 的 `torch.equal` 通过），所以测试执行到 `degenerate_single_token` 时还是 ok；但 `normal_8x8_gqa` 第一个就数值超差。数学上，任何 $h \neq w$ 的 token 相位都错；即使 $h=w$，相加等于 $2h$ 也比正确的「H 用 $h$、W 用 $w$」多了一倍相位。真实后果：模型分不清行与列方向，动态分辨率下视觉定位能力崩溃，但训练/推理都不会报错，只能从任务指标或数值比对发现。
- `buggy_2`：同样形状/dtype/有限性全合法；`S=1` 时角度为 0，`cos=1, sin=0`，输出逐位正确；$s=1$ 起 W 半区第一个通道的相位就从 0.01 rad 变成 0.1 rad，但输出仍在合理数值范围（`q` 与旋转后差异约 0.1 量级），不会触发 NaN/Inf。它随位置和通道累积：位置越大、通道越靠近低频端，误差越大。在真实 VLM 里表现为「短上下文/小图还行，长序列或大网格时位置泛化变差、评测掉点」，极难定位。

**修复的 diff 级说明。**

- `buggy_1`：把 `_rope_additive` 换成按轴切分的 `_rope_2d`——`quarter = head_dim // 4`；`freq_h = inv_freq[:quarter]`、`freq_w = inv_freq[quarter:2*quarter]`；`cos_h/sin_h` 用 `pos_h`、`cos_w/sin_w` 用 `pos_w`；`out_h = _rotate_axis(t32[..., :D/2], cos_h, sin_h)`、`out_w = _rotate_axis(t32[..., D/2:], cos_w, sin_w)`；`cat` 后 `.to(dtype)`。
- `buggy_2`：

```python
exponent = torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)
```

**测试套件如何抓住它们。** 两者都在 `normal_8x8_gqa` 首个失败（Gate 3 数值超差），因此 Gate 2 的形状/边界门禁会先通过、到 Gate 3 才报 `NUMERICAL_FAIL`；`degenerate_single_token` 对两者都通过，说明「$S=1$ 正确」不能证明实现正确。pytest 里的独立测试更细：`test_single_position_is_identity`（S=1 恒等）、`test_text_grid_keeps_height_half_identity`（H 半区恒等）、`test_text_grid_matches_manual_1d_rope`（W 半区手算 1D RoPE）、`test_axes_are_independent`（同 h 不同 w 的 H 半区相同、同 w 不同 h 的 W 半区相同、不同 h 的 H 半区不同）、`test_gqa_head_counts_are_independent`、`test_noncontiguous_input_matches_contiguous`、`test_low_precision_output_dtype_is_preserved`、`test_gradients_flow_back_to_q_and_k`、`test_invalid_grid_is_rejected`。其中 `test_axes_are_independent` 是专门打 `buggy_1` 的：频率相加时同一 h 不同 w 的前半区会不同，立即暴露。

## 6. 面试防伪追问

### 追问 1（meta）：Qwen2-VL / M-RoPE 这类原生动态分辨率 VLM 中，2D/3D RoPE 如何保证拼接文本 Token 后位置索引平滑过渡？

**回答。** M-RoPE 为 $(t, h, w)$ 三个轴各准备一份 position id，频率表仍然只构造一次 $\text{inv\_freq}[j] = \text{base}^{-2j/D}$（$D=128$ 时 64 对），然后按 section 把频率**对**分给三个轴：Qwen2-VL 取 `mrope_section = [16, 24, 24]`，即 16 对给 t、24 对给 h、24 对给 w。以当前 HuggingFace `modeling_qwen2_vl.py` 为例：`Qwen2VLRotaryEmbedding` 先对每个轴算出长度 64 的角度，再用 `recomposition_frequencies` 把 64 个角度按 `[16, 24, 24]` 切段、第 $i$ 段取第 $i$ 个轴（t / h / w）的值，最后 `cat((freq, freq))` 复制成 128 作为 cos/sin，配合标准 `rotate_half`（跨整维配对 $j \leftrightarrow j+64$）。因此每一对通道的两半必然来自同一个轴、同一个角度：t 轴占通道 $0..15$ 与 $64..79$，h 轴占 $16..39$ 与 $80..103$，w 轴占 $40..63$ 与 $104..127$——每个 pair 都是正交的二维旋转。**视觉 token**：$h, w$ 是 patch 网格的行列坐标（`start + row`、`start + col`），$t$ 在同一帧内相同（图像只有一帧；视频按帧间隔递增，例如 25 tokens/s 且 temporal patch 为 2 时每帧步长可为 50）。**文本 token**：把 $(t, h, w)$ 三个位置都设为同一个文本绝对位置 $p$——于是 64 对频率全部按 $p$ 旋转，M-RoPE 退化为标准 1D RoPE（这正是它与本题简化版「H 恒等 + W 用低频段」的区别）。**拼接平滑**：`get_rope_index` 维护一个单调递增的 `current_pos`：文本段用 `arange(text_len) + current_pos`（三轴相同），视觉段用 `start + row/col`，视觉段结束后令 `current_pos = 视觉位置最大值 + 1`，后续文本从该值继续递增；因此文本与图像交界处位置编号连续推进、不回退、不从头计数。增量 Decode 时用 `mrope_position_deltas` 把「视觉段最大位置 + 1 与序列长度之差」带到后续步骤，保证每步位置与 KV Cache 对齐。**动态分辨率**：频率表与 base 固定，视觉 token 的网格 $(H, W)$ 随分辨率变化，位置只是用不同的 $h, w$ 代入同一公式，因此同一套权重可以处理任意分辨率，放大分辨率无需重训。**注意**：Qwen2-VL 的视觉塔内部还有一套独立的 axial 2D RoPE（H/W 共用 $D/4$ 个频率、拼成整维后 `rotate_half`），与 LLM 侧的 M-RoPE 是两套机制；本题参考实现是第三种（H 用高频段、W 用低频段）的简化写法，三者共享「轴向分解、同轴同频配对」的原则，但频率分配必须按各自公式区分。

**数字核算。** Qwen2-VL-7B：`head_dim = 128`，`inv_freq` 64 个频率通道；`mrope_section = [16, 24, 24]` 之和 $16+24+24 = 64$ ✓；实现上每段复制成 2 份与 `rotate_half` 配对，合计 $[32, 48, 48]$，总长 $32+48+48 = 128 = D$ ✓。最高频通道 $j=0$ 波长 $2\pi \approx 6.28$ token；最低频通道 $j=63$ 波长 $2\pi \times 10000^{126/128} \approx 54{,}410$ token。位置 0 与位置 100 在高频通道上差 $100/6.28 \approx 15.9$ 个完整周期（分得清）；在最低频通道上只差 $100/54{,}410 \approx 0.0018$ 个周期（几乎不变）。高低频共同编码「局部顺序 + 长程绝对位置」。另注：真实 VLM 中文本/图像使用不同 section，因此「文本段」的 64 对全旋转；本题 `grid=(1,S)` 只有 W 半区旋转——做题时不要用真实 M-RoPE 的公式去套本题的 `(1,S)` 特例。

### 追问 2（meta）：为什么 2D RoPE 必须把 `head_dim` 切成两个独立旋转的子空间，而不能把 H/W 频率相加？相加会破坏什么？

**回答。** 旋转位置编码的信息量来自「多个不同频率的相位组合」：每个频率对是一把不同波长的尺子，不同尺度的位移在不同通道上呈现不同相位差，模型据此分辨相对位置。若把 $h$ 与 $w$ 先加成标量 $h+w$，则 $(h=1, w=0)$ 与 $(h=0, w=1)$ 得到完全相同的所有通道相位——模型无法区分「向下走一格」和「向右走一格」，二维空间的各向异性被彻底抹平（只有一维网格时才是巧合）。切成两个子空间后，H 半区只携带行坐标、W 半区只携带列坐标：两个方向的位移在正交的通道组上独立表现为相位差，注意力既能感知相对行偏移也能感知相对列偏移。代价是每个轴可用的频率对只剩 $D/4$ 对（本题 H 用前 $D/4$ 对、W 用后 $D/4$ 对），低频端的最大波长比「两轴各用全部 64 对」要短——这是带宽与空间分辨率的取舍；也可以让两轴各自重复整套频率，但那样同一对通道会被两个轴共用，就不再是「独立子空间」。

**数字核算（复核并修正 meta）。** `head_dim = 128`：正确切分时 H 轴拿到 32 对（$j=0..31$），W 轴拿到 32 对（$j=32..63$）。H 轴最高频波长 $2\pi \approx 6.28$ token；最低频（$j=31$）波长 $2\pi \times 10000^{62/128} \approx 544.1$ token——**meta 的 `defense_qa` 写「最低频波长 ≈ 53 token」，是把指数 62/128 误写成 30/128 得到的，正确值是 544.1**（差 10 倍）。因此 13×19 网格的 0..12 行偏移能被**27 个**通道清晰分辨（满足 $\lambda_j > 12$ 的 $j$ 为 5..31：$j=5$ 时 $\lambda \approx 12.9$，$j=4$ 时 $\lambda \approx 11.2$；meta 写「5 个以上」方向对但数量保守）。W 轴覆盖波长 628.3~54,410，“0..18 列偏移”在所有 32 个通道上都远小于波长，分辨率充足。**相加的折叠效应**：13×19 网格的 $h+w$ 只有 $0..30$ 共 **31** 个取值（meta 写「32 个桶」应为 31；更不是「$2\max(H,W)$」），247 个视觉 token 被压进 31 个桶，平均每桶约 8 个不同位置不可区分；且 $(h,w)$ 与 $(w,h)$ 在重叠区域完全同相位，行列方向信息丢失。

### 追问 3（meta）：RoPE 的 `base` 从 10000 调到 500000（长上下文外推）时，对 2D 视觉 RoPE 有什么影响？

**回答。** `base` 决定频率分布：$\text{inv\_freq}[j] = \text{base}^{-2j/D} = e^{-(2j/D)\ln\text{base}}$。`base` 变大时，对每个 $j>0$，$\ln\text{base}$ 变大、指数更负，所以**频率变低、波长变长**（meta 的 `defense_qa` 写成「频率变高（波长变长）」，前半句方向反了：实际是频率变低；波长变长是对的）。效果：① 低频“尺子”变长，相同位置差在低频通道上只产生很小的相位差，长上下文（128K）下不会出现训练分布外的相位折叠/混叠；② 视觉侧动态分辨率的大网格（例如 64×64=4096 个 token）的行列坐标被压进更平缓的相位范围，避免小 base 在长坐标上的周期性歧义；③ 代价是频率带整体向低频压缩：低频/中频通道在 128K 内几乎走不满一圈，长距离信息更多依赖高频通道；局部定位精度在最高频通道上基本不变（$j=0$ 的波长恒为 $2\pi$），但 $j\ge1$ 的相位差都变小（例如 $j=1$ 的频率下降约 5.9%，$j=32$ 下降 86%，$j=63$ 下降 98%），相邻 token 在中低频通道上的可区分度下降。因此工业界通常配合位置插值（PI）+ 分段频率缩放（YaRN）使用：高频通道（短波长）少缩放或不缩放以保留局部精度，低频通道（长波长）多缩放以延展可编码长度，YaRN 对不同频段使用不同的 scale 和注意力温度修正，而不是简单粗暴只改 base。**真实配置佐证**：Qwen2-7B 与 Qwen2.5-VL-7B 的 `rope_theta` 都是 $1{,}000{,}000$（不是 10000），`max_position_embeddings` 分别为 131072 与 128000；本题与测试为便于手算固定用 `base=10000.0`，但 API 支持传入任意 `base`，生产模型的长上下文正是靠大 base（再叠加 YaRN 等）实现的。

**数字核算（复核并修正 meta）。** `head_dim = 128`：

- `base = 10000`：$j=0$ 波长 $2\pi \approx 6.28$；$j=63$ 波长 $2\pi \times 10000^{126/128} \approx 54{,}410$ token。128K 上下文中最低频通道走 $131{,}072 / 54{,}410 \approx 2.41$ 圈。
- `base = 500000`：$j=63$ 的 $\text{inv\_freq} = 500000^{-126/128} \approx 2.45\times10^{-6}$，波长 $\approx 2.56\times10^{6}$ token（meta 写「≈2.3e6」偏小，按 $500000^{126/128}\approx 4.07\times10^5$ 再乘 $2\pi$ 得 $2.56\times10^6$）；128K 上下文中最低频通道只走 $131{,}072 / 2.56\times10^{6} \approx 0.051$ 圈（meta 写 0.056，按 $2.3\times10^6$ 算得；正确值 0.051）。
- 各通道频率下降幅度：$j=1$ 从 $0.866$ 降到 $500000^{-2/128} \approx 0.8146$（$-5.9\%$）；$j=32$ 从 $0.01$ 降到 $500000^{-0.5} \approx 0.001414$（$-85.9\%$）；$j=63$ 从 $1.155\times10^{-4}$ 降到 $2.45\times10^{-6}$（$-97.9\%$）；$j=0$ 恒为 1。
- 对视觉网格：13×19 的 $h \le 12$、$w \le 18$，在两种 base 下都远小于最慢波长，基本无影响；当网格放大到 64×64（$h,w \le 63$）时，base=10000 下 W 轴最慢波长 54,410 仍远大于 63，但中频通道已开始出现多个周期，base 调大可以把相位铺得更平缓；代价是相邻行列的相位差整体变小。

### 进阶追问（meta 之外）：如果直接在 float16 中算 `angle = pos * inv_freq` 与 `cos/sin`，会发生什么？为什么参考实现坚持在 float32 中构造？

**回答。** 两个问题：① **溢出**。最高频通道 $j=0$ 的 `inv_freq = 1`，角度就是位置 $p$；FP16 最大有限值 65504，当 $p \ge 65520$ 时 `angle` 在 fp16 中直接溢出为 `Inf`（65520 是 65504 与 65536 的中点，按 ties-to-even 舍入到 65536 即 Inf），`cos(Inf)` 得到 `NaN`，整行输出污染。长上下文（64K/128K）模型必然踩到。② **舍入误差**。即便未溢出，fp16 在 $|x|\in[512,1024)$ 的间距是 0.5 rad，在 $[1024,2048)$ 是 1 rad；角度先乘再加、再取 `cos/sin`，相位误差可达 $0.1\sim1$ rad。例如 $D=128$、$j=1$ 时 $\text{inv\_freq}\approx 0.866$：$p=2048$ 时精确角度 $2048\times0.866 = 1773.49$，fp16 舍入到 $1773.0$，相位误差 $0.49$ rad $\approx 28^\circ$；$p=8192$ 时精确 $7093.98$，fp16 为 $7092.0$，误差 $1.98$ rad；$p=65536$ 时误差 $15.8$ rad。此外 `cos/sin` 若在 fp16 中算，$|\cos|,|\sin|$ 的绝对精度只有 $2^{-11}\approx 4.9\times10^{-4}$，乘到 $q$ 上再叠加，误差进一步放大；而 `q*cos + rotate*sin` 若全程 fp16，两个乘积各自舍入后再相加，正负抵消时还会损失有效位。所以参考实现把 `pos`、`inv_freq`、`angles`、`cos/sin`、旋转乘加全部放在 float32，最后只把结果 cast 回输入 dtype；这也是 FlashAttention / vLLM 等推理 kernel 的通用做法（RoPE 的 cos/sin 缓存本身就以 fp32 存储）。

**数字核算。** 复核上面几个点（$D=128$，$j=1$ 频率 $0.8660$）：$p=1001$：精确 $866.83$，fp16 为 $867.0$，误差 $0.17$ rad $\approx 9.7^\circ$；$p=2048$：$1773.49 \to 1773.0$，误差 $0.495$ rad $\approx 28.4^\circ$；$p=8192$：$7093.98 \to 7092.0$，误差 $-1.98$ rad；$p=65536$：$56751.84 \to 56736$，误差 $-15.84$ rad。若 $j=0$（频率 1），$p=65536$ 已超过 fp16 上限 65504（$p\ge65520$ 即溢出）→ `angle=Inf` → `cos=NaN`。因此「cos/sin 与乘加在 float32、输出还原 dtype」不是可选的精度优化，而是长上下文正确性的前提；本题 `degenerate_single_token` 与 `normal_8x8_gqa` 虽未覆盖长位置，但规范与 `meta.edge_cases` 明确要求该行为。

## 7. 常见误区与边界清单

1. **2D 位置与轴分解**：必须 $h = s // W$、$w = s \% W$，用的是**宽度 $W$**，不是高度 $H$、也不是 $\sqrt{S}$（13×19 网格上从 $s=13$ 起行列角色互换；`grid=(1,S)` 时 $W=S$、$w=s$、$h=0$）；并且不能把 H/W 频率相加——`combined = pos_h + pos_w` 会把二维位置折叠成 $h+w$（`buggy_1`），$(h=1,w=0)$ 与 $(h=0,w=1)$ 不可区分，13×19 只有 31 个不同和值。正确做法：head_dim 切两半、频率表切两段、H/W 各自以本轴坐标旋转。`prime_13x19` 与 `test_axes_are_independent` 覆盖。
3. **频率幂指数步长写错**：`arange(0, head_dim)` 得到 $j/D$，正确是 `arange(0, head_dim, 2)` 得到 $2j/D$（`buggy_2`）。错误现象：$S=1$ 正确，但位置 1 起相位偏差；$D=128$ 时最慢通道波长从 54,410 缩到 585（约 1/93），长波频段丢失。注意方向：buggy 的频率偏**高**、波长偏**短**，不是「波长 2 倍」。
4. **`rotate_half` 负号写反**：正确是 `cat(-x[..., half:], x[..., :half])`。若写成 `cat(-x[..., :half], x[..., half:])`，得到的是两半各自对角缩放（不是旋转），一般不正交、不保范数、相对位置性质被破坏；若写成 `cat(x[..., half:], -x[..., :half])`，得到的是反向旋转 $R(-\theta)$，范数与相对位置性质仍在，但混合方向与参考实现相反、数值不符。两种写法在 $S=1$（$\theta=0$）时都仍恒等，因此只有多位置用例或手算 oracle 才能抓住（见自测题 Q2）。
5. **通道切分与配对不齐**：H 半区是通道 `0..D/2-1`，W 半区是 `D/2..D-1`；每半区内部 `rotate_half` 的配对是 $j \leftrightarrow j+D/4$，对应的 `cos/sin` 必须把长度 $D/4$ 的角向量复制一份成 $D/2$。若把 `inv_freq` 的整段 $D/2$ 直接给每个半区，长度对不上（形状报错）；若只复制错位，则是静默错配。
6. **`grid_hw=(1,1)` 的恒等要求**：位置 $(0,0)$ 角度全 0，$\cos=1,\sin=0$，输出必须逐位等于输入；`post_check` 对 `degenerate_single_token` 用 `torch.equal`，pytest 用 `atol=0`。不要为了「数值稳定」加 eps 或做多余缩放，否则恒等不成立。
7. **1D 文本特例 `grid_hw=(1, S)`**：H 坐标恒 0 → 前 $D/2$ 通道严格恒等；W 半区用**频率表后 1/4 段** `inv_freq[D/4:D/2]` 做 1D RoPE。它不是标准全频段 1D RoPE；`test_text_grid_keeps_height_half_identity` 断言前一半逐位相等且后一半确实变化，`test_text_grid_matches_manual_1d_rope` 用同一频率段手算核对。真实 M-RoPE 的文本处理不同（三轴同位置、全频段旋转），不要把两者混用。
8. **GQA 的 head 数不等**：`H_q=8, H_kv=2` 时 q/k 各自独立旋转，cos/sin 在 head 维广播；**不要**在 RoPE 里做 `repeat_interleave` 或 `repeat` 扩展 KV 头（那是 T1-03 注意力的职责），否则输出形状与 `k` 不一致，或在 head 错配时静默算错。`test_gqa_head_counts_are_independent` 覆盖。
9. **非连续输入依赖 `.view()`**：`q` 可能是 `[B,S,H,D].transpose(1,2)` 的视图；`t32[..., :d_half]` 与 `torch.cat` 天然支持非连续，不要为了 reshape 去 `.view()`；需要时用 `.reshape()` 或 `.contiguous()`。测试用 `rtol=0, atol=0` 比较非连续与连续路径，说明应逐位一致。
10. **混合精度 dtype 与溢出**：cos/sin 与乘加必须在 fp32，输出必须 cast 回输入 dtype；若返回 fp32 会在 `post_check` 触发 `SHAPE_ERROR`（dtype mismatch）；若全程 fp16，长位置角度会溢出为 Inf/NaN（见进阶追问）。`test_low_precision_output_dtype_is_preserved` 覆盖 fp16/bf16 dtype；`normal_8x8_gqa` 的 `requires_grad=True` 还要求反向梯度正常。
11. **非法输入未校验与 `base` 方向**：`head_dim % 4 != 0`（无法切成两个轴再各做 `rotate_half`）、`H*W != S`、q/k 的 $S$ / $D$ / batch 不一致、`base <= 0`、`grid_hw` 非正、非 tensor 输入，都应显式抛 `ValueError` / `TypeError`（`test_invalid_grid_is_rejected` 测了 `(3,3)` 配 $S=10$ 与 `head_dim=10` 两种情况），不要用 `assert` 顶替输入校验（`-O` 下会被移除）。另外频率为 $\text{base}^{-2j/D}$，`base` 越大 → 频率越低、波长越长；不要把 `base` 写成 `1/10000` 或把指数符号写反（会得到 $\text{base}^{+2j/D}$，高频与低频互换）。`setup` 与测试均用 `base=10000.0`，但 API 要求可配置。

## 8. 延伸与关联

- **关联题目**：**T1-03（Causal GQA）**——注意力里先用本题的 `apply_2d_rope` 旋转 $q/k$，再按 GQA 扩展 KV 头、叠 Causal Mask；注意「RoPE 的 head 独立」与「注意力的 KV 头扩展」是两件事；**T1-04（KV Cache）**——Decode 每步的 `position_ids` 决定旋转角，prefix cache 复用时位置必须与缓存时一致；**T1-05（ViT Patch Embedding 与 Pixel Shuffle）**——决定视觉 token 的网格 $(H, W)$ 与行主序；**T1-06（多模态 Projector）**——视觉特征如何进入 LLM；**T0-04（Left-Padding 与 Position IDs）**——1D 文本位置的构造与漂移问题；**T4-01**——Triton 融合 kernel 里可以把 RoPE 与 QK 计算融合。
- **论文 / 文档 / 源码**：Su 等，*RoFormer: Enhanced Transformer with Rotary Position Embedding*（2021，1D RoPE 原始论文）；Wang 等，*Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution*（2024，M-RoPE 与 `mrope_section`）；Qwen2.5-VL 技术报告（2025）；Peng 等，*YaRN: Efficient Context Window Extension of Large Language Models*（2023，分段频率缩放与注意力温度）；Chen 等，*Extending Context Window of Large Language Models via Positional Interpolation*（2023）；HuggingFace `transformers` 的 `modeling_qwen2_vl.py`（`get_rope_index`、`apply_multimodal_rotary_pos_emb`）与 LLaMA 的 RoPE 实现；vLLM `vllm/model_executor/layers/rotary_embedding.py`（`MRotaryEmbedding`）。
- **下一题怎么学**：合上讲义先手写 1D RoPE 与 2D RoPE，用本文 $D=8$、`grid=(2,3)`、$q=(1,0,0,0,1,0,0,0)$ 的手算结果核对 `s=5` 与 `s=1`；再自己构造 `grid=(1,1)`、`(1,S)`、`(13,19)`、GQA、非连续、fp16 六组边界，逐条验证不变量（恒等、轴独立、范数守恒、dtype）。之后进入 **T1-03**，把旋转后的 $q/k$ 送进带 Causal Mask 的 GQA 注意力——你会看到 RoPE、GQA 头扩展、mask 与缩放因子如何在一个完整注意力块里协作。

## 9. 自测题

**Q1（数值核算）** $D=8$、`base=10000`、`grid_hw=(2,3)`，$q=(1,0,0,0,1,0,0,0)$。分别求位置 $s=5$（$h=1,w=2$）与 $s=1$（$h=0,w=1$）旋转后的 $q'$（保留 4 位小数）；并说明 $s=0$ 的结果。

**Q2（找错题）** 某实现把 `_rotate_half` 写成了：

```python
def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., :half], x[..., half:]), dim=-1)
```

其余部分与参考实现相同。`degenerate_single_token`（`grid=(1,1)`）会通过吗？`normal_8x8_gqa` 为什么失败？从几何上解释这个实现做了什么。

**Q3（数值核算）** $D=128$、`base=10000`，求 H 轴最慢通道（$j=31$）与 W 轴最慢通道（$j=63$）的正确频率、波长；再求 `buggy_2` 写错指数后这两个通道的频率、波长，并计算缩短倍数。

**Q4（设计取舍）** 把本题的 2D RoPE 扩展成 Qwen2-VL 的 M-RoPE（$(t,h,w)$ 三轴，`mrope_section=[16,24,24]`）：频率表要不要改？三个轴如何分配到 `head_dim`？文本 token 与视觉 token 的位置 id 分别怎么给？与本题的 `grid_hw=(1,S)` 特例相比，文本处理有什么本质区别？

<details>
<summary>参考答案与解析</summary>

**Q1.** `inv_freq = (1, 0.1, 0.01, 0.001)`；`freq_H = (1, 0.1)`、`freq_W = (0.01, 0.001)`；H 半区配对为通道 $(0,2),(1,3)$，W 半区配对为 $(4,6),(5,7)$。

- $s=5 \Rightarrow (h,w)=(1,2)$：H 角度 $(1, 0.1)$，$q_H' = (\cos1, 0, \sin1, 0) \approx (0.5403, 0, 0.8415, 0)$；W 角度 $(0.02, 0.002)$，$q_W' = (\cos0.02, 0, \sin0.02, 0) \approx (0.9998, 0, 0.0200, 0)$。所以 $q' \approx (0.5403, 0, 0.8415, 0, 0.9998, 0, 0.0200, 0)$。
- $s=1 \Rightarrow (h,w)=(0,1)$：H 角度全 0 → $q_H' = q_H = (1,0,0,0)$；W 角度 $(0.01, 0.001)$，$q_W' = (\cos0.01, 0, \sin0.01, 0) \approx (0.99995, 0, 0.0100, 0)$。所以 $q' \approx (1, 0, 0, 0, 0.99995, 0, 0.0100, 0)$。
- $s=0 \Rightarrow (h,w)=(0,0)$：所有角度为 0，$\cos=1,\sin=0$，$q' = q = (1,0,0,0,1,0,0,0)$，逐位相等。

**Q2.** `degenerate_single_token` 会通过：$S=1$ 时角度全 0，$\cos=1$、$\sin=0$，于是 $y = x\cdot 1 + \text{rotate\_half}(x)\cdot 0 = x$，与 `rotate_half` 的符号无关。`normal_8x8_gqa` 会失败（数值超差）。几何上，正确的 `rotate_half` 应把后半段取负放前面：$\text{rot}(x) = (-x_2, x_1)$（把向量写成前后两半 $(x_1, x_2)$），于是 $y = (x_1\cos\theta - x_2\sin\theta,\; x_2\cos\theta + x_1\sin\theta)$，是标准二维旋转。错误写法把前半段取负：$\text{rot}_{\text{bad}}(x) = (-x_1, x_2)$，于是 $y_1 = x_1\cos\theta - x_1\sin\theta = x_1(\cos\theta - \sin\theta)$，$y_2 = x_2\cos\theta + x_2\sin\theta = x_2(\cos\theta + \sin\theta)$——这不是旋转，而是两个分量各自被对角缩放，矩阵 $\begin{pmatrix}\cos\theta-\sin\theta & 0 \\ 0 & \cos\theta+\sin\theta\end{pmatrix}$ 一般既不正交也不保范数（两半能量恰好相等时，如全 1 向量，范数会碰巧守恒，所以只用范数检查可能漏掉它）：$\theta=\pi/4$ 时前半段被整体清零，$\theta=3\pi/4$ 时后半段被清零；两个分量之间不再混合，相对位置性质也被破坏。因此 $S=1$ 与「每对通道只出现一个非零分量」的特例可能碰巧正确，但一般输入必然数值超差；测试里 `test_text_grid_matches_manual_1d_rope`、`test_axes_are_independent` 与 `normal_8x8_gqa` 都会抓住它。补充：若实现写成 `cat(x[..., half:], -x[..., :half])`（两半同时交换与取负），得到的是反向旋转 $R(-\theta)$：范数仍守恒、分数仍只依赖相对位置 $\Delta$，但 $q/k$ 的混合方向与参考实现相反，数值与参考实现不符；这类「整体反向」无法用范数或相对性检查发现，只能靠 `test_text_grid_matches_manual_1d_rope` 这类手算 oracle 或逐位比对抓出。

**Q3.** 正确：$j=31$（H）：$\text{inv} = 10000^{-62/128} = 10^{-1.9375} \approx 0.01155$，波长 $\lambda = 2\pi/0.01155 \approx 544.1$ token；$j=63$（W）：$\text{inv} = 10000^{-126/128} = 10^{-3.9375} \approx 1.155\times10^{-4}$，波长 $\approx 54{,}410$ token。`buggy_2`：指数改为 $j/128$，所以 $j=31$ 的 $\text{inv} = 10000^{-31/128} = 10^{-0.96875} \approx 0.1075$，波长 $\approx 58.47$ token；$j=63$ 的 $\text{inv} = 10000^{-63/128} = 10^{-1.96875} \approx 0.01075$，波长 $\approx 584.7$ token。缩短倍数：H 最慢 $544.1/58.47 \approx 9.3$ 倍；W 最慢 $54{,}410/584.7 \approx 93$ 倍。结论：指数少乘 2 使频率偏高、波长偏短，整张频率表从约 4 个数量级压缩到约 2 个数量级，长波通道丢失；$S=1$ 时角度为 0 仍正确，$s\ge1$ 起 W 轴相位差就是正确的 10 倍，因此从第一个非零位置开始数值就偏离。

**Q4.** ① 频率表**不改**：仍是 $\text{inv\_freq}[j] = \text{base}^{-2j/D}$，$D=128$ 时 64 对。② 把 64 对按 `mrope_section=[16,24,24]` 分给三个轴：t 轴 16 对、h 轴 24 对、w 轴 24 对；每一对占据 `head_dim` 的两个对称通道（例如 t 轴占通道 $0..15$ 与 $64..79$，h 轴占 $16..39$ 与 $80..103$，w 轴占 $40..63$ 与 $104..127$），cos/sin 拼成长度 128 后用标准 `rotate_half`（全 `head_dim` 配对）旋转。③ 位置 id：视觉 token 的 $h,w$ 由 patch 网格行主序给出（同一帧 $t$ 相同，视频按帧递增）；文本 token 的 $(t,h,w)$ 都取同一个文本绝对位置 $p$，位置计数在文本与图像间连续推进（具体起始偏移以对应版本 `get_rope_index` 为准）。④ 与本题 `grid=(1,S)` 的本质区别：本题把 H 半区固定为恒等（$h=0$）、只用 W 半区的低频段旋转，相当于把一半通道浪费在零角度上；M-RoPE 的文本 token 三轴同位置，**全部 64 对频率都按同一个 $p$ 旋转**，M-RoPE 在文本上严格退化为标准 1D RoPE。因此 M-RoPE 的文本位置表达与长程行为比本题的简化退化版更完整，也更贴近 LLaMA/Qwen 的文本 RoPE。

</details>
