# T3-01 · 单趟分块 Online Softmax 与 FlashAttention 在线重缩放原型 · 教学讲义

> 难度 Hard ｜ 限时 30 min ｜ 标签：flash-attention / online-softmax / tiling / memory-bound / sram ｜ 场景：不物化 [S, S] 注意力矩阵，按 K/V 分块流式计算全注意力，用 running max/sum 与输出累加器的在线重缩放完成单趟 softmax。

> 阅读建议：先自己推导"旧累加器为什么乘 $\alpha=e^{m_{\text{old}}-m_{\text{new}}}$"，再手写分块循环；重点核对"第一块 $\alpha$ 初值"、"最后一块长度"与"循环末尾除以 $l$"三处。

## 0. 学习目标

学完本讲义后，你应当能够独立做到：

1. 从标准 softmax attention 定义出发，推导 online softmax 的 running max $m$、running sum $l$、输出累加器 $O$ 的更新公式，解释 $\alpha=e^{m_{\text{old}}-m_{\text{new}}}$ 的来源与"初始化 $m=-\infty,l=0,O=0$ 后第一块 $\alpha=0$"的合理性。
2. 手写 `tiled_flash_attention_proto`：仅按 `block_size` 切片 K/V，每块只产生 `[B,H,S,block]` 中间量，绝不实例化 `[S,S]`；正确处理尾块、$S=1$、单块、非 2 次幂 block、非连续输入与 fp16/bf16 输入。
3. 用稠密 oracle 验证实现，并解释为什么结果与稠密注意力在 $10^{-5}$ 内一致、不同 `block_size` 只改变分块方式不改变数学语义。
4. 识别两类静默 bug（漏乘 $\alpha$、漏除 $l$），说清它们为什么在单块 / $S=1$ 下隐身，并核算 HBM 流量、FLOPs、算术强度与反向重算代价。

## 1. 题目在考什么

**考点定位。** FlashAttention 是过去几年 LLM 训练/推理最重要的系统优化之一。面试官爱问，因为它把"数值算法"与"硬件访存"结合在一起：你需要同时理解 softmax 的数值稳定化（减最大值）、流式归约的结合律（在线重缩放）、分块与 HBM/SRAM 的层级、以及"计算量不变、访存量骤降"的 roofline 判断。题目本身是 CPU 上的原型，但写错任何一处（漏 $\alpha$、漏除 $l$、尾块补零、提前物化 $[S,S]$）都会让结果静默错误或失去 FlashAttention 的根本意义。

**与真实系统的对应。**

- **FlashAttention**（Dao et al., 2022）与 **FlashAttention-2**（Dao, 2023）：在 CUDA kernel 中把 Q/K/V 切成 SRAM 能容纳的 tile，融合 $QK^\top$ → online softmax → $PV$，不把 $[S,S]$ 分数/概率矩阵写回 HBM；反向用重算（recompute）代替保存 $P$。
- **PyTorch `F.scaled_dot_product_attention`**：当后端选择 FlashAttention/内存高效注意力时，走的正是这条路径；本题禁止直接调用它，要求手写公式。
- **xFormers**、**TensorRT-LLM**、**vLLM 的 attention backend**：都实现了分块/流式注意力；`T4-02`（Triton fused softmax）是把行归约融合进 kernel 的基础练习。
- **Online softmax** 本身可追溯到 "Online normalizer calculation for softmax"（Milakov & Gimelshein, 2018）与 "Self-attention Does Not Need $O(n^2)$ Memory"（Rabe & Staats, 2021）。

**在 24 题体系中的位置。** 前置题：`T1-03`（带 causal mask 的 GQA 注意力，理解 $QK^\top/\sqrt{D}$、softmax、$PV$ 的标准三步）、`T1-04`（KV Cache 的 prefill/decode，理解长序列注意力为什么成为瓶颈）、`T2-01`（LogSumExp 数值稳定）。后续/关联题：`T4-02`（Triton 行融合 softmax，把 online 归约搬进 kernel）、`T4-03`（Triton RMSNorm，练习 SRAM 驻留与归约融合）、`T3-02`（W8A8 量化，另一个"访存/算力"主题）、`T2-04`（长序列 RL 训练会直接用 FlashAttention 加速）。`T3-01` 是"从算法到 kernel"的桥。

## 2. 数学推导

### 2.1 标准注意力与数值稳定

对每个 $(b,h)$，记 $q_i,k_j,v_j\in\mathbb{R}^{D}$，$S_{ij}=(q_i\cdot k_j)/\sqrt{D}$。标准（全注意力、非 causal）定义为

$$m_i=\max_j S_{ij},\qquad l_i=\sum_j e^{S_{ij}-m_i},\qquad O_i=\frac{1}{l_i}\sum_j e^{S_{ij}-m_i}\,v_j.$$

减 $m_i$ 是数值稳定的关键：若直接算 $\sum_j e^{S_{ij}}$，当 $S_{ij}$ 达到 90 量级时 fp32 的 $\exp$ 溢出为 `inf`，归一化变成 `inf/inf=NaN`。减去行最大值后所有指数项 $\le 1$，求和不会上溢，且至少有一项为 $e^0=1$，分母 $\ge1$。

但标准做法需要先扫描完整一行求出 $m_i$ 与 $l_i$，再把整行 $[S,S]$ 的分数/概率留在内存里——这正是分块 online 算法要消除的。

### 2.2 在线 softmax：把归约拆成可结合的流式更新

把 $j=1..S$ 切成若干块 $B_t$（每块长度 $b_t\le block\_size$）。处理完前 $t$ 块后，维护三个量：

$$m_i^{(t)}=\max_{j\in B_1\cup\cdots\cup B_t}S_{ij},\qquad l_i^{(t)}=\sum_{j\le t}e^{S_{ij}-m_i^{(t)}},\qquad O_i^{(t)}=\sum_{j\le t}e^{S_{ij}-m_i^{(t)}}\,v_j.$$

这里 $l_i^{(t)}$ 与 $O_i^{(t)}$ 都是**以当前最大值 $m_i^{(t)}$ 为基准**的未归一化量。处理第 $t$ 块时，新基准是

$$m_i^{(t)}=\max\big(m_i^{(t-1)},\;\max_{j\in B_t}S_{ij}\big).$$

定义重缩放系数

$$\alpha_i^{(t)}=\exp\big(m_i^{(t-1)}-m_i^{(t)}\big).$$

因为 $m_i^{(t)}\ge m_i^{(t-1)}$，所以 $\alpha_i^{(t)}\in(0,1]$。历史累加器需要从旧基准换到新基准：

$$\sum_{j\le t-1}e^{S_{ij}-m_i^{(t)}}=\sum_{j\le t-1}e^{S_{ij}-m_i^{(t-1)}}\cdot e^{m_i^{(t-1)}-m_i^{(t)}}=\alpha_i^{(t)}\,l_i^{(t-1)},$$

于是得到在线更新式：

$$l_i^{(t)}=\alpha_i^{(t)}\,l_i^{(t-1)}+\sum_{j\in B_t}e^{S_{ij}-m_i^{(t)}},\qquad O_i^{(t)}=\alpha_i^{(t)}\,O_i^{(t-1)}+\sum_{j\in B_t}e^{S_{ij}-m_i^{(t)}}\,v_j.$$

**初始化**：$m_i^{(0)}=-\infty$、$l_i^{(0)}=0$、$O_i^{(0)}=0$。第一块时 $m_i^{(1)}=\max(-\infty,\max_{B_1}S)=\max_{B_1}S$（有限），$\alpha_i^{(1)}=\exp(-\infty-\text{有限})=0$，历史项自然清零，**不需要特判"是不是第一块"**。循环结束后统一归一化：

$$O_i=\frac{O_i^{(T)}}{l_i^{(T)}}.$$

**为什么不能只用最终最大值？** 流式处理时在块 $t$ 无法预知后面是否会出现更大的分数；一旦基准从 $m_{\text{old}}$ 变成 $m_{\text{new}}$，旧块里所有 $e^{S_{ij}-m_{\text{old}}}$ 都相对新基准多乘了 $e^{m_{\text{new}}-m_{\text{old}}}$，所以必须把旧累加器乘 $\alpha$。这就是"把归一化推迟到最后一除法"的代价与精髓。

### 2.3 手算数字例子（S=3，block_size=2，D=1）

取 $D=1$（$\sqrt{D}=1$），$q=[1,1,1]$（三个 query 行相同），$k=[0,0,10]$，$v=[1,0,2]$，则每个 query 的分数为 $[0,0,10]$，真实 softmax 权重为

$$\big[e^{-10},e^{-10},1\big]/\big(1+2e^{-10}\big)=[4.5396\times10^{-5},\;4.5396\times10^{-5},\;0.9999092],$$

真实输出 $=4.5396\times10^{-5}\times1+4.5396\times10^{-5}\times0+0.9999092\times2=1.9998636$。

按 `block_size=2` 分两块（$B_1=\{0,1\}$，$B_2=\{2\}$）：

1. **块 1**：分数 $[0,0]$，$m^{(1)}=0$，$\alpha^{(1)}=0$（初始化），$l^{(1)}=0\cdot0+e^0+e^0=2$，$O^{(1)}=0+e^0\cdot v_0+e^0\cdot v_1=1+0=1$。
2. **块 2**：分数 $[10]$，新 $m^{(2)}=\max(0,10)=10$，$\alpha^{(2)}=e^{0-10}=4.53999\times10^{-5}$；
   $l^{(2)}=4.53999\times10^{-5}\times2+e^{10-10}=9.07999\times10^{-5}+1=1.0000908$；
   $O^{(2)}=4.53999\times10^{-5}\times1+e^{0}\times2=2.0000454$。
3. **归一化**：$O=2.0000454/1.0000908=1.9998636$，与真实值一致。

对照两种 bug（同一输入）：

- **漏乘 $\alpha$**（`buggy_1`）：$O^{(2)}=O^{(1)}+e^0\cdot v_2=1+2=3$，除以 $l^{(2)}=1.0000908$ 得 $2.9997276$，误差约 $0.99986$。注意分母 $l$ 仍然正确，所以是"分子分母基准不一致"：旧块贡献被按 $m=0$ 的尺度当成与 $10$ 同量级，而正确权重只有 $4.54\times10^{-5}$。
- **漏除 $l$**（`buggy_2`）：直接返回 $O^{(2)}=2.0000454$，本例误差较小（0.000182），因为 $l\approx1$；若分数接近 0 使 $l\approx S$，误差就会被放大 $l$ 倍。例如 $S=2$、分数全为 0、$v_0=[1,0],v_1=[0,1]$ 时，$l=2$、$O=[1,1]$：正确输出 $[0.5,0.5]$，`buggy_2` 输出 $[1,1]$，放大 2 倍。

### 2.4 浮点误差与分块不变性

数学上 online softmax 与稠密 softmax 完全相等（不是近似！）。数值上：不同 `block_size` 只改变分块与重缩放的顺序，累加顺序不同会带来 $O(10^{-7})$ 量级的差异；内部全程 fp32 累加，最后 cast 回输入 dtype。实测（$S=37$、$D=12$、$B=1$、$H=2$，`block_size` 取 37/1/5/16/64）：相对 `block_size=37` 的最大绝对差分别为 $3.58\times10^{-7}$、$2.98\times10^{-7}$、$2.38\times10^{-7}$、$0$（`block_size=64` 与 37 都是单块或同分块，结果逐位相同；`block_size=1` 为 37 块）。所有值远小于测试容差 `1e-5`。

**尾块处理。** 当 $S$ 不能被 `block_size` 整除时，最后一块的长度是 $S-\lfloor S/block\_size\rfloor\cdot block\_size$（例如 $S=37,block=16$ 时三块长度为 $16,16,5$）。参考实现用 `end = min(start + block_size, seq)` 按实际长度切片，**不补零**。若补零作为 key 参与 softmax，这些"假 key"的分数 $=0$（若 $q$ 非零、$k=0$），会贡献额外的 $e^{0-m}$ 权重并把 $v=0$ 混入输出——相当于凭空增加了若干个 token，结果错误。若一定要用固定 tile 长度，就必须把尾块 padding 位置的分数 mask 成 $-\infty$。

## 3. 维度推演

### 3.1 输入输出契约

| 名称 | shape | dtype | 说明 |
| --- | --- | --- | --- |
| `q` | `[B, H, S, D]` | fp32 / fp16 / bf16 | Query；支持 transpose 后非连续张量 |
| `k` | `[B, H, S, D]` | 同上 | Key；本题全注意力（非 causal），每个 query 可见全部 $S$ 个 key |
| `v` | `[B, H, S, D]` | 同上 | Value；与 q/k 同 shape |
| `block_size` | Python int | int | K/V 分块长度，可整除 S 也可不整除 |
| `out` | `[B, H, S, D]` | **与 `q.dtype` 严格一致** | 内部 fp32 累加，最后 cast |

参考实现校验：`q.dim()==4`；`q/k/v` 三者 shape 完全相同；`block_size >= 1`；`S >= 1`、`D >= 1`。本题 $q,k,v$ 同 shape（非 GQA），不做 causal mask、不乘 dropout。

### 3.2 中间张量

| 中间量 | shape | dtype | 说明 |
| --- | --- | --- | --- |
| `q32/k32/v32` | `[B, H, S, D]` | float32 | 提升精度后的输入（fp32 输入时 to() 为 no-op） |
| `scale` | `()` | float | $1/\sqrt{D}$ |
| `out` | `[B, H, S, D]` | float32 | 输出累加器 $O$，初值 0 |
| `running_max` | `[B, H, S]` | float32 | $m_i$，初值 $-\infty$ |
| `running_sum` | `[B, H, S]` | float32 | $l_i$，初值 0 |
| `k_block` / `v_block` | `[B, H, block_len, D]` | float32 | 当前块；`block_len = min(block_size, S - start)` |
| `scores` | `[B, H, S, block_len]` | float32 | **允许的最大中间量**，绝不是 `[B,H,S,S]` |
| `block_max` | `[B, H, S]` | float32 | 当前块内 $S_{ij}$ 的行最大值 |
| `new_max` | `[B, H, S]` | float32 | `maximum(running_max, block_max)` |
| `alpha` | `[B, H, S]` | float32 | $\exp(m_{\text{old}}-m_{\text{new}})$，`[B,H,S]` |
| `scores`（exp 后） | `[B, H, S, block_len]` | float32 | $e^{S_{ij}-m_{\text{new}}}$，即当前块的 $P_t$ |
| `matmul(scores, v_block)` | `[B, H, S, D]` | float32 | 当前块对 $O$ 的贡献 |

广播关系：`new_max.unsqueeze(-1)` 与 `scores` 的最后一维广播（`[B,H,S,1]` × `[B,H,S,b]`）；`alpha.unsqueeze(-1)` 与 `out` 的 $D$ 维广播（`[B,H,S,1]` × `[B,H,S,D]`）；`running_sum.unsqueeze(-1)` 与 `out` 广播。

### 3.3 常规与质数 shape、各 case 的块划分

| case | B | H | S | D | block_size | 块数 / 块长 | 说明 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `normal_aligned` | 2 | 3 | 16 | 8 | 16 | 1 块 `[16]` | 单块常规路径 |
| `prime_shape` | 1 | 2 | 37 | 12 | 16 | 3 块 `[16,16,5]` | 质数 S + 尾块 5 |
| `degenerate_single_token` | 2 | 2 | 1 | 16 | 16 | 1 块 `[1]` | $S=1$，输出逐位等于 $V$ |
| `degenerate_block_seven` | 1 | 2 | 13 | 8 | 7 | 2 块 `[7,6]` | 非 2 次幂 block |
| `degenerate_single_block` | 1 | 1 | 5 | 8 | 64 | 1 块 `[5]` | `block_size > S` |
| `noncontiguous_view` | 2 | 2 | 23 | 8 | 8 | 3 块 `[8,8,7]` | 非连续 q/k/v |

以 `prime_shape` 为例走一遍：`q32*scale` 是 `[1,2,37,12]`；块 0 取 `k32[..., 0:16, :]` 得 `[1,2,16,12]`，`scores` 为 `[1,2,37,16]`；块 1 同样 `[1,2,37,16]`；块 2 取 `k32[..., 32:37, :]` 得 `[1,2,5,12]`，`scores` 为 `[1,2,37,5]`。三个块结束后 `out` 为 `[1,2,37,12]`，除以 `running_sum.unsqueeze(-1)`，cast 回 `q.dtype`。整个过程中最大的分数张量只有 $37\times16$，而不是 $37\times37$。

### 3.4 非连续输入

`noncontiguous_view` 的 q/k/v 由 `[B,S,H,D].transpose(1,2)` 得到 `[B,H,S,D]`，stride 顺序为 `(S·H·D, D, H·D, 1)`（$S$ 维 stride 为 $H\cdot D$，非连续）。要点：

- `q.to(torch.float32)` 对 fp32 非连续输入返回同一 view，不强制拷贝；`torch.matmul`、`torch.max`、`torch.exp` 等按逻辑 shape 工作，**无需** `.contiguous()`。
- 切片 `k32[..., start:end, :]` 保留非连续 stride；`k_block.transpose(-1,-2)` 得到 `[B,H,D,block_len]` 的 view，`matmul` 能直接处理。
- `out`、`running_max`、`running_sum` 都是新建的连续张量，写回时不存在别名问题；`out.to(dtype)` 生成新张量，返回结果与输入连续性无关。
- 反向传播不是本题要求（`requires_grad=false`），但若需要，所有算子（切片、matmul、exp、maximum）都是可微的；真正的 FlashAttention 反向会重算，见第 6 节。

## 4. 参考实现逐段精讲

### 4.1 校验与 dtype/scale 准备

```python
if q.dim() != 4:
    raise ValueError(...)
if tuple(q.shape) != tuple(k.shape) or tuple(q.shape) != tuple(v.shape):
    raise ValueError(...)
block_size = int(block_size)
if block_size < 1:
    raise ValueError("block_size 必须 >= 1")
batch, heads, seq, dim = (int(s) for s in q.shape)
if seq < 1 or dim < 1:
    raise ValueError("S 与 D 必须为正数")

dtype = q.dtype
q32 = q.to(torch.float32)
k32 = k.to(torch.float32)
v32 = v.to(torch.float32)
scale = 1.0 / math.sqrt(float(dim))
```

- 记录 `dtype = q.dtype` 供最后还原；q/k/v 统一升 fp32：fp16 的 `exp`/累加会丢精度甚至溢出，bf16 尾数只有 7 位（相对误差约 $2^{-8}$），都不足以支撑在线重缩放。
- `scale = 1/sqrt(D)` 在 fp32 中计算。
- 注意参考实现没有校验 q/k/v 的 dtype 是否一致；`dtype` 取 q 的 dtype，若 k/v 是 fp16 而 q 是 fp32，结果会 cast 成 fp32。本题契约默认三者同 dtype。

### 4.2 累加器与循环

```python
out = torch.zeros((batch, heads, seq, dim), dtype=torch.float32)
running_max = torch.full((batch, heads, seq), float("-inf"), dtype=torch.float32)
running_sum = torch.zeros((batch, heads, seq), dtype=torch.float32)

for start in range(0, seq, block_size):
    end = min(start + block_size, seq)
    k_block = k32[..., start:end, :]
    v_block = v32[..., start:end, :]
    scores = torch.matmul(q32 * scale, k_block.transpose(-1, -2))
    block_max = scores.max(dim=-1).values
    new_max = torch.maximum(running_max, block_max)
    alpha = torch.exp(running_max - new_max)
    scores = torch.exp(scores - new_max.unsqueeze(-1))
    running_sum = running_sum * alpha + scores.sum(dim=-1)
    out = out * alpha.unsqueeze(-1) + torch.matmul(scores, v_block)
    running_max = new_max

out = out / running_sum.unsqueeze(-1)
return out.to(dtype)
```

逐行解释：

- **循环与尾块**：`range(0, seq, block_size)` 对 $S=37,block=16$ 产生 `start=0,16,32`，`end=16,32,37`，天然处理不整除；`k_block` 为 `[B,H,block_len,D]`。
- **分数块**：`torch.matmul(q32 * scale, k_block.transpose(-1, -2))` 得到 `[B,H,S,block_len]`。先缩放 Q 再乘 K 与"先乘再除 $\sqrt{D}$"数学等价；参考实现把 `q32 * scale` 写在循环内，每块重算一次（小优化：可提到循环外 `q_scaled` 一次算好，或把 scale 融进 matmul 的 alpha 参数）。
- **`block_max` 与 `new_max`**：`scores.max(dim=-1).values` 得 `[B,H,S]`；`torch.maximum(running_max, block_max)` 逐元素取大。第一块时 `running_max=-inf`，`new_max=block_max`（有限）。
- **`alpha = exp(running_max - new_max)`**：第一块 `exp(-inf - 有限) = exp(-inf) = 0`，历史项清零。注意若 `new_max` 为 `-inf`（所有分数都是 `-inf`，只有非法输入才会出现），`-inf-(-inf)` 会得到 `NaN`；本题输入有限，不会触发。
- **`scores = exp(scores - new_max.unsqueeze(-1))`**：当前块相对新基准的未归一化概率，全部 $\le1$。
- **`running_sum` 与 `out`**：先乘 `alpha` 换基准，再累加当前块。`scores.sum(dim=-1)` 得 `[B,H,S]`；`matmul(scores, v_block)` 得 `[B,H,S,D]`。注意 `out` 与 `running_sum` 必须用同一个 `alpha`，否则分子分母基准不一致（`buggy_1` 正是漏了 `out` 的 `alpha`）。
- **`running_max = new_max`**：更新基准，供下一块使用。
- **最后归一化**：`out / running_sum.unsqueeze(-1)` 得凸组合；再 `.to(dtype)` 还原输入 dtype。`running_sum` 至少为 1（每块最大值处 $e^0=1$），不会除零。

### 4.3 不变量与检查点

1. **稠密等价**：与独立 oracle（手写 `exp/sum` 的稠密注意力）在 `rtol=1e-5, atol=1e-6` 内一致；实测 `test_matches_dense_attention` 通过。
2. **分块不变性**：`block_size ∈ {1,5,16,64}` 相对 `37` 的最大差 $\le3.58\times10^{-7}$；`test_block_size_invariance` 断言 `1e-5/1e-6`。
3. **$S=1$**：`scores` 是标量，$m=S_{0}$、$e^{0}=1$、$l=1$；输出逐位等于 $v$（float32 输入时 `torch.testing.assert_close(out, v, rtol=0, atol=0)`）。
4. **单块**：`block_size >= S` 时循环只跑一次，$\alpha=0$ 清零历史，输出 $=PV/l$，与标准 attention 一致。
5. **尾块**：最后一块长度 $=S\bmod block\_size$（或 `block_size` 若整除），不补零。
6. **dtype**：输出 dtype 与 `q.dtype` 相同（fp32/fp16/bf16 均验证），且有限。
7. **不物化 $[S,S]$**：`test_does_not_materialize_full_score_matrix` 用 `torch.profiler(profile_memory=True)` 统计单次分配峰值：$S=128$ 时完整矩阵 $128^2\times4=65{,}536\text{ B}$，阈值取其一半 $32{,}768\text{ B}$；参考实现单块分数只分配 $128\times16\times4=8{,}192\text{ B}$，`out` 为 $128\times8\times4=4{,}096\text{ B}$，测试通过。
8. **非连续**：`test_noncontiguous_matches_contiguous` 断言非连续与连续输入结果在 `1e-6/1e-7` 内一致。

### 4.4 测试套件结构

- `post_check`：输出是 Tensor、shape 与 q 相同、dtype 与 q.dtype 相同、全部有限。由于核心性质（稠密等价、分块不变性、不物化）由 pytest 独立测试覆盖，`post_check` 只做契约层校验。
- pytest 独立 oracle：`_dense_attention(q,k,v)` 手写 `matmul → 减 max → exp → sum → matmul/sum`，**不使用**任何 softmax 高层 API（test_suite 不受 Gate 1 的 banned_calls 扫描，但作者仍用独立实现，避免"用被禁 API 当 oracle"的循环论证）。
- 引擎里这个题 `requires_grad=false`，所以不做反向梯度比对；若把 `requires_grad` 打开，参考实现的反向会沿着 `matmul/exp/max` 自动微分——但注意 `torch.max` 在并列最大值时梯度只分给其中一个，且真实 FlashAttention 反向是重算 `P`（见追问 3）。

## 5. 静默 Bug 复盘

### 5.1 变体 1：在线更新时旧输出累加器漏乘 $\alpha$

**根因。** `buggy_1` 把

```python
out = out * alpha.unsqueeze(-1) + torch.matmul(scores, v_block)
```

写成

```python
out = out + torch.matmul(scores, v_block)
```

`running_sum` 仍然按 `running_sum * alpha + ...` 正确更新，于是**分母换了基准、分子没换**。

**为什么静默。** 单块路径（`S <= block_size`）下循环只跑一次：第一块 $\alpha=0$，但 `out` 初值本来就是 0，乘不乘 $\alpha$ 结果相同。因此 `normal_aligned`（1 块）、`degenerate_single_token`（1 块）、`degenerate_single_block`（1 块）全部通过（实测 `max_abs_diff=0`）。只有多块时才暴露：

| case | 块数 | 参考 vs `buggy_1` 最大绝对差 |
| --- | --- | --- |
| `prime_shape`（S=37, bs=16） | 3 | 1.10719 |
| `degenerate_block_seven`（S=13, bs=7） | 2 | 0.69955 |
| `noncontiguous_view`（S=23, bs=8） | 3 | 2.27527 |

误差来源是旧块在旧基准下的 $O$ 没有乘 $\alpha$ 换到新基准，而 `scores` 与 $l$ 都用新基准；$O$ 与 $l$ 的尺度不一致，输出静默偏大。2.3 节手算例中偏差约 $0.99986$。误差随块数、分数动态范围（块间最大值差）增大而增大。

**检测与修复。** `prime_shape`、`degenerate_block_seven`、`noncontiguous_view` 的前向数值比对（`rtol=1e-4, atol=1e-5`）全部超差；pytest 里 `test_matches_dense_attention`（含 `S=37,bs=16` 与 `S=13,bs=7`）也会失败。修复只需在 `out` 的旧项上乘 `alpha.unsqueeze(-1)`：

```python
out = out * alpha.unsqueeze(-1) + torch.matmul(scores, v_block)
```

### 5.2 变体 2：循环结束后漏除全局归一化分母 $l$

**根因。** `buggy_2` 的 `m`、`l`、`alpha` 与 `out` 更新都正确，但把最后的 `out = out / running_sum.unsqueeze(-1)` 删掉，直接 `return out.to(dtype)`。

**为什么静默。** $S=1$ 时 $l=e^{0}=1$，除以 1 与不除完全一样，所以 `degenerate_single_token` 通过（实测 `max_abs_diff = 0`）；其余用例全部失败。输出相当于被放大 $l$ 倍（$l_i=\sum_j e^{S_{ij}-m_i}$ 在 1 到 $S$ 之间）。各 case 的实测：

| case | $l$ 均值 / 范围 | 参考 vs `buggy_2` 最大绝对差 |
| --- | --- | --- |
| `normal_aligned`（S=16） | 4.73（1.54～9.91） | 5.19864 |
| `prime_shape`（S=37） | 7.13（1.62～15.89） | 6.54508 |
| `degenerate_block_seven`（S=13） | 4.31（1.56～7.12） | 3.89392 |
| `degenerate_single_block`（S=5） | 2.58（2.15～3.14） | 2.16505 |
| `noncontiguous_view`（S=23） | 5.74（1.68～15.34） | 6.73502 |

**【核算纠偏】** meta 写"`normal_aligned`（S=16, l≈16 量级）输出被放大一个数量级，max_abs_diff ≈ 5.7"。按实测，随机 $\mathcal{N}(0,1)$ 分数下 $l$ 的均值只有 4.73（范围 1.54～9.91），因为 $l=\sum e^{S_{ij}-m_i}$ 中最大值项为 1、其余项被 $e^{-(m_i-S_{ij})}$ 衰减；只有当所有分数都接近 0（完全均匀）时 $l$ 才等于 $S=16$。实测最大差是 **5.19864**（不是 5.7）。"输出被放大 $l$ 倍"的结论正确，但 $l$ 的量级要按分数分布来算，不能直接写 $S$。

**检测与修复。** `normal_aligned` 是第一个 normal 用例，`buggy_2` 在此即失败；`test_matches_dense_attention` 与 `test_single_token_decode_equals_v`（后者反而通过，说明单 token 不是有效回归）都会验证。修复：

```python
out = out / running_sum.unsqueeze(-1)
return out.to(dtype)
```

### 5.3 Bug 复盘表

| 变体 | 根因 | 为什么常规/退化输入能过 | 触发条件 | 被哪个 case / 断言抓到 | 修复方式 |
| --- | --- | --- | --- | --- | --- |
| `buggy_1` | `out` 更新漏乘 `alpha.unsqueeze(-1)`，分母 $l$ 仍正确重缩放 | 单块路径 $\alpha$ 不参与历史累加：`normal_aligned`、`degenerate_single_token`、`degenerate_single_block` 全通过 | 至少 2 个块（`S > block_size`） | `prime_shape`（maxdiff 1.107）、`degenerate_block_seven`（0.700）、`noncontiguous_view`（2.275）；pytest `test_matches_dense_attention` | `out = out * alpha.unsqueeze(-1) + ...` |
| `buggy_2` | 循环后漏 `out = out / running_sum.unsqueeze(-1)` | $S=1$ 时 $l=1$，`degenerate_single_token` 通过 | $S>1$ 且分数非平凡（$l\ne1$） | `normal_aligned`（maxdiff 5.199）等全部非单 token 用例；pytest `test_matches_dense_attention`、`test_block_size_invariance` | 末尾加除法 |

**捕获矩阵**（✓=通过，✗=被抓）：

| case | `buggy_1` | `buggy_2` |
| --- | --- | --- |
| `normal_aligned` | ✓ | ✗ |
| `prime_shape` | ✗ | ✗ |
| `degenerate_single_token` | ✓ | ✓ |
| `degenerate_block_seven` | ✗ | ✗ |
| `degenerate_single_block` | ✓ | ✗ |
| `noncontiguous_view` | ✗ | ✗ |

可见：**单块用例抓不住 `buggy_1`，$S=1$ 抓不住 `buggy_2`**；必须同时覆盖"单块/多块"与"$S=1$/一般 $S$"。

## 6. 面试防伪追问

### 追问 1（meta）：传统三趟 Softmax Attention 的 HBM 读写复杂度与 $S$ 成什么关系？FlashAttention 通过 Tiling + Online Softmax 把 HBM 读写降到什么级别？

**朴素实现（PyTorch eager attention）** 会显式物化 `[S, S]` 分数矩阵：$QK^\top$ 写一次分数，softmax 读分数并写概率，$P V$ 再读概率。每个中间张量都要往返 HBM，总流量与 $S^2$ 成正比（$O(S^2\cdot D)$ 量级），显存占用也是 $O(S^2)$。**FlashAttention** 把 Q/K/V 切成 SRAM 能容纳的 tile，在片上融合 $QK^\top$ → online softmax → $PV$，永不把 $[S,S]$ 写回 HBM：HBM 只读写 Q/K/V/O 各一次，总流量降到 $O(S\cdot D)$，显存占用降到 $O(S\cdot D)$。代价是计算量不变（仍是 $O(S^2 D)$ FLOPs），本质是"用算力换 HBM 带宽/显存"，在长序列下把 Memory-bound 的三趟实现变成 Compute-bound 的单趟实现。

**数字核算（$B=1,H=32,S=8192,D=128$, fp16）。**

| 项目 | 计算 | 结果 |
| --- | --- | --- |
| 单 head 分数矩阵 | $8192^2\times2\text{ B}$ | $134{,}217{,}728\text{ B}=128\text{ MiB}$ |
| 32 head 分数矩阵 | $128\text{ MiB}\times32$ | $4\text{ GiB}=4.295\text{ GB}$ |
| 朴素 4 趟（写分数、读分数、写概率、读概率） | $4\times4\text{ GiB}$ | $16\text{ GiB}=17.18\text{ GB}$ → $17.18\times10^9/3.35\times10^{12}\approx5.1\text{ ms}$ |
| 朴素 6 趟（softmax 多 pass 口径） | $6\times4\text{ GiB}$ | $24\text{ GiB}=25.77\text{ GB}$ → $7.7\text{ ms}$ |
| Flash 只读写 Q/K/V/O | $4\times8192\times128\times2\times32$ | $268.4\text{ MB}$ → $80.1\text{ µs}$ |
| 提速（HBM 流量比） | $25.77/0.2684\approx96$（6 趟）；$17.18/0.2684\approx64$（4 趟） | 约 1～2 个数量级 |

**【核算纠偏】** meta 的 roofline 写"24GB / 3.35TB/s ≈ 7.2ms"与"约 1/90"：24 GiB 实际是 25.77 GB，按字节算是 7.69 ms；"约 90 倍"在 6 趟口径下更接近 96 倍。这些是单位口径（GiB vs GB）与 pass 计数差异，不影响数量级结论。

**再看算力下限（重要纠偏）。** 单 head 每层 FLOPs：

$$2S^2D\;(QK^\top)+2S^2D\;(PV)=4\times8192^2\times128=3.436\times10^{10}.$$

但一层有 $H=32$ 个 head，**整层总 FLOPs** $=32\times3.436\times10^{10}=1.0995\times10^{12}$（约 1.10 TFLOP）。按 H100 稠密 FP16 tensor core 约 1000 TFLOPS 估算，整层计算下限约 **1.10 ms**，而不是单 head 的 0.034 ms。与 HBM 下限 0.08 ms 相比，计算下限高约 14 倍——**大 $S$ 下 FlashAttention 是强 Compute-bound**，HBM 优化只是把内存时间压到不再成为瓶颈。meta 用"单 head 的 0.034ms"对比"整卡 HBM 的 0.08ms"是口径不一致；正确比较应用整层 1.10 ms vs 0.08 ms。算术强度也可核对：整层 FLOPs $4S^2D$（每 head）对应读写 $8SD$ 字节（Q/K/V/O 各一次，fp16），强度 $=4S^2D/(8SD)=S/2=4096\text{ FLOP/byte}$（meta 写的 8192 高估了 2 倍）。H100 的 FP16 稠密拐点约 $1000\text{ TFLOPS}/3.35\text{ TB/s}\approx300\text{ FLOP/byte}$；4096 仍远高于它，**Compute-bound 的结论不变**（meta 的约 80 更接近上一代/保守口径）。

### 追问 2（meta）：Online Softmax 为什么必须用 $e^{m_{\text{old}}-m_{\text{new}}}$ 对已经累加的输出/分母做重缩放？如果只用最终最大值会怎样？

**原因。** 流式分块时无法预知全局最大值：第 $t$ 块处理完后可能发现更大的分数，导致 $\exp$ 的基准从 $m_{\text{old}}$ 变成 $m_{\text{new}}$。之前块里每个 $e^{S_{ij}-m_{\text{old}}}$ 都相对新基准多乘了 $e^{m_{\text{new}}-m_{\text{old}}}$，所以必须把旧累加器乘 $\alpha=e^{m_{\text{old}}-m_{\text{new}}}$ 换到新基准，否则不同块的有效权重尺度不同，直接相加不是任何一致的 softmax 权重。数学上这是结合律的体现：

$$\sum_{j\in\text{历史}}e^{S_{ij}-m_{\text{new}}}=e^{m_{\text{old}}-m_{\text{new}}}\sum_{j\in\text{历史}}e^{S_{ij}-m_{\text{old}}}.$$

$\alpha$ 同时作用在 $l$ 与 $O$ 两个累加器上。等价地说，online softmax 把"归一化"推迟到最后一次除法，中途只维护未归一化量。

**数字核算（重算）。** 第一块分数 $[0,0]$：$m_{\text{old}}=0$、$l_{\text{old}}=2$、$O_{\text{old}}=v_1+v_2$。第二块出现分数 $10$：$m_{\text{new}}=10$，$\alpha=e^{0-10}=4.53999\times10^{-5}$。

- 正确：$l=4.53999\times10^{-5}\times2+1=1.0000908$；$O=4.53999\times10^{-5}\times(v_1+v_2)+v_3$，旧块贡献被正确压到 $4.54\times10^{-5}$ 量级；
- 不乘 $\alpha$（只错在 $O$ 上）：$l$ 仍为 1.0000908，但 $O=v_1+v_2+v_3$，旧块被当成与 score=10 同量级，权重被放大约 $e^{10}\approx22026$ 倍（2.3 节手算例实测输出从 1.99986 变成 2.99973）。
- 漏掉最后除以 $l$：若 $S=16$ 且所有分数都等于 0，则 $l=16$，输出被整体放大 16 倍；对随机分数（$\mathcal{N}(0,1)$、$S=16$），实测 $l$ 均值 4.73，最大差 5.20。

### 追问 3（meta）：FlashAttention 反向传播为什么选择"重算"而不是保存 $[S,S]$ 注意力矩阵？重算的额外 FLOPs 代价有多大？

**原因。** 反向需要 $P=\operatorname{softmax}(S)$ 来计算 $dV=P^\top dO$、$dS=(dO\,V^\top-dV)\odot P$ 等项。若前向保存 $P$，显存是 $O(S^2)$，每层每头一份，长上下文下不可承受；FlashAttention 只保存 $O$ 与 $m/l$ 这些 $O(S)$ 的统计量，反向时用 Q/K/V 分块重新计算 $S$ 与 $P$，用一次额外前向等价算力换掉 $O(S^2)$ 的显存与 HBM 流量。这是典型的 "recompute trade FLOPs for memory"，在 GPU 上算力远比 HBM 带宽/显存便宜。

**数字核算（7B 模型：$L=32$ 层、$H=32$ 头、$S=8192$、$D=128$、fp16）。**

- 保存 $P$：$L\cdot H\cdot S^2\cdot2\text{ B}=32\times32\times8192^2\times2=1.3744\times10^{11}\text{ B}\approx137.4\text{ GB}$（128 GiB），远超单卡 80 GB，根本放不下。
- 重算额外 FLOPs：$2S^2D$ per head per layer $=2\times8192^2\times128=1.718\times10^{10}$；乘 $H=32$、$L=32$（共 1024 个 head-layer）得 $1.759\times10^{13}$ FLOP，约 **17.6 TFLOP**。
- 在 300 TFLOPS 有效算力下约 $17.6/300\approx0.059\text{ s}$，相比省下的 137 GB 显存完全不值一提。

### 追问 4（meta 之外）：FlashAttention 是"精确注意力"还是近似？online softmax 与标准 softmax 的数值差异来自哪里？

**是精确的（exact）**：online softmax 只是重新排列了求和与缩放的顺序，数学上严格等于标准 softmax attention，不丢任何 token；它与稀疏注意力、线性注意力（如 Linformer/Performer）或低秩近似有本质区别——后者改变的是模型可表达的注意力函数，FlashAttention 只改变计算顺序与访存方式。

**数值差异来源**：(1) 分块改变累加顺序（浮点加法不满足结合律）；(2) 每块内部先减当前块最大值再 exp、之后用 $\alpha$ 换基准，与一次性减全局最大值再 exp 的舍入路径不同；(3) fp16/bf16 输入统一升 fp32 累加后再 cast 回，cast 本身也有舍入。实测同一输入不同 `block_size` 之间最大差约 $3.6\times10^{-7}$（fp32），与稠密 oracle 在 `1e-5` 内一致。工程上把累积统计量保持 fp32 是标准做法。

**额外追问（顺带）：为什么本原型不是"完整"的 FlashAttention？** 它只对 K/V 分块，每块分数是 `[B,H,S,block]`，仍然把整个 `out` `[B,H,S,D]` 与 `m/l` `[B,H,S]` 存在 HBM；真实 FlashAttention 同时对 Q 分块（每块 `[block_q, D]`），块内分数是 `block_q × block_k`（如 $128\times128$ fp16 $\approx$ 32 KiB）常驻 SRAM，`out` 累加器也按 Q 块驻留寄存器/SRAM，并配合双缓冲、warp 级并行、tensor core MMA、causal mask 与 dropout 支持。本题原型的价值在于**用纯 PyTorch 把 online softmax 的数学与"不物化 $[S,S]$"的访存语义显式写出来**；掌握后再看 `T4-02` 的 Triton 融合 softmax 与真实 FlashAttention kernel 会顺畅得多。

### 追问 5（meta 之外）：如果序列长度非常大，FlashAttention 一定更快吗？什么情况下它反而不划算？

不一定。FlashAttention 的收益来自"避免 HBM 往返 $[S,S]$"，而代价是：
- 额外的 online 重缩放（每块一次 `exp`、两次乘加）与更复杂的 kernel 调度；
- 小 $S$（如 $S\le128$）时，$[S,S]$ 能放进 SRAM/L2，朴素实现本来就快，FlashAttention 的 tile 启停开销与低并行度（$B\cdot H$ 小）反而可能更慢；
- 需要精确反向时还要重算，算力紧张的场景（batch 很大、compute-bound）重算会带来约 1/3 的额外 FLOPs；
- 对稀疏/causal 场景，纯 causal 可省一半计算，但带任意 mask、滑动窗口、ALiBi 等复杂 mask 的实现复杂度上升。

工程上要按形状（$B,H,S,D$）、硬件（SRAM 大小、tensor core）、是否需要反向、是否有 mask 来选择 kernel；vLLM/FlashAttention 库通常会按 $S$、head 数、dtype 做启发式分派。这也解释了为什么本题只是在 CPU 上验证数学与访存语义，真正的性能结论必须回到 roofline 与实测。

## 7. 常见误区与边界清单

1. **漏乘 $\alpha$**：只更新 `l` 的 `alpha` 而忘了 `out` 的，导致分子分母基准不一致；单块时看不出来。正确：`out = out * alpha.unsqueeze(-1) + matmul(scores, v_block)`。
2. **漏除最终 $l$**：返回未归一化的加权和；$S=1$ 时 $l=1$ 恰好正确，掩盖问题。正确：循环后 `out = out / running_sum.unsqueeze(-1)`。
3. **物化 $[S,S]$**：先算 `scores = q @ k.T` 再整体 softmax；显存与 HBM 流量都是 $O(S^2)$，违反题意，也会被 profiler 内存测试与代码审查抓住。正确：循环内只切片 `[B,H,S,block]`。
4. **尾块补零**：把最后一块的 K/V 补零参与 softmax，等价于加入额外"假 key"（分数可能为 0），改变权重并污染输出；正确：按实际长度切片，或对 padding 位置的分数 mask 成 $-\infty$。
5. **初始化写成 $m=0$ 或 $l=1$**：若第一块最大值小于 0，$m=0$ 会让 $e^{S-m}>1$ 但尚可；更严重的是第一块 $\alpha=e^{0-m_{\text{new}}}$ 不为 0，历史（本来为 0）虽无影响，但若 $m_{\text{old}}=0$ 而第一块最大值 $<0$，$\alpha>1$ 会放大初值 0 仍为 0，数值上可能掩盖问题；真正的问题是 $l$ 初值若写成 1 会多加 1。正确：$m=-\infty$、$l=0$、$O=0$。
6. **$\exp$ 前不减最大值**：直接 `exp(scores)`，分数稍大就溢出成 `inf`，进而 `inf/inf=NaN`。正确：每块先更新 `new_max`，再 `exp(scores - new_max)`；历史项用 $\alpha$ 换基准。
7. **dtype 处理错误**：全程 fp16 累加会丢精度/溢出；最后忘记 cast 回 `q.dtype` 或把 `dtype` 取成 `k.dtype` 会违反输出契约。正确：内部 fp32，输出 `.to(q.dtype)`。
8. **把 `block_size` 当成"必须是 2 的幂"**：`block_size=7` 这种非 2 次幂完全合法，循环用 `range(0, S, block_size)` 与 `min(start+block_size, S)` 即可；不要写 `S // block_size` 假设整除。
9. **非连续输入上做 `.view`/原地操作**：`transpose(1,2)` 后的 q/k/v 直接用逻辑算子即可；不要对 `scores`/`out` 做假设连续性的操作，也不必手动 `.contiguous()`（会多拷贝）。
10. **把 "online softmax" 当成近似**：它精确等价；误差只来自浮点舍入。面试时若说"FlashAttention 近似注意力"是明显错误。
11. **忽略 `q32 * scale` 在循环内重复计算**：参考实现每块重算一次 `q32 * scale`（小开销）；生产 kernel 会预缩放或把 scale 融进 matmul，属于性能优化点，不是正确性问题。
12. **$S=1$ 与单块回归不足**：它们分别放过了 `buggy_2` 与 `buggy_1`；测试必须同时包含多块与 $S>1$ 的用例（如 S=37/bs=16、S=13/bs=7、S=23/bs=8）。

### 7.1 对应 meta `edge_cases` 的覆盖核对

| meta edge_case | 本讲义的落点与验收 |
| --- | --- |
| 禁止实例化完整 $[S,S]$，只能分块加载 K/V、在线更新 $m/l/O$ | 2.2、4.2、4.3 不变量 7；`test_does_not_materialize_full_score_matrix`（profiler 内存阈值）；`banned_calls` 禁止 softmax/SDPA |
| $S$ 不能被 `block_size` 整除（S=37, bs=16），尾块按实际长度、不得补零 | 2.4、3.3、4.2；`prime_shape`（块长 16/16/5）；`test_matches_dense_attention` |
| $S=1$ 单 Token Decode：输出逐位等于 $V$ | 2.3、4.3 不变量 3；`degenerate_single_token` 与 `test_single_token_decode_equals_v`（`atol=0`） |
| `block_size >= S` 单块路径：$\alpha=e^{-\infty-m}=0$ 初始化必须正确 | 2.2、4.2；`degenerate_single_block`（bs=64, S=5） |
| `block_size=7` 非 2 次幂的多块循环仍需与全量 softmax 对齐 | 3.3、4.3；`degenerate_block_seven`（7+6）与 `test_block_size_invariance` 的 1/5/16/64 |
| 非连续 q/k/v（transpose(1,2)）必须正确处理 | 3.4、4.3 不变量 8；`noncontiguous_view` 与 `test_noncontiguous_matches_contiguous` |
| 输出 dtype 与输入一致，内部 fp32 累加 | 3.1、4.1、4.3 不变量 6；`test_output_dtype_preserved`（fp32/fp16/bf16） |
| 不同 `block_size` 数值一致 | 2.4、4.3 不变量 2；`test_block_size_invariance`（实测最大差 $\le3.6\times10^{-7}$） |

## 8. 延伸与关联

**关联题目。**

- `T1-03`（带 causal mask 的 GQA 注意力）：标准三步注意力；把它的 $QK^\top$、softmax、$PV$ 换成 online 分块，就是本题。GQA 的 KV 头共享在真实 FlashAttention 中还要处理 head 映射。
- `T1-04`（KV Cache 的 Prefill/Decode）：Prefill 阶段是长 $S$ 的注意力（本题场景）；Decode 阶段 $S_q=1$、$S_k$ 很长，online softmax 同样适用（甚至更自然，因为只有一个 query 行）。
- `T2-01`（LogSumExp 数值稳定）：softmax 的减最大值与 online 重缩放是 LogSumExp 在分块流式场景的推广；先理解 logsumexp 再看 online softmax 会轻松很多。
- `T4-02`（Triton fused softmax）：把"逐行归约 + exp + 归一化"融合成单个 kernel 的练习，是本题走向真正 GPU kernel 的第一步；`T4-03`（RMSNorm 融合）与 `T4-04`（W4A16 GEMV）延续"SRAM 驻留 + 减少 HBM 往返"的主题。
- `T3-02`（W8A8 量化）：另一个"用访存/算力换性能"的 T3 题，对照两者的 roofline 分析框架。

**推荐资料（真实存在）。**

- 论文：*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*（Dao, Fu, Ermon, Rudra, Ré；NeurIPS 2022）；*FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*（Dao, 2023）；*Online normalizer calculation for softmax*（Milakov & Gimelshein, 2018）；*Self-attention Does Not Need $O(n^2)$ Memory*（Rabe & Staats, 2021）。
- 框架/源码：PyTorch `torch.nn.functional.scaled_dot_product_attention` 文档与 FlashAttention 后端；xFormers 的 memory-efficient attention；Triton 官方教程中的 fused attention 示例；FlashAttention 官方仓库（`flash-attention`）。
- 工程阅读：Dao 的 FlashAttention 论文第 3 节（online softmax 与 tiling）与第 4 节（反向重算）——与本题公式一一对应。

**下一题怎么学。** 建议先做 `T4-02`（Triton 行融合 softmax）：把本题的 online softmax 归约搬进 Triton kernel，亲手处理 block 切分、`tl.max/tl.sum` 与 masking；若更想继续算法侧，则回看 `T1-03` 的 causal mask 与 GQA，思考如何在分块循环里加入 causal 跳过与 head 映射。无论如何，先把 2.3 的手算例子默写一遍，确认 $\alpha$ 与 $l$、$O$ 的更新不再写错。

## 9. 自测题

**题 1（数值核算）** $S=3$、$D=1$、`block_size=2`，每个 query 的分数为 $[0,0,10]$，$v=[[1],[0],[2]]$。请按 online softmax 计算：块 1 的 $m,l,O$；块 2 的 $\alpha$、新 $m$、$l$、$O$；最终输出；真实 softmax 权重；以及 `buggy_1`（漏乘 $\alpha$）与 `buggy_2`（漏除 $l$）的输出。

**题 2（边界）** $S=2$、分数全为 0、$v_0=[1,0]$、$v_1=[0,1]$、`block_size=2`：正确输出与 `buggy_2` 输出分别是什么？$S=1$ 时为什么 `buggy_2` 能通过？`block_size >= S` 时 `buggy_1` 为什么能通过？

**题 3（找错）** 下面分块循环有两个静默 bug，指出它们，并说明每个 bug 会被本测试套件的哪些 case 抓住、哪些 case 会放过：

```python
for start in range(0, seq, block_size):
    end = min(start + block_size, seq)
    k_block = k32[..., start:end, :]
    v_block = v32[..., start:end, :]
    scores = torch.matmul(q32 * scale, k_block.transpose(-1, -2))
    block_max = scores.max(dim=-1).values
    new_max = torch.maximum(running_max, block_max)
    alpha = torch.exp(running_max - new_max)
    scores = torch.exp(scores - new_max.unsqueeze(-1))
    running_sum = running_sum * alpha + scores.sum(dim=-1)
    out = out + torch.matmul(scores, v_block)   # 行 A
    running_max = new_max
return out.to(dtype)                            # 行 B
```

**题 4（roofline 核算）** $B=1,H=32,S=8192,D=128$, fp16：

1. 单 head 的 $[S,S]$ 分数矩阵占多少字节？32 个 head 合计多少 GiB？
2. 朴素三趟至少读写几次分数/概率矩阵？按 $3.35\text{ TB/s}$ 分别估算 4 趟与 6 趟的 HBM 时间。
3. FlashAttention 只读写 Q/K/V/O 的 HBM 流量与时间是多少？相对 6 趟的流量比是多少？
4. 整层 $QK^\top+PV$ 的 FLOPs 是多少？按 1000 TFLOPS 计算下限是多少？算术强度是多少 FLOP/byte？为什么说它是 Compute-bound？

**题 5（尾块与分块不变性）** $S=37$、`block_size=16`：

1. 各块长度是多少？参考实现如何切片？
2. 如果把最后一块补零到 16 个 key（$k=0,v=0$），会对 softmax 产生什么影响？为什么结果是错的？
3. 实测 `block_size` 取 1/5/16/64 相对 37 的最大差是多少？这说明什么？

<details>
<summary>参考答案（点击展开）</summary>

**题 1**

- 真实权重：$[e^{-10},e^{-10},1]/(1+2e^{-10})=[4.5396\times10^{-5},\;4.5396\times10^{-5},\;0.9999092]$；真实输出 $=4.5396\times10^{-5}\times1+4.5396\times10^{-5}\times0+0.9999092\times2=1.9998636$。
- 块 1：分数 $[0,0]$，$m^{(1)}=0$，$\alpha^{(1)}=0$，$l^{(1)}=2$，$O^{(1)}=v_0+v_1=1+0=1$。
- 块 2：分数 $[10]$，$m^{(2)}=10$，$\alpha^{(2)}=e^{-10}=4.53999\times10^{-5}$；$l^{(2)}=2\alpha+1=1.0000908$；$O^{(2)}=\alpha\times1+2=2.0000454$。
- 最终 $O=2.0000454/1.0000908=1.9998636$。
- `buggy_1`（`out` 不乘 $\alpha$）：$O^{(2)}=1+2=3$，$O=3/1.0000908=2.9997276$，误差约 0.99986。
- `buggy_2`（不除 $l$）：返回 $O^{(2)}=2.0000454$，误差约 0.000182（本例 $l\approx1$，误差小）。

**题 2**

- $S=2$ 全 0 分数：$m=0$、$l=2$、$O=v_0+v_1=[1,1]$；正确输出 $O/l=[0.5,0.5]$；`buggy_2` 返回 $[1.0,1.0]$（被放大 2 倍）。
- $S=1$：只有一个 key，分数 $S_{00}$，$m=S_{00}$，$e^{S_{00}-m}=e^0=1$，$l=1$，$O=v$；除以 1 与不除完全相同，所以 `buggy_2` 通过。
- `block_size >= S`：循环只执行一次，初始 $O=0$，$\alpha=0$，`out = out * alpha + ...` 与 `out = out + ...` 都得到 $O=P_1V_1$；$\alpha$ 不参与任何历史项，所以 `buggy_1` 通过。

**题 3**

- **bug A（行 A）**：`out` 更新漏乘 `alpha.unsqueeze(-1)`，而 `running_sum` 乘了 `alpha`。单块路径（`normal_aligned`、`degenerate_single_token`、`degenerate_single_block`）通过；多块路径失败：`prime_shape`（maxdiff 1.107）、`degenerate_block_seven`（0.700）、`noncontiguous_view`（2.275）；pytest `test_matches_dense_attention` 失败。正确：`out = out * alpha.unsqueeze(-1) + torch.matmul(scores, v_block)`。
- **bug B（行 B）**：循环后漏 `out = out / running_sum.unsqueeze(-1)`。`degenerate_single_token`（$l=1$）通过；`normal_aligned`（maxdiff 5.199）、`prime_shape`（6.545）、`degenerate_block_seven`（3.894）、`degenerate_single_block`（2.165）、`noncontiguous_view`（6.735）全部失败；pytest `test_matches_dense_attention`、`test_block_size_invariance` 失败。正确：return 前先除以 `running_sum.unsqueeze(-1)` 再 cast。

**题 4**

1. 单 head：$8192^2\times2=134{,}217{,}728\text{ B}=128\text{ MiB}$；32 head：$128\text{ MiB}\times32=4\text{ GiB}=4.295\text{ GB}$。
2. 朴素三趟中，$QK^\top$ 写分数、softmax 读分数写概率、$PV$ 读概率 → 至少 4 趟（2 写 2 读）。4 趟：$4\times4\text{ GiB}=16\text{ GiB}=17.18\text{ GB}$，$17.18\times10^9/3.35\times10^{12}\approx5.13\text{ ms}$；6 趟：$24\text{ GiB}=25.77\text{ GB}$，约 $7.69\text{ ms}$。
3. Flash：$4\times8192\times128\times2\times32=268{,}435{,}456\text{ B}=268.4\text{ MB}$；时间 $268.4\times10^6/3.35\times10^{12}\approx80.1\text{ µs}$；相对 6 趟流量比 $25.77/0.2684\approx96$ 倍（4 趟口径约 64 倍）。
4. 单 head FLOPs $=2S^2D+2S^2D=4\times8192^2\times128=3.436\times10^{10}$；整层 $H=32$：$32\times3.436\times10^{10}=1.0995\times10^{12}$ FLOP。1000 TFLOPS 下 $1.0995\times10^{12}/10^{15}\approx1.10\text{ ms}$。算术强度 $=4S^2D/(8SD)=S/2=4096\text{ FLOP/byte}$。H100 稠密 FP16 拐点约 $1000/3.35\approx300\text{ FLOP/byte}$，4096 远高于它，且计算下限 1.10 ms 远大于 HBM 下限 0.08 ms，因此是 Compute-bound。

**题 5**

1. 块长：`start=0 → [0:16]`（16）、`start=16 → [16:32]`（16）、`start=32 → [32:37]`（5），共 3 块。参考实现用 `end = min(start + block_size, seq)`，最后一块按实际长度 5 切片。
2. 补零到 16 意味着加入 11 个虚拟 key：$q\cdot 0/\sqrt{D}=0$，对应分数 0、$v=0$。它们在 softmax 中贡献 $e^{0-m}$ 的权重，相当于凭空多出 11 个"中性"token，改变了归一化分母并稀释真实 key 的权重（若真实分数都小于 0，它们甚至会主导输出）。结果不再等于真实注意力。正确做法是切片到实际长度，或对 padding 位置的分数 mask 为 $-\infty$ 后再做 `exp`（mask 后其概率为 0）。
3. 实测最大差：`block=1` 为 $3.58\times10^{-7}$，`block=5` 为 $2.98\times10^{-7}$，`block=16` 为 $2.38\times10^{-7}$，`block=64` 为 0（与 37 同属单块/等价分块）。说明 `block_size` 只改变分块与浮点累加顺序，不改变数学语义；差异在 fp32 舍入量级，远小于测试容差。

</details>
