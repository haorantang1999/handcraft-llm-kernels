# T4-03 · Triton 融合算子：RMSNorm + 残差相加融合前向 Kernel · 教学讲义

> 难度 **Medium** · 限时 30 min · 考点：triton / rmsnorm / residual / fusion / memory-bound / mixed-precision · 真实场景：vLLM、SGLang 等推理引擎每层调用的 `fused_add_rmsnorm`（LLaMA 系 Pre-Norm 残差流）。

> 命名说明：目录名沿用 manifest 的 slug `triton_fused_rmsnorm_fwd`；公开 API 以 meta/starter 的 signature 为准，即 `triton_fused_add_rmsnorm(x, residual, weight, eps=1e-6) -> (out, h)`。

## 0. 学习目标

学完本节，你应该能独立做到：

1. 写出/解释"一个 program 处理一整行、一次 kernel 同时输出 `out` 与 `h`"的融合 Add+RMSNorm kernel，说清 `x`、`residual`、`h`、`weight`、`out` 五个张量在寄存器与 HBM 之间的流转。
2. 正确处理 $D$ 非 2 次幂（$D=3584$、`BLOCK_SIZE=4096`）时的三条铁律：越界 lane 置 0、均值除以真实 $D$、统计量在 float32 中累加并做 rsqrt。
3. 独立完成 Prefill 与 Decode 两种场景的 HBM 流量与延迟账本，解释为什么 FLOPs 占比不到 1% 的算子仍是推理框架的核心融合靶点。
4. 看到 $D=3584$ 输出整体偏大约 6.9% 或 FP16 大激活输出整片 0 时，能在 30 秒内定位到"除以 `BLOCK_SIZE`"或"fp16 平方溢出"，并给出精确修复。

## 1. 题目在考什么

### 1.1 考点定位

这道题把 T4-01 的"逐元素融合"与 T4-02 的"行内归约"合在一起，面试官重点考察：

- **融合算子的数据流设计**：`h = x + residual` 既要写回作为下一层的残差流，又要立刻用于归一化；一次 kernel 同时产出两个输出，避免"写 `h` 再读 `h`"的 HBM 往返。这是 vLLM/SGLang 里 `fused_add_rmsnorm` 存在的根本原因。
- **非 2 次幂维度的 mask 与分母**：$D=3584$、`BLOCK_SIZE=4096` 时，512 个越界 lane 不能污染平方和，且均值必须除以 3584 而不是 4096。这是"看起来对、实际系统性偏大 6.9%"的经典陷阱。
- **混合精度**：FP16 的平方在 $|h|>256$ 时上溢为 $+\infty$；统计量、rsqrt、乘法必须在 fp32 中完成，写回时再 cast。BF16 的指数范围与 fp32 相同，但尾数只有 7 位，同样需要 fp32 累加。
- **残差流的语义**：`h` 是新的残差状态，必须返回给下一层继续累加；返回值顺序是 `(out, h)`，两者 shape/dtype 都要与 `x` 一致。

### 1.2 与真实系统的对应

- **RMSNorm**：Zhang & Sennrich（NeurIPS 2019）提出 *Root Mean Square Layer Normalization*，去掉 LayerNorm 的均值中心化与偏置，只保留均方根归一化与可学习缩放 $\gamma$；LLaMA 系列（Touvron 等，2023）采用 RMSNorm + Pre-Norm 结构。
- **`fused_add_rmsnorm`**：vLLM 的 CUDA ops、SGLang 的 kernels 都提供这个融合算子，语义是：给定当前输入 `x`、残差 `residual`、权重 `weight`，计算 `residual += x`（或 `h = x + residual`），再对 `h` 做 RMSNorm 写到 `x`/输出。很多实现是**原地更新**（`residual` 变成 `h`，`input` 变成 `out`）；本题为了看清数据流，返回 `(out, h)` 两个新张量，数学语义等价。
- **TensorRT-LLM**、**llama.cpp** 等也有各自的 Add+RMSNorm 融合实现；在 Prefill 阶段它减少 HBM 流量与 kernel launch，在 Decode 阶段则主要省 launch 与中间张量。
- 本题的简化点：不支持 bias、不支持权重广播以外的 shape、不做原地更新、不做反向传播；但前向的数学、mask、混合精度、双输出数据流与工业实现一致。

### 1.3 在 24 题体系中的位置

- **前置题**：`T1-01`（混合精度安全版 RMSNorm 与 SwiGLU）给出 RMSNorm 的数学定义、eps、fp32 统计量与 dtype 还原；本题把它搬到 Triton，并加入残差融合与双输出。
- **关联题**：`T4-01`（elementwise SwiGLU）共享 HBM 账本方法，但本题有行内归约；`T4-02`（row-wise softmax）同样是一行一个 program 的归约，对比"max/sum"与"平方和 + rsqrt"；`T4-04`（W4A16 GEMV）是另一种行级归约（点积）。
- **后续**：`T1-03`（Causal GQA）与 `T1-04`（KV Cache Decode）中的残差流、Pre-Norm 结构会反复调用这个算子；理解它之后，看推理框架的 `model_runner` 会更轻松。`mock_fit` 为 `["T1", "T3"]`。

## 2. 数学推导

### 2.1 RMSNorm 的定义

对一行 $h \in \mathbb{R}^D$（$D$ 为隐藏维度，即 `hidden_size`），RMSNorm 定义为

$$
\operatorname{RMS}(h) = \sqrt{\frac{1}{D}\sum_{j=0}^{D-1} h_j^2},
$$

$$
y_j = \frac{h_j}{\sqrt{\frac{1}{D}\sum_{k=0}^{D-1} h_k^2 + \varepsilon}} \cdot w_j, \qquad j=0,\dots,D-1.
$$

其中 $w \in \mathbb{R}^D$ 是可学习的缩放参数（gamma），$\varepsilon$ 是防除零的小常数（默认 $10^{-6}$）。把 $1/\sqrt{\cdot}$ 写成 `rsqrt`（reciprocal square root）是为了减少一次除法：

$$
\operatorname{inv\_rms} = \operatorname{rsqrt}(\text{mean\_sq}+\varepsilon), \qquad y_j = h_j\cdot \operatorname{inv\_rms}\cdot w_j.
$$

与 LayerNorm 的区别：LayerNorm 还要减去均值并估计方差（$\frac{1}{D}\sum (h_j-\mu)^2$），且通常带偏置；RMSNorm 只归一化二阶矩，不做中心化。它假设激活的均值偏移可以由后续线性层/缩放吸收，计算上少一次归约与均值减法，在 Transformer 中精度与 LayerNorm 相当。数学差异的例子：$h=[10,10,10,10]$，RMSNorm 输出（$w=1,\varepsilon\approx0$）为 $[1,1,1,1]$；LayerNorm 先减均值得到 $[0,0,0,0]$，除以 $\sqrt{0+\varepsilon}$ 后输出 $[0,0,0,0]$。RMSNorm 保留了（缩放后的）直流分量，LayerNorm 则把它消掉。

### 2.2 残差相加与双输出

题目要求的一次融合为：

$$
h_j = x_j + \text{residual}_j, \qquad
\text{out}_j = \frac{h_j}{\sqrt{\frac{1}{D}\sum_k h_k^2 + \varepsilon}}\cdot w_j.
$$

`h` 必须写回（下一层继续累加残差），`out` 是归一化结果。注意：`h` 的统计量应使用**寄存器中的 fp32 $h$**，而不是写回 fp16 后再读出的舍入值；参考实现正是先在 fp32 里算 `h`、`mean_square`、`normed`，同时把 fp32 `h` 隐式 cast 写回 `h` 张量。这样统计量精度更高，返回的 `h` 满足"与 `x + residual` 在输出 dtype 的舍入误差内一致"。

### 2.3 `eps` 与全 0 输入

当 $h=0$ 时，均方值为 0；如果没有 eps，`rsqrt(0)=Inf`，随后 $0\times\infty=\mathrm{NaN}$。加上 eps 后：

$$
\operatorname{inv\_rms} = \frac{1}{\sqrt{0+10^{-6}}} = 1000,
$$

$y_j = 0\times1000\times w_j = 0$，输出全 0 且有限。注意 eps 必须加在 `rsqrt` 的**参数里**（`rsqrt(mean_sq + eps)`），而不是加在 `rsqrt` 结果上（`rsqrt(mean_sq) + eps`），否则全 0 行仍会得到 Inf。eps 也不能取太大（如 $10^{-2}$），否则会扭曲小激活的归一化；$10^{-6}$ 是 LLaMA 系常用值。对于 $h$ 量级为 $10^3$ 的激活，均方值约 $10^6$，eps 完全可以忽略。

### 2.4 误差分析一：均值错除以 `BLOCK_SIZE`

设真实特征维度 $D=3584$，`BLOCK_SIZE = next_power_of_2(3584) = 4096`，越界 lane 的 $h$ 被 `other=0.0` 置零，平方和记为 $S=\sum_{j=0}^{D-1} h_j^2$。

- 正确：$\text{mean\_sq} = S/D$；
- 错误（除以 `BLOCK_SIZE`）：$\text{mean\_sq}' = S/4096 = \frac{3584}{4096}\cdot\frac{S}{3584} = 0.875\cdot\text{mean\_sq}$。

于是

$$
\operatorname{inv\_rms}' = \frac{1}{\sqrt{0.875\cdot\text{mean\_sq}+\varepsilon}}
\approx \sqrt{\frac{4096}{3584}}\cdot\operatorname{inv\_rms}
= \sqrt{1.142857}\cdot\operatorname{inv\_rms}
\approx 1.069045\cdot\operatorname{inv\_rms}.
$$

整行输出被放大 **约 6.90%**。如果 $D$ 恰好是 2 的幂（如 512，`BLOCK_SIZE=512`），两个分母相同，错误完全不可见。这就是为什么测试同时包含 `normal_pow2`（$D=512$）与 `prime_cols`（$D=3584$）：前者保证正确实现在对齐维度上不出问题，后者击穿错误分母。

如果误以为"32 层会放大 $1.069^{32}\approx8.47$ 倍"需要谨慎：单层确实会整体放大 1.069 倍，但下一层的 RMSNorm 会重新归一化，所以实际网络中的误差不会简单按 32 次幂线性累积；它更多表现为每层的归一化尺度偏移、残差流与权重之间的比例改变、attention/FFN 输入分布漂移，最终造成 logits 偏移与生成质量下降。$1.069^{32}$ 可以作为"偏差量级"的直观提醒（正确计算：$1.069045^{32}\approx8.47$，meta 中的 8.6 是近似值），但不是严格的误差传播模型。

### 2.5 误差分析二：越界 lane 未置 0

`BLOCK_SIZE - D = 512` 个越界 lane。若 load 时没有用 `other=0.0` 置零（例如读到未初始化/garbage，或错误地填了 1 之类的值），平方和会多出这 512 个 lane 的贡献。假设它们每个的 $h^2\sim1$（与正常激活同量级），则

$$
\frac{S'}{S} = \frac{3584+512}{3584} = 1.142857,
$$

输出变为原来的 $1/\sqrt{1.142857}=0.935414$，即缩小 **约 6.46%**。与"除以 `BLOCK_SIZE`"造成的放大 6.90% 方向相反、量级相同；两个错误叠加时可能互相掩盖一部分，让排查更困难。若越界 lane 读到的是垃圾大值（如 $10^6$），平方和会被彻底支配，输出趋近 0，甚至溢出成 Inf/NaN。

**手算小例子（$D=3$、`BLOCK_SIZE=4`）**：设 $h=[1,2,2]$，正确平方和 $S=1+4+4=9$，均方值 $S/3=3$。若 1 个越界 lane 被填成 0，平方和仍为 9，除以 `BLOCK_SIZE=4` 得 2.25；$1/\sqrt{3}=0.57735$，$1/\sqrt{2.25}=0.66667$，放大比例 $0.66667/0.57735=1.1547=\sqrt{4/3}$，与公式一致。若越界 lane 被污染成 1，平方和变成 $9+1=10$，均方值 $10/3=3.333$，输出缩小到 $1/\sqrt{3.333}=0.5477$ 倍。

### 2.6 误差分析三：FP16 平方溢出

FP16 最大有限值是 65504，因此当 $|h|>256$ 时 $h^2>65536$，在 fp16 中直接上溢为 $+\infty$。考虑测试用例 `degenerate_fp16_large`：`x`、`residual` 都是 `randn * 600` 的 fp16，$h=x+\text{residual}$ 的标准差约 $\sqrt{600^2+600^2}\approx849$，绝大多数 $|h|>256$。在 fp16 中：

- $h$ 本身仍有限（约 ±3000 以内，远小于 65504）；
- $h\times h$ 对 $|h|>256$ 的元素变成 $+\infty$；
- `tl.sum(h*h, axis=0)` 得到 $+\infty$；
- `tl.rsqrt(+∞) = 0`；
- `normed = h * 0 * weight = 0`（$h$ 有限时 $h\times0=0$）；
- 输出整行/整片为 0，而参考实现输出是 $O(1)$ 量级（因为归一化后 RMS 被压到 1，乘上 `weight`≈1）。

**手算**：取 $h=[1200,1200]$（例如 $x=600$、`residual=600`）：

- fp16：$h^2=[+\infty,+\infty]$，`sum=+∞`，`rsqrt=0`，输出 $[0,0]$；
- fp32：$h^2=[1{,}440{,}000,1{,}440{,}000]$，`mean_sq=1{,}440{,}000`，$\sqrt{1{,}440{,}000}=1200$，`inv_rms=1/1200≈8.333×10^{-4}`，输出 $[1200\times8.333\times10^{-4}\times w]$；$w=1$ 时为 $[1,1]$。

注意这里不会产生 NaN（因为 $h$ 有限、$0\times h=0$），而是"整片归零"；如果 $h$ 本身溢出成 Inf，则会出现 `Inf * 0 = NaN`。测试中 `scale=600`，$h$ 有限，所以现象是"输出整片 0"。`post_check` 只检查有限性、shape/dtype 与 `h` 是否等于 `x+residual`，这三项在 buggy 版本里**都通过**；真正抓住它的是候选与参考的逐元素数值比对（参考输出 $O(1)$，buggy 输出 0，远超 `rtol=2e-2, atol=5e-3`）。这也说明"只写形状/有限性断言"是不够的。

### 2.7 HBM 流量与延迟账本

取 Prefill 场景 $B\cdot S=4096$ 行、$D=3584$、FP16。单张量大小：

$$
4096\times3584\times2 = 29{,}360{,}128\ \text{B} \approx 29.36\ \text{MB}.
$$

**未融合（Add + RMSNorm 两个算子）**：

- Add kernel：读 `x`、读 `residual`、写 `h`，共 3 趟（$3\times29.36=88.08$ MB）；
- RMSNorm kernel：读 `h` 算平方和、再读 `h` 做归一化、读 `weight`（只有 $3584\times2=7.17$ KB，可忽略）、写 `out`，约 3 趟（$88.08$ MB）；
- 合计约 6 趟：$6\times29.36=176.16$ MB。

**融合 kernel**：读 `x`、读 `residual`、写 `h`、写 `out`，共 4 趟：

$$
4\times29.36 = 117.44\ \text{MB}.
$$

节省 $58.72$ MB（约 33.3%），H100（3.35 TB/s）下：

$$
\Delta t = \frac{58.72\ \text{MB}}{3.35\ \text{TB/s}} \approx 17.53\ \mu\text{s/层}.
$$

按每层 1 次 Add+RMSNorm 计，32 层约 $17.53\times32\approx0.561$ ms（即 meta 中的 0.56 ms）。注意 LLaMA 每个 Transformer block 在 attention 前与 FFN 前各做一次残差+norm（即每层 2 次），若按 64 次计则约 1.12 ms；面试时给出单次数字并说明"按每层调用次数缩放"最稳妥。

**Decode 场景**（$B\cdot S=1$）：单张量 $3584\times2=7168$ B ≈ 7.17 KB；融合 4 趟约 28.7 KB，按 3.35 TB/s 仅约 8.6 ns，带宽完全不是瓶颈。此时主要收益是：

- 少一次 kernel launch（约 3~5 μs/次）：每层 2 次 norm 就少 2 次 launch，32 层约省 0.2~0.3 ms 量级的启动延迟（按每层 1 次计约 0.1~0.16 ms）；
- 少一次中间张量 `h` 的写后读，减少 L2/HBM 往返与 allocator 压力；
- 在端侧/小 batch 推理中，launch 开销与小算子调度占比更高，融合收益更明显。

## 3. 维度推演

### 3.1 输入输出契约

| 名称 | shape | dtype | 说明 |
|---|---|---|---|
| `x` | `[..., D]`（最后一维是归一化轴） | float32 / float16 / bfloat16 | 支持非连续输入；$D$ 可为 3584 等非 2 次幂 |
| `residual` | 与 `x` 完全一致 | 与 `x` 一致 | 残差流；`h = x + residual` 写回 |
| `weight` | `[D]` | 与 `x` 一致（或 float32） | RMSNorm 的可学习缩放 gamma |
| `eps` | 标量 | float | 防除零，默认 `1e-6` |
| `out` | `[..., D]` | 与 `x` 严格一致 | 返回值第 0 项：`RMSNorm(h) * weight` |
| `h` | `[..., D]` | 与 `x` 严格一致 | 返回值第 1 项：新残差 `h = x + residual` |

### 3.2 中间张量/变量 shape 推演

| 名称 | 表达式 | shape | 说明 |
|---|---|---|---|
| `x_c` / `residual_c` | `.contiguous()` | 与输入同 shape | 连续化（必要时拷贝） |
| `weight_c` | `.contiguous()` | `[D]` | 线性寻址的前提 |
| `out` / `h` | `torch.empty_like(x_c)` | 与输入同 shape | 同 dtype/device；两输出都新建 |
| `n_cols` | `int(x.shape[-1])` | 标量 | $D$ |
| `n_rows` | `x_c.numel() // n_cols` | 标量 | 前导维度展平后的行数 $R$ |
| `block_size` | `triton.next_power_of_2(n_cols)` | 2 的幂 | $D=3584\to4096$；$D=512\to512$；$D=1000\to1024$ |
| `grid` | `(n_rows,)` | 1D | 每行一个 program |
| `cols` | `tl.arange(0, BLOCK_SIZE)` | `[BLOCK_SIZE]` | 行内列下标 |
| `mask` | `cols < n_cols` | `[BLOCK_SIZE]` bool | 有效列谓词 |
| `x` / `residual`（寄存器） | `tl.load(..., mask, other=0.0).to(tl.float32)` | `[BLOCK_SIZE]` | 越界 lane 为 0 |
| `h`（寄存器） | `x + residual` | `[BLOCK_SIZE]` | fp32；同时 `tl.store` 写回 `h_ptr`（cast 到 x dtype） |
| `mean_square` | `tl.sum(h * h, axis=0) * inv_n_cols` | 标量 fp32 | `inv_n_cols = 1.0 / D`（不是 $1/\text{BLOCK}$） |
| `inv_rms` | `tl.rsqrt(mean_square + eps)` | 标量 fp32 | $D=3584$、$h\sim1$ 时约 1 |
| `weight`（寄存器） | `tl.load(weight_ptr + cols, mask, other=0.0).to(tl.float32)` | `[BLOCK_SIZE]` | fp32；越界 lane 为 0 |
| `normed` | `h * inv_rms * weight` | `[BLOCK_SIZE]` | fp32；`tl.store` 写回 `out_ptr`（cast） |

### 3.3 常规 shape 与质数/非对齐 shape 的走查

| 用例 | 输入 shape | $R$ | $D$ | BLOCK_SIZE | 越界 lane | grid | 说明 |
|---|---|---:|---:|---:|---:|---:|---|
| `normal_pow2` | `(2,16,512)` | 32 | 512 | 512 | 0 | 32 | $D$ 是 2 的幂，`BLOCK==D` |
| `prime_cols` | `(37,3584)` | 37 | 3584 | 4096 | 512 | 37 | 击穿"除以 BLOCK"与"越界未置 0" |
| `degenerate_fp16_large` | `(4,512)` | 4 | 512 | 512 | 0 | 4 | FP16 + 600 量级激活，击穿 fp16 平方溢出 |
| `degenerate_zero` | `(3,1000)` | 3 | 1000 | 1024 | 24 | 3 | $D$ 非 2 次幂且全 0，验证 eps 兜底 |
| `noncontiguous_view` | `(2,16,3584)` 转置视图 | 32 | 3584 | 4096 | 512 | 32 | 考验连续化；$D$ 非 2 次幂 |

**`prime_cols` 的逐行推演**：

- $D=3584$；`next_power_of_2(3584)`：$2048<3584\le4096$，所以 `BLOCK_SIZE=4096`，越界 lane 数 $4096-3584=512$；
- `cols = 0..4095`，`mask = cols < 3584`；
- load `x`、`residual` 时越界 lane 得到 `other=0.0`，所以 `h=x+residual` 在越界 lane 上为 0；
- `h * h` 在越界 lane 上为 0，`tl.sum` 只累加真实 3584 个元素；
- `mean_square = sum * (1.0/3584)`（host 传入 `inv_n_cols=1.0/float(n_cols)`）；
- `tl.store` 的 `h` 与 `out` 都只写前 3584 列；越界 512 列不写（尤其 `out` 若漏 mask 会越界写或写坏下一行）。

**`degenerate_zero` 的走查**：$D=1000$，`BLOCK_SIZE=1024`，越界 24 lane；$x=\text{residual}=0$ → $h=0$ → `mean_square = 0 * (1/1000) = 0` → `inv_rms = rsqrt(1e-6) = 1000` → `normed = 0 * 1000 * weight = 0`；`h` 也是 0。全程有限。注意这里的 `weight` 由 `(1.0 + 0.15 * randn((d,), seed+2))` 生成，并非全 0；即使 weight 非 1，乘 0 仍是 0。

**`degenerate_fp16_large` 的走查**：$D=512$（`BLOCK_SIZE=512`，无越界），$x,\text{residual}$ 为 `randn*600` 的 fp16；参考实现 load 后立刻 `.to(tl.float32)`，所以 `h`、`h*h`、`sum`、`rsqrt`、`normed` 都在 fp32 中，结果有限、量级 $O(1)$（乘 weight 后约 1）。buggy 版本在 fp16 中算 `h*h`，溢出成 Inf，输出全 0。

### 3.4 非连续输入会发生什么

`noncontiguous_view` 用 `base_x`/`base_r` 形状 `(2, 3584, 16)`，再 `transpose(1,2)` 得到 `(2,16,3584)` 的视图；此时最后一维 $D=3584$ 在内存中不连续（stride 为 16 而不是 1）。参考实现：

```python
x_c = x.contiguous()
residual_c = residual.contiguous()
weight_c = weight.contiguous()
```

把三者都物化成连续内存，kernel 里的 `row * n_cols + cols` 才成立。如果直接传非连续张量，末尾维度不连续会导致 `x_ptr + row*D + cols` 读到错误元素；结果 shape/dtype 全对但数值错，且不会抛异常。注意：

- 对已连续的张量，`.contiguous()` 是 no-op；
- `weight` 可能 shape `[D]`，但参考实现只校验 `weight.numel() == n_cols`，并线性加载 `weight_ptr + cols`；因此传入 `[1,D]` 或 `[D,1]` 的连续张量在内存布局上也等价于 `[D]`，但契约写的是 `[D]`，不要依赖这个宽松检查；
- 输出 `out`、`h` 都用 `empty_like(x_c)`，是连续张量，与输入 shape/dtype/device 一致；非连续输入不会导致非连续输出。

## 4. 参考实现逐段精讲

### 4.1 无卡降级与模块结构

与 T4-01/T4-02 一致：import 失败时 `_HAS_TRITON=False`，调用时由 `_require_cuda()` 抛 `RuntimeError("requires CUDA: ...")`；文件不加 `from __future__ import annotations`，避免 `BLOCK_SIZE: tl.constexpr` 注解被字符串化。无卡环境可以 import 模块并做静态检查。

### 4.2 Kernel 逐行解释

```python
@triton.jit
def _add_rmsnorm_kernel(x_ptr, residual_ptr, h_ptr, weight_ptr, out_ptr,
                        n_cols, inv_n_cols, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    residual = tl.load(residual_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    h = x + residual
    tl.store(h_ptr + row * n_cols + cols, h, mask=mask)
    mean_square = tl.sum(h * h, axis=0) * inv_n_cols
    inv_rms = tl.rsqrt(mean_square + eps)
    weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    normed = h * inv_rms * weight
    tl.store(out_ptr + row * n_cols + cols, normed, mask=mask)
```

逐段说明：

- **`row = tl.program_id(0)` / `cols` / `mask`**：与 T4-02 相同，一行一个 program；`grid=(n_rows,)`。
- **load `x`、`residual`，`other=0.0`**：越界 lane 置零是**平方和正确性的前提**。如果这里用 `other=1.0` 或 garbage，越界 lane 的 $h^2$ 会进入 `tl.sum`，把均方值抬高、输出整体缩小；如果 load 缺 mask，会越界读。`other=0.0` 使越界 lane 的 $h=0$，既不贡献平方和，也不影响后续 `normed`（反正不会写回）。
- **`.to(tl.float32)`**：把 fp16/bf16 提升到 fp32；`h = x + residual` 也在 fp32 中完成。如果漏掉，`h*h` 在 fp16 中会溢出（见 2.6）；对 bf16 虽然指数范围够大，但 7 位尾数会让平方和与归一化精度明显下降，因此同样应升 fp32。
- **`tl.store(h_ptr + ..., h, mask=mask)`**：先写回新残差 `h`（fp32→输出 dtype 的隐式 cast），再去算 `mean_square`。写回在语义上先于/独立于统计量计算；`h` 在寄存器中仍是 fp32，所以统计量不受写回舍入影响。注意 `h` 的 store 也必须带 mask，否则越界 lane 会写坏相邻行或越界内存。
- **`mean_square = tl.sum(h * h, axis=0) * inv_n_cols`**：`h*h` 是 fp32 向量，`tl.sum` 沿 `axis=0` 归约成标量；`inv_n_cols` 是 host 传入的 `1.0 / float(n_cols)`，即 $1/D$。这里**绝不能**用 `1.0 / BLOCK_SIZE`，否则 $D=3584$ 时输出放大 6.9%（`buggy_1`）。也可以不传 `inv_n_cols`、在 kernel 里直接除以 `n_cols`（`tl.sum(h*h, axis=0) / n_cols`）；参考实现传倒数是为了用乘法代替除法，并把"真实 $D$"与"`BLOCK_SIZE`"在命名上明确区分（`inv_n_cols` 对应 `n_cols`，不是 `block_size`）。
- **`inv_rms = tl.rsqrt(mean_square + eps)`**：eps 在 `rsqrt` 内；`rsqrt` 在 fp32 中执行。`tl.rsqrt` 对应 GPU 的 `rsqrt.approx.f32` 或等价指令，精度足够（测试容差 `rtol=1e-5` 对 fp32 用例，实际误差远小于此）。
- **`weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)`**：weight 也可能 fp16/bf16，升到 fp32 再乘；越界 lane 用 `other=0.0`（虽然越界 lane 不会被写出，但保持计算干净）。weight 的读取会命中 L1/常量缓存，3584×2=7 KB 对每行重复读取，开销很小。
- **`normed = h * inv_rms * weight`**：标量 `inv_rms` 广播到整个向量；按 `(h * inv_rms) * weight` 顺序计算，结果 fp32。
- **`tl.store(out_ptr + ..., normed, mask=mask)`**：写最终归一化结果，隐式 cast 回 `x.dtype`；mask 与 load 相同。

### 4.3 Host 侧入口 `triton_fused_add_rmsnorm`

```python
_require_cuda()
if not isinstance(x, torch.Tensor) or not isinstance(residual, torch.Tensor):
    raise TypeError("x / residual 必须是 torch.Tensor")
if not isinstance(weight, torch.Tensor):
    raise TypeError("weight 必须是 torch.Tensor")
if tuple(x.shape) != tuple(residual.shape):
    raise ValueError(...)
if x.dim() < 1:
    raise ValueError("x 至少要有 1 个维度")
n_cols = int(x.shape[-1])
if n_cols <= 0:
    raise ValueError(...)
if int(weight.numel()) != n_cols:
    raise ValueError(...)
x_c = x.contiguous()
residual_c = residual.contiguous()
weight_c = weight.contiguous()
out = torch.empty_like(x_c)
h = torch.empty_like(x_c)
n_rows = x_c.numel() // n_cols
if n_rows == 0:
    return out, h
block_size = triton.next_power_of_2(n_cols)
_add_rmsnorm_kernel[(n_rows,)](
    x_c, residual_c, h, weight_c, out,
    n_cols, 1.0 / float(n_cols), float(eps), BLOCK_SIZE=block_size,
)
return out, h
```

- **校验**：`x`、`residual` 必须是 Tensor 且 shape 完全一致；`weight` 元素数必须等于 $D$；`x.dim() >= 1`、$D>0$。注意 `weight` 的 shape 只校验 `numel`，不强制一维，但 kernel 按线性平坦内存读，因此实际应传 `[D]`。
- **连续化与输出**：三个输入都 `.contiguous()`；`out`、`h` 都用 `empty_like(x_c)`，一次分配两个输出。为什么用 `empty_like` 而不是 `zeros_like`？因为每一行的有效列都会被写入，`h` 与 `out` 的每个有效元素都有确定值；`store` 有 mask 保护，越界 lane 不会写。`empty_like` 省一次清零，且不会掩盖"某行没被写"的问题（这类问题应由测试与形状检查负责）。
- **提前返回**：$R=0$ 时返回两个空张量，避免 `grid=(0,)`。
- **`block_size = triton.next_power_of_2(n_cols)`**：$D=3584\to4096$；$D=512\to512$；$D=1000\to1024$。这是"一块装下一整行"的要求；`tl.arange` 长度必须是 2 的幂，所以不能直接取 $D=3584$。
- **启动参数**：`n_cols`（运行时 $D$）、`1.0/float(n_cols)`（真实 $D$ 的倒数）、`float(eps)`、`BLOCK_SIZE=block_size`。`inv_n_cols` 是 Python float，传给 Triton 后作为标量参与乘法。
- **返回顺序**：`return out, h`。契约要求 `(out, h)`，不要写成 `(h, out)`；`post_check` 会检查第二个返回值必须是 `x + residual`。

### 4.4 不变量与检查点

1. **返回契约**：返回 `(out, h)` 二元组，两项都是 Tensor，shape 与 `x` 相同、dtype 与 `x` 相同、finite。
2. **残差不变量**：`h == x + residual`（在输出 dtype 的舍入误差内；fp16 下允许 1 ulp 级误差，`post_check` 用 `rtol=5e-2, atol=5e-2` 兼容）。
3. **归一化不变量**：`out == h * rsqrt(mean(h^2) + eps) * weight`，其中 `mean` 沿最后一维、分母是真实 $D$；验证时可用 `out / (h * weight)` 检查每行尺度是否等于 `rsqrt(mean_sq+eps)`。
4. **mask 与分母不变量**：越界 lane 的 $h=0$ 不参与平方和；均值分母是 $D$ 而不是 `BLOCK_SIZE`；`h` 与 `out` 的 store 都带 mask。
5. **混合精度不变量**：fp16/bf16 输入下，`h*h`、平方和、`rsqrt` 都在 fp32 中完成；`out`/`h` 写回输入 dtype。
6. **边界不变量**：全 0 输入 → `out`、`h` 全 0 且有限；$D$ 为 2 的幂与非 2 次幂都正确；非连续输入与连续输入结果一致。

## 5. 静默 Bug 复盘

### 5.1 变体 1：`buggy_1.py` —— 均值错除以 `BLOCK_SIZE`

**根因**：kernel 代码与参考一致（`mean_square = tl.sum(h * h, axis=0) * inv_n_cols`），问题在 host 侧启动时传错了倒数：

```python
# buggy_1.py（错误）
_add_rmsnorm_kernel[(n_rows,)](
    ..., 1.0 / float(block_size), float(eps), BLOCK_SIZE=block_size,
)
# 参考实现（正确）
    ..., 1.0 / float(n_cols), float(eps), BLOCK_SIZE=block_size,
```

于是 `mean_square` 被除以 `BLOCK_SIZE` 而不是真实 $D$：

- $D=512$：`BLOCK_SIZE=512`，两者相同，结果与参考逐位一致；
- $D=3584$：`BLOCK_SIZE=4096`，`mean_square` 被低估 $3584/4096=0.875$ 倍，`inv_rms` 偏大 $\sqrt{4096/3584}\approx1.069045$ 倍，整行 `out` 偏大约 **6.90%**；
- $D=1000$：`BLOCK_SIZE=1024`，若输入非零，输出会偏大 $\sqrt{1024/1000}\approx1.0119$ 倍（1.19%）；但 `degenerate_zero` 输入全 0，`out` 仍是 0，这个用例抓不住它。

**为什么是"静默"的**：不抛异常、shape/dtype/finite 全对、`h` 完全正确、`out` 仍然"看起来像归一化结果"（均值约为 1 的向量，只是整体乘了 1.069）。6.9% 的偏差不会让任何断言自然报错（`post_check` 不检查 `out` 的均值/尺度，只检查有限性、shape/dtype 与 `h`），只有和参考逐元素比对才会失败。对 $D$ 为 2 的幂的模型/用例，完全不可见。

**测试套件哪类断言能抓住它**：`prime_cols`（$D=3584$）和 `noncontiguous_view`（$D=3584$）的 `out` 与参考不一致 → Gate 3 `NUMERICAL_FAIL`（`prime_cols` 容差 `rtol=1e-4, atol=1e-5`，6.9% 远超容差）。`normal_pow2`（$D=512$）、`degenerate_fp16_large`（$D=512$）与 `degenerate_zero`（全 0）都能通过。测试套件中的 `test_padded_block_division_is_observably_wrong` 在 CPU 侧演示了 $D=3584$ 时正确/错误分母的输出比例应约为 $\sqrt{4096/3584}\approx1.069$，并断言两者不可 `allclose`。

**最小修复**：

```diff
- 1.0 / float(block_size),
+ 1.0 / float(n_cols),
```

或者把 `inv_n_cols` 去掉，在 kernel 里写 `mean_square = tl.sum(h * h, axis=0) / n_cols`；无论哪种，关键是分母与真实特征维度 $D$ 绑定，而不是与加载块大小绑定。

### 5.2 变体 2：`buggy_2.py` —— 统计量在输入 dtype（fp16）中计算

**根因**：kernel 加载 `x`、`residual` 后**没有** `.to(tl.float32)`：

```python
# buggy_2.py（错误）
x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0)
residual = tl.load(residual_ptr + row * n_cols + cols, mask=mask, other=0.0)
h = x + residual
tl.store(h_ptr + row * n_cols + cols, h, mask=mask)
mean_square = tl.sum(h * h, axis=0) * inv_n_cols
inv_rms = tl.rsqrt(mean_square + eps)
weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
normed = h * inv_rms * weight
```

于是 `h`、`h*h`、`tl.sum` 都在输入 dtype（fp16 或 fp32）中完成；注意 `weight` 仍被升到 fp32，所以最后乘法是 fp32，但 `inv_rms` 已经因为平方和溢出变成 0。

- 输入为 **fp32** 时，`h*h` 与 `sum` 本来就在 fp32 中，"用输入 dtype 算"恰好等于正确精度，结果与参考几乎逐位一致；
- 输入为 **fp16** 且 $|h|>256$ 时，`h*h` 上溢为 $+\infty$，`tl.sum` 得到 $+\infty$，`tl.rsqrt(+∞)=0`，`normed = h * 0 * weight = 0`（$h$ 有限时），整片输出被静默清零；
- 输入为 **bf16** 时，因指数范围与 fp32 相同，$h^2$ 不会上溢（除非 $|h|>1.8\times10^{19}$），但 7 位尾数会引入约 $10^{-3}$ 量级的统计量误差；本题测试没有 bf16 用例，但工程上同样应升 fp32。

**为什么是"静默"的**：不抛异常、不产生 NaN（因为 $h$ 有限，$0\times h=0$）；`h` 的写回值完全正确（fp16 的 `x+residual` 与参考的 fp32 计算后 cast 到 fp16 在容差内一致，`post_check` 的 `h` 检查通过）；`post_check` 的有限性检查也通过（0 是有限值）；只有 `out` 的数值错得离谱（参考为 $O(1)$，buggy 为 0）。因此**只检查形状、dtype、有限性和 `h` 的测试套件无法发现它**，必须与参考逐元素比对。

**测试套件哪类断言能抓住它**：`degenerate_fp16_large`（$D=512$、`scale=600`、fp16）的 `out` 全 0，而参考输出 $O(1)$ → Gate 3 `NUMERICAL_FAIL`。其余用例：`normal_pow2`（fp32）、`prime_cols`（fp32）、`degenerate_zero`（fp32 全 0）、`noncontiguous_view`（fp32）都能通过。CPU 侧 `test_fp16_square_overflow_requires_float32` 演示了 $h=[1200,1200]$ 的 fp16 平方为 Inf、fp32 平方有限，并验证 fp32 统计量下归一化输出的平均绝对值约为 1。

**最小修复**：

```diff
- x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0)
- residual = tl.load(residual_ptr + row * n_cols + cols, mask=mask, other=0.0)
+ x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
+ residual = tl.load(residual_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
```

或者保持 load 原始 dtype，但在 `h = x + residual` 前统一 `.to(tl.float32)`；关键是让 `h`、`h*h`、`sum`、`rsqrt` 都在 fp32 中完成。

### 5.3 Bug 复盘总表

| 变体 | 根因 | 触发条件 | 被哪个 case 抓到 | 修复方式 |
|---|---|---|---|---|
| `buggy_1.py` | host 传 `1.0 / BLOCK_SIZE` 作为均值倒数，实际分母应为真实 $D$ | $D$ 不是 2 的幂（$D=3584$，`BLOCK_SIZE=4096`；或 $D=1000$） | `prime_cols`、`noncontiguous_view`（$D=3584$，Gate 3 数值）；`normal_pow2`（$D=512$）与 `degenerate_zero` 抓不住 | 传 `1.0 / float(n_cols)`（或 kernel 内除以 `n_cols`） |
| `buggy_2.py` | load 后未 `.to(tl.float32)`，`h*h` 与 `sum` 在 fp16 中溢出 | 输入 fp16 且 $\lvert h\rvert>256$（$h\sim600$ 量级相加后约 1200） | `degenerate_fp16_large`（fp16 + 600 量级，Gate 3 数值）；所有 fp32 用例与全 0 用例抓不住 | load 后立即 `.to(tl.float32)`，使平方和/rsqrt/乘法都在 fp32 |

**用例覆盖矩阵**：

| 用例 | 输入 dtype | $D$ | `BLOCK_SIZE` | 越界 lane | `buggy_1`（除错块） | `buggy_2`（fp16 统计） |
|---|---|---:|---:|---:|---|---|
| `normal_pow2` | fp32 | 512 | 512 | 0 | 通过（$D$ 是 2 的幂） | 通过（fp32） |
| `prime_cols` | fp32 | 3584 | 4096 | 512 | **失败**（+6.9%） | 通过（fp32） |
| `degenerate_fp16_large` | fp16 | 512 | 512 | 0 | 通过（$D$ 是 2 的幂） | **失败**（输出全 0） |
| `degenerate_zero` | fp32 | 1000 | 1024 | 24 | 通过（全 0 时 0 乘任何数仍为 0） | 通过（fp32） |
| `noncontiguous_view` | fp32 | 3584 | 4096 | 512 | **失败**（+6.9%；同时考验连续化） | 通过（fp32） |

两个 bug 分别被"非 2 次幂的 fp32 维度"与"fp16 大激活"两类用例抓住，覆盖面相切但互补；这也解释了测试矩阵为什么要同时包含 `prime_cols` 与 `degenerate_fp16_large`。

## 6. 面试防伪追问

### 追问 1（meta defense_qa）：Add + RMSNorm 的 FLOPs 连 MatMul 的 1% 都不到，为什么在推理框架中却是必做的算子融合靶点？

**标准回答**：因为 Transformer 推理（尤其 Decode）是 memory-bound，而 Add+RMSNorm 正好夹在两次 MatMul 之间，是纯访存 + 启动延迟的算子。不融合时它需要两个 kernel：① Add 写新残差 `h`；② RMSNorm 再读 `h` 算统计量、再读 `h` 归一化。`h` 的"写后读"完全是浪费的 HBM 往返。融合后 `h` 只在寄存器里存在一次，同时写回残差与归一化结果；在推理引擎里这个模式固定出现在每层注意力和 FFN 之前，累计的 launch 延迟与 HBM 流量相当可观。vLLM 的 `fused_add_rmsnorm`、SGLang 的 `fused_add_rmsnorm` 就是为此存在。

**可核对数字（Prefill $B\cdot S=4096$、$D=3584$、FP16）**：

- 单张量 $=4096\times3584\times2=29{,}360{,}128$ B ≈ 29.36 MB；
- 原生：Add 3 趟（88.08 MB）+ RMSNorm 约 3 趟（88.08 MB）= 176.16 MB；
- 融合：读 `x` + 读 `residual` + 写 `h` + 写 `out` = 4 趟 = 117.44 MB；
- 节省 58.72 MB/层；H100 3.35 TB/s 下约 17.53 μs/层；按每层 1 次、32 层计 ≈ 0.56 ms；若按 LLaMA 每 block 在 attention 与 FFN 前各一次（64 次）计 ≈ 1.12 ms；
- 同时每层少一次 kernel launch（约 3~5 μs）。

**追问**：Prefill 阶段整体是 compute-bound 的（大 GEMM 占主导），为什么还要省这 17.5 μs？——单算子看它相对于 GEMM 很小，但：① 它是纯访存算子，会与 GEMM 争抢 HBM 带宽与 L2；② 32 层累计后是毫秒级；③ 它减少了 kernel 数量与 launch 气泡，改善流水；④ 在 Decode/小 batch 场景，launch 开销与延迟占比更高，收益更明显。Prefill 与 Decode 的收益来源不同，但融合在两个阶段都划算。

**追问**：Decode（$B\cdot S=1$）时每层只有约 7.17 KB 的张量，带宽时间不到 0.01 μs，融合还有意义吗？——有，但主要收益变成"省 launch 与中间张量"：每层少一次 launch，32 层累计约 0.1~0.3 ms 量级；在端侧/小 batch 下 launch 开销占比更高。同时减少一次 `h` 的写后读，降低 L2/HBM 往返与 allocator 压力。

### 追问 2（meta defense_qa）：如果 kernel 里用 `BLOCK_SIZE=next_power_of_2(D)` 去算均值，$D=3584$ 时会错多少？为什么这个错误在工程上非常危险？

**标准回答**：均值分母必须是真实元素个数 $D$。用 4096 做分母会把 `mean_square` 系统性低估 $3584/4096=0.875$ 倍，于是 `rsqrt` 偏大 $\sqrt{4096/3584}\approx1.069045$ 倍，整行输出同比例放大 **约 6.9%**。它不会 NaN、不会越界，只是每个 token 的激活都被乘上同一个 1.069 的常数因子；进入后续 MatMul 后影响逐层传递，最终表现为 logits 整体偏移、生成质量下降——典型的"能跑但悄悄变差"。另外越界 lane 的 `h` 必须先置 0，否则它们的平方也会进入 `sum`。

**可核对数字**：

- $D=3584$、`BLOCK_SIZE=4096`：`mean_sq_correct = S/3584`，`mean_sq_buggy = S/4096 = 0.875 × mean_sq_correct`；
- `rsqrt` 比值 $=\sqrt{4096/3584}=\sqrt{1.142857}=1.069045$，输出相对误差 $+6.90\%$；
- 若每层都发生，按 $1.069045^{32}$ 估算放大到约 8.47 倍（meta 写的 8.6 是近似；准确值约 8.47）。但严格说，下一层 RMSNorm 会重新归一化，实际网络中的影响不是简单的 32 次幂，而是逐层尺度偏移、残差流与权重比例改变、attention/FFN 输入分布漂移，最终导致质量下降；
- 越界 lane 若未置 0：`BLOCK_SIZE - D = 512` 个 lane；若每个 $h^2\sim1$，平方和增加 512，相对 3584 增加 14.29%，输出缩小 $1/\sqrt{1.142857}=0.9354$，即约 **-6.46%**（meta 写 6.7% 是近似值）；与"除错分母"的 +6.90% 方向相反、量级相同，两个错误叠加时更难排查。

**追问**：为什么说它"工程上非常危险"？——因为它不触发任何异常/NaN，输出仍然是一个均值约 1 的归一化向量，监控指标（loss、吞吐、显存）都正常；只有做数值级对比（与参考实现比、或多卡/多框架对拍）或观察生成质量下降才能发现。并且 $D$ 是 2 的幂的模型（如某些 512/1024 隐藏维度）完全不受影响，导致开发机小模型测试全绿、上线大模型才出问题。

### 追问 3（进阶，meta 之外）：RMSNorm 和 LayerNorm 的数学差异是什么？为什么 LLaMA 系选择 RMSNorm？在本题 kernel 里，如果输入是 bf16 或 `weight` 是 fp32，需要调整什么？全 0 输入与 eps 该如何选？

**第一部分：RMSNorm vs LayerNorm**

- LayerNorm：$\mu=\frac{1}{D}\sum h_j$，$\sigma^2=\frac{1}{D}\sum(h_j-\mu)^2$，$y_j=\frac{h_j-\mu}{\sqrt{\sigma^2+\varepsilon}}\gamma_j+\beta_j$；
- RMSNorm：不做中心化，$\text{mean\_sq}=\frac{1}{D}\sum h_j^2$，$y_j=\frac{h_j}{\sqrt{\text{mean\_sq}+\varepsilon}}\gamma_j$，通常无偏置。
- 数值差异：$h=[10,10,10,10]$ 时，RMSNorm（$\gamma=1,\varepsilon\approx0$）输出 $[1,1,1,1]$，保留了直流分量（只按均方根缩放）；LayerNorm 输出 $[0,0,0,0]$（减均值后为 0）。$h=[1,2,3,4]$ 时，RMSNorm 的 $\text{mean\_sq}=7.5$，输出 $h/\sqrt{7.5}$；LayerNorm 的 $\mu=2.5$、$\sigma^2=1.25$，输出 $(h-2.5)/\sqrt{1.25}$。前者只做尺度归一，后者做中心化+尺度归一。
- 为什么 LLaMA 用 RMSNorm：少一次均值归约与减法，kernel 更简单、带宽更省；去掉偏置减少参数；在 Transformer 中激活均值偏移可由后续线性层吸收，实验上精度与 LayerNorm 相当。对本题 kernel，RMSNorm 只需要一次 `sum(h*h)`，比 LayerNorm（需求均值再求方差，需要两趟或 online 两遍）更适合单 block 融合。

**第二部分：bf16 与 weight dtype**

- bf16 输入的指数范围与 fp32 相同（8 位指数），所以 `h*h` 不会因为 $|h|>256$ 上溢（除非 $|h|>1.8\times10^{19}$）；但 bf16 只有 7 位显式尾数，`h` 相加和平方和累加若留在 bf16 会有约 $10^{-3}$ 的相对误差。本题仍应 load 后 `.to(tl.float32)`，让 `h`、平方和、`rsqrt`、乘法都在 fp32 中完成，写回时 cast 到 bf16；这样精度与 fp32 参考的差距主要由输出写回决定。
- `weight` 允许与 `x` 同 dtype 或 fp32。kernel 中 `tl.load(weight_ptr + cols, ...).to(tl.float32)` 统一升 fp32 再乘；输出 `out` 的 dtype 由 `out` 张量（`empty_like(x_c)`）决定，因此即使 weight 是 fp32，`out` 仍会 cast 回 `x.dtype`，满足契约。不要因为 weight 是 fp32 就返回 fp32 输出。
- 若 `x` 是 fp16、`weight` 是 fp32，`h`、`inv_rms` 在 fp32，乘法后写回 fp16；与参考实现一致（参考也是 weight 先 `.to(tl.float32)`）。

**第三部分：全 0 与 eps**

- 全 0 输入时 `mean_square=0`，`rsqrt(0+eps)`；取 `eps=1e-6` 得 `inv_rms=1000`，`out=0*1000*weight=0`，有限且正确。
- eps 必须放在 `rsqrt` 里面（`rsqrt(mean_sq + eps)`），不能写成 `rsqrt(mean_sq) + eps`；eps 取太大（如 $10^{-2}$）会压缩小激活的归一化尺度，取太小（如 $10^{-12}$）在 fp16 输入下可能导致 `mean_sq` 被舍入为 0 时仍然数值过大；LLaMA 常用 $10^{-6}$。
- 如果要支持"整行全 0 且希望输出全 0 而不是非 0"，当前公式已经满足（$0\times$ 任何有限数 $=0$）；不要为了让 `rsqrt(0)` 有限而把 eps 改成 1.0。

## 7. 常见误区与边界清单

1. **均值分母用 `BLOCK_SIZE`**：错误 `1.0 / float(block_size)`；正确 `1.0 / float(n_cols)`（真实 $D$）。$D=3584$ 时 `mean_sq` 被低估 0.875 倍、输出放大 6.9%；$D=512$ 时 `BLOCK_SIZE==D`，错误不可见（`buggy_1`）。
2. **越界 lane 与 store mask**：load `x`/`residual` 必须 `mask` + `other=0.0`，越界 lane 的 $h=0$ 才不污染平方和；`h` 与 `out` 的 store 都要带同一个 mask，否则越界 512 lane 会写坏下一行或越界显存。若越界 lane 未置 0 且 $h^2\sim1$，输出约缩小 6.46%。
3. **在 fp16 中做平方/累加**：load 后必须 `.to(tl.float32)`；$|h|>256$ 时 fp16 的 $h^2$ 溢出为 Inf，`rsqrt(Inf)=0`，`out` 被静默清零（`buggy_2`）。bf16 指数范围与 fp32 相同、不易溢出，但 7 位尾数仍要求 fp32 累加。
4. **双输出与返回顺序**：返回 `(out, h)`；第 0 项是 `RMSNorm(h) * weight`，第 1 项是 `x + residual`。写成 `(h, out)` 或只返回一个都会被 `post_check` 拦截；两者 shape/dtype 都必须与 `x` 一致。
5. **eps 与 LayerNorm 混淆**：eps 必须放在 `rsqrt` 内：`rsqrt(mean_sq + eps)`；写成 `rsqrt(mean_sq) + eps` 时全 0 行仍是 Inf。eps 取 $10^{-6}$ 左右，过大会扭曲小激活。RMSNorm 不做中心化，不要误写成 LayerNorm（先减均值）；例如 $h=[10,10,10,10]$ 时 RMSNorm 输出 $[1,1,1,1]$，LayerNorm 输出 $[0,0,0,0]$。
6. **weight 与输出 dtype**：`weight` 契约是 `[D]`，kernel 内升 fp32 再乘；输出 dtype 仍由 `x` 决定，即使 weight 是 fp32 也不能返回 fp32。参考实现只校验 `weight.numel() == D` 并线性加载，实际应传 `[D]` 连续张量，不要依赖宽松检查。
7. **非连续输入**：`x` / `residual` 的 transpose 视图在 $D$ 维不连续，直接 `row * D + cols` 会读错；三个输入都要 `.contiguous()`。输出用 `empty_like(x_c)`，保持连续与输入 shape/dtype。
8. **维度与空输入覆盖**：$D=512$（2 的幂）与 $D=3584$（非 2 次幂）都要测；$D=1000$ + 全 0 用于验证 eps 与越界置零；$R=0$ 提前返回空张量；$D\le0$ 报错；$D=1$ 时 `block_size=1`，$h=0$ 由 eps 兜底。
9. **只检查结构/有限性不够**：`buggy_2` 输出全 0（有限）、`h` 正确，`post_check` 的 shape/dtype/finite 与 `h == x+residual` 检查都会通过；只有与参考逐元素比对 `out` 才能发现。验收应覆盖数值幅度/归一化性质（例如检查 `out/(h*weight)` 是否等于各行 `rsqrt(mean_sq+eps)`），不能只做有限性断言。
10. **实现细节**：不要加 `from __future__ import annotations`（`BLOCK_SIZE: tl.constexpr` 识别问题）；`inv_n_cols` 对应 `n_cols` 而非 `block_size`，命名/传参别混；`G` 等运行时标量不要误写成 constexpr；`num_warps` 可按行宽调优。

## 8. 延伸与关联

**关联题目**

- **`T1-01`（混合精度安全版 RMSNorm 与 SwiGLU）**：RMSNorm 的数学、eps、fp32 统计量与原 dtype 输出；`T1-01` 在 CPU 上练数学与梯度，本题在 Triton 上练融合与访存。
- **`T4-01`（融合 SwiGLU）**：同为逐元素/融合算子，HBM 账本方法一致；本题多了一次行内归约与双输出。
- **`T4-02`（row-wise fused softmax）**：同样一行一个 program 的归约；对比 softmax 的 max/sum 与 RMSNorm 的平方和 + rsqrt，以及 `other` 的语义（softmax 的 max 需要 $-\infty$，RMSNorm 的平方和用 0）。
- **`T4-04`（W4A16 GEMV）**：沿 $K$ 维的点积归约，`other=0.0` 是 sum 的单位元；与本题的"行内平方和"形成对照。
- **`T1-03` / `T1-04`（GQA 与 KV Cache Decode）**：残差流与 Pre-Norm 结构所在的完整 Transformer block；真实推理引擎会在每个 block 的 attention 与 FFN 前调用 `fused_add_rmsnorm`。

**论文与文档推荐**

- Biao Zhang, Rico Sennrich, *Root Mean Square Layer Normalization*（NeurIPS 2019）——RMSNorm 的提出与理论分析。
- Hugo Touvron 等, *LLaMA: Open and Efficient Foundation Language Models*（2023）——Pre-Norm + RMSNorm + SwiGLU 的现代 Transformer 结构。
- vLLM 的 `fused_add_rmsnorm` 相关 CUDA/C++ 算子实现与文档；SGLang 的 `fused_add_rmsnorm` kernel；TensorRT-LLM 的 RMSNorm 融合实现——对照真实实现如何处理原地更新、bias、dtype 与不同 hidden size。
- Triton 官方文档：`tl.rsqrt`、`tl.sum`、`tl.load` / `tl.store` 的 mask、`tl.constexpr`，以及归约与广播语义说明。

**下一题怎么学**

建议先在 CPU 上用纯 PyTorch 写一遍残差 + RMSNorm，并手算 $D=3584$ 的 $\sqrt{4096/3584}\approx1.069$ 与 $D=512$ 的 1.0；再打开 `starter.py` 手写 kernel，检查四处：`other=0.0`（load）、`mask`（两个 store）、`inv_n_cols=1/D`、load 后 `.to(tl.float32)`。写完后用 $D=3584$ 的 fp32 与 $D=512$ 的 fp16 大激活两个自测跑一遍，再对照 `buggy_1`/`buggy_2` 复盘。最后进入 `T4-04`：把"平方和归约"换成"解包 + 点积归约"，并把 `T3-03` 的 nibble/group 索引带进去。

## 9. 自测题

**Q1（数值核算）** 取 $D=4$，$x=[1,2,3,4]$，`residual=[0,1,0,1]`，`weight=[1,2,0.5,1]`，`eps=0`（可忽略）。求 `h`、`mean_square`、`inv_rms` 与 `out`，并验证 `out` 与 `h * inv_rms * weight` 一致。

**Q2（数值核算）** $D=3584$、`BLOCK_SIZE=4096`。求：（a）正确均值分母与错误分母的比值、输出放大比例；（b）若每层都错，按 $1.069^32$ 的粗略估算放大多少（准确计算），并说明为什么不能简单这么乘；（c）若 512 个越界 lane 未被置 0 且每个 $h^2\approx1$，输出会缩小多少？

**Q3（找错题）** 某实现 host 侧写成：

```python
block_size = triton.next_power_of_2(n_cols)
_add_rmsnorm_kernel[(n_rows,)](x_c, residual_c, h, weight_c, out,
                               n_cols, 1.0 / float(block_size), float(eps),
                               BLOCK_SIZE=block_size)
```

当 $D=512$ 与 $D=3584$ 时结果分别如何？哪个测试用例能抓住它？最小修复是什么？

**Q4（数值核算）** Prefill 场景 $B\cdot S=4096$、$D=3584$、FP16。求单张量大小、未融合（Add 3 趟 + RMSNorm 3 趟）与融合（4 趟）的 HBM 流量、节省字节数、H100（3.35 TB/s）下每层节省的时间，以及 32 层（每层 1 次）与 64 次（每层 2 次）的总时间。

**Q5（找错/边界）** 下面 kernel 在 `fp16`、$D=512$、`x` 与 `residual` 为 600 量级随机数时输出什么？为什么？如果在 `fp32` 输入下相同的 kernel 是否正确？请给出最小修复，并说明 `post_check` 的哪一项会通过、哪一项会失败（或需要与参考比对才能发现）。

```python
x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0)
residual = tl.load(residual_ptr + row * n_cols + cols, mask=mask, other=0.0)
h = x + residual
tl.store(h_ptr + row * n_cols + cols, h, mask=mask)
mean_square = tl.sum(h * h, axis=0) * inv_n_cols
inv_rms = tl.rsqrt(mean_square + eps)
weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
normed = h * inv_rms * weight
tl.store(out_ptr + row * n_cols + cols, normed, mask=mask)
```

<details>
<summary>参考答案（先自己做完再看）</summary>

**A1**：$h = x+\text{residual} = [1,3,3,5]$；平方和 $=1+9+9+25=44$；$D=4$，`mean_square = 44/4 = 11`；`inv_rms = 1/√11 ≈ 0.301511`。`h * inv_rms = [0.301511, 0.904534, 0.904534, 1.507557]`；乘 `weight=[1,2,0.5,1]` 得 `out ≈ [0.301511, 1.809068, 0.452267, 1.507557]`。验证：逐项等于 $h_j\cdot\text{inv\_rms}\cdot w_j$。

**A2**：（a）正确分母 $D=3584$，错误分母 `BLOCK_SIZE=4096`；`mean_sq_buggy / mean_sq_correct = 3584/4096 = 0.875`；`inv_rms` 比值（也是输出放大比例）$=\sqrt{4096/3584}=\sqrt{1.142857}\approx1.069045$，即 $+6.90\%$。（b）$1.069045^{32}\approx8.47$（meta 的 8.6 是近似值）。不能简单这么乘，是因为下一层的 RMSNorm 会重新归一化，实际误差不会按 32 次幂单调累积；真实影响是逐层尺度偏移、残差流与权重比例改变、attention/FFN 输入分布漂移，最终导致 logits 偏移与生成质量下降。（c）512 个越界 lane 各贡献约 1，平方和从 $S$ 变成 $S+512$，相对增加 $512/3584=14.29\%$；输出缩放 $1/\sqrt{1.142857}\approx0.935414$，即缩小约 **6.46%**（meta 的 6.7% 是近似值）。

**A3**：$D=512$ 时 `BLOCK_SIZE=512`，`1.0/block_size == 1.0/n_cols`，结果与参考一致；`normal_pow2`、`degenerate_fp16_large`（$D=512$）都通过。$D=3584$ 时 `BLOCK_SIZE=4096`，`mean_square` 被低估 0.875 倍，`inv_rms` 偏大 1.069 倍，`out` 整体偏大 6.9%；`prime_cols` 与 `noncontiguous_view`（$D=3584$）会因与参考数值不一致而失败（Gate 3）。`degenerate_zero` 因为输出全 0 而通过。最小修复：把 `1.0 / float(block_size)` 改为 `1.0 / float(n_cols)`，或在 kernel 内直接 `mean_square = tl.sum(h*h, axis=0) / n_cols`。

**A4**：单张量 $=4096\times3584\times2=29{,}360{,}128$ B ≈ 29.36 MB。未融合：Add 3 趟（88.08 MB）+ RMSNorm 3 趟（88.08 MB）= 176.16 MB。融合：4 趟 $=117.44$ MB。节省 58.72 MB（约 33.3%）。H100 3.35 TB/s：$58.72/3.35\approx17.53\ \mu\text{s/层}$；32 层（每层 1 次）≈ 0.561 ms；64 次（每层 2 次）≈ 1.122 ms。另外每次融合少一次 kernel launch（约 3~5 μs）。

**A5**：`fp16`、$D=512$、$|h|>256$ 时，`h*h` 在 fp16 中上溢为 $+\infty$，`tl.sum` 得到 $+\infty$，`tl.rsqrt(+∞)=0`，`normed = h * 0 * weight = 0`（`h` 有限），所以输出整片 0；`h` 的写回值仍正确。若输入是 `fp32`，`h*h` 与 `sum` 本来就在 fp32 中完成，与参考精度一致，结果正确（除了"用输入 dtype 算"这个事实本身，fp32 输入时它恰好等于正确做法）。最小修复：在两次 `tl.load` 后加 `.to(tl.float32)`（`weight` 的 load 已经升了 fp32，无需重复），使 `h`、`h*h`、`sum`、`rsqrt` 都在 fp32 中完成。`post_check` 的 shape/dtype、finite、`h == x+residual` 检查都会通过（输出 0 是有限的，`h` 也正确）；只有与参考逐元素比对 `out` 时才会发现全 0 与 $O(1)$ 的巨大差异（Gate 3 `NUMERICAL_FAIL`）。这也提醒我们：数值测试必须包含"输出幅度/分布"的正确性比对，而不能只做有限性检查。

</details>
