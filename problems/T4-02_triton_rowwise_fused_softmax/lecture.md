# T4-02 · Triton 融合算子：单次驻留 SRAM 的 Row-wise Fused Softmax · 教学讲义

> 难度 **Medium** · 限时 30 min · 考点：triton / softmax / reduction / numerical-stability / memory-bound · 真实场景：Attention logits 归一化、LLM 输出头采样前的 row-wise softmax，以及 FlashAttention 中 online softmax 的基础形态。

## 0. 学习目标

学完本节，你应该能独立做到：

1. 写出"一个 program 处理一整行"的 row-wise softmax Triton kernel，正确设置 `BLOCK_SIZE = triton.next_power_of_2(N)`、`grid = (M,)`、`mask = cols < N`，并解释 `tl.max` / `tl.sum` 的 `axis=0` 归约语义。
2. 说清为什么越界列的填充值必须是 $-\infty$ 而不是 `0.0`，能定量计算 `other=0.0` 对分母和行和的污染，并对 $N=1300$ 的用例给出具体数值。
3. 推导"先减行最大值再取 exp"的数值稳定性理由，给出 float32/fp16 的 exp 上溢/下溢阈值，并能解释大负值行在全下溢时同样会得到 NaN。
4. 看到"非 2 次幂列宽下行和小于 1"或"大 logits 输出 NaN"时，能在 30 秒内定位到 `other=0.0` 或漏减最大值；能说明 128K 行宽为何必须演进到 online softmax（`T3-01`）。

## 1. 题目在考什么

### 1.1 考点定位

这道题是 Triton 从"逐元素"跨到"行内归约"的第一道题，面试官主要看四点：

- **归约与掩码的交互**：`tl.max(x, axis=0)` 和 `tl.sum(numerator, axis=0)` 会把整个 `BLOCK_SIZE` 向量折成一个标量；被 mask 掉的 lane 是否参与归约、以什么身份参与，直接决定正确性。`other` 的取值不是"随便填个 0"，而是由归约单位元决定。
- **数值稳定**：softmax 的平移不变性在数学上成立，但浮点指数范围有限；会不会先减最大值，是区分"会背公式"和"知道 FP 表示"的关键。
- **Block 尺寸与布局**：为什么 `BLOCK_SIZE` 不能直接取 $N$（`tl.arange` 要求 2 的幂）；为什么一个 program 处理一整行；行宽超过寄存器/SMEM 时怎么办。
- **Memory-bound 账本**：softmax 的 FLOPs 很少，性能由读写 HBM 的次数决定；要能计算融合与朴素多算子实现的流量差，并知道 `torch.softmax` 本身也是融合 kernel 这一事实。

### 1.2 与真实系统的对应

- **Triton 官方 Fused Softmax 教程**：逐行 load 进一个 block，用 `tl.max` / `tl.exp` / `tl.sum` 完成归一化，是学习 Triton 归约的经典入口；本题的结构与它一致（官方教程还讨论了行宽很大时的分块/持久化变体）。
- **FlashAttention**（Dao 等，NeurIPS 2022）与 **Online Softmax**（Milakov & Gimelshein, 2018）：当行宽很大、无法整行驻留时，把 softmax 拆成"在线维护 running max 与 running sum + 重缩放"的分块算法，并与 $QK^\top$、$AV$ 融合。`T3-01` 就是它的原型；本题的单 block 版本是理解 online softmax 的必经台阶。
- **vLLM / SGLang / TensorRT-LLM**：attention kernel 里把 scale、mask、softmax（或 online softmax）融合；采样器里对 logits 做 temperature/top-k/top-p 前也需要 softmax 或 log-softmax。真实实现通常会进一步把 softmax 与前后算子融合，而不是单独调用一个 softmax kernel。
- **PyTorch 的 `torch.softmax`**：它本身已经是融合 CUDA kernel（不是逐算子组合），长行时可能采用多趟/在线策略。因此本题"融合 vs 朴素实现"的 4 倍流量差，对比的是**手动逐算子组合**（`max` / 相减 / `exp` / `sum` / 除），不要误说成"比 `torch.softmax` 快 4 倍"。手写 Triton 的真实收益在于：与 scale/mask/采样融合、避免物化中间张量、控制精度与布局、以及可调 occupancy。

### 1.3 在 24 题体系中的位置

- **前置题**：`T3-01`（单趟分块 Online Softmax 与 FlashAttention 在线重缩放原型）给出数学与在线重缩放公式；`T2-05`（Temperature + Top-K + Top-P 采样器）说明 softmax/logits 在采样前的角色。
- **关联题**：`T4-01`（elementwise SwiGLU）对比"无归约时 `other=0.0` 安全"；`T4-03`（RMSNorm + 残差）是另一种 row-wise 归约（平方和 + rsqrt）；`T4-04`（W4A16 GEMV）是沿 K 维归约的另一种形态；`T1-03`（Causal GQA）与 `T1-04`（KV Cache Decode）是 softmax 在 attention 中的真实落点。
- **后续**：把本题 kernel 嵌进 attention（scale + causal mask + online softmax + AV）就是 `T3-01` 的 GPU 版；把 softmax 与 top-k/top-p 融合就是采样器的优化方向。

## 2. 数学推导

### 2.1 定义与平移不变性

对矩阵 $X \in \mathbb{R}^{M\times N}$ 的每一行 $r$，softmax 定义为

$$
y_{r,j} = \frac{e^{x_{r,j}}}{\sum_{k=0}^{N-1} e^{x_{r,k}}}, \qquad j=0,\dots,N-1.
$$

显然 $y_{r,j}>0$ 且 $\sum_j y_{r,j}=1$。对任意常数 $c$：

$$
\frac{e^{x_{r,j}-c}}{\sum_k e^{x_{r,k}-c}}
= \frac{e^{-c}e^{x_{r,j}}}{e^{-c}\sum_k e^{x_{r,k}}}
= y_{r,j}.
$$

这就是平移不变性。数学上 $c$ 可以任取；数值上要选一个让指数运算安全的 $c$，最自然的选择是行最大值

$$
m_r = \max_j x_{r,j}.
$$

于是 $x_{r,j}-m_r \le 0$，$e^{x_{r,j}-m_r}\in(0,1]$，至少有一个元素（最大值）的指数项等于 $e^0=1$，因此分母

$$
Z_r = \sum_k e^{x_{r,k}-m_r} \ge 1,
$$

既不会上溢，也不会整体下溢成 0。最终

$$
y_{r,j} = \frac{e^{x_{r,j}-m_r}}{Z_r}.
$$

### 2.2 为什么不能直接算 $e^{x}$：浮点阈值

IEEE-754 float32 的 `exp` 不是全实数域可用的：

- 上溢：$e^x > \text{FLT\_MAX}\approx3.40\times10^{38}$，即 $x > \ln(3.40\times10^{38}) \approx 88.72$ 时，`exp(x)` 变成 `+Inf`；
- 下溢：$x < \ln(\text{FLT\_MIN\_NORMAL})\approx\ln(1.18\times10^{-38})\approx-87.34$ 时进入次正规区，$x\lesssim-103.97$ 时变成 0；
- float16 更窄：最大有限值 65504，$x>\ln(65504)\approx11.09$ 就上溢；$x\lesssim-17.3$ 左右下溢为 0。

**反例 1（上溢）**：$x=[10^4, 0]$。不减法时 $e^{10^4}=+\infty$，分母 $+\infty$，$\infty/\infty=\mathrm{NaN}$。减最大值 $m=10^4$ 后，指数为 $[0, -10^4]$，$e^{-10^4}=0$，得到 $[1,0]$，和为 1，完全稳定。

**反例 2（全下溢）**：$x=[-10^4, -2\times10^4]$。不减法时 $e^{-10^4}=0$、$e^{-2\times10^4}=0$，分母为 0，$0/0=\mathrm{NaN}$。这说明**不只是大正值会溢出，全为很负的值也会因为总体下溢得到 NaN**。减最大值 $m=-10^4$ 后，指数为 $[0,-10^4]$，得到 $[1,0]$，正确。

**反例 3（fp16 中间量）**：如果先转 fp16 再算 exp，$x=12$ 就会溢出（$e^{12}=1.6\times10^5>65504$）。所以 softmax 的中间量必须在 float32（至少比输入更高的精度）中计算；输入是 fp16/bf16 时先 `.to(tl.float32)`，写回时再 cast 到输出 dtype。

**补零与 `-inf` 的差别**：设列宽 $N$，`BLOCK_SIZE=B`（$B=2^{\lceil\log_2 N\rceil}$），填充列数 $P=B-N$。`other=-inf` 时，填充列满足

$$
e^{-\infty-m_r}=0,
$$

既不改变 $m_r$，也不增加分母，完美等价于"这些列不存在"。若误用 `other=0.0`，填充列会参与 `tl.max` 与 `tl.sum`：

- 行最大值变成 $m'_r=\max(m_r,0)$（因为填充的 0 也被纳入 max）；
- 分母变成 $Z'_r=Z_r+P\cdot e^{-m'_r}$；
- 输出 $y'_{r,j}=e^{x_{r,j}-m'_r}/Z'_r$，行和

$$
\sum_j y'_{r,j} = \frac{Z_r}{Z_r+P e^{-m'_r}} < 1.
$$

当所有有效 logits 都小于 0 时，$m'_r=0$，填充列每列贡献 $e^0=1$，分母被增加 $P$；极端情况下行和可以低至 $N/(N+P)$ 以下。这不是"形状错误"，而是**所有概率被系统性缩小、行和小于 1**——softmax 的分布形状（相对大小）大体保留，所以肉眼不容易看出来。

### 2.3 手算数字例子：$N=3$、$B=4$ 的 `other=0.0` 污染

取一行 $x=[1,2,3]$，$N=3$，$B=4$，填充 1 列。

**正确（`other=-inf`）**：$m=3$，$e^{x-m}=[e^{-2},e^{-1},1]\approx[0.135335,0.367879,1]$，$Z=1.503215$，输出

$$
y\approx[0.090031,\ 0.244728,\ 0.665241], \qquad \sum y = 1.
$$

**错误（`other=0.0`）**：填充列为 0，$m'=\max(3,0)=3$，分母多出 $e^{0-3}=e^{-3}\approx0.049787$，$Z'=1.553002$，输出

$$
y'\approx[0.087144,\ 0.236883,\ 0.643914], \qquad \sum y' \approx 0.967941.
$$

行和少了约 3.2%，每个元素都偏小约 3.2%。

**再看全负行** $x=[-1,-2,-3]$：

- 正确（`-inf`）：$m=-1$，$e^{x-m}=[1,e^{-1},e^{-2}]\approx[1,0.367879,0.135335]$，$Z=1.503215$，$y\approx[0.665241,0.244728,0.090031]$，和为 1。
- 错误（`0.0`）：填充的 0 成为最大值，$m'=0$；$e^{x}=[0.367879,0.135335,0.049787]$，$Z'=0.553002$，分母还要加填充列的 1，得 $1.553002$；输出

$$
y'\approx[0.236883,\ 0.087144,\ 0.032059], \qquad \sum y'\approx 0.356086.
$$

行和只剩 35.6%，且元素相对比例也从 $[0.665,0.245,0.090]$ 变成 $[0.237,0.087,0.032]$——因为填充列参与了 max，改变了平移基准。可见全负行的污染远比全正行严重。

**测试数据上的实测**：`prime_cols` 用 `(37,1300)`、`torch.randn`（$N(0,1)$）生成。`BLOCK=2048`，$P=748$。用纯 PyTorch oracle 复算 `other=0.0` 时，8 行和 1300 列的一组样本（seed 1302）的行和落在 **0.7328~0.7436**，平均跌幅约 **26.1%**，单元素最大绝对误差约 **0.00496**；正确实现的行和在 0.9999999~1.0000001。注意跌幅不是固定值 $(B-N)/B=748/2048\approx36.5\%$，而是依赖于该行最大值：$m$ 越大，$P e^{-m}$ 越小，跌幅越小；反之全负行跌幅可达 64% 以上。`post_check` 用 `rtol=2e-3, atol=2e-4` 检查行和，0.73 会被直接拦截；逐元素比对也会失败。

### 2.4 行和的浮点误差

理论上 $\sum_j y_j=1$，浮点实现里会有 $O(N\epsilon)$ 量级的舍入误差。fp32 下 $N=1300$、$\epsilon=2^{-24}\approx6\times10^{-8}$，误差通常在 $10^{-6}$ 量级以内；测试 `prime_cols` 的容差是 `rtol=1e-4`，`post_check` 行和容差是 `rtol=2e-3`，都留了充足余量。注意如果输出 dtype 是 fp16（本题测试输入都是 fp32，但契约允许 fp16/bf16），每行和会因写回舍入偏离 1 约 $N\cdot2^{-11}$ 量级，行和检查需要相应放宽；参考实现用 fp32 累加、写回时 cast，因此误差主要来自输出舍入。

### 2.5 HBM 流量账本

以 $M\times N=4096\times4096$、FP16 为例，单张量

$$
4096^2\times2 = 33{,}554{,}432\ \text{B} \approx 33.55\ \text{MB}.
$$

**融合 Triton kernel**：读一遍 $x$、写一遍 $y$：

$$
2\times33.55 = 67.1\ \text{MB}, \qquad t=\frac{67.1\ \text{MB}}{3.35\ \text{TB/s}}\approx 20.0\ \mu\text{s}.
$$

**朴素逐算子实现**（eager）：

1. `m = x.max(-1)`：读 $x$ 一遍（行最大值很小，可忽略）；
2. `z = x - m[:, None]`：读 $x$、写 $z$；
3. `e = torch.exp(z)`：读 $z$、写 $e$；
4. `s = e.sum(-1)`：读 $e$ 一遍；
5. `y = e / s[:, None]`：读 $e$、写 $y$。

按"全量张量遍数"计：读 $x$ 1 次、读/写 $z$ 各 1 次、读/写 $e$ 各 1 次、读 $e$ 1 次（sum）、读 $e$ 1 次、写 $y$ 1 次，合计 5 读 + 3 写 = 8 趟，约

$$
8\times33.55 = 268.4\ \text{MB}, \qquad t\approx 80.1\ \mu\text{s}.
$$

meta 的粗算按 6~7 趟得到约 235 MB，也是同一量级；无论按 6 趟还是 8 趟，融合版都把流量降到 $1/3\sim1/4$，并省掉多份中间张量（$z$、$e$ 各 33.55 MB）与 4 次 kernel launch。

需要强调：`torch.softmax` 自身是融合 CUDA kernel，不会执行上述 5 个独立 kernel；上面的 268 MB 是"手写逐算子"的账本。真正体现 Triton 价值的场景是：scale + mask + softmax 融合、softmax + 采样融合、或者需要把 softmax 融进 attention 的 online 版本。面试时把这一点说清楚，比单纯背"融合省 4 倍"更有说服力。

FLOPs 方面，单趟 softmax 每元素约 5 FLOP（max 比较、exp、加法、除法等），算术强度约 $5/4=1.25$ FLOP/byte（FP16 读+写 4 字节），同样远低于 GPU ridge point，因此是 memory-bound。

## 3. 维度推演

### 3.1 输入输出契约

| 名称 | shape | dtype | 说明 |
|---|---|---|---|
| `x` | `[M, N]`（行优先；最后一维 $N$ 是 softmax 轴） | float32 / float16 / bfloat16 | $N$ 可为任意正整数（如 1300，不是 2 的幂）；支持非连续输入 |
| `y` | `[M, N]` | 与 `x` 严格一致 | 每行和必须为 1（fp32 容差内），不允许 NaN/Inf |

参考实现实际上支持 $x$ 为任意维度（只要 `dim >= 1`）：它把前导维度展平成 $M = \text{numel} / N$，对最后一个维度做 softmax，输出保持原 shape。这与 `io_contract` 的 `[M,N]` 一致，且对 `[B,S,N]` 这种三维输入也能工作。

### 3.2 中间张量/变量 shape 推演

| 名称 | 表达式 | shape | 说明 |
|---|---|---|---|
| `x_c` | `x.contiguous()` | 与输入同 shape | 连续化（必要时拷贝） |
| `out` | `torch.empty_like(x_c)` | 与输入同 shape | 与输入同 dtype/device |
| `n_cols` | `int(x.shape[-1])` | 标量 | softmax 轴长度 $N$ |
| `n_rows` | `x_c.numel() // n_cols` | 标量 | 行数 $M$（前导维度展平） |
| `block_size` | `triton.next_power_of_2(n_cols)` | 标量，2 的幂 | $N=1300\to2048$；$N=256\to256$ |
| `grid` | `(n_rows,)` | 1D | 每行一个 program |
| `row` | `tl.program_id(0)` | 标量 | 当前行号 |
| `cols` | `tl.arange(0, BLOCK_SIZE)` | `[BLOCK_SIZE]` | 行内列下标 |
| `mask` | `cols < n_cols` | `[BLOCK_SIZE]` bool | 有效列谓词 |
| `x`（寄存器） | `tl.load(x_ptr + row*n_cols + cols, mask, other=-inf).to(tl.float32)` | `[BLOCK_SIZE]` | fp32 寄存器向量 |
| `m` | `tl.max(x, axis=0)` | 标量 | 行最大值（$-\infty$ 不参与 max） |
| `numerator` | `tl.exp(x - m)` | `[BLOCK_SIZE]` | fp32；$e^{-\infty-m}=0$ |
| `denominator` | `tl.sum(numerator, axis=0)` | 标量 | $\ge 1$（有效行） |
| `softmax` | `numerator / denominator` | `[BLOCK_SIZE]` | fp32；store 时隐式 cast |

### 3.3 常规 shape 与质数 shape 的走查

| 用例 | 输入 shape | $M$ | $N$ | BLOCK_SIZE | 填充列 $P$ | grid | 说明 |
|---|---|---:|---:|---:|---:|---:|---|
| `normal_pow2_cols` | `(128,256)` | 128 | 256 | 256 | 0 | 128 | mask 全真，`other` 不影响结果 |
| `prime_cols` | `(37,1300)` | 37 | 1300 | 2048 | 748 | 37 | 考验 `other=-inf` 与 `next_power_of_2` |
| `degenerate_large_logits` | `(8,512)` | 8 | 512 | 512 | 0 | 8 | $\lvert x\rvert\sim10^4$，考验减最大值 |
| `degenerate_zero` | `(4,128)` | 4 | 128 | 128 | 0 | 4 | 全 0 行 → 均匀 $1/128$ |
| `noncontiguous_view` | `(64,256)` 转置视图 | 64 | 256 | 256 | 0 | 64 | 考验 `.contiguous()` |

**质数 shape 的逐行走查（`prime_cols`）**：

- $N=1300$，`next_power_of_2(1300)=2048`（因为 $1024<1300\le2048$）；
- 每行 `cols = 0..2047`，`mask = cols < 1300`；前 1300 列有效，后 748 列被 `other=-inf` 填充；
- `x_ptr + row * 1300 + cols`：行与行之间在内存中只相隔 1300 个元素，但核内每个 program 只访问自己那一行的 `row*1300 + cols`；越界列通过 mask 保护，不会读到下一行（`cols >= 1300` 即使地址落在下一行，也不会被访问）；
- `tl.max` 忽略 $-\infty$，得到真实行最大值；`tl.exp(-inf - m)=0`，`tl.sum` 不受填充影响；`tl.store` 的 mask 只写前 1300 列。

**全 0 行**：$m=0$，$\exp(0)=1$，$Z=128$，输出每元素 $1/128$，行和严格为 1（fp32 下 $128\times(1/128)=1$）。对于 $N=1300$ 的 `other=-inf` 全 0 行，$Z=1300$，输出 $1/1300$。

**大 logits**：`scale=1e4` 生成 $|x|\sim10^4$；对于正值行，不减法会直接上溢；对于全负行，不减法会全下溢。减最大值后 $x-m\le0$，$e^{x-m}\in(0,1]$，稳定。

### 3.4 非连续输入会发生什么

`noncontiguous_view` 先构造 `base`（shape `(256,64)`），再 `transpose(0,1)` 得到 `(64,256)`，strides 为 `(1,64)`（列方向不连续）。参考实现：

```python
x_c = x.contiguous()
out = torch.empty_like(x_c)
```

`x_c` 是一次显式拷贝，得到行优先连续布局；kernel 的 `row * n_cols + cols` 才成立。若不拷贝：

- `row * n_cols + cols` 假设第 `row` 行从 `row*N` 开始、行内连续；对转置视图，这会读到错误元素，且可能读到其他行的数据；
- 输出 `out` 是连续张量，最终 shape/dtype 正确，但数值错误，属于静默 bug；
- 如果改写成"按 stride 寻址"的 kernel（传 `stride_row`、`stride_col`），可以避免拷贝，但要处理非合并访存与更复杂的指针计算；对于行内数据不连续的情况，访存合并度会显著下降，性能未必更好。

另外，`x.dim() >= 1` 的检查使 1D 输入 `[N]` 也能工作：$M=1$，`row=0`，相当于对单个向量做 softmax。`n_cols <= 0` 被拒绝（空轴没有 softmax 定义）；`n_rows == 0` 时直接返回 `empty_like`，避免 `grid=(0,)`。

## 4. 参考实现逐段精讲

### 4.1 无卡降级与模块结构

与 T4-01 相同：`try: import triton / triton.language as tl` 失败时 `_HAS_TRITON=False`，`_require_cuda()` 在调用时抛 `RuntimeError("requires CUDA: ...")`。这样 CPU 机器上可以 import 模块做静态检查，而不会在 import 阶段崩溃。文件刻意不使用 `from __future__ import annotations`，原因同 T4-01：延迟注解会破坏 Triton 对 `BLOCK_SIZE: tl.constexpr` 的识别。

### 4.2 Kernel 逐行解释

```python
@triton.jit
def _row_softmax_kernel(x_ptr, out_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float("-inf")).to(tl.float32)
    x = x - tl.max(x, axis=0)
    numerator = tl.exp(x)
    denominator = tl.sum(numerator, axis=0)
    softmax = numerator / denominator
    tl.store(out_ptr + row * n_cols + cols, softmax, mask=mask)
```

- **`row = tl.program_id(0)`**：每行一个 program；`grid=(M,)`。这样做的好处是行内归约完全在 CTA 内完成（通过 warp shuffle / shared memory），不需要跨 block 通信，也不需要原子操作。
- **`cols = tl.arange(0, BLOCK_SIZE)`**：生成长度为 `BLOCK_SIZE` 的列下标向量；`BLOCK_SIZE` 必须是 2 的幂，所以 host 侧用 `next_power_of_2(N)`。
- **`mask = cols < n_cols`**：lane 级有效谓词。
- **`tl.load(..., mask=mask, other=float("-inf"))`**：越界列不访问内存，返回 $-\infty$。这个 `-inf` 是本题的灵魂：它既是 `tl.max` 的单位元（不会把行最大值错误抬到 0），又让 `tl.exp(-inf - m)=0`（不污染分母）。再 `.to(tl.float32)` 把 fp16/bf16 输入提升到 fp32。
- **`x = x - tl.max(x, axis=0)`**：`tl.max` 对长度为 `BLOCK_SIZE` 的一维向量做归约，`axis=0` 是唯一的轴；结果是标量，广播减到每个 lane。对于有效行，最大值至少是某个有限元素，因此 $x-m\le0$；若整行（含填充）都是 $-\infty$，则 $-\infty-(-\infty)=\mathrm{NaN}$，这是输入本身无定义（softmax 全 $-\infty$ 无意义），不在契约内。
- **`numerator = tl.exp(x)`**：逐 lane 指数；$e^{x-m}\in(0,1]$。
- **`denominator = tl.sum(numerator, axis=0)`**：逐 lane 求和；有效行至少有最大元素贡献 $e^0=1$，故 $Z\ge1$，不会除零。
- **`softmax = numerator / denominator`**：标量广播除法。
- **`tl.store(..., mask=mask)`**：只写有效列；越界列不写，避免写坏下一行或越界。输出指针指向 `out`（与输入同 dtype），fp32 的 `softmax` 被隐式 cast。

**如果漏掉 `x = x - tl.max(...)`**：数学上 $\operatorname{softmax}(x)=\operatorname{softmax}(x-m)$，所以对 $|x|\lesssim 80$ 的输入，结果几乎相同（只有舍入差异）；但 $|x|\sim10^4$ 时，$e^x$ 上溢为 Inf（或全下溢为 0），得到 NaN。`degenerate_large_logits` 用 `scale=1e4` 正是为了击穿这个错误。

**如果 `other` 写成 `0.0`**：填充列参与 max 与 sum，N 为 2 的幂时没有填充列所以完全正常；N=1300 时行和降到约 0.74，所有元素偏小，但形状/有限性/正性都正常，属于静默数值错误。

### 4.3 Host 侧入口 `triton_fused_softmax`

```python
_require_cuda()
if not isinstance(x, torch.Tensor):
    raise TypeError("x 必须是 torch.Tensor")
if x.dim() < 1:
    raise ValueError("x 至少要有 1 个维度")
n_cols = int(x.shape[-1])
if n_cols <= 0:
    raise ValueError(...)
x_c = x.contiguous()
out = torch.empty_like(x_c)
n_rows = x_c.numel() // n_cols
if n_rows == 0:
    return out
block_size = triton.next_power_of_2(n_cols)
_row_softmax_kernel[(n_rows,)](x_c, out, n_cols, BLOCK_SIZE=block_size)
return out
```

- **校验**：`x` 必须是 Tensor、至少 1 维、最后一维为正。`n_cols` 取 `x.shape[-1]`，因为 softmax 沿最后一维；`n_rows` 用 `numel // n_cols`，自动把前导维度展平。
- **`x.contiguous()` + `empty_like`**：与 T4-01 相同的连续化与输出 dtype/device 契约。这里用 `empty_like`（不是 `zeros_like`）：因为每行有效列都会被写入，`store` 有 mask 保护，未写的越界列不会影响输出形状（输出本身只有 $N$ 列，没有"尾部元素"）；`empty_like` 省去一次清零。若 `store` 漏 mask，越界 lane 会写到下一行/越界区域，这是严重 bug。
- **`n_rows == 0` 提前返回**：空输入直接返回空张量，避免启动 0 个 program。
- **`block_size = triton.next_power_of_2(n_cols)`**：$N=1300\to2048$，$N=256\to256$，$N=1\to1$。注意不能直接用 `BLOCK_SIZE=N`：`tl.arange(0, N)` 要求长度是 2 的幂；对非 2 次幂的 N，要么编译失败，要么需要另想办法。
- **grid `(n_rows,)`**：每行一个 program；`BLOCK_SIZE` 编译期常量。参考实现没有显式传 `num_warps`（用 Triton 默认值，通常是 4）；对于 `BLOCK_SIZE=2048`，每程序处理 2048 个 fp32 元素，寄存器压力较大，实际调优时可尝试 8 warps 或减小 block（但这需要配合分块/在线算法）。

### 4.4 不变量与检查点

1. **输出契约**：`out.shape == x.shape`、`out.dtype == x.dtype`、`out` 有限；`out` 每行和在 fp32 容差内等于 1。
2. **行和与概率性**：$y_{r,j}\ge0$，$\sum_j y_{r,j}=1$；全 0 行输出均匀 $1/N$。
3. **平移不变性**：在数值安全范围内，$\operatorname{softmax}(x+c)=\operatorname{softmax}(x)$；大 logits 下只有减最大值版本保持有限。
4. **掩码不变量**：越界列既不参与 `tl.max`/`tl.sum`（`other=-inf`），也不被写入（store mask）；`mask` 与 `other` 必须成对正确。
5. **非连续一致性**：非连续输入与 `.contiguous()` 后输入结果一致。
6. **长行限制**：单个 program 需要把整行 `BLOCK_SIZE` 个 fp32 值驻留在寄存器/SMEM；$N$ 越大，寄存器压力越高；超过硬件容量时必须改用 online softmax（见追问 1）。

## 5. 静默 Bug 复盘

### 5.1 变体 1：`buggy_1.py` —— `other=0.0` 污染分母

**根因**：kernel 的 load 写成：

```python
# buggy_1.py（错误）
x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
# 参考实现（正确）
x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float("-inf")).to(tl.float32)
```

其余代码（减最大值、exp、sum、除法、store mask）与参考一致。

**污染机制**：当 $N$ 不是 2 的幂时，有 $P=B-N$ 个填充 lane，它们被填成 0.0：

- 若行最大值 $m>0$：填充列的 0 不改变 max，但 `x - m` 后变成 $-m$，`tl.exp` 得到 $e^{-m}$，被 `tl.sum` 计入分母，分母虚增 $P e^{-m}$；
- 若所有有效 logits $<0$：填充列的 0 直接成为行最大值（$m'=0$），既改变平移基准，又让每个填充列贡献 $e^0=1$ 到分母，污染更严重。

结果：每个输出元素变为 $e^{x_j-m'}/(Z'+P e^{-m'})$，整行被系统性缩小，行和 $<1$。用 2.3 的手算例子：$N=3,B=4$ 时行和从 1 降到 0.968（全正行）或 0.356（全负行）。在 `prime_cols` 的 $(37,1300)$ 随机输入上，实测行和 0.733~0.744，平均跌幅 26.1%。

**为什么"静默"**：$N$ 是 2 的幂时没有填充列（$P=0$），结果与参考逐位一致，所以 `normal_pow2_cols`、`degenerate_zero`、`noncontiguous_view` 全部通过；$N=1300$ 时输出 shape/dtype 正确、全部有限、每个元素都是正数、概率的相对排序也基本正确——如果把结果拿去 argmax 或 top-k，可能都"看起来正常"。只有检查行和、或逐元素与参考比对，才会发现整体缩放错误。它不抛异常，也不产生 NaN。

**测试套件哪类断言能抓住它**：

- `prime_cols`：候选与参考逐元素比对 → Gate 3 `NUMERICAL_FAIL`；
- `post_check` 的行和断言 `allclose(row_sums, 1, rtol=2e-3, atol=2e-4)`：0.73~0.74 远低于 0.998，直接返回 `numerical` 失败（即使数值比对器被绕过也能抓住）；
- `test_other_must_be_negative_infinity_not_zero` 在 CPU 侧用 oracle 演示了 `other=0.0` 必须产生可观测偏差，并断言 `wrong.sum(-1).max() < 0.999`。

**最小修复**：

```diff
- x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
+ x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float("-inf")).to(tl.float32)
```

### 5.2 变体 2：`buggy_2.py` —— 漏写减行最大值

**根因**：kernel 直接：

```python
# buggy_2.py（错误）
x = tl.load(..., other=float("-inf")).to(tl.float32)
numerator = tl.exp(x)
denominator = tl.sum(numerator, axis=0)
softmax = numerator / denominator
```

参考实现中有一行 `x = x - tl.max(x, axis=0)`，buggy 把它删掉了。

**为什么数学等价却会出错**：$\operatorname{softmax}(x)=\operatorname{softmax}(x-m)$ 只在实数域成立；浮点 `exp` 的值域有限：

- 正常输入（如 `torch.randn`，$|x|\lesssim4$）：$e^x\in[0.018,55]$，没有溢出/下溢，结果与参考几乎逐位一致（只有极小的舍入差异）——所以 `normal_pow2_cols`、`prime_cols`、`degenerate_zero`、`noncontiguous_view` 都能通过；
- `degenerate_large_logits`（`scale=1e4`，$(8,512)$）：正值 $e^{10^4}=+\infty$，`denominator=Inf`，`Inf/Inf=NaN`；若某行全为很负的值，$e^{x}=0$，`denominator=0`，`0/0=NaN`。输出整片 NaN。

**为什么"静默"**：不抛异常；常规分布下与参考几乎一致；只有达到 $|x|\gtrsim 89$（fp32）才会在 `exp` 上溢出。很多测试只用标准正态输入，因此这个 bug 很容易漏网。

**测试套件哪类断言能抓住它**：`degenerate_large_logits` 前向数值不匹配 → Gate 3 `NUMERICAL_FAIL`；同时 `post_check` 明确检查 `torch.isfinite(out).all()`，NaN 不会被默认比较器"放过"（默认 `allclose` 在 `equal_nan=False` 时对 NaN 也会判不等，但显式 finite 断言能给出更清晰的错误信息：`输出包含 NaN/Inf（未做减最大值等数值稳定化）`）。CPU 侧 `test_max_subtraction_prevents_overflow` 用 `[[1e4,0],[-1e4,0]]` 验证"不减最大值会产生 NaN、减了之后有限且行和为 1"。

**最小修复**：

```diff
  x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float("-inf")).to(tl.float32)
+ x = x - tl.max(x, axis=0)
  numerator = tl.exp(x)
```

### 5.3 Bug 复盘总表

| 变体 | 根因 | 触发条件 | 被哪个 case 抓到 | 修复方式 |
|---|---|---|---|---|
| `buggy_1.py` | `tl.load` 的 `other=0.0` 被 `tl.max`/`tl.sum` 计入，虚增分母 | $N$ 不是 2 的幂（$N=1300$，$P=748$ 个填充列）；全负行更严重 | `prime_cols`（Gate 3 数值；`post_check` 行和断言也会拦截） | `other=float("-inf")`，使填充列对 max 与 sum 都无贡献 |
| `buggy_2.py` | 漏掉 `x = x - tl.max(x, axis=0)`，大 logits 直接 `exp` 上溢/全下溢 | $\lvert x\rvert\gtrsim89$（fp32）或全负值行导致 $e^x$ 溢出/全为 0 | `degenerate_large_logits`（Gate 3 数值；`post_check` 有限性断言） | 在 `tl.exp` 前减去行最大值 |

**行为对照小结**：

| 用例 | 是否含填充列 | 是否含大 logits | `buggy_1`（other=0） | `buggy_2`（漏减 max） |
|---|---|---|---|---|
| `normal_pow2_cols` | 否 | 否 | 通过（不可见） | 通过（数值几乎一致） |
| `prime_cols` | 是（748 列） | 否 | 失败（行和≈0.73~0.74） | 通过（$e^{1.3}$ 级别不溢出） |
| `degenerate_large_logits` | 否（512 是 2 次幂） | 是（$\sim10^4$） | 通过（无填充列） | 失败（NaN） |
| `degenerate_zero` | 否 | 否 | 通过 | 通过（$e^0=1$ 正常） |
| `noncontiguous_view` | 否 | 否 | 通过 | 通过 |

这张表说明：两个 bug 的触发条件正好互补，必须同时有"非 2 次幂列宽"和"大 logits"两类用例才能覆盖。

## 6. 面试防伪追问

### 追问 1（meta defense_qa）：当单行长度极大（如 128K），超出单个 SM 的 SRAM/寄存器容量时，这个 kernel 应如何演进？

**标准回答**：单 block row-wise softmax 要求整行 $N$ 个元素同时驻留在一个 CTA 的寄存器/SMEM 中。行宽 128K 时，仅 `x` 的 fp32 存储就需要

$$
128\text{K}\times4\ \text{B} = 512\ \text{KiB}.
$$

而 H100 每个 SM 的 shared memory 上限约 228 KiB（可配置）、寄存器文件约 256 KiB；512 KiB 已经超过两者之和，更不用说 `numerator`、`denominator` 等中间量。因此必须改成**沿行分块**的 online softmax（也就是 FlashAttention 的 softmax 部分）：

1. 把行切成若干 tile（如 `BLOCK_N=1024`），每块只需 4 KiB（fp32）；
2. 在线维护 running max $m$ 与 running sum $\ell$；处理新块时：

$$
m_{\text{new}} = \max(m_{\text{old}}, m_{\text{block}}),
$$

$$
\ell_{\text{new}} = \ell_{\text{old}}\cdot e^{m_{\text{old}}-m_{\text{new}}}
+ \sum_{j\in\text{block}} e^{x_j-m_{\text{new}}};
$$

3. 输出阶段：可以第二趟重新读入每块，计算 $e^{x_j-m_{\text{final}}}/\ell_{\text{final}}$ 写出；也可以像 FlashAttention 那样在第一趟同时维护未归一化的输出累加器 $O$，每来一个新块就按 $e^{m_{\text{old}}-m_{\text{new}}}$ 重缩放旧 $O$，最后除以 $\ell_{\text{final}}$；
4. 额外代价：至少 2 趟 HBM 读（若重算注意力分数则更多），但避免了整行驻留与 $O(S^2)$ 中间矩阵；
5. 在 Decode 场景（$M$ 很小、$N$ 很大），通常直接把 softmax 融进 attention 的 streaming 归约，而不是单独调用 softmax。

**可核对数字**：

- 一行 128K fp32：`x` 512 KiB；一个 1024 元素 tile = $1024\times4=4$ KiB，SM 可同时驻留多个 block；
- H100 每 SM：shared memory 228 KiB、寄存器文件 256 KiB；128K 行无法整行驻留；
- 单行 128K 的 HBM 流量：读 512 KiB + 写 512 KiB = 1 MiB（若两趟读则 1.5 MiB）；在 3.35 TB/s 下单行约 0.3 μs，但这个算子通常嵌在 attention 里，真正的收益是避免物化 $S\times S$ 矩阵；
- 对比：T3-01 的 online softmax 公式中，$m_{\text{old}}-m_{\text{new}}\le0$，因此重缩放因子 $e^{m_{\text{old}}-m_{\text{new}}}\in(0,1]$，数值稳定。

**追问**：为什么不能简单把 `BLOCK_SIZE` 设成 131072？——Triton 的 `tl.arange` 长度必须是 2 的幂（131072 是），但单个 block 的寄存器/SMEM 需求远超硬件；编译器会溢出到本地内存（spill）或直接编译失败/occupancy 崩塌，性能极差甚至无法运行。实际可行的是分块 + 多趟，或者使用专门的长行 softmax（persistent/split-K）实现。

### 追问 2（meta defense_qa）：softmax 不是有平移不变性吗？为什么还必须先减行最大值？

**标准回答**：数学上 $\operatorname{softmax}(x)=\operatorname{softmax}(x-c)$ 对任意常数 $c$ 成立；但浮点 `exp` 的指数范围有限。float32 的 `exp` 在 $x>88.72$ 时上溢为 `+Inf`，在 $x<-87.34$ 时进入次正规区、$x\lesssim-104$ 时下溢为 0；fp16 更窄，$x>11.09$ 就上溢。如果不减最大值，只要某行出现 $10^3$ 量级的 logit，$e^{10^3}=+\infty$，分母 $\infty$，$\infty/\infty=\mathrm{NaN}$。

减去 $m=\max_j x_j$ 后，自变量最大值恒为 0，$e^{x_j-m}\in(0,1]$，且至少有一个元素等于 $e^0=1$，分母 $\ge1$：既不会上溢，也不会被全部下溢清零。选择最大值而不是任意常数（比如 0 或每行均值）的原因是：只有最大值能保证所有指数非正且最大指数为 0，从而同时避免上溢和下溢。

**可核对数字**：

- float32：$\ln(3.4028235\times10^{38})\approx88.72$；$\ln(1.17549435\times10^{-38})\approx-87.34$；$\exp(-104)\approx0$；
- float16：$\ln(65504)\approx11.09$；
- 例：$x=[10^3,0]$：不减法 $e^{10^3}=+\infty$，$Z=+\infty$，$\infty/\infty=\mathrm{NaN}$；减法后 $m=10^3$，$e^{[0,-10^3]}=[1,0]$，$Z=1$，输出 $[1,0]$；
- 例：$x=[-10^4,-2\times10^4]$：不减法 $e^{-10^4}=e^{-2\times10^4}=0$，$Z=0$，$0/0=\mathrm{NaN}$；减法后 $m=-10^4$，输出 $[1,0]$。

**追问**：如果行内存在 $+\infty$ 或 $-\infty$（比如 attention mask 用 $-\infty$）怎么办？——$-\infty$ 作为 mask 是合法的：它参与 `tl.max` 时会被忽略（只要行内还有有限值）；$e^{-\infty-m}=0$ 不贡献分母。但如果整行都是 $-\infty$（例如完全被 mask 的 query），$m=-\infty$，$x-m=\mathrm{NaN}$，结果 NaN；工程上需要保证每行至少有一个可见位置，或将整行 $-\infty$ 特判为 0 输出（在 softmax 层一般不处理，由 attention mask 设计保证）。

### 追问 3（进阶，meta 之外）：这个 Triton softmax 一定比 PyTorch 的 `torch.softmax` 快吗？当 $M=1$、$N=1300$ 时，grid 只有 1 个 program，怎么优化？

**第一问**：不一定。`torch.softmax` 本身是融合 CUDA kernel，不是逐算子组合；拿"融合 Triton 67 MB vs 朴素 8 趟 268 MB"去和 `torch.softmax` 比是不公平的。手写 Triton 的收益主要来自：

1. **与相邻算子融合**：attention 中的 scale、causal mask、dropout，采样器中的 temperature/top-k/top-p，都可以和 softmax 放进同一个 kernel，避免把 logits 写回 HBM 再读；
2. **控制精度与布局**：显式 fp32 中间量、exp2 近似、特定输入布局；
3. **可调 occupancy/block/warp**：针对特定行宽选择 `BLOCK_SIZE` 与 `num_warps`，或做 persistent kernel；
4. **避免框架分发/回退**：某些形状或 dtype 下 PyTorch 可能走 fallback 路径。

因此正确的说法是："对同一套朴素逐算子实现，融合能把流量降到约 1/3~1/4；但 `torch.softmax` 已是融合实现，真实对比要看具体形状、是否还要融合其他操作以及 kernel 调优。"

**第二问**：$M=1$、$N=1300$ 时，`grid=(1,)`，只启动 1 个 CTA，落在 1 个 SM 上；H100 有 132 个 SM（以 H100 SXM 为例），利用率不到 1%。同时每行要处理 2048 个 lane，单个 CTA 的寄存器压力大；整个算子耗时容易被 kernel launch（约 3~5 μs）和单 CTA 延迟主导。优化方向：

- **Split-K / 两阶段**：把一行切成若干段（如每段 256 或 512 列），用多个 CTA 并行计算各段的局部 max 与局部 sum，再用第二个小 kernel（或 atomic/单 block）合并得到全局 $m$、$Z$，最后各段（或第二趟）计算输出。代价是额外一趟 HBM 读和一次小 kernel 启动，但当 $N$ 很大、$M$ 很小时，并行度收益远大于开销。
- **融合进更大的算子**：Decode 场景的 softmax 通常不独立存在，而是融进 attention（每个 query 只有 1 行，但 KV 很长）或采样器；把 softmax 融进 attention 的 online softmax 可以避免单独的 launch。
- **Persistent kernel / 多行合并**：如果 $M$ 很小但 batch 内有很多请求，可以把多个请求的行合并到一个 grid；或者在单 CTA 里用更多 warps/ILP 隐藏延迟。
- **$N$ 较小时（如 $N\le 256$）**：可以用单 warp/少 warp，减少寄存器与同步开销；$M=1$ 的延迟更多受 launch 与单 CTA 计算延迟限制，而不是 HBM 带宽。

**可核对数字**：$N=1300$，1 个 CTA 的 `BLOCK_SIZE=2048`，按 4 warps=128 线程计算，每线程约 16 个元素；寄存器占用约 $16\times3\sim4$ 个 fp32 量级（x、numerator、中间量），仍可运行，但对照 132 个 SM 的资源，显然浪费。若 split 成 5 段（每段 256/512 列）并行，理论并行度从 1 提升到 5，但多一次小 kernel 合并（约 3~5 μs），在 $M=1$ 的延迟敏感场景是否划算需要按实际 profile 决定。

## 7. 常见误区与边界清单

1. **`other=0.0` 而非 `-inf`**：softmax 有 `tl.max` / `tl.sum` 归约，越界 lane 必须填 $-\infty$：它是 max 的单位元，且 $e^{-\infty-m}=0$ 不贡献分母。填 0.0 会改变行最大值（全负行时）并虚增分母，$N=1300$ 时行和降到约 0.73~0.74（`buggy_1`）。
2. **漏减行最大值**：数学上平移不变，但浮点 `exp` 范围有限；$|x|\gtrsim88.72$ 时 fp32 上溢，全负大值行会全下溢为 0，最终 `Inf/Inf` 或 `0/0` 得 NaN；必须在 `tl.exp` 前执行 `x = x - tl.max(x, axis=0)`（`buggy_2`）。
3. **`BLOCK_SIZE` 与 mask**：`tl.arange` 长度必须是 2 的幂，所以用 `triton.next_power_of_2(N)`（$1300\to2048$），不能直接取 $N$；load 与 store 都必须带 `cols < n_cols`，store 漏 mask 会把越界 lane 写进下一行或越界显存；本题 grid 是 `(n_rows,)`，不需要 `cdiv`。
4. **dtype 与精度**：load 后 `.to(tl.float32)`；fp16/bf16 中做 `exp`/`sum` 易溢出或丢精度；输出用 `empty_like(x_c)` 保持输入 dtype，行和检查按 fp32 容差（本文测试容差 `rtol=2e-3, atol=2e-4`）；不要返回 fp32 输出。
5. **归约轴与退化形状**：kernel 内 `x` 是一维 `[BLOCK_SIZE]`，`tl.max` / `tl.sum` 用 `axis=0`；$N=1$ 时 `block_size=1`、输出恒为 1；$M=0$ 时提前返回空张量，避免 `grid=(0,)`；$N\le0$ 拒绝。
6. **非连续输入**：transpose 视图下 `row * n_cols + cols` 预连续行布局，会读错元素；必须先 `.contiguous()`，或在 kernel 内显式按 strides 寻址。多维输入（如 `[B,S,N]`）会被展平成 $M$ 行，输出保持原 shape。
7. **特殊行**：全 0 行 → $m=0,Z=N$，输出均匀 $1/N$；全 $-\infty$ 行 → $m=-\infty$，$x-m=\mathrm{NaN}$，softmax 无定义；工程上要保证每行至少一个可见位置（causal mask 下 query 至少能看到自己），或特判全 $-\infty$ 行为 0。
8. **长行仍用单 block**：128K 行的 fp32 `x` 就要 512 KiB，超过 H100 每 SM 的 228 KiB shared memory 与 256 KiB 寄存器文件；单 block 行内驻留不可行，必须用 online softmax / 分块（`T3-01`）或 split-K，否则编译失败或性能崩塌。
9. **误以为一定比 `torch.softmax` 快 4 倍**：`torch.softmax` 本身已是融合 kernel，268 MB 是手动逐算子实现的账本；手写 Triton 的收益来自与 scale/mask/采样融合、精度/布局控制与 occupancy 调优。$M=1$ 时 `grid=(1,)` 只用 1 个 SM（H100 约 132 个），应考虑 split-K 或融进 attention/采样器。
10. **实现细节**：文件不要加 `from __future__ import annotations`（`BLOCK_SIZE: tl.constexpr` 识别问题）；`BLOCK_SIZE` 关键字传入；`num_warps` 可用默认或按行宽调优；`tl.exp` 可用 `tl.exp2` + $\log_2 e$ 缩放做性能优化，但要验证精度。

## 8. 延伸与关联

**关联题目**

- **`T3-01`（Online Softmax 与 FlashAttention 在线重缩放原型）**：本题的直接演进。当行宽超过单 block 容量时，把整行 softmax 拆成 online 版本，维护 $m$、$\ell$ 并用 $e^{m_{\text{old}}-m_{\text{new}}}$ 重缩放；理解本题的 `tl.max`/`tl.sum` 后，再看 T3-01 的循环公式会非常顺。
- **`T4-01`（融合 SwiGLU）**：对比"无归约时 `other=0.0` 安全"与"有归约时必须用单位元"；两题的 HBM 账本方法一致。
- **`T4-03`（RMSNorm + 残差融合）**：同样是一行一个 program 的归约（平方和 + rsqrt），但一次输出两个张量，且要处理真实维度 $D$ 非 2 次幂时"均值除以 $D$ 而不是 `BLOCK_SIZE`"的陷阱。
- **`T4-04`（W4A16 GEMV）**：沿 $K$ 维做点积归约，`other=0.0` 是 sum 的单位元；与本题对比可以理解不同归约（max/sum/点积）对 `other` 的不同要求。
- **`T1-03`（Causal GQA）与 `T1-04`（KV Cache Decode）**：softmax 的真实落点——注意 causal mask 也是用 $-\infty$ 填充被屏蔽位置，原理与本题的 `other=-inf` 完全一致。

**论文与文档推荐**

- Tri Dao 等, *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*（NeurIPS 2022）与 *FlashAttention-2*（2023）——online softmax 与 IO-aware attention 的经典。
- Maxim Milakov, Natalia Gimelshein, *Online normalizer calculation for softmax*（2018）——online softmax 的 running max/sum 公式来源之一。
- Markus N. Rabe, Charles Staats, *Self-attention Does Not Need O(n²) Memory*（2021）——分块 attention 与数值稳定实现。
- Triton 官方 Fused Softmax 教程与 `tl.max` / `tl.sum` / `tl.exp` / `tl.load` 的 API 文档；PyTorch `torch.softmax` 的文档与实现说明（了解其本身已是融合 kernel）。
- vLLM / SGLang / TensorRT-LLM 的 attention 与采样器源码，观察 scale、mask、softmax、top-k/top-p 如何融合。

**下一题怎么学**

建议先在 CPU 上用纯 PyTorch 复刻 `_padded_softmax_oracle(x, other)`，分别取 `other=-inf` 与 `other=0.0`，观察 $N=1300$ 时行和从 1 掉到 0.73；再取 `x=[[1e4,0],[-1e4,0]]` 观察不减最大值的 NaN。然后打开 `starter.py` 手写 kernel，重点检查三处：`other=-inf`、`x = x - tl.max(...)`、store 的 mask。写完后自己构造 $N=1300$ 与 $|x|\sim10^4$ 的测试，再对照两个 buggy 变体复盘。最后进入 `T4-03`，把"max/sum 归约"换成"平方和 + rsqrt"，并体会"均值分母必须是真实 $D$"的陷阱。

## 9. 自测题

**Q1（数值核算）** 取 $N=3$、`BLOCK_SIZE=4`，一行 $x=[1,2,3]$。（a）`other=-inf` 时输出是多少？行和是多少？（b）`other=0.0` 时输出是多少？行和是多少？（c）若 $x=[-1,-2,-3]$，`other=0.0` 的行和是多少？为什么比全正行更严重？

**Q2（数值核算）** $M\times N=4096\times4096$，FP16。求融合 kernel 与"手动逐算子 eager 实现"的 HBM 流量、H100（3.35 TB/s）理论耗时，以及中间张量体积；并说明为什么不能简单宣称"比 `torch.softmax` 快 4 倍"。

**Q3（找错题）** 某 kernel 写成：

```python
cols = tl.arange(0, BLOCK_SIZE)
mask = cols < n_cols
x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
x = x - tl.max(x, axis=0)
numerator = tl.exp(x)
denominator = tl.sum(numerator, axis=0)
softmax = numerator / denominator
tl.store(out_ptr + row * n_cols + cols, softmax, mask=mask)
```

（a）当 $N=256$ 时结果如何？（b）当 $N=1300$ 时结果如何？行和大约是多少？（c）`post_check` 的哪条断言会拦住它？最小修复是什么？

**Q4（数值/边界）** 某行所有 logits 都是很负的值，例如 $x=[-10^4,-2\times10^4]$。如果不减最大值，计算过程和结果是什么？减最大值后呢？再考虑"整行被 mask 成 $-\infty$"的情况，减最大值后会发生什么？工程上应如何保证不出现这种输入？

**Q5（设计）** 当 $M=1$、$N=1300$ 时，这个 kernel 的 `grid=(1,)`，性能瓶颈是什么？给出至少两种优化方案，并说明各自代价（可用"1 个 CTA vs 132 个 SM"的量级说明）。

<details>
<summary>参考答案（先自己做完再看）</summary>

**A1**：（a）`other=-inf`：$m=3$，$e^{x-m}=[e^{-2},e^{-1},1]\approx[0.135335,0.367879,1]$，$Z\approx1.503215$，输出 $\approx[0.090031,0.244728,0.665241]$，行和 1。（b）`other=0.0`：填充列的 0 参与 max（$m$ 仍为 3）与 sum，分母多出 $e^{-3}\approx0.049787$，$Z'\approx1.553002$，输出 $\approx[0.087144,0.236883,0.643914]$，行和 $\approx0.967941$。（c）$x=[-1,-2,-3]$ 且 `other=0.0`：填充的 0 成为最大值，$m'=0$；$e^{x}=[0.367879,0.135335,0.049787]$，$Z'=0.553002+1=1.553002$，输出 $\approx[0.236883,0.087144,0.032059]$，行和 $\approx0.356086$。比全正行严重，因为填充列不仅增加分母，还把平移基准从真实最大值 $-1$ 改成了 0，改变了有效元素的相对指数（$e^{x_j}$ 而非 $e^{x_j-m}$），同时每个填充列贡献 $e^0=1$ 而不是 $e^{-m}$。

**A2**：单张量 $=4096^2\times2=33{,}554{,}432$ B ≈ 33.55 MB。融合：读+写 $2\times33.55=67.1$ MB，$67.1/3.35\approx20.0\ \mu\text{s}$。逐算子 eager：`max` 读 1 次；`x-max` 读+写 2 次；`exp` 读+写 2 次；`sum` 读 1 次；除法读+写 2 次；合计 5 读 3 写 = 8 趟 ≈ 268.4 MB，$268.4/3.35\approx80.1\ \mu\text{s}$；还要物化 $z$、$e$ 两个中间张量（各 33.55 MB），并多 4 次 launch。不能简单说比 `torch.softmax` 快 4 倍，因为 `torch.softmax` 本身就是融合 CUDA kernel；上述 8 趟是"手动逐算子"的账本。手写 Triton 的价值在于与 scale/mask/采样等融合、精度与布局控制、可调 occupancy/block。

**A3**：（a）$N=256$ 是 2 的幂，`BLOCK_SIZE=256`，没有填充列，`other` 不影响结果；减最大值也正确，所以结果与参考一致。（b）$N=1300$，`BLOCK_SIZE=2048`，748 个填充列被填 0：若行最大值 $>0$，分母虚增 $748e^{-m}$；若全负，max 被抬成 0，分母虚增 748；结果整行偏小，行和约 0.73~0.74（全负行可低至 0.36 以下）。（c）`post_check` 会检查行和 `allclose(row_sums, 1, rtol=2e-3, atol=2e-4)`，0.74 不通过；同时与参考逐元素比对也失败。最小修复：`other=float("-inf")`。

**A4**：不减法：$e^{-10^4}=0$、$e^{-2\times10^4}=0$（fp32 下均下溢为 0），`denominator=0`，`0/0=NaN`；结果 `[NaN, NaN]`。减最大值：$m=-10^4$，$x-m=[0,-10^4]$，$e^{x-m}=[1,0]$，$Z=1$，输出 $[1,0]$，稳定。若整行都是 $-\infty$：$m=-\infty$，$x-m=-\infty-(-\infty)=\mathrm{NaN}$，输出全 NaN；softmax 对全 $-\infty$ 行没有数学定义。工程上要保证每个 query 行至少有一个未被 mask 的位置（例如 causal mask 下 query 至少能看到自己），或在 attention 中对整行 $-\infty$ 特判为 0；不能把全 $-\infty$ 行直接送进 softmax 还期望得到合法输出。

**A5**：`grid=(1,)` 只启动 1 个 CTA，只占用 1 个 SM；H100 约 132 个 SM（SXM 版本），利用率不到 1%。瓶颈主要是：单 CTA 的延迟（要处理 2048 个 lane 的 load/max/exp/sum/store）、kernel launch 开销（约 3~5 μs）、以及寄存器压力；HBM 带宽远未用满。优化方案：① **split-K/两阶段**：把一行分成若干段（如每段 256 或 512 列）用多个 CTA 并行算局部 max 与局部 sum，第二个小 kernel/单 CTA 合并得到全局 $m,Z$，再计算输出（或第二趟重读 x）；代价是额外一次 HBM 读和一次小 kernel 启动，但当 $M=1$、$N=1300$ 时可把并行度从 1 提到 5 左右。② **融合进 attention/采样器**：Decode 时 softmax 通常不独立存在，融进 attention 的 online softmax 可以直接消除这次 launch，并避免独立读写。③ **persistent/单 CTA 调优**：$N$ 不大时用更合适的 `num_warps`（如 8）、减少寄存器占用；或对 batch 内多请求合并行。④ 若必须独立运行，评估 launch 开销（3~5 μs）是否已经超过计算本身，再决定是否值得 split。

</details>
