# T4-04 · 端侧/推理终极挑战：Triton W4A16 在线解包反量化矩阵向量乘 (GEMV) · 教学讲义

> 难度 **Hard** · 限时 40 min · 考点：triton / w4a16 / int4 / dequant / gemv / memory-bound / bit-manipulation · 真实场景：GPTQ、AWQ 等 W4A16 量化模型在 Decode（Batch=1）阶段的线性层。

## 0. 学习目标

学完本节，你应该能独立做到：

1. 不查资料写出/解释 W4A16 在线解包 GEMV 的 Triton kernel：一个 program 负责一个输出通道 $n$，沿 $K$ 维加载 packed uint8、在寄存器内用位运算解包、按 group 取 `scale/zero` 反量化、与 `x` 做 fp32 点积归约，且**全程不把 `[N,K]` 的 FP16 权重写回 HBM**。
2. 正确区分三个容易混淆的下标：原始 $K$ 元素下标 $k$、packed 字节下标 $k//2$、group 下标 $k//\text{group\_size}$；能对 $K=250$、`group_size=32` 逐个 group 写出映射表并指出 `k//64` 错在哪。
3. 独立完成"在线解包 vs 外部 dequant + cuBLAS matmul"的 HBM 账本：$N=K=4096$ 时 10.49 MB vs 77.6 MB、3.13 μs vs 23.16 μs、约 7.4 倍；并复核 7B 端侧模型的 4.38 GB 口径与 3.2 倍加速。
4. 看到"所有输出 O(1) 偏差"或"单 group 小 K 正常、多 group 大 K 错"时，能在 30 秒内定位到 nibble 高低位颠倒或 group 索引按字节计算，并给出修复与测试用例。

## 1. 题目在考什么

### 1.1 考点定位

这是 Track 4 的综合题，也是"端侧量化 + Triton"的收束题，面试官主要看：

- **位运算与数据布局**：uint8 里低 4 位是高 4 位分别对应哪个 $k$；`.to(tl.int32)` 的零扩展为什么重要；`tl.where((offs_k & 1) == 0, low, high)` 的语义；`GROUP_SIZE: tl.constexpr` 如何让除法变成常量优化。
- **索引推导**：group 是"每 `group_size` 个原始 $K$ 元素"共享一个 scale/zero，而 packed 是"每 2 个 $K$ 元素"一个字节。两个映射叠加时，最容易把 `k // group_size` 写成 `(k // 2) // group_size`，等价于把 group 宽度翻倍。K 不整除 `group_size` 时还要用 `ceil(K/group_size)` 个 group，最后一组不满。
- **归约与掩码**：一个 program 一个输出通道，沿 $K$ 维归约；`BLOCK_K = next_power_of_2(K)`；mask 掉的 lane 用 `other=0`（sum 的单位元）；`dequant * x` 在 fp32 中累加，最后 cast 回 `x.dtype`。
- **系统账本**：GEMV 在 Decode 阶段是纯 memory-bound；W4A16 的收益来自权重字节数减少；如果先在外部把权重解压成 FP16 再 matmul，额外的写回+重读会吃掉大部分收益，还多占显存。

### 1.2 与真实系统的对应

- **GPTQ**（Frantar 等，ICLR 2023）：训练后 4-bit 权重量化，按 group 保存 scale/zero，权重打包存储；推理 kernel 在寄存器内解包并与激活乘加。工业实现通常把 8 个 Int4 打包进一个 `int32`（如 GPTQ 的 `qweight`），并可能有 act-order、group 重排；本题用更简单的 `uint8` 两两打包，但 nibble 序、group 索引、寄存器反量化的骨架一致。
- **AWQ**（Lin 等，MLSys 2024）：激活感知的缩放 + group-wise 4-bit 权重，部署时同样依赖高效的 W4A16 kernel；优化重点之一就是"避免把反量化后的权重写回 HBM"。
- **vLLM 的 4-bit kernel**（如 GPTQ、Marlin 等）与 **llama.cpp** 的量化 GEMV/GEMM：Decode（batch=1）走 GEMV/小 batch 路径，Prefill（大 batch）走 GEMM 路径；两者对权重布局、解包方式、tile 划分的要求不同。本题只做 `x: [1,K]` 的 Decode GEMV。
- 本题的简化：无 act-order、无 group 重排、无 bias、无 LoRA/并行线性层融合、无 split-K；这些是生产 kernel 的增量复杂度，但核心数学与索引映射就是本题内容。

### 1.3 在 24 题体系中的位置

- **前置题**：`T3-03`（W4A16 group-wise 量化与 uint8 双 Int4 打包/解包）给出 `packed`、`scales`、`zeros` 的生成方式与 nibble 约定；`T3-02`（W8A8）建立量化线性层与整数累加的概念；`T4-01`/`T4-02`/`T4-03` 建立 Triton 的 `program_id`、mask、`other`、`tl.sum`、`tl.constexpr`、`num_warps` 基础。
- **关联题**：`T2-02`（LoRA 合并）追问"W4 基座能否 merge FP16 LoRA"；`T3-04`（投机采样）与本题共同构成"Decode 为什么 memory-bound、如何减少权重读取"的完整叙事；`T3-01`/`T1-04` 解释 Decode 阶段的 KV Cache 与 attention 成本。
- **后续**：把本题的"一 program 一输出通道"扩展到"一 program 多个输出通道 + 分块 $K$ + 向量化加载"，就是生产级 W4A16 GEMV/GEMM kernel 的起点；把 $M>1$ 的 batch 加进来，就涉及 `tl.dot` 与 W4A16 的 GEMM 布局。`mock_fit` 为 `["T3", "T4"]`。

## 2. 数学推导

### 2.1 数学定义与下标约定

权重 $W\in\mathbb{R}^{N\times K}$ 采用 group-wise 无符号 Int4 量化，沿 $K$ 维每 `group_size` 个元素共享一组参数：

$$
g(n,k) = \left\lfloor \frac{k}{\text{group\_size}}\right\rfloor, \qquad
\hat W_{n,k} = \big(q_{n,k} - z_{n,g}\big)\cdot s_{n,g},
$$

其中 $q_{n,k}\in\{0,\dots,15\}$，$s_{n,g}$ 是 scale，$z_{n,g}$ 是（以浮点存储的）整数 zero-point。注意这里的 $k$ 是**原始 $K$ 元素下标**，不是 packed 字节下标。

打包约定：相邻两个码字进一个 `uint8`，低 4 位 = 偶数 $k$、高 4 位 = 奇数 $k$：

$$
\text{packed}_{n,m} = q_{n,2m} \ \big|\ \big(q_{n,2m+1}\ll4\big), \qquad m = \left\lfloor\frac{k}{2}\right\rfloor.
$$

解包：

$$
q_{n,2m} = \text{packed}_{n,m}\ \&\ 0x0F, \qquad
q_{n,2m+1} = (\text{packed}_{n,m}\gg4)\ \&\ 0x0F.
$$

等价地，对任意 $k$：

$$
q_{n,k} = \big(\text{packed}_{n,\,k//2} \gg 4\cdot(k\bmod 2)\big)\ \&\ 0x0F.
$$

两种写法（`tl.where` 选低/高 vs 按位移取）在数学上等价；参考实现用 `tl.where`，因为它在编译后就是一次选择，语义也直观。

GEMV 输出：

$$
y_{0,n} = \sum_{k=0}^{K-1} x_{0,k}\cdot \hat W_{n,k}
= \sum_{k=0}^{K-1} x_{0,k}\cdot \big(q_{n,k}-z_{n,\,k//G}\big)\cdot s_{n,\,k//G},
$$

其中 $G=\text{group\_size}$。输出 shape `[1, N]`，dtype 与 `x` 一致。

**group 索引的推导**：把 $k$ 写成 $k=2m+r$（$r=k\bmod2\in\{0,1\}$），则

$$
g = \left\lfloor\frac{k}{G}\right\rfloor = \left\lfloor\frac{2m+r}{G}\right\rfloor.
$$

如果误用字节下标 $m$ 去算 group：

$$
g' = \left\lfloor\frac{m}{G}\right\rfloor = \left\lfloor\frac{\lfloor k/2\rfloor}{G}\right\rfloor = \left\lfloor\frac{k}{2G}\right\rfloor.
$$

也就是说，$g'$ 把 group 宽度当成了 $2G$。当 $K\le G$（只有 1 个 group）时，$g=g'=0$，结果完全正确；一旦 $K>G$，两者开始错位。以 $K=250$、$G=32$ 为例：

| $k$ 范围 | 正确 $g=k//32$ | 错误 $g'=k//64$ | 是否一致 |
|---|---|---:|---|
| 0..31 | 0 | 0 | 是 |
| 32..63 | 1 | 0 | **否（从 k=32 起错）** |
| 64..95 | 2 | 1 | 否 |
| 96..127 | 3 | 1 | 否 |
| 128..159 | 4 | 2 | 否 |
| 160..191 | 5 | 2 | 否 |
| 192..223 | 6 | 3 | 否 |
| 224..249 | 7 | 3 | 否 |

注意：错误并非 meta 所写的"从 $k=64$ 开始"——**从 $k=32$ 就已经错了**（$k=32$ 时字节下标 16，$16//32=0$，而正确 group 是 1）。错误映射 $g'$ 最大只到 3，永远访问不到 $g=4,5,6,7$ 的 scale/zero。测试 `test_group_index_must_use_k_elements_not_bytes` 在 CPU 侧直接断言 `correct_group.max()==7`、`buggy_group.max()==3`、且单 group 时二者相等，正是为了说明"为什么 `normal_aligned`（$K=32,G=32$）完全抓不住它"。

**最后一个不满 group**：$K=250$、$G=32$ 时，$K/G=7.8125$，组数 $=\lceil250/32\rceil=8$；最后一组 $g=7$ 只覆盖 $k=224..249$（26 个元素）。`scales/zeros` 的第二维是 8，不是 7；host 侧用

$$
\text{num\_groups} = \left\lceil\frac{K}{G}\right\rceil = \frac{K+G-1}{G}
$$

计算。kernel 里 `group_idx = offs_k // GROUP_SIZE`：对有效 $k\le249$，最大 `group_idx = 249//32 = 7`，合法；对 mask 掉的 $k=250..255$，`group_idx` 可能是 7 或 8，但 load 带 `mask`，不会真的访问越界内存，`other=0.0` 让它们对点积贡献 0。

### 2.2 手算数字例子：$K=4$、$G=2$、$N=1$

取码字 $q=[0,15,3,12]$，打包为

- 字节 0：$q_0 \mid (q_1\ll4)=0 \mid (15\ll4)=0x0F$；
- 字节 1：$q_2 \mid (q_3\ll4)=3 \mid (12\ll4)=3+192=0xC3$。

取激活 $x=[1,-2,0.5,0.25]$，`scales=[0.1, 0.2]`，`zeros=[0, 8]`（每个 group 一个）。

**正确反量化**：

| $k$ | $q_k$ | $g=k//2$ | scale | zero | $\hat w=(q-z)s$ | $x_k\hat w$ |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0.1 | 0 | $(0-0)\times0.1=0.0$ | $1\times0=0$ |
| 1 | 15 | 0 | 0.1 | 0 | $(15-0)\times0.1=1.5$ | $(-2)\times1.5=-3.0$ |
| 2 | 3 | 1 | 0.2 | 8 | $(3-8)\times0.2=-1.0$ | $0.5\times(-1.0)=-0.5$ |
| 3 | 12 | 1 | 0.2 | 8 | $(12-8)\times0.2=0.8$ | $0.25\times0.8=0.2$ |

$$
y_{0,0} = 0 - 3.0 - 0.5 + 0.2 = -3.3.
$$

**buggy_1（高低位颠倒）**：$k$ 为偶数时取 high、奇数时取 low，等价于码字变成 $[15,0,12,3]$：

- $k=0$：$(15-0)\times0.1=1.5$，$x_0\hat w=1.5$；
- $k=1$：$(0-0)\times0.1=0$；
- $k=2$：$(12-8)\times0.2=0.8$，$0.5\times0.8=0.4$；
- $k=3$：$(3-8)\times0.2=-1.0$，$0.25\times(-1.0)=-0.25$；

$$
y_{\text{buggy1}} = 1.5 + 0 + 0.4 - 0.25 = 1.65.
$$

与正确值 $-3.3$ 相差 $4.95$，且每个相邻权重对都被交换。

**buggy_2（group 按字节下标）**：$g'=(k//2)//2$：$k=0,1$ 的字节下标 0 → $g'=0$；$k=2,3$ 的字节下标 1 → $g'=1//2=0$。于是所有 $k$ 都用 `scales[0]=0.1`、`zeros[0]=0`：

- $k=0$：$0\times0.1=0$；
- $k=1$：$15\times0.1=1.5$，贡献 $-3.0$；
- $k=2$：$(3-0)\times0.1=0.3$，贡献 $0.5\times0.3=0.15$；
- $k=3$：$(12-0)\times0.1=1.2$，贡献 $0.25\times1.2=0.3$；

$$
y_{\text{buggy2}} = 0 - 3.0 + 0.15 + 0.3 = -2.55.
$$

与正确值 $-3.3$ 相差 $0.75$。这个例子同时展示了两个 bug 的静默性：输出都是有限数、shape `[1,1]` 正确、dtype 正确，若不与参考对比根本看不出。

### 2.3 HBM 流量账本：在线解包 vs 外部 dequant + cuBLAS

取 $N=K=4096$，FP16 激活，`group_size=32`，`scales/zeros` 以 FP16 存储（与测试一致）。注意下面统一用**十进制 MB**（$10^6$ B），与 MiB 区分。

**在线解包（本题 kernel）**：

- packed 权重：$N\cdot K/2 = 4096^2/2 = 8{,}388{,}608$ B ≈ 8.39 MB；
- scales + zeros：$N\cdot\lceil K/32\rceil\cdot 2\ \text{bytes}\times2 = 4096\times128\times4 = 2{,}097{,}152$ B ≈ 2.10 MB；
- 激活 `x`：$K\times2=8192$ B ≈ 8.19 KB；输出 `y`：$N\times2=8192$ B ≈ 8.19 KB（可忽略）；
- 合计约 **10.49 MB**；FLOPs $=2NK=33.55$ MFLOP；算术强度 $33.55/10.49\approx3.20$ FLOP/byte。

在 H100（3.35 TB/s）上理论下限：

$$
t_{\text{online}} = \frac{10.49\ \text{MB}}{3.35\ \text{TB/s}} \approx 3.13\ \mu\text{s}.
$$

**外部 dequant + cuBLAS matmul**：

- dequant kernel：读 packed 8.39 MB + 元数据 2.10 MB，写出 FP16 权重 $N\cdot K\cdot2 = 33{,}554{,}432$ B ≈ 33.55 MB；合计 44.04 MB；
- matmul：再读 FP16 权重 33.55 MB（+ 写 `y` 可忽略）；合计 33.55 MB；
- 总计约 **77.6 MB**，理论下限

$$
t_{\text{ext}} = \frac{77.6\ \text{MB}}{3.35\ \text{TB/s}} \approx 23.16\ \mu\text{s},
\qquad
\frac{t_{\text{ext}}}{t_{\text{online}}} \approx 7.4\times.
$$

此外还要多占 33.55 MB 的 FP16 中间权重显存（每层）；若 32 层全部常驻，约 $32\times33.55=1.07$ GB；而 W4 权重本身 $32\times8.39\approx0.27$ GB（不含元数据）。这就是"宁可在寄存器里边解包边乘，也不要把 FP16 权重物化"的原因。

> 与 meta 的差异说明：meta 的 roofline 写"packed 8.0 MB、scales/zeros 2.0 MB、总访存 ≈10.0 MB → 3.0 μs；外部 74 MB → 22 μs、7.4 倍"。这里 8.0/2.0/10.0/74 是按 MiB（$2^{20}$）口径取的近似；按十进制 MB 重新核算为 8.39/2.10/10.49 MB 与 77.6 MB，时间 3.13 μs 与 23.16 μs，比值 7.4 倍不变。两种口径结论一致，但写讲义/面试时应说明单位，避免"10 MB 还是 10 MiB"的歧义。另外真实 kernel 还受 launch 开销（约 3~5 μs）与 occupancy 影响，$N=4096$ 的 GEMV 实际耗时可能高于 3.13 μs 的理论值；但外部 dequant 的 77.6 MB 是硬成本，无法被隐藏。

**7B 端侧模型账本（复核并纠正 meta）**：

- FP16 权重：$7\times10^9\times2\ \text{B}=14.0$ GB；@335 GB/s 读一遍 $14/335\approx41.8$ ms/token，理论约 $23.9$ token/s；
- W4 packed：$7\times10^9\times0.5\ \text{B}=3.5$ GB；
- 元数据（`group_size=32`，FP16）：组数 $7\times10^9/32=2.1875\times10^8$，每组 scale+zero $4$ B，共 $0.875$ GB；
- W4 总权重：$3.5+0.875=4.375$ GB；@335 GB/s 约 $13.06$ ms/token，理论约 $76.6$ token/s；
- 加速比：$14.0/4.375\approx3.20\times$（$41.8/13.06\approx3.20$）。

> 与 meta 的差异说明：meta 的 defense_qa 写"W4 权重 ≈ 3.9 GB（含 scale/zero 约 +0.2 GB）→ 12 ms/token → ~80 token/s，约 3.4 倍"。按 `group_size=32`、FP16 scale/zero（各 2 B）计算，元数据应是 $7\times10^9/32\times4=0.875$ GB，而不是 0.2 GB；因此正确口径是 **4.375 GB、约 13.1 ms/token、约 76.6 token/s、约 3.2 倍**。若 `group_size=128`，元数据降为约 0.219 GB，总重 3.72 GB，约 11.1 ms/token、90 token/s、3.76 倍；若元数据存成 fp32（scale 4B + zero 1B，如 `T3-03`），group=32 时元数据约 1.094 GB，总重 4.59 GB，约 13.7 ms/token、73 token/s、3.05 倍。不同量化格式的元数据开销差异很大，面试时要先明确口径。

**单层（N=K=4096）@335 GB/s**：FP16 权重 33.55 MB → 100.2 μs；W4 10.49 MB → 31.3 μs；约 3.2 倍。Prefill（大 batch）时瓶颈转向 tensor core 的 FP16 算力，W4A16 的带宽优势会缩小，反量化指令反而增加开销；所以 W4A16 主要收益在 Decode/小 batch。

### 2.4 归约的数值精度

`acc = tl.sum(dequant * x, axis=0)` 在 fp32 中完成；`dequant` 与 `x` 先升到 fp32。对于 $K=250$、$x$ 量级 100 的 `degenerate_extreme_x`，$w$ 量级约 1，每个乘积约 100，总和约 $10^3\sim10^4$；fp32 有 24 位尾数，累加误差远小于测试容差（`rtol=2e-2, atol=2.0`）。如果把归约放在 fp16 中，$K=4096$、值量级 100 时，累加和可能达到 $10^5\sim10^6$，超过 fp16 的 65504 直接溢出；即使不溢出，大数吃小数的舍入误差也很可观。因此"**乘法/反量化/累加都在 fp32，最后写回 `x.dtype`**"是铁律。

## 3. 维度推演

### 3.1 输入输出契约

| 名称 | shape | dtype | 说明 |
|---|---|---|---|
| `x` | `[1, K]`（Decode batch=1） | float16 / bfloat16 / float32 | $K$ 必须为偶数；支持非连续输入 |
| `packed_qweight` | `[N, K // 2]` | `torch.uint8` | 低 4 位 = 偶数 $k$，高 4 位 = 奇数 $k$ |
| `scales` | `[N, ceil(K / group_size)]` | 与 `x` 一致 | 每组一个反量化 scale |
| `zeros` | `[N, ceil(K / group_size)]` | 与 `x` 一致 | 无符号 zero-point $\in[0,15]$（浮点存储） |
| `group_size` | 标量 int | int | 默认 32；不要求整除 $K$，最后一组可不满 |
| `y` | `[1, N]` | 与 `x` 严格一致 | $y_{0,n}=\sum_k x_{0,k}\hat W_{n,k}$；不得有 NaN/Inf |

### 3.2 中间张量/变量 shape 推演

| 名称 | 表达式 | shape | 说明 |
|---|---|---|---|
| `x_c` | `x.contiguous()` | `[1, K]` | 连续化 |
| `qweight_c` | `packed_qweight.contiguous()` | `[N, K/2]` | uint8 |
| `scales_c` / `zeros_c` | `.contiguous()` | `[N, G_n]` | $G_n=\lceil K/\text{group\_size}\rceil$ |
| `out` | `torch.empty((1, n_rows), dtype=x.dtype, device=x.device)` | `[1, N]` | 与 `x` 同 dtype/device |
| `grid` | `(n_rows,)` | 1D | 每个 program 负责一个输出通道 $n$ |
| `offs_k` | `tl.arange(0, BLOCK_K)` | `[BLOCK_K]` | 原始 $K$ 下标；`BLOCK_K=next_power_of_2(K)` |
| `mask` | `offs_k < k` | `[BLOCK_K]` bool | 有效 $K$ 谓词 |
| `byte_idx` | `offs_k // 2` | `[BLOCK_K]` | packed 字节下标 |
| `packed`（寄存器） | `tl.load(qweight_ptr + n*k_packed + byte_idx, mask, other=0)` → `.to(tl.int32)` | `[BLOCK_K]` int32 | 每个字节被偶数/奇数两个 lane 各加载一次 |
| `low` / `high` | `packed & 0x0F` / `(packed >> 4) & 0x0F` | `[BLOCK_K]` int32 | 低/高 4 位 |
| `code` | `tl.where((offs_k & 1) == 0, low, high)` | `[BLOCK_K]` int32 | 偶 low、奇 high |
| `group_idx` | `offs_k // GROUP_SIZE` | `[BLOCK_K]` int32 | 原始 $K$ 的 group 索引 |
| `scale` / `zero` | `tl.load(... + n*num_groups + group_idx, mask, other=0.0).to(tl.float32)` | `[BLOCK_K]` fp32 | 每组参数按 lane 广播 |
| `dequant` | `(code.to(tl.float32) - zero) * scale` | `[BLOCK_K]` fp32 | 在线反量化 |
| `x`（寄存器） | `tl.load(x_ptr + offs_k, mask, other=0.0).to(tl.float32)` | `[BLOCK_K]` fp32 | 激活只加载一次（每 program 一份） |
| `acc` | `tl.sum(dequant * x, axis=0)` | 标量 fp32 | 沿 $K$ 维点积归约 |
| `out[0,n]` | `tl.store(out_ptr + n, acc)` | 标量 | 隐式 cast 到 `x.dtype` |

### 3.3 常规 shape 与质数/非对齐 shape 的走查

| 用例 | $N$ | $K$ | `group_size` | `packed` | `num_groups` | `BLOCK_K` | `num_warps` | grid | 越界 lane |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `normal_aligned` | 256 | 32 | 32 | `[256,16]` | 1 | 32 | 1 | 256 | 0 |
| `prime_shape` | 37 | 250 | 32 | `[37,125]` | 8 | 256 | 4 | 37 | 6 |
| `degenerate_zero_x` | 16 | 64 | 32 | `[16,32]` | 2 | 64 | 1 | 16 | 0 |
| `degenerate_extreme_x` | 8 | 64 | 32 | `[8,32]` | 2 | 64 | 1 | 8 | 0 |
| `noncontiguous_view` | 32 | 64 | 32 | `[32,32]` | 2 | 64 | 1 | 32 | 0 |

**`prime_shape` 的逐行/逐 lane 推演**：

- $K=250$ 是偶数，`packed` 第二维 $=125$；`num_groups = ceil(250/32) = 8`；
- `BLOCK_K = next_power_of_2(250) = 256`；`mask` 对 `k=0..249` 为真，`250..255` 为假；
- `byte_idx = k//2`：$k=0,1\to0$；...；$k=248,249\to124$；对 masked 的 $k=250..255$，`byte_idx=125..127`，但 load 带 mask，不会访问越界；`other=0` 使这些 lane 的 `packed=0`；
- `code` 对有效 lane 正确（偶 low、奇 high）；`group_idx = k//32`，$k=224..249$ 得到 7，合法；masked lane 的 `group_idx` 可能为 7/8，但 `scales/zeros` 的 load 带 mask，`other=0.0`；
- `x` 的 load 带 mask，`other=0.0`；所有 masked lane 的 `dequant*x` 为 0，不污染 `tl.sum`；
- `tl.store(out_ptr + n, acc)` 写入 `out[0,n]`；$N=37$ 个 program 各写一个标量，无竞争。

**`normal_aligned`**：$K=32=G$，只有 1 个 group。此时 `group_idx = k//32 = 0` 恒成立，`buggy_2` 的 `(k//2)//32 = 0` 也恒成立——所以该用例完全抓不住 group 索引 bug，只能抓 nibble 颠倒。反之，`prime_shape` 同时能抓 nibble 与 group 索引两个 bug。

**`degenerate_extreme_x`**：$x$ 量级 100、$K=64$；每个输出是 64 项乘积之和，量级约 $10^3\sim10^4$；fp32 累加稳定，最后 cast 回 fp16（最大值远小于 65504，不会溢出）。若累加放在 fp16，和可能超过 65504；即使不溢出，精度也不够，因此必须 fp32。

**非连续 `x`**：`noncontiguous_view` 先构造 `base` 形状 `[1, 2K]`，再取 `base[:, ::2]` 得到 `[1, K]` 的步长 2 视图。kernel 假设 `x_ptr + offs_k` 是连续的，所以必须先 `.contiguous()`；否则会读到一半的偶数位、一半的奇数位，数值全错。注意 `x` 的非连续是沿 $K$ 维的 stride=2，`x.contiguous()` 会拷贝成 `[1,K]` 连续张量。

### 3.4 每个 program 的访存与冗余

- **packed 字节被读两次**：$k=2m$ 与 $k=2m+1$ 两个 lane 都加载 `qweight[n, m]`；同一个字节会被 L1/缓存合并，实际 HBM 只读一次，但指令数是 2 倍。生产 kernel 常改为"每个 lane 加载一个 `int32`（4 个字节 = 8 个 Int4），在寄存器里展开成 8 个 $k$"，用更少的 load 指令与更高的向量化宽度。
- **`x` 被每个 program 重复读取**：$N$ 个 program 各读一遍 `x`（$K$ 个元素）；以 $N=K=4096$ 为例，逻辑上 $4096\times8$ KB $=32$ MB，但 `x` 只有 8 KB，会常驻 L2/L1，实际 HBM 流量约 8 KB。这也是为什么账本里 `x` 可忽略。
- **scale/zero 按 lane 加载**：同一 group 内 32 个 lane 加载同一个 `scales[n,g]`，会命中同一缓存行；逻辑上每 lane 一次 load，实际 HBM 只读一次。`group_size` 越小，group 数越多、元数据越大、load 指令也越多。
- **`N` 个 program 的并行度**：$N=256$ 时 256 个 program，足以填满 SM；$N$ 很小（如 8）时并行度不足，但实际模型层 $N$ 通常几千。每个 program 的 $K$ 维归约在一个 CTA 内完成，无原子操作、无跨 block 同步。

## 4. 参考实现逐段精讲

### 4.1 无卡降级与模块结构

与 T4-01/02/03 一致：`try: import triton / triton.language as tl`，失败时 `_HAS_TRITON=False`，调用时 `_require_cuda()` 抛 `RuntimeError`；文件不加 `from __future__ import annotations`（避免 `tl.constexpr` 注解被字符串化）。无卡环境可 import 做静态校验。

### 4.2 Kernel 逐行解释

```python
@triton.jit
def _w4a16_gemv_kernel(x_ptr, qweight_ptr, scales_ptr, zeros_ptr, out_ptr,
                       k, k_packed, num_groups,
                       GROUP_SIZE: tl.constexpr, BLOCK_K: tl.constexpr):
    n = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    mask = offs_k < k
    byte_idx = offs_k // 2
    packed = tl.load(qweight_ptr + n * k_packed + byte_idx, mask=mask, other=0)
    packed = packed.to(tl.int32)
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    code = tl.where((offs_k & 1) == 0, low, high)
    group_idx = offs_k // GROUP_SIZE
    scale = tl.load(scales_ptr + n * num_groups + group_idx, mask=mask, other=0.0).to(tl.float32)
    zero = tl.load(zeros_ptr + n * num_groups + group_idx, mask=mask, other=0.0).to(tl.float32)
    dequant = (code.to(tl.float32) - zero) * scale
    x = tl.load(x_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)
    acc = tl.sum(dequant * x, axis=0)
    tl.store(out_ptr + n, acc)
```

逐行说明：

- **`n = tl.program_id(0)`**：一个 program 负责一个输出通道 $n$；`grid=(N,)`。$N$ 个输出之间相互独立，归约只在 $K$ 维内做，因此不需要原子加或 split-K 的第二阶段（代价见追问 4）。
- **`offs_k = tl.arange(0, BLOCK_K)`**：长度必须是 2 的幂（$K=250\to256$）；`mask = offs_k < k` 保护尾部。
- **`byte_idx = offs_k // 2`**：原始 $K$ 下标映射到 packed 字节下标。这里用的是 `offs_k`（原始 $K$），不是 group 下标；两个映射不要混淆。
- **`packed = tl.load(qweight_ptr + n*k_packed + byte_idx, mask=mask, other=0)`**：按行偏移 `n * k_packed` 加字节下标读取；越界 lane 返回 0（`other=0`）。注意偶数 $k$ 与奇数 $k$ 会读同一个字节（`byte_idx` 相同），这是预期的。
- **`packed = packed.to(tl.int32)`**：`packed` 是 `uint8`，转 `int32` 是**零扩展**（不是符号扩展），保证后续右移不会带入符号位。虽然 Triton 对 `uint8` 的 `>>` 应为逻辑右移，但显式转 `int32` 更稳妥，也便于位运算与 `tl.where` 的类型统一。若误转成 `int8`，`0xC8` 会变成 `-56`，算术右移得到 `-4`；再 `& 0x0F` 得到 12，数值上仍可恢复，但如果漏掉 `& 0x0F` 就会污染。
- **`low = packed & 0x0F`、`high = (packed >> 4) & 0x0F`**：取低/高 4 位，结果在 `0..15`。
- **`code = tl.where((offs_k & 1) == 0, low, high)`**：偶数 $k$ 取低 4 位、奇数 $k$ 取高 4 位。`offs_k & 1` 判断奇偶；`tl.where` 是逐元素选择（不是分支发散）。等价写法：`(packed >> (4 * (offs_k & 1))) & 0x0F`，结果相同。
- **`group_idx = offs_k // GROUP_SIZE`**：用**原始 $K$** 下标除以 `GROUP_SIZE`（`tl.constexpr`，编译期常量）。$K=250,G=32$ 时得到 0..7；masked lane 的 `group_idx` 可能为 8，但 load 带 mask。
- **`scale` / `zero` 加载**：按行偏移 `n * num_groups` 加 `group_idx` 读取；`mask=mask` 保护尾部；`other=0.0`；`.to(tl.float32)` 把 fp16/bf16 的 scale/zero 升到 fp32。注意这里 `scales/zeros` 的 dtype 契约是"与 `x` 一致"，但 kernel 内统一 fp32 计算；输出写回时再 cast 到 `x.dtype`。
- **`dequant = (code.to(tl.float32) - zero) * scale`**：先减 zero 再乘 scale；`code` 是 int32，需要先转 fp32 再减。注意反量化公式是 $(q-z)\cdot s$，不是 $q\cdot s - z$（虽然数学上等价，但浮点舍入与量级不同，且批量实现里 $(q-z)s$ 更直观）。
- **`x = tl.load(x_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)`**：激活按 $K$ 下标加载；`x` 是 `[1,K]`，行偏移为 0，所以直接 `x_ptr + offs_k`；越界 lane 为 0。
- **`acc = tl.sum(dequant * x, axis=0)`**：逐 lane 相乘后沿 `axis=0` 归约；fp32 累加；masked lane 的 `dequant*x=0`，不影响结果。
- **`tl.store(out_ptr + n, acc)`**：每个 program 写一个标量；`out` 是 `[1,N]`，第 $n$ 个元素在 `out_ptr + n`；`acc` 是 fp32，写入时隐式 cast 到 `out` 的 dtype（即 `x.dtype`）。这里没有 mask（每个 program 都有合法的 $n$）。

### 4.3 Host 侧入口 `triton_w4a16_gemv`

```python
_require_cuda()
if not isinstance(x, torch.Tensor) or not isinstance(packed_qweight, torch.Tensor):
    raise TypeError(...)
if not isinstance(scales, torch.Tensor) or not isinstance(zeros, torch.Tensor):
    raise TypeError(...)
if x.dim() != 2 or int(x.shape[0]) != 1:
    raise ValueError(...)
k = int(x.shape[1])
if k <= 0 or k % 2 != 0:
    raise ValueError(...)
if packed_qweight.dtype != torch.uint8:
    raise TypeError(...)
if packed_qweight.dim() != 2:
    raise ValueError(...)
n_rows = int(packed_qweight.shape[0])
if int(packed_qweight.shape[1]) != k // 2:
    raise ValueError(...)
group_size = int(group_size)
if group_size <= 0:
    raise ValueError(...)
num_groups = (k + group_size - 1) // group_size
if tuple(scales.shape) != (n_rows, num_groups) or tuple(zeros.shape) != (n_rows, num_groups):
    raise ValueError(...)
x_c = x.contiguous()
qweight_c = packed_qweight.contiguous()
scales_c = scales.contiguous()
zeros_c = zeros.contiguous()
out = torch.empty((1, n_rows), dtype=x.dtype, device=x.device)
if n_rows == 0:
    return out
block_k = triton.next_power_of_2(k)
num_warps = 1 if block_k <= 64 else 4
_w4a16_gemv_kernel[(n_rows,)](
    x_c, qweight_c, scales_c, zeros_c, out,
    k, k // 2, num_groups,
    GROUP_SIZE=group_size, BLOCK_K=block_k, num_warps=num_warps,
)
return out
```

- **校验**：`x` 必须是 `[1,K]`（Decode batch=1）；$K>0$ 且为偶数（Int4 两两打包）；`packed_qweight` 必须是 `uint8`、二维、第二维等于 $K//2$；`group_size>0`；`num_groups=ceil(K/group_size)`；`scales/zeros` 形状必须是 `[N, num_groups]`。这些检查把"形状/打包约定错位"挡在 kernel 之前。
- **连续化**：`x` 可能来自步长切片（`noncontiguous_view` 用 `base[:, ::2]`），必须 `.contiguous()`；`packed/scales/zeros` 也统一连续化，保证 kernel 的线性寻址成立。
- **输出**：`torch.empty((1, n_rows), dtype=x.dtype, device=x.device)`；注意 shape 是 `[1, N]`，不是 `[N]`；dtype 与 `x` 严格一致（`acc` 是 fp32，store 时 cast）。$N=0$ 提前返回。
- **`block_k = triton.next_power_of_2(k)`**：$K=32\to32$，$K=250\to256$，$K=4096\to4096$。`tl.arange` 要求 2 的幂；不作分块时，整个 $K$ 放进一个 block 做归约。
- **`num_warps`**：`block_k <= 64` 时用 1 个 warp，避免"线程数超过 block 工作量"造成的浪费；$K=250$（`block_k=256`）或更大时用 4 个 warp。`num_warps` 是启动参数，不是 kernel 形参；它影响线程数、每线程处理的元素数（$256$ 元素 / 4 warps = 每线程 2 个元素）与寄存器压力。
- **`GROUP_SIZE=group_size`**：作为 `tl.constexpr` 传入，编译器把它当常量，`offs_k // GROUP_SIZE` 可被优化（例如 `group_size=32` 时是右移 5 位）；也避免把 $K$ 维 group 宽度误写成别的值。因为每个模型的 `group_size` 固定，特化编译的代价可接受。
- **启动参数**：`k`（运行时 $K$）、`k // 2`（packed 行宽）、`num_groups`（用于行偏移 `n*num_groups`）。注意 `n * k_packed` 与 `n * num_groups` 都是行偏移，别写成 `k` 或 `K//group_size` 的错误组合。
- **返回 `out`**：shape `[1,N]`、dtype 与 `x` 一致；kernel 异步提交，PyTorch stream 保证后续使用前就绪。

### 4.4 不变量与检查点

1. **输出契约**：`y.shape == (1, N)`、`y.dtype == x.dtype`、`y` 全部有限。
2. **点积不变量**：对每个 $n$，$y_{0,n}=\sum_k x_{0,k}(q_{n,k}-z_{n,g})s_{n,g}$，其中 $q$ 按低 4 位=偶数 $k$、高 4 位=奇数 $k$ 解包，$g=k//G$。
3. **索引导航不变量**：`byte_idx = k//2`、`group_idx = k//G`、`num_groups = ceil(K/G)`；$K=250,G=32$ 时最后一个 group 是 $g=7$，覆盖 $k=224..249$。
4. **掩码不变量**：`mask = offs_k < k` 用于所有 load（packed、scales、zeros、x）；masked lane 的 `other` 都是 0（sum 的单位元），`dequant*x=0`，不污染归约；越界地址不被访问。
5. **不物化不变量**：kernel 只读 `packed`（$N\cdot K/2$ 字节）与元数据，不写 $[N,K]$ 的 FP16 权重；反量化结果只存在于寄存器。
6. **边界不变量**：全 0 激活 → 输出全 0 且有限；非连续 `x` 与连续 `x` 结果一致；$K$ 不整除 `group_size` 时最后一组索引正确；$N=0$ 返回空 `[1,0]`。

## 5. 静默 Bug 复盘

### 5.1 变体 1：`buggy_1.py` —— 高低 4 位解包颠倒

**根因**：kernel 中 `tl.where` 的两个分支写反：

```python
# buggy_1.py（错误）
code = tl.where((offs_k & 1) == 0, high, low)
# 参考实现（正确）
code = tl.where((offs_k & 1) == 0, low, high)
```

打包约定是"低 4 位 = 偶数 $k$、高 4 位 = 奇数 $k$"；buggy 让偶数 $k$ 取 high、奇数 $k$ 取 low，相当于把每一对相邻权重 $(w_{2m}, w_{2m+1})$ 互换。反量化公式、group scale/zero、点积归约、shape/dtype 全部正确，只有"权重与 $x$ 的配对"错了。

**误差为什么是 O(1) 且随机的**：正确点积是

$$
\sum_m \big(x_{2m}\hat w_{2m} + x_{2m+1}\hat w_{2m+1}\big),
$$

buggy 变成

$$
\sum_m \big(x_{2m}\hat w_{2m+1} + x_{2m+1}\hat w_{2m}\big).
$$

每对的差值 $(x_{2m}-x_{2m+1})(\hat w_{2m}-\hat w_{2m+1})$ 可正可负，量级与单个乘积同阶，不会系统抵消；$K$ 越大、权重随机性越强，输出相对误差通常越接近 O(1)。只有当 $x$ 成对相等（如全 0 激活）或权重成对相等时，bug 才不可见。2.2 的手算例子给出了具体数值：正确 $-3.3$，buggy 为 $1.65$。

**为什么是"静默"的**：不抛异常；输出 shape `[1,N]`、dtype 与 `x` 一致、全部有限；不产生 NaN/Inf；单看某个输出值只是"偏了"，没有明显越界。它并非"常规输入能通过"——随机权重下几乎每个输出都错——但代码本身完全合法，所以是"静默数值错误"。

**探针（用 test_suite 的输入 + 纯 PyTorch 复刻 kernel 语义）**：按测试容差 `rtol=2e-2, atol=5e-3` 统计：

| 用例 | 输出超差个数/总数 | 最大绝对误差 |
|---|---:|---:|
| `normal_aligned`（$N=256,K=32$） | 255 / 256 | 18.03 |
| `prime_shape`（$N=37,K=250$） | 37 / 37 | 64.42 |
| `degenerate_zero_x`（$x=0$） | 0 / 16 | 0.0 |
| `degenerate_extreme_x`（$x$ 量级 100） | 8 / 8 | 2251.28 |
| `noncontiguous_view` | 32 / 32 | 32.00 |

**测试套件哪类断言能抓住它**：`normal_aligned` 就有 255/256 个输出超出容差 → Gate 3 `NUMERICAL_FAIL`；`prime_shape`、`noncontiguous_view`、`degenerate_extreme_x` 同样失败；只有 `degenerate_zero_x`（$x=0$，任何配对都得到 0）通过。`test_int4_pack_unpack_roundtrip` 在 CPU 侧验证"低 4 位还原到偶数 $k$、高 4 位还原到奇数 $k$"，并显式构造 swapped 版本证明它一定可观测。

**最小修复**：

```diff
- code = tl.where((offs_k & 1) == 0, high, low)
+ code = tl.where((offs_k & 1) == 0, low, high)
```

### 5.2 变体 2：`buggy_2.py` —— group 索引按 packed 字节数计算

**根因**：kernel 写成：

```python
# buggy_2.py（错误）
group_idx = byte_idx // GROUP_SIZE          # byte_idx = offs_k // 2
# 参考实现（正确）
group_idx = offs_k // GROUP_SIZE
```

因为 `byte_idx = offs_k // 2`，所以 `byte_idx // GROUP_SIZE = offs_k // (2*GROUP_SIZE)`：group 宽度被当成 $2G$。当 $K\le G$（只有一个 group）时，$g'=0=g$，结果完全正确；当 $K>G$ 时从 $k=32$（$G=32$）开始错位，最大只访问到 $g'=3$（$K=250$ 时），永远用不到 $g=4..7$ 的 scale/zero。

**为什么是"静默"的**：`scales/zeros` 的读取仍在合法 shape 内（$g'\le3<8$），不会越界；输出 shape/dtype/有限性全对；单 group 用例 `normal_aligned`（$K=32,G=32$）完全通过；只有多 group 才能暴露。与 `buggy_1` 不同，它甚至不会让 `normal_aligned` 失败——所以测试矩阵必须有 $K>G$ 的 `prime_shape`（$K=250,G=32$，8 个 group）与 `noncontiguous_view`（$K=64,G=32$，2 个 group）等用例。

**探针（按 kernel 语义复算，容差同上）**：

| 用例 | $K$ / $G$ | 组数 | 输出超差个数/总数 | 最大绝对误差 |
|---|---|---:|---:|---:|
| `normal_aligned` | 32 / 32 | 1 | 0 / 256 | 0.0（完全静默） |
| `prime_shape` | 250 / 32 | 8 | 36 / 37 | 16.96 |
| `degenerate_zero_x` | 64 / 32 | 2 | 0 / 16 | 0.0（$x=0$ 掩盖） |
| `degenerate_extreme_x` | 64 / 32 | 2 | 8 / 8 | 900.61 |
| `noncontiguous_view` | 64 / 32 | 2 | 32 / 32 | 10.17 |

**测试套件哪类断言能抓住它**：`prime_shape` 36/37 个输出超出容差 → Gate 3 `NUMERICAL_FAIL`；`noncontiguous_view` 与 `degenerate_extreme_x` 也失败；`normal_aligned` 与 `degenerate_zero_x` 通过。CPU 侧 `test_group_index_must_use_k_elements_not_bytes` 直接对比正确/错误 group 索引，断言 $K=250$ 时 `correct_group.max()==7`、`buggy_group.max()==3`，且 $K=32$ 单 group 时两者完全相同，解释了"为什么常规单 group 用例抓不住"。

**最小修复**：

```diff
- group_idx = byte_idx // GROUP_SIZE
+ group_idx = offs_k // GROUP_SIZE
```

### 5.3 Bug 复盘总表

| 变体 | 根因 | 触发条件 | 被哪个 case 抓到 | 修复方式 |
|---|---|---|---|---|
| `buggy_1.py` | `tl.where` 分支写反，偶数 $k$ 取 high、奇数 $k$ 取 low | 存在 $x_{2m}\ne x_{2m+1}$ 或 $\hat w_{2m}\ne\hat w_{2m+1}$（几乎所有非零输入） | `normal_aligned`（Gate 3 数值，255/256 超差）；`prime_shape`、`noncontiguous_view`、`degenerate_extreme_x` 同样失败 | 奇偶分支换回 `where(even, low, high)` |
| `buggy_2.py` | group 索引用 `byte_idx // GROUP_SIZE`，等价于 group 宽度 $2G$ | $K>G$（多 group）：$K=250,G=32$ 从 $k=32$ 起错；$K=64,G=32$ 也错 | `prime_shape`（Gate 3 数值，36/37 超差）；`noncontiguous_view`、`degenerate_extreme_x` 也失败；`normal_aligned`（单 group）抓不住 | `group_idx = offs_k // GROUP_SIZE` |

**为什么两个 bug 要分两个用例抓**：`normal_aligned` 是单 group（$K=G=32$），只能抓 nibble 颠倒；`prime_shape` 既有多个 group 又有非 2 次幂 $K$，能同时抓两个；`degenerate_zero_x` 因为 $x=0$，两个 bug 都不可见（任何权重乘 0 都是 0）——这说明"全 0 激活"用例只能验证"不会产生 NaN/Inf"，不能验证解包与 group 索引的正确性。测试设计要让每个用例的"可观测性"互补。

## 6. 面试防伪追问

### 追问 1（meta defense_qa）：先在算子外部用 PyTorch 把 Int4 解压成 FP16 矩阵再调 cuBLAS `torch.matmul`，和在 Triton 寄存器内边解包边乘加，性能差距为什么巨大？

**标准回答**：Decode（batch=1）的 GEMV 是纯 memory-bound，耗时由有效 HBM 字节数除以带宽决定。寄存器内解包只读 packed 权重（约 $NK/2$ 字节）+ 少量 scale/zero + 激活 `x`，写 `y`；外部 dequant 则要：① dequant kernel 读 packed 与元数据、把 $N\times K\times2$ 字节的 FP16 权重**写进 HBM**；② matmul 再把这个 FP16 矩阵**完整读回来**。平白多出两次全量权重 HBM 往返，还多占一份 FP16 显存。即使 cuBLAS 的 GEMV 本身已经打满带宽，前面这两趟额外流量也无法被隐藏，W4A16 的带宽收益会被吃掉大半。

**可核对数字（$N=K=4096$，FP16 激活，`group_size=32`）**：

- 在线解包：packed 8.39 MB + 元数据 2.10 MB + `x/y` 0.016 MB ≈ **10.49 MB**；@3.35 TB/s ≈ **3.13 μs**；
- 外部 dequant：dequant 读 8.39+2.10=10.49 MB、写 FP16 权重 33.55 MB；matmul 读 33.55 MB；合计 **77.6 MB**；≈ **23.16 μs**；约为前者的 **7.4 倍**；
- 额外显存：33.55 MB/层；32 层全部物化约 1.07 GB；W4 权重本身（含元数据）每层约 10.49 MB。

**追问**：那为什么生产框架里有时还是用 dequant + GEMM？——因为 Prefill / 大 batch 时是 GEMM（compute-bound 或接近 compute-bound），把 FP16 权重物化后可以复用给多个 token（$M$ 大时权重只读一次，算术强度升高），cuBLAS 的 GEMM 效率远高于手写 GEMV；而 Decode（$M=1$）时权重只被用一次，在线解包更优。生产上通常按 batch 大小分派：小 batch 用融合 GEMV（如 Marlin/GPTQ kernel），大 batch 用 dequant + GEMM 或专门的 W4A16 GEMM kernel。本题只针对 Decode batch=1。

**追问**：如果 $M=2$ 或 $M=4$ 呢？——GEMV 变成小 GEMM，权重复用次数增加，在线解包仍可能划算（避免 33.55 MB 写回），但算力占比上升；是否用 tensor core、是否物化权重需要按 $M$、$N$、$K$、带宽与算力比做 roofline 分析。生产 kernel（如 Marlin）会针对不同 $M$ 选择不同 tile 与流水。

### 追问 2（meta defense_qa）：为什么必须 `(packed >> 4) & 0x0F`，直接 `packed >> 4` 有什么问题？group 索引为什么要用 $k$ 而不是字节下标？

**第一部分：nibble 提取**

`packed` 是 `uint8`，高 4 位逻辑上就是 `packed >> 4`。但这一步只在它被当作无符号数时才安全：

- 参考实现先 `packed.to(tl.int32)` 零扩展，再 `(packed >> 4) & 0x0F`；`int32` 的 `0..255` 右移 4 位得到 `0..15`，`&0x0F` 是冗余但保险的掩码。
- 如果中间被转成 `int8`（有符号），`0xC8` 变成 `-56`，算术右移得到 `-4`；此时 `&0x0F` 恰好得到 `12`（`-4` 的补码低 4 位是 `0xC`），**掩码能救回来**；但只要漏掉掩码，`-4` 就会被当成码字，误差 $-16$ 个码字（与 `T3-03` 的 `buggy_1` 同源）。
- 例：`packed = 0xA5`（$q_{\text{even}}=5$、$q_{\text{odd}}=10$）：`low = 0xA5 & 0x0F = 5`；`high = (0xA5 >> 4) & 0x0F = 10`。若按 `int8` 解释，`0xA5 = -91`，算术右移 $-91 \gg 4 = -6$，`-6 & 0x0F = 10`；不加掩码得到 `-6`，错。
- 结论：**先零扩展（`uint8`→`int32`），高位右移后仍保留 `& 0x0F`**；不要依赖"输入一定无符号"或"我会记得先转 int32"。

**第二部分：group 索引**

group 的单位是原始 $K$ 元素：每 $G$ 个连续 $k$ 共享一个 scale/zero；而一个 packed 字节装 2 个 $k$。所以字节下标 $m=k//2$ 与 group 下标 $g=k//G$ 的关系是

$$
g = \left\lfloor\frac{k}{G}\right\rfloor, \qquad
g' = \left\lfloor\frac{m}{G}\right\rfloor = \left\lfloor\frac{k}{2G}\right\rfloor.
$$

必须用 $g=k//G$，绝不能写 $g'=(k//2)//G$（等价于 group 宽度翻倍）。这类 bug 在 $K\le G$ 的单 group 配置下完全不可见，非常隐蔽。

**可核对数字（$K=250,G=32$）**：组数 $\lceil250/32\rceil=8$，合法 $g\in[0,7]$：

- $k=0..31\to g=0$；$32..63\to1$；$64..95\to2$；$96..127\to3$；$128..159\to4$；$160..191\to5$；$192..223\to6$；$224..249\to7$；
- 错误 $g'=k//64$：$0..63\to0$（$k=32..63$ 本应 $g=1$，**从 $k=32$ 起错**）；$64..127\to1$（本应 $g=2,3$）；$128..191\to2$（本应 $g=4,5$）；$192..249\to3$（本应 $g=6,7$）；最大只到 3，永远访问不到 $g=4..7$。
- 探针模拟 `prime_shape`：36/37 个输出超差，最大误差 16.96；`normal_aligned`（$K=32,G=32$）0/256 超差，完全静默。

**追问**：`group_size` 为什么作为 `tl.constexpr` 传入？——`group_size` 对每个模型是固定的；作为编译期常量，`offs_k // GROUP_SIZE` 可被常量折叠/强度削弱（如 32 变右移 5 位），避免运行时整数除法；代价是不同 `group_size` 会触发重新编译。若 `group_size` 是运行时变量，Triton 也能处理，但除法的指令开销更高，且失去常量优化。

### 追问 3（meta defense_qa）：W4A16 在端侧 GPU/NPU 上并没有 Int4 算力单元（计算前仍要反量化回 FP16 做 FMA），它凭什么还能比 FP16 推理快 2~3 倍？

**标准回答**：因为 Decode 阶段的瓶颈不是算力而是 HBM/LPDDR 带宽：每生成一个 token 要把整层权重从显存搬到 SM，W4A16 把权重体积压到 FP16 的约 1/4（加元数据后约 1/3.6），同一带宽下单位时间能搬运的参数量提升约 3 倍，Decode 吞吐随之提升。反量化只需少量位运算 + 一次乘法/减法，相对一次 128-byte 的向量化 HBM 读取可以忽略；数据被搬进 SM 后在寄存器里解包即可参与 FFMA，SM 的算力完全够用（GEMV 的算术强度只有约 3 FLOP/byte）。Prefill（大 batch、compute-bound）时，瓶颈变成 tensor core 的 FP16 算力，反量化反而增加指令开销，W4A16 的优势会大幅缩小。

**可核对数字（按复核后的口径）**：

- 7B 模型 FP16 权重 ≈ 14 GB；@335 GB/s 读一遍 ≈ 41.8 ms/token，理论 ≈ 23.9 token/s；
- W4 packed ≈ 3.5 GB；FP16 元数据（`group_size=32`）≈ 0.875 GB；合计 ≈ 4.375 GB；@335 GB/s ≈ 13.06 ms/token，理论 ≈ 76.6 token/s；
- 加速比 ≈ 3.20×（不是 meta 写的 3.4×；meta 把元数据低估为 0.2 GB，得到 3.9 GB/80 token/s；正确口径下元数据约 0.875 GB）。
- 单层 $N=K=4096$：FP16 33.55 MB → 100.2 μs；W4 10.49 MB → 31.3 μs；≈3.2×。
- `group_size=128` 时元数据降到约 0.219 GB，总重 3.72 GB，约 11.1 ms/token、90 token/s、3.76×；`group_size=32` 且元数据用 fp32（scale 4B + zero 1B）时总重约 4.59 GB，约 13.7 ms/token、73 token/s、3.05×。

**追问**：那端侧为什么不干脆用 group_size=128 把权重压得更小？——group 越大，量化误差越大，接受率/生成质量下降；且元数据只占总重约 20%，从 32 退到 128 只能把 7B 权重从 4.38 GB 降到 3.72 GB（约 15%），精度损失可能不值得。实际选择要结合模型对量化的敏感度、目标设备的显存/带宽、以及 kernel 对 group 大小的友好程度（如 group=32/64/128 与向量化加载的对齐）。

### 追问 4（进阶，meta 之外）：当 $K$ 很大（如 8192）或 $N$ 很小（如 8）时，这个 kernel 会遇到什么问题？如何优化？另外，为什么 `packed` 的每字节被读两次却通常不是带宽瓶颈？

**第一问：$K$ 很大 / $N$ 很小**

- 当前实现 `BLOCK_K = next_power_of_2(K)`：$K=8192$ 时一个 program 要处理 8192 个 lane；即使 4 warps（128 线程），每线程约 64 个元素，`dequant`、`x`、中间量带来很高寄存器压力，容易 spill 到 local memory，occupancy 下降。$K=16384$ 更严重。
- $N$ 很小时（如 8），`grid=(8,)` 只用 8 个 CTA；H100 有 132 个 SM，利用率极低；每个 CTA 还要独自完成整个 $K$ 维归约，延迟高。
- 优化方向：
  1. **沿 $K$ 分块循环**：`BLOCK_K` 固定为 256/512/1024，用 `for k_start in range(0, K, BLOCK_K)` 逐块解包、反量化、累加 `acc += tl.sum(...)`；寄存器压力与 $K$ 解耦，$K=8192/32768$ 也能跑；注意每块重复计算 `byte_idx/group_idx`，但可接受。
  2. **Split-K**：当 $N$ 小、$K$ 大时，把 $K$ 维切给多个 CTA，各自算部分和，再用第二个 kernel/atomic 合并；代价是额外写/读 mid buffer 与同步，收益是并行度从 $N$ 提升到 $N\times\text{split}$。
  3. **向量化加载与更宽的打包**：当前每 lane 加载 1 字节（且相邻两 lane 重复加载同一字节）；生产 kernel 常以 `int32`（4 字节 = 8 个 Int4）或 `uint4`/`int4` 向量化加载，一次读 8 个码字，再用位运算展开，减少 load 指令数、提升访存合并与指令级并行。
  4. **一 program 处理多个输出通道**：例如一个 program 处理 4/8 个 $n$，复用 `x` 的加载（`x` 只需读一次），提高 `x` 重用与计算密度；但寄存器和归约复杂度上升，需要 tile 设计。
  5. **针对 batch>1 用 `tl.dot`**：$M>1$ 时把 GEMV 变成小 GEMM，解包后调用 tensor core（`tl.dot`）；这时块布局、精度（fp16/bf16 输入、fp32 累加）与 $M$ 的分块都需重新设计，可能反而不如"外部 dequant + cuBLAS GEMM"（见追问 1）。
  6. **调 `num_warps` 与占用率**：`block_k` 大时用 8 warps 也可考虑；但根本上是减少每线程寄存器与循环分块。

**第二问：每字节读两次为什么通常不是带宽瓶颈**

`byte_idx = offs_k // 2` 使 $k=2m$ 与 $k=2m+1$ 两个 lane 访问同一个 `packed[n,m]`；在 Triton/GPU 上，同一 warp 内相邻线程的地址相同或相邻，硬件会合并（coalesce）成一次内存事务；同一个 128-byte cache line 被重复访问时命中 L1，不会产生两次 HBM 流量。因此"每字节被两个 lane 读"增加的是**load 指令数与寄存器**，而不是 HBM 带宽。真正要优化时，应把这些重复 load 合并成更宽的字节加载并在寄存器内展开——这正是生产 W4A16 kernel 用 `int32` 打包与位运算展开的动机之一。

## 7. 常见误区与边界清单

1. **nibble 高低位颠倒**：约定是低 4 位 = 偶数 $k$、高 4 位 = 奇数 $k$；`tl.where((offs_k & 1) == 0, high, low)` 会把每对相邻权重交换，输出随机偏移（`buggy_1`）。正确 `where(even, low, high)`，或等价写成 `(packed >> (4 * (offs_k & 1))) & 0x0F`。
2. **group 索引按字节下标算**：错误 `(offs_k // 2) // GROUP_SIZE`，等价于 group 宽度 $2G$；$K=250,G=32$ 时从 $k=32$ 起错位，最大 $g'=3$，永远用不到 $g=4..7$（`buggy_2`）。正确 `offs_k // GROUP_SIZE`，用原始 $K$ 下标。
3. **组数、$K$ 与打包形状**：`num_groups = ceil(K/group_size)`（$250/32\to8$，不是 7）；$K$ 必须为偶数；`packed_qweight` 必须是 `[N, K//2]` 的 `uint8`；`x` 必须是 `[1,K]`；$K=250,G=32$ 时最后一组 $g=7$ 覆盖 $k=224..249$，仍要能取到 `scales[:,7]`。这些约束应在 host 侧校验，避免 kernel 越界。
4. **有符号右移/未零扩展**：`uint8` 加载后先 `.to(tl.int32)` 零扩展，并保留 `& 0x0F`；`0xC8` 若被当作 `int8` 算术右移得到 `-4`，漏掩码会错 16 个码字。`low` 也要 `& 0x0F`（对干净 uint8 冗余但防御性）。
5. **掩码与 `other`**：本题是沿 $K$ 维的 sum 归约，masked lane 必须贡献 0；`packed`、`scales`、`zeros`、`x` 的 `other` 都用 0（`x` 用 0.0）。`BLOCK_K = next_power_of_2(K)`；masked lane 的 `group_idx` 可能等于 `num_groups`，但 load 带 mask，不会越界访问。
6. **输出 shape/dtype**：输出是 `[1, N]` 而不是 `[N]`；dtype 必须与 `x` 一致（`empty((1,N), dtype=x.dtype)`，store 隐式 cast）；`scales/zeros` 契约 dtype 与 `x` 一致，但 kernel 内统一升 fp32；不要返回 fp32 或一维向量。
7. **非连续 `x`**：`noncontiguous_view` 用 `base[:, ::2]` 得到步长 2 的 `[1,K]`，直接 `x_ptr + offs_k` 会读错；`x` 必须 `.contiguous()`，`packed/scales/zeros` 同样连续化。
8. **在外部物化 FP16 权重**：`N=K=4096` 时 dequant + matmul 总流量约 77.6 MB，而在线解包仅 10.49 MB（7.4 倍），还多占 33.55 MB/层（32 层约 1.07 GB）；解包、反量化、点积必须在寄存器内完成，不能先落 HBM。
9. **用例可观测性**：$x$ 全 0 时任何权重错误都得到 0，只能验证无 NaN/Inf；`normal_aligned`（$K=32,G=32$ 单 group）抓不住 group 索引 bug；必须用多 group、非对齐 $K$（`prime_shape` $K=250,G=32$）同时覆盖 nibble 与 group 两个 bug。累加必须在 fp32：$K=4096$、$x$ 量级 100 时 fp16 累加可能超过 65504，即使不溢出也会大数吃小数。
10. **实现细节与扩展**：不要加 `from __future__ import annotations`（`GROUP_SIZE`/`BLOCK_K: tl.constexpr` 识别问题）；`num_warps` 是启动参数（`block_k<=64` 用 1 warp）；$N=0$ 提前返回 `[1,0]` 空张量；$K=8192$ 时 `BLOCK_K=8192` 寄存器压力大，应改为 $K$ 维分块循环 / split-K / `int32` 打包向量化加载；每字节被两个 lane 读通常命中 L1，不是 HBM 瓶颈，但增加 load 指令数。

## 8. 延伸与关联

**关联题目**

- **`T3-03`（W4A16 group-wise 量化与 uint8 双 Int4 打包/解包）**：本题的直接前置。`packed_qweight` 的 nibble 约定、`scales/zeros` 的形状、`group_size` 语义都来自 T3-03；区别是 T3-03 用 `repeat_interleave` 物化 `[N,K]` 的 scale/zero 做 PyTorch 反量化，而本题在 Triton 里按 `k//G` 逐 lane 读取、不物化。
- **`T3-02`（W8A8 per-channel 动态量化）**：8-bit 量化线性层，强调 int32 累加与 scale 的外积；与本题对比可理解"为什么 8-bit 可以整数 GEMM、4-bit 通常需要反量化回 FP16 做 FMA"。
- **`T2-02`（LoRA 线性层与 merge）**：W4A16 基座 + FP16 LoRA 一般不能无损 merge 回 Int4；推理时通常保留 LoRA 分支单独计算，或在反量化后的权重上合并（那就失去 W4 的显存/带宽优势）。结合本题可讨论"端侧 W4 + LoRA 的部署取舍"。
- **`T3-04`（投机采样）**：Decode 阶段的另一个加速维度——减少 target 权重读取次数；本题减少单次读取字节数。两者可以叠加，但量化误差会降低接受率，需要联合评估。
- **`T4-01` / `T4-02` / `T4-03`**：Triton 基础（`program_id`、mask、`other`、`tl.sum`、`tl.constexpr`、`num_warps`）；本题是这些基础在"位运算解包 + 点积归约"上的综合应用。

**论文与源码推荐**

- Elias Frantar 等, *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*（ICLR 2023）——group-wise 4-bit 权重、打包与推理 kernel 的工业起点。
- Ji Lin 等, *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*（MLSys 2024）——激活感知缩放与 W4A16 部署。
- vLLM 的量化 kernel 源码（GPTQ、Marlin 等 4-bit 路径）与文档——观察生产实现如何用 `int32` 打包、如何按 batch 分派 GEMV/GEMM、如何处理 group 重排与 act-order。
- llama.cpp 的 quantization 文档与矩阵乘法实现（`Q4_0`/`Q4_K` 等）——了解端侧 CPU/GPU 的 block 量化与 GEMV 优化。
- Triton 官方文档：`tl.where`、`tl.load` / `tl.store` 的 mask/other、`tl.sum`、`tl.constexpr`、`num_warps`，以及 "Matrix Vector Multiplication" 类教程（若有）与 "Matrix Multiplication" 教程。

**下一题怎么学**

建议先回到 `T3-03`，确认 `packed_qweight/scales/zeros` 的生成与 nibble 顺序；然后在 CPU 上用纯 PyTorch 复刻本题 kernel 的语义（`byte_idx`、`low/high`、`where`、`group_idx`、`dequant`、点积），用第 9 节的 $K=4$ 手算例子逐项核对；最后再打开 `starter.py` 手写 Triton kernel，重点自查四处：`byte_idx = offs_k // 2`、`code = where(even, low, high)`、`group_idx = offs_k // GROUP_SIZE`、`mask/other=0` 与 fp32 累加。写完后用 $K=250,G=32$（多 group）与 $K=32,G=32$（单 group）各跑一遍，确认前者能抓住两个 bug、后者只能抓 nibble 颠倒；再思考追问 4 的分块/split-K 优化。**先独立手写，再对照本讲义**。

## 9. 自测题

**Q1（数值核算 + 找错）** 取 $K=4$、`group_size=2`、$N=1$，`packed_qweight = [0x0F, 0xC3]`，`scales = [0.1, 0.2]`，`zeros = [0, 8]`，$x=[1,-2,0.5,0.25]$。（a）解包出 4 个码字；（b）写出每个 $k$ 的 group、反量化权重与乘积；（c）求 $y_{0,0}$；（d）若 kernel 把高低位取反（buggy_1），$y$ 是多少？若 group 索引用 `(k//2)//2`（buggy_2），$y$ 又是多少？

**Q2（数值核算）** $K=250$、`group_size=32`。求：（a）`num_groups` 与 `BLOCK_K`；（b）写出 8 个 group 各自的 $k$ 范围；（c）错误公式 $g'=(k//2)//32$ 的取值与最大 $g'$，并指出从哪个 $k$ 开始与正确 $g$ 不一致；（d）为什么 `normal_aligned`（$K=32,G=32$）抓不住这个 bug？

**Q3（数值核算）** $N=K=4096$，FP16 激活，`group_size=32`，`scales/zeros` 为 FP16。求：（a）在线解包的 HBM 字节数（packed、元数据、x/y 可忽略）与 H100（3.35 TB/s）理论时间；（b）外部 dequant + matmul 的总字节数与时间；（c）两者比值与额外显存；（d）若改为 `group_size=128`，在线解包的总字节数与时间变为多少？

**Q4（找错题）** 某 kernel 写成：

```python
byte_idx = offs_k // 2
packed = tl.load(qweight_ptr + n * k_packed + byte_idx, mask=mask, other=0).to(tl.int32)
low = packed & 0x0F
high = (packed >> 4) & 0x0F
code = tl.where((offs_k & 1) == 0, high, low)
group_idx = byte_idx // GROUP_SIZE
```

在 $K=32,G=32$ 与 $K=250,G=32$ 时分别会发生什么？哪些用例能抓住它？请逐行给出修复。

**Q5（设计题）** 若把 $K$ 扩大到 8192、$N$ 仍为 4096，当前 `BLOCK_K=next_power_of_2(K)` 的实现有什么风险？给出至少两种改进方案（分块循环、split-K、int32 打包/向量化加载等），并说明各自的代价。为什么 `packed` 每字节被两个 lane 读两次通常不是 HBM 带宽瓶颈？

<details>
<summary>参考答案（先自己做完再看）</summary>

**A1**：（a）字节 `0x0F`：低 4 位 15 对应 $k=0$，高 4 位 0 对应 $k=1$；字节 `0xC3`：低 4 位 3 对应 $k=2$，高 4 位 12 对应 $k=3$。码字 $q=[0,15,3,12]$。（b）$k=0,1$ 属于 group 0（`scale=0.1, zero=0`）；$k=2,3$ 属于 group 1（`scale=0.2, zero=8`）。反量化权重：$[0.0, 1.5, -1.0, 0.8]$；乘积：$1\times0=0$、$(-2)\times1.5=-3.0$、$0.5\times(-1.0)=-0.5$、$0.25\times0.8=0.2$。（c）$y=0-3.0-0.5+0.2=-3.3$。（d）buggy_1：码字变 $[15,0,12,3]$，权重 $[1.5,0,0.8,-1.0]$，$y=1.5+0+0.4-0.25=1.65$。buggy_2：$g'=(k//2)//2$：$k=0,1\to0$；$k=2,3\to0$（$1//2=0$），全部用 `scale=0.1, zero=0`；权重 $[0,1.5,0.3,1.2]$，$y=0-3.0+0.15+0.3=-2.55$。

**A2**：（a）`num_groups = ceil(250/32) = 8`；`BLOCK_K = next_power_of_2(250) = 256`。（b）$g=0:[0,31]$；$g=1:[32,63]$；$g=2:[64,95]$；$g=3:[96,127]$；$g=4:[128,159]$；$g=5:[160,191]$；$g=6:[192,223]$；$g=7:[224,249]$（最后一组 26 个元素）。（c）$g'=k//64$：$0..63\to0$、$64..127\to1$、$128..191\to2$、$192..249\to3$；最大 $g'=3$；从 $k=32$ 开始不一致（$k=32$ 正确 $g=1$，错误 $g'=0$），不是从 $k=64$ 开始。（d）$K=32,G=32$ 时只有 1 个 group，正确 $g=k//32=0$，错误 $g'=(k//2)//32=0$，两者恒等，结果完全正确；只有 $K>G$ 的多 group 才能暴露。

**A3**：（a）packed $=4096^2/2=8{,}388{,}608$ B ≈ 8.39 MB；元数据 $=4096\times128\times4=2{,}097{,}152$ B ≈ 2.10 MB；合计 10.49 MB；@3.35 TB/s ≈ 3.13 μs。（b）外部 dequant：读 10.49 MB + 写 FP16 权重 $4096^2\times2=33.55$ MB = 44.04 MB；matmul 读 33.55 MB；合计 77.6 MB；≈23.16 μs。（c）比值 $77.6/10.49\approx7.4\times$（时间 $23.16/3.13\approx7.4\times$）；额外显存 33.55 MB/层，32 层约 1.07 GB。（d）`group_size=128`：组数 $4096/128=32$/行；元数据 $=4096\times32\times4=524{,}288$ B ≈ 0.52 MB；packed 8.39 MB；合计 8.91 MB；@3.35 TB/s ≈ 2.66 μs（注意 packed 不变，只有元数据减少约 1.57 MB）。

**A4**：$K=32,G=32$ 时：单 group，`code = tl.where(even, high, low)` 会把相邻码字交换（nibble 颠倒），输出错误；但 `group_idx = (k//2)//32 = 0` 恰好等于正确值 0，group 索引 bug 不可见。$K=250,G=32$ 时：nibble 颠倒与 group 索引错位同时存在（从 $k=32$ 起 group 用错，最大 $g'=3$），输出严重错误。能抓住的用例：`normal_aligned`（$K=32$）能抓 nibble 颠倒，但抓不住 group 索引 bug；`prime_shape`（$K=250$）、`noncontiguous_view`（$K=64$）能同时抓两个；`degenerate_zero_x` 因 $x=0$ 抓不住任何解包/索引错误。修复：

```python
code = tl.where((offs_k & 1) == 0, low, high)   # 偶 low、奇 high
group_idx = offs_k // GROUP_SIZE                # 用原始 K 下标，不用 byte_idx
```

其余行（`byte_idx`、`packed.to(int32)`、掩码、fp32 累加）保持不变。

**A5**：$K=8192$ 时 `BLOCK_K=8192`，一个 program 处理 8192 个 lane；即使 4 warps（128 线程），每线程约 64 个元素，`packed/low/high/code/scale/zero/dequant/x` 等中间量的寄存器需求巨大，容易 spill 到 local memory，occupancy 下降，甚至编译失败/性能崩塌；且 `N=4096` 个 program 各读一遍 `x`（8 KB，L2 可缓存），问题主要在 $K$ 维的寄存器与单 CTA 延迟。改进：① **$K$ 维分块循环**：`BLOCK_K` 固定为 256/512，循环 `for k0 in range(0, K, BLOCK_K)`，每块解包/反量化/乘加并累加到 `acc`，寄存器与 $K$ 解耦；代价是循环控制、重复计算索引与多次 `tl.sum` 累加（可接受）。② **Split-K**：把 $K$ 切成 $S$ 份交给多个 CTA，各自输出部分和，再用第二个 kernel/atomic 合并；代价是额外 mid buffer 读写与同步，收益是 $N$ 小、$K$ 大时提升并行度。③ **用 `int32` 打包与向量化加载**：一次加载 4 字节（8 个 Int4），在寄存器里用位运算展开，减少 load 指令数并消除每字节重复加载。④ **一 program 多个 $n$**：复用 `x` 的加载、提高计算密度，但寄存器/tile 设计更复杂。⑤ **batch>1 时用 `tl.dot`**：转为小 GEMM，利用 tensor core。关于每字节读两次：相邻两 lane 访问同一字节，warp 内地址合并、同一 cache line 命中 L1，HBM 实际只读一次；增加的是 load 指令数与寄存器压力，不是 HBM 带宽，所以它通常不是带宽瓶颈，但可以通过 `int32` 打包/向量化加载来减少指令开销。

</details>
