# T3-03 · 端侧核心：W4A16 Group-wise 量化与 uint8 双 Int4 位运算打包/解包 · 教学讲义

> 难度 **Hard** · 限时 30 min · 考点：quantization / int4 / bitpack / memory-bound / edge-deployment · 真实场景：llama.cpp、GPTQ、AWQ、MLC 等端侧推理栈的 4-bit 权重离线打包与在线反量化。

## 0. 学习目标

学完本节，你应该能独立做到：

1. 给定任意一组 8 个浮点权重，手算出 group-wise 非对称量化的 `scale`、`zero-point`、16 个量化码字、打包后的 uint8 字节，以及反量化后的误差，并说清 `0.5 LSB` 误差上界成立的前提。
2. 不查资料手写 `pack_int4_weights` / `unpack_and_dequant_int4`，正确处理有符号/无符号右移、`& 0x0F`、`round`/`clamp` 顺序与非连续输入。
3. 独立完成 W4A16 的显存账本与 decode 带宽账本：比较 FP16 与 W4 的字节数，解释"没有 Int4 算力单元仍能快 2.5~3 倍"的根因。
4. 看到"packed/scales/zeros 完全正确、只有 dequant 的奇数下标偏移"或"zeros 与参考差 1"时，能在 3 分钟内定位到算术右移符号扩展或 zero-point 未 round/clamp。

## 1. 题目在考什么

### 1.1 考点定位

这道题表面在考"量化公式"，实际在考四层底层能力：

- **整数表示与位运算**：4-bit 无符号数只有 16 个电平；`uint8` 的 `>>` 是逻辑右移，`int8` 的 `>>` 是算术右移；负浮点强转整数、负数强转 `uint8` 都会发生意想不到的截断/回绕。这些是面试官判断候选人是否真正写过底层代码的分水岭。
- **量化误差建模**：能说清 `scale`、`zero-point` 各自控制什么，什么时候 min/max 映射严格成立，什么时候（同号 group）误差上界会崩塌。
- **Memory-bound 的系统直觉**：W4A16 不省算力，只省权重字节数；decode（Batch=1）的瓶颈是 HBM/LPDDR 带宽，不是 FLOPs。
- **契约意识**：返回的 `dtype`、`shape`、值域、输出是否连续、是否构建 autograd 图，都是判题与真实框架的硬契约。

### 1.2 与真实系统的对应

真实 W4A16 推理栈里，这道题对应"离线量化打包 → 权重落盘 → 推理时在线解包反量化"这条链路：

- **GPTQ**（Frantar 等，ICLR 2023）把权重按列/组量化为 4-bit 整数，并打包进 `int32`（一个 32-bit 字存 8 个 Int4），同时保存 per-group 的 scale 与 zero（或其等价形式）；kernel 在寄存器里解包后做反量化乘加。
- **AWQ**（Lin 等，MLSys 2024）同样使用 group-wise 4-bit 权重存储，重点在通过激活感知的缩放保护显著通道，打包/解包骨架与本题相同。
- **llama.cpp** 使用 `Q4_0`、`Q4_1`、`Q4_K` 等 block 量化格式：每若干权重共享 scale（`Q4_1` 还带 min 偏移，等价于非对称量化），块内 4-bit 值两两打包进字节。
- **bitsandbytes** 的 4-bit 路径更特殊：NF4 使用固定的 16 电平查表而非线性量化；但 FP4/NF4 的"每字节存 2 个 code + 每块 absmax"的存储骨架与本题一致。

需要说明：本题的公式是**简化的无符号 Int4 group-wise 非对称线性量化**，不是对 GPTQ/AWQ 某个具体 kernel 的逐行复刻；但 `q`、`packed`、`scales`、`zeros` 的表示与 bit 级打包约定，正是上述系统共同的核心骨架。

### 1.3 在 24 题体系中的位置

- **前置题**：`T3-02`（W8A8 per-channel / per-token 量化）建立了"scale、量化、反量化、整数累加"的基本词汇；本题把数据类型进一步压到 4-bit，并加入 bit packing。
- **后续题**：`T4-04`（Triton W4A16 在线解包 GEMV）直接消费本题产出的 `packed_qweight`、`scales`、`zeros`，并把 `k // group_size` 与 nibble 序放进 kernel 里再考一遍。
- **关联题**：`T2-02`（LoRA 合并）会追问"4-bit 基座上能否无损 merge LoRA"；`T3-04`（投机采样）与本题共同构成"端侧 decode 为什么是 memory-bound"的完整叙事；`T1-01`（RMSNorm/SwiGLU）共享"统计量必须在 float32 里算"的混合精度铁律。

## 2. 数学推导

### 2.1 从量化定义出发

无符号 Int4 只有 16 个离散电平：

$$
q \in \{0, 1, \dots, 15\}, \qquad q_{\min}=0,\quad q_{\max}=15.
$$

设某一 group 内的权重为 $W_g$（共 `group_size` 个元素），记

$$
w_{\min} = \min(W_g), \qquad w_{\max} = \max(W_g), \qquad \Delta = w_{\max} - w_{\min}.
$$

我们希望把区间 $[w_{\min}, w_{\max}]$ 线性映射到整数区间 $[0,15]$，使得最小值落在 0、最大值落在 15。令步长

$$
s_g = \max\!\left(\frac{\Delta}{15},\ \varepsilon\right),
$$

则任意权重 $w$ 的量化码字为

$$
q = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{w}{s_g}\right) + z_g,\ 0,\ 15\right),
$$

其中 $z_g$ 是整数 zero-point（零点）偏移。为什么这样定义？因为反量化是

$$
\hat w = (q - z_g)\, s_g.
$$

把 $q \approx w/s_g + z_g$ 代回，立刻得到 $\hat w \approx w$。也就是说，$z_g$ 的唯一作用是**把真实零点 0 平移成整数码字 $z_g$**，让无符号码字能表示负数。

要让 $w_{\min}$ 映射到 0，需要 $q_{\min} = \operatorname{round}(w_{\min}/s_g) + z_g \approx 0$，即

$$
z_g = \operatorname{clamp}\!\left(\operatorname{round}\!\left(-\frac{w_{\min}}{s_g}\right),\ 0,\ 15\right).
$$

这里有一个顺序上的关键点：**先 round 成整数，再 clamp 到 $[0,15]$**。因为 `zeros` 要以 `int8` 存储并参与整数减法，浮点的 zero-point 没有意义；而 clamp 保证它落在无符号 Int4 的表示域内。

`eps` 的作用是防止全 0 或常数 group 出现 $\Delta=0$ 导致除零：此时 $s_g=\varepsilon$，$q$ 被 clamp 到 0，反量化得到 0，全程无 `NaN/Inf`。`_SCALE_EPS = 1e-8`，远小于正常权重的量级，不会影响正常 group 的精度。

### 2.2 误差上界：0.5 LSB 在什么前提下成立

对任意 $w \in [w_{\min}, w_{\max}]$，在 **zero-point 未被 clamp 截断、且 $q$ 未触碰 0/15 饱和边界** 的常规情况（group 跨零）下：

$$
\hat w - w = \left(\operatorname{round}\!\left(\frac{w}{s_g}\right) - \frac{w}{s_g}\right) s_g,
$$

所以

$$
|\hat w - w| \le \frac{1}{2} s_g.
$$

这就是"误差 ≤ 0.5 个量化步长"的来源。但要注意两个例外：

1. **$z_g$ 被 clamp 截断**（同号 group）：例如全正 group $[1,2]$，$s_g = 1/15$，$-w_{\min}/s_g = -15$，clamp 后 $z_g=0$；此时 $q=\operatorname{clamp}(\operatorname{round}(w/s_g),0,15)$，所有 $w/s_g \in [15,30]$ 都被压到 15，整组反量化为 $(15-0)\cdot s_g = 1.0$，最大误差达到 $1.0 = 15$ 个量化步长。这是无符号 4-bit 对同号 group 的固有缺陷。
2. **端点处的舍入叠加**：$z_g$ 的舍入误差与 $w/s_g$ 的舍入误差在端点叠加，可能让码字碰到 0 或 15 后被 clamp。此时误差上界会从 $0.5s_g$ 放宽到约 $1s_g$。测试套件的 `post_check` 用 `1.05 * step` 作为上界，正是给这种端点情况留的余量。

还有一个常见误解：$w_{\min}$ 并不总是精确映射到 $q=0$。由于 `round` 是四舍五入、$z_g$ 也是四舍五入，端点可能落在 $q=\pm 1$ 再被 clamp。但"覆盖整个动态范围"的结论不变：$\Delta/15$ 的步长由 min/max 撑满。

### 2.3 手算数字例子（scale=0.2, zero=8）

取一个 group：`group_size=8`，权重

$$
W = [-1.6,\ -1.1,\ -0.7,\ -0.1,\ 0.3,\ 0.9,\ 1.4,\ 0.5].
$$

先算统计量：

- $w_{\min}=-1.6$，$w_{\max}=1.4$，$\Delta=3.0$；
- $s = 3.0/15 = 0.2$；
- $z = \operatorname{round}(-(-1.6)/0.2) = \operatorname{round}(8.0) = 8$。

按 $q=\operatorname{clamp}(\operatorname{round}(w/0.2)+8, 0, 15)$ 逐项计算。注意 PyTorch 的 `torch.round` 采用 **ties-to-even（四舍六入五成双）**：`round(-5.5)=-6`、`round(0.5)=0`、`round(2.5)=2`、`round(4.5)=4`。

| $k$ | $w$ | $w/s$ | `round(w/s)` | $+z$ | $q$ | $\hat w=(q-8)\times 0.2$ | 误差 $\hat w-w$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | -1.6 | -8.0 | -8 | 0 | 0 | -1.6 | 0.0 |
| 1 | -1.1 | -5.5 | -6 | 2 | 2 | -1.2 | -0.1 |
| 2 | -0.7 | -3.5 | -4 | 4 | 4 | -0.8 | -0.1 |
| 3 | -0.1 | -0.5 | 0 | 8 | 8 | 0.0 | +0.1 |
| 4 | 0.3 | 1.5 | 2 | 10 | 10 | 0.4 | +0.1 |
| 5 | 0.9 | 4.5 | 4 | 12 | 12 | 0.8 | -0.1 |
| 6 | 1.4 | 7.0 | 7 | 15 | 15 | 1.4 | 0.0 |
| 7 | 0.5 | 2.5 | 2 | 10 | 10 | 0.4 | -0.1 |

最大误差为 0.1，恰好是 $0.5s = 0.1$。8 个码字为

$$
q = [0, 2, 4, 8, 10, 12, 15, 10].
$$

### 2.4 双 Int4 打包与解包

相邻两个码字共用一个 `torch.uint8` 字节，偶数下标放低 4 位、奇数下标放高 4 位：

$$
\operatorname{packed}[n, j] = q[n, 2j] \ \big|\ \big(q[n, 2j+1] \ll 4\big).
$$

上面的码字两两配对：

- $(q_0,q_1)=(0,2)$：$0 \mid (2\ll 4)=0x20$；
- $(q_2,q_3)=(4,8)$：$4 \mid (8\ll 4)=0x84$；
- $(q_4,q_5)=(10,12)$：$10 \mid (12\ll 4)=0xCA$；
- $(q_6,q_7)=(15,10)$：$15 \mid (10\ll 4)=0xAF$。

即 `packed = [0x20, 0x84, 0xCA, 0xAF]`。解包时：

$$
q_{\text{even}} = \text{packed} \ \&\ 0x0F, \qquad
q_{\text{odd}} = (\text{packed} \gg 4) \ \&\ 0x0F.
$$

为什么高 4 位必须再 `& 0x0F`？看 `0xC8` 这个字节：

- 作为 `uint8`：$0xC8 = 200$，逻辑右移 4 位得到 $12 = 0xC$；
- 若先转成 `int8`：$0xC8 = -56$，算术右移 4 位补符号位，得到 $-56 \gg 4 = -4$；
- 加上 `& 0x0F` 后，$-4 \ \&\ 0x0F = 12$，数值被"救回来"；不加掩码则 $q_{\text{odd}} = -4$，与真实的 12 相差整整 16 个码字。

在参考实现里，`packed_qweight` 是 `uint8`，`uint8 >> 4` 本身就是逻辑右移，所以 `& 0x0F` 在参考实现中是**防御性冗余**；但只要中间张量变成有符号类型（例如某些解包 kernel 先做 `int8` 转换），掩码就是正确性底线。这就是"高 4 位必须再 `& 0x0F`"的工程含义。

### 2.5 显存账本与带宽账本

设线性层权重为 $[N, K]$。

| 存储形式 | 字节数 | $N=K=4096$ 时的体积 |
|---|---:|---:|
| FP16 原始权重 | $2NK$ | $2\times 4096^2 = 33{,}554{,}432$ B ≈ 33.55 MB |
| packed Int4 | $NK/2$ | $8{,}388{,}608$ B ≈ 8.39 MB |
| `group_size=32` 的 scales（fp32） | $N\cdot\frac{K}{32}\cdot 4$ | $2{,}097{,}152$ B ≈ 2.10 MB |
| `group_size=32` 的 zeros（int8） | $N\cdot\frac{K}{32}\cdot 1$ | $524{,}288$ B ≈ 0.52 MB |
| W4 合计（group=32） | — | $11{,}010{,}048$ B ≈ 11.01 MB |

压缩比：

$$
\frac{33.55\ \text{MB}}{11.01\ \text{MB}} \approx 3.05\times.
$$

如果 `group_size=128`，元数据变成 $4096 \times 32 \times (4+1) = 655{,}360$ B ≈ 0.66 MB，W4 合计 $9{,}043{,}968$ B ≈ 9.04 MB，压缩比提升到约 $3.71\times$，但量化精度下降——这就是 group 大小的核心权衡。

带宽账本：端侧 LPDDR5/UFS 有效带宽按 50 GB/s 估算，则读一遍权重的理论下限为

$$
t_{\text{FP16}} = \frac{33.55\ \text{MB}}{50\ \text{GB/s}} \approx 0.671\ \text{ms}, \qquad
t_{\text{W4}} = \frac{11.01\ \text{MB}}{50\ \text{GB/s}} \approx 0.220\ \text{ms}.
$$

而 GEMV 的计算量只有 $2NK = 33.55\ \text{MFLOP}$，算术强度约 $33.55\ \text{MFLOP}/33.55\ \text{MB} = 1$ FLOP/byte（FP16），远低于任何芯片的 Compute/Memory 拐点。因此瓶颈必然在带宽，权重少读 3 倍，时间就接近少 3 倍——**哪怕计算前仍要把 Int4 解包成 FP16**。这就是 W4A16 在端侧能快 2.5~3 倍的根因。

## 3. 维度推演

### 3.1 输入输出契约

| 名称 | shape | dtype | 说明 |
|---|---|---|---|
| `weight` | `[N, K]` | float32 / float16 / bfloat16 | $K$ 必须能被 2 与 `group_size` 整除；支持非连续张量 |
| `group_size` | 标量 | int | 默认 32；沿 $K$ 维每 `group_size` 个元素共享一组 scale/zero |
| `packed_qweight` | `[N, K // 2]` | `torch.uint8` | 元素数恰为 `weight.numel() // 2` |
| `scales` | `[N, K // group_size]` | `torch.float32` | 每组一个严格为正的 scale |
| `zeros` | `[N, K // group_size]` | `torch.int8` | 每组一个整数 zero-point，值域 `[0, 15]` |
| `dequant` | `[N, K]` | `torch.float32` | `(q - zero) * scale` 的还原结果 |

### 3.2 中间张量 shape 推演

**pack 路径**（记 $G = K / \text{group\_size}$）：

| 步骤 | 表达式 | shape | dtype |
|---|---|---|---|
| 升精度 | `weight.detach().to(float32)` | `[N, K]` | float32 |
| 分组 | `w.reshape(N, G, group_size)` | `[N, G, gs]` | float32 |
| 组内极值 | `w_group.amin/amax(dim=-1)` | `[N, G]` | float32 |
| scale | `((w_max - w_min)/15).clamp_min(eps)` | `[N, G]` | float32 |
| zero | `round(-w_min / scale).clamp(0,15)` | `[N, G]` | float32（待转 int8） |
| 码字 | `round(w_group / scale.unsqueeze(-1)) + z.unsqueeze(-1)` | `[N, G, gs]` | float32 |
| 码字展平 | `.clamp(0,15).to(uint8).reshape(N,K)` | `[N, K]` | uint8 |
| 偶/奇切片 | `q[:, 0::2]` / `q[:, 1::2]` | `[N, K/2]` | uint8（stride=2 的视图） |
| 打包 | `low \| (high << 4)` | `[N, K/2]` | uint8（新分配的连续张量） |

**unpack 路径**：

| 步骤 | 表达式 | shape | dtype |
|---|---|---|---|
| 低/高 nibble | `packed & 0x0F` / `(packed >> 4) & 0x0F` | `[N, K/2]` | uint8 → float32 |
| 交错还原 | `torch.stack((low, high), dim=-1).reshape(N, K)` | `[N, K]` | float32 |
| 展开 scale | `scales.repeat_interleave(group_size, dim=1)` | `[N, K]` | float32 |
| 展开 zero | `zeros.repeat_interleave(group_size, dim=1)` | `[N, K]` | float32 |
| 反量化 | `(q - zero_per_k) * scale_per_k` | `[N, K]` | float32 |

`repeat_interleave` 的语义是"每个元素连续重复 `group_size` 次"：`scales[n, g]` 被复制到 $k = g\cdot gs, \dots, (g+1)\cdot gs-1$，正好对应 $k // group\_size = g$。不要误用 `repeat`（整行重复），也不要用 `cat` 代替 `stack`（`cat` 会变成"先全部偶数、再全部奇数"，顺序全错）。

### 3.3 常规 shape 与质数/非对齐 shape

**常规对齐**：`N=8, K=64, group_size=32`（`normal_aligned`）。

- $G = 64/32 = 2$；
- `w_group`: `[8, 2, 32]`；`w_min/max`、`scale`、`zero`: `[8, 2]`；
- `q`: `[8, 64]`；`packed`: `[8, 32]`；`dequant`: `[8, 64]`。

**非 32 倍数、但满足整除条件**：`N=3, K=48, group_size=16`（`prime_fp16_nonaligned`）。

- $K=48$ 不能被 32 整除，但能被 2 和 16 整除，合法；
- $G = 48/16 = 3$；`packed`: `[3, 24]`；`scales/zeros`: `[3, 3]`；
- group 索引：$k \in [0,15] \to g=0$，$k \in [16,31] \to g=1$，$k \in [32,47] \to g=2$。因为 `group_size` 恰好整除 $K$，不会出现"最后一组不满"的情况；若题目允许不整除，则 `w_group` 需要 padding，本题明确禁止。

**极值 shape**：`N=2, K=64, group_size=32`，值域 ±8（`degenerate_extreme_range`）。每个 group 的 `min/max` 被撑满，$z$ 落在 0~15 附近，码字覆盖 0~15；`post_check` 会检查 `zeros ∈ [0,15]`、`q ∈ [0,15]`，以及反量化往返误差不超过 1.05 个量化步长。

### 3.4 非连续张量会发生什么

- `weight` 由 `base.transpose(0, 1)` 得到，shape `[N, K]`，strides 例如 `(1, N)`。参考实现用 `w.reshape(n_rows, num_groups, group_size)`：`.reshape` 在步长不兼容时会**自动拷贝**一份连续内存；如果写成 `w.view(...)`，在 transpose 后的张量上会直接 `RuntimeError`。这是"必须支持非连续输入"的第一层含义。
- `packed` 是位运算的新输出，天然连续；`scales` / `zeros` 显式 `.contiguous()`，保证返回契约。
- `unpack` 中 `packed_qweight` 若是非连续（例如转置得到的 uint8 视图），`&`、`>>`、`stack` 都按逻辑下标工作，不依赖内存布局；`scales/zeros` 的 `repeat_interleave` 也按逻辑下标工作。因此反量化路径对非连续输入天然安全，但仍建议在入口做 `.contiguous()` 或明确说明不依赖 stride。
- 本题的 `noncontiguous_weight` 用例会把非连续输入的结果与连续版本做**逐位比较**（`torch.equal`），所以任何隐式按物理内存顺序展平的写法都会暴露。

## 4. 参考实现逐段精讲

### 4.1 参数校验 `_validate_weight`

参考实现先做了一组防御性校验：

- `weight` 必须是 `torch.Tensor`、二维、浮点类型；
- `group_size` 必须为正整数；
- `K` 必须为偶数（两个 Int4 拼一个字节）；
- `K % group_size == 0`（否则无法整齐分组）。

这些校验的意义不只是"更健壮"：在真实框架里，`packed` 的最后一维、`scales/zeros` 的组数、`unpack` 时的 `repeat_interleave` 展开长度都依赖这几个整除关系；任何一条不成立，后面的 shape 推导就会静默错位，所以应在入口尽早失败。

### 4.2 统计量在 float32 中计算

```python
with torch.no_grad():
    w = weight.detach().to(torch.float32)
    w_group = w.reshape(n_rows, num_groups, group_size)
    w_min = w_group.amin(dim=-1)
    w_max = w_group.amax(dim=-1)
```

三个关键点：

1. **`torch.no_grad()` + `.detach()`**：量化是不可导操作，且契约要求输出 `requires_grad=False`。即使输入 `requires_grad=True`，`w` 也不会携带梯度；后续 `packed/scales/zeros/dequant` 都不在 autograd 图上。
2. **`.to(torch.float32)`**：这是混合精度铁律。FP16 的除法与舍入都只有 10 位尾数，`w / scale` 与 `round` 的边界值在低精度下更容易漂移；BF16 更只有 7 位尾数。把所有统计量、除法、round 都放在 float32，最后再按契约存成 `uint8/int8/float32`，结果才稳定可复现。
3. **`reshape(N, G, gs)`**：分组沿 $K$ 维顺序切分；因为 `w` 是行优先，`w_group[n, g, r] = w[n, g*gs + r]`，所以 $k = g\cdot gs + r$ 满足 $k // gs = g$。这正是"group 索引 $k // group\_size$"在张量布局上的体现。

### 4.3 scale / zero / q 的三行公式

```python
scale = ((w_max - w_min) / float(INT4_QMAX - INT4_QMIN)).clamp_min(_SCALE_EPS)
zero_int = torch.round(-w_min / scale).clamp(INT4_QMIN, INT4_QMAX)
q = torch.round(w_group / scale.unsqueeze(-1)) + zero_int.unsqueeze(-1)
q = q.clamp(INT4_QMIN, INT4_QMAX).to(torch.uint8).reshape(n_rows, k_dim)
```

- `clamp_min(_SCALE_EPS)`：全 0 group 的 `w_max - w_min = 0`，如果不加 eps，`scale=0`，随后 `-w_min/scale = 0/0 = NaN`、`w_group/scale = 0/0 = NaN`。加 eps 后：`scale=1e-8`，`zero=round(0/1e-8)=0`，`q=round(0/1e-8)=0`，反量化 $(0-0)\times 10^{-8}=0$，全链路有限。
- `torch.round` 再 `clamp`：先 round 保证 `zero_int` 是整数，clamp 把它限制在 `[0,15]`。顺序不能反：如果先 clamp 再 round，浮点边界仍然可能产生不在整数域的值；而"round 后 clamp"是语义最清晰的写法。
- `q` 的构造使用广播：`scale.unsqueeze(-1)` 从 `[N,G]` 变成 `[N,G,1]`，与 `w_group [N,G,gs]` 对齐；`zero_int.unsqueeze(-1)` 同理。
- **先 clamp 再 `.to(torch.uint8)`**：如果某一步漏了 clamp，负的 `q` 转 `uint8` 会发生回绕（例如 -1 可能变成 255），得到一个"看起来合法"的 uint8 却完全错误的值；先 clamp 到 `[0,15]` 后再 cast，值域有保证。

### 4.4 打包与解包的布局

```python
low = q[:, 0::2]          # 形状 [N, K/2]，stride=2 的视图
high = q[:, 1::2]
packed = low | (high << 4)
```

- 这里的 `low`/`high` 不是"前一半/后一半"，而是"偶数下标/奇数下标"；`q[:, 0::2]` 的步长是 2。
- `high` 最大为 15，`high << 4` 最大为 240，仍在 `uint8` 范围内，不会溢出；结果与 `low` 按位或后仍落在 `[0,255]`。
- 关于运算符优先级：在 Python 与 C 中，移位的优先级都高于按位或，所以 `low | high << 4` 实际等价于 `low | (high << 4)`；但**显式括号是防御性写法**，避免后续有人改成 `(low | high) << 4` 或加入加减法时踩坑。参考实现与 starter 都要求显式括号。

解包侧：

```python
low = (packed_qweight & 0x0F).to(torch.float32)
high = ((packed_qweight >> 4) & 0x0F).to(torch.float32)
q = torch.stack((low, high), dim=-1).reshape(n_rows, k_dim)
```

- `torch.stack((low, high), dim=-1)` 得到 `[N, K/2, 2]`，即 `[low_0, high_0, low_1, high_1, ...]`；`reshape(N, K)` 后正好是 `k=0,1,2,3,...` 的顺序。
- 若写成 `torch.cat((low, high), dim=1)`，会得到 `[low_0, ..., low_{K/2-1}, high_0, ...]`，shape 仍然是 `[N,K]`、dtype 仍然合法，但权重顺序被重排，属于典型的"静默错误"。
- `& 0x0F` 在 `uint8` 上是冗余但无害的；它的价值在于任何有符号中间类型下都能兜底。
- 反量化前把 `scales/zeros` 都 `.to(torch.float32)`；`zeros` 是 `int8`，参与减法前必须先转浮点，否则 `q(float32) - zero(int8)` 会发生类型提升（PyTorch 会提升到 float32），但显式转换更清晰，也避免某些后端/低精度下的隐式行为。
- `repeat_interleave(group_size, dim=1)`：`scales[n, g]` 连续重复 `group_size` 次，得到 `[N, K]`；第 $k$ 列对应 `scales[n, k // group_size]`，与打包侧的组索引严格一致。

### 4.5 不变量与检查点

写完实现后，至少用下面 5 条不变量自检：

1. **体积不变量**：`packed.shape == (N, K//2)`、`packed.numel() == weight.numel()//2`、`packed.dtype == uint8`。
2. **参数表不变量**：`scales.shape == zeros.shape == (N, K//group_size)`；`scales` 全有限且严格大于 0；`zeros` 是 `int8` 且值域 `[0,15]`。
3. **位序不变量**：`q_even = packed & 0x0F`、`q_odd = (packed >> 4) & 0x0F`；偶数下标来自低 4 位、奇数下标来自高 4 位。用 `[1,0,1,0,...]` 的权重测一次：所有 packed 字节应为 `0x0F`；用 `[0,1,0,1,...]` 测一次：所有字节应为 `0xF0`。
4. **往返误差不变量**：对跨零 group，`|dequant - weight| <= 1.05 * scale_per_k`；全 0 group 的 `dequant` 全 0 且 `scales` 全有限。
5. **无梯度不变量**：输入 `requires_grad=True` 时，`packed/scales/zeros/dequant` 的 `requires_grad` 全为 `False`。

## 5. 静默 Bug 复盘

### 5.1 变体 1：`buggy_1.py` —— 高 4 位忘记 `& 0x0F`（有符号算术右移符号扩展）

**根因**：`buggy_1.py` 的 `pack_int4_weights` 与参考实现逐位一致；问题只出在解包：

```python
# buggy_1.py（错误）
high = (packed_qweight.to(torch.int8) >> 4).to(torch.float32)
# 参考实现（正确）
high = ((packed_qweight >> 4) & 0x0F).to(torch.float32)
```

`packed_qweight` 先被转成 `torch.int8`，再右移 4 位。`int8` 的 `>>` 是**算术右移**：字节最高位为 1（即高 4 位 ≥ 8）时，右移补 1，结果落在 `-8..-1`，而不是 `8..15`。例如 `0xC8`：

- `int8(0xC8) = -56`；
- `-56 >> 4 = -4`；
- 真实高 4 位应为 `0xC = 12`。

**为什么是"静默"的**：代码可以正常 import、正常跑完，不抛异常；`packed/scales/zeros` 全部正确，`dequant` 的 shape/dtype 也完全合法。错误只发生在**奇数下标**（高 4 位）且**该高 4 位 ≥ 8** 的元素上；偶数下标与高 4 位 < 8 的元素完全正确。于是现象是"奇数列整体偏移"。

**误差定量**：若某奇数下标的真实码字是 $h \in [8,15]$，bug 把它解释成 $h-16$，反量化结果差

$$
\big((h-16)-z\big)s - \big((h-z)s\big) = -16s,
$$

即固定偏移 **-16 个量化步长**（不是随机噪声）。只有当 $h<8$ 时，算术右移与逻辑右移结果相同，才恰好正确。

**最小修复**：

```diff
- high = (packed_qweight.to(torch.int8) >> 4).to(torch.float32)
+ high = ((packed_qweight >> 4) & 0x0F).to(torch.float32)
```

或者先零扩展到 `int32` 再移位：`(packed_qweight.to(torch.int32) >> 4) & 0x0F`。核心是**不要在右移前把无符号字节变成有符号类型**，并且保留 `& 0x0F` 兜底。

**测试套件哪一类断言能抓住它**：`normal_aligned` 就会立刻失败——该用例中 `packed` 与参考完全一致，但 `dequant` 的奇数元素出现大幅偏差，Gate 3 与参考实现比对时数值不匹配。`post_check` 的往返误差断言（`error <= 1.05 * step`）同样能拦截：受影响的奇数元素误差为 $16s$，远超 $1.05s$。用探针按参考实现复算：`normal_aligned` 上 `buggy_1` 的 `dequant` 最大绝对误差为 **6.2239**，`prime_fp16_nonaligned` 为 **4.8469**，`degenerate_extreme_range` 为 **17.0667**，`noncontiguous_weight` 为 **5.3111**。

> 需要纠正一个常见叙述：`buggy_1` 并不是"常规输入都能通过、只有边界才错"。只要奇数下标的高 4 位 ≥ 8 就会错，普通随机权重几乎必然命中；它真正的"静默"在于**不报错、pack 侧全对、shape/dtype 全合法**，如果测试只检查偶数位置、或只检查输出形状/范围，就会漏掉。

### 5.2 变体 2：`buggy_2.py` —— zero-point 未 round、未 clamp

**根因**：`buggy_2.py` 的 `unpack_and_dequant_int4` 与参考实现完全一致；问题出在 `pack_int4_weights`：

```python
# buggy_2.py（错误）
zero_int = (-w_min / scale).to(torch.int8)
# 参考实现（正确）
zero_int = torch.round(-w_min / scale).clamp(INT4_QMIN, INT4_QMAX)
```

这里同时缺了两件事：

1. **没有 `torch.round`**：`.to(torch.int8)` 对浮点做的是**向零截断**，不是四舍五入。当 `-w_min / scale` 的小数部分 ≥ 0.5 时，截断值与 round 值相差 1；于是 `zeros` 整体偏 1，`q = round(w/scale) + zero` 也随之偏 1，`packed` 字节全部错位。
2. **没有 `clamp(0, 15)`**：当整个 group 同号时，理论 zero-point 会越出 `[0,15]`（全正时 < 0，全负时 > 15）。`int8` 只能表示 `-128..127`；超出部分会被回绕/截断，产生完全错误的零点，随后 `q` 大面积撞上 0/15 饱和边界，反量化出现整段直流偏移（DC offset）。

**为什么是"静默"的**：

- 没有异常；`zeros` 仍是合法的 `int8`，`packed` 仍是合法的 `uint8`，shape 全对。
- 对跨零的常规 group，`-w_min/scale` 通常在 7~8 附近，截断值仍然落在 `[0,15]` 内，所以 `post_check` 的"zeros 值域"检查不会报错；只有和参考逐元素比对 `zeros/packed/dequant` 才会暴露。
- 误差量级看起来"像量化噪声"：探针显示 `normal_aligned` 上 `zeros` 16 组里有 9 组与参考差 1，`dequant` 最大绝对误差 0.389；不跑参考对比很难用肉眼判断对错。

**同号 group 的极端例子（int8 回绕）**：取 `group_size=8`、权重全在 100 附近：`[100.0, 100.2, ..., 101.0]`。此时

- $s = (101.0-100.0)/15 = 0.066667$；
- 参考：$-w_{\min}/s = -1500$，round 后 clamp 到 `0`；$q=\operatorname{clamp}(\operatorname{round}(w/s),0,15)$，由于 $w/s \in [1500,1515]$ 全部压到 15；反量化 $(15-0)\times 0.066667 = 1.0$，整组变成常数 1.0（参考实现本身对同号 group 就有这个固有缺陷）；
- buggy：$-1500$ 截断成 `-1499`，再强转 `int8` 回绕成 **+37**；$q = \operatorname{clamp}(\operatorname{round}(w/s)+37) = 15$；反量化 $(15-37)\times 0.066667 = -1.4667$，整组变成常数 **-1.47**，出现明显 DC offset，而且 `zeros=37` 越出 `[0,15]`，会被 `post_check` 的值域断言直接拦截。

再取全正 group `[1.0, 1.2, 1.5, 2.0, 1.1, 1.9, 1.3, 1.8]`：参考 `scale=0.066667`、`zero=0`（理论 `round(-15)=-15` 被 clamp 到 0）、`q` 全部饱和到 15、反量化全为 1.0；buggy 的 `zero=-14`（`-14.9999` 向零截断），`q` 落在 1~15、反量化反而更接近原权重，但 `zeros=-14` 越界、`packed` 与参考完全不同。**注意：`buggy_2` 在部分同号 group 上甚至可能"误差更小"，但它是非法的：zeros 不在 `[0,15]`，packed 契约与参考不一致。** 这提醒我们：判题不是"看谁离原权重更近"，而是先满足表示域与契约，再比精度。

**最小修复**：

```diff
- zero_int = (-w_min / scale).to(torch.int8)
+ zero_int = torch.round(-w_min / scale).clamp(INT4_QMIN, INT4_QMAX)
```

**测试套件哪一类断言能抓住它**：`normal_aligned` 上 `zeros` 有 9/16 组与参考不同、`packed` 不同、`dequant` 最大误差 0.389，Gate 3 数值比对失败；`degenerate_extreme_range` 上 2/4 组不同、最大误差 0.867；`prime_fp16_nonaligned` 上 6/9 组不同；`noncontiguous_weight` 上 4/8 组不同。`degenerate_zero_weight` 恰好通过（0/4 组不同：全 0 时 `-0/1e-8 = 0`，截断与 round 都是 0，且 0 在值域内）。对同号 group 导致 `zeros` 越界的输入，`post_check` 的 `zeros ∈ [0,15]` 断言会直接报 `numerical` 错误。

### 5.3 Bug 复盘总表

| 变体 | 根因 | 触发条件 | 被哪个 case 抓到 | 修复方式 |
|---|---|---|---|---|
| `buggy_1.py` | 解包高 4 位前转 `int8` 做算术右移，且漏 `& 0x0F` | 任意奇数下标且其高 4 位 ≥ 8（字节 ≥ 0x80） | `normal_aligned`（Gate 3 数值）；`prime_fp16_nonaligned` / `degenerate_extreme_range` / `noncontiguous_weight` 同样失败 | `high = ((packed >> 4) & 0x0F).to(float32)`，或用 `int32` 零扩展后再移位 |
| `buggy_2.py` | zero-point 直接 `.to(torch.int8)`，缺 `round` 与 `clamp(0,15)` | `-w_min/scale` 小数部分 ≥ 0.5（差 1）；或同号 group 使零点越界/回绕 | `normal_aligned`（Gate 3 数值；9/16 组 zeros 不同）；`prime_fp16_nonaligned`、`degenerate_extreme_range`、`noncontiguous_weight` | `torch.round(-w_min / scale).clamp(0, 15)` |

补充一个"观察对比"表（探针按参考实现/两个 buggy 在测试套件输入上复算）：

| 用例 | `buggy_1` dequant 最大误差 | `buggy_2` zeros 不同组数 | `buggy_2` packed 是否一致 | `buggy_2` dequant 最大误差 |
|---|---:|---:|---|---:|
| `normal_aligned` | 6.2239 | 9 / 16 | 否 | 0.389 |
| `prime_fp16_nonaligned` | 4.8469 | 6 / 9 | 否 | 0.3029 |
| `degenerate_zero_weight` | 0.0 | 0 / 4 | 是 | 0.0 |
| `degenerate_extreme_range` | 17.0667 | 2 / 4 | 否 | 0.8667 |
| `noncontiguous_weight` | 5.3111 | 4 / 8 | 否 | 0.3222 |

## 6. 面试防伪追问

### 追问 1（meta defense_qa）：W4A16 没有用 Int4 算力单元，计算前还要反量化回 FP16，凭什么还能比 FP16 快 2.5~3 倍？

**标准回答要点**：Decode 阶段（Batch=1 的 GEMV）每个权重只参与一次乘加，算术强度约 1 FLOP/byte，远低于 GPU/NPU 的 Compute/Memory 拐点，因此延迟由"每生成一个 Token 要读完多少权重字节"决定。W4A16 把权重存储从 16 bit 压到 4 bit，权重体积缩到 1/4；加上 per-group 的 scale/zero 小表后仍有约 3 倍压缩。解包与反量化只需少量位移/整数指令，可以被 HBM 读取延迟掩盖。因此同一带宽下单位时间能搬更多参数，token/s 提升通常落在 2.5~3 倍；如果 scale/zero 存成 fp32、group 又很小，净收益会下降到 2.5 倍左右。

**可核对数字（$N=K=4096$，group_size=32，scale 为 fp32、zero 为 int8）**：

- FP16 权重：$4096^2\times 2 = 33{,}554{,}432$ B ≈ 33.55 MB；
- packed：$4096^2/2 = 8{,}388{,}608$ B ≈ 8.39 MB；
- 元数据：$4096\times 128\times(4+1) = 2{,}621{,}440$ B ≈ 2.62 MB；
- 合计：$11{,}010{,}048$ B ≈ 11.01 MB；压缩比 $33.55/11.01 = 3.05\times$；
- 50 GB/s 有效带宽下：FP16 层 $\approx 0.671$ ms，W4 层 $\approx 0.220$ ms；
- 若 group_size=128：元数据 $4096\times 32\times 5 = 655{,}360$ B ≈ 0.66 MB，合计 9.04 MB，压缩比 3.71×，层耗时 ≈ 0.181 ms，但量化精度下降。

**追问**：那为什么端侧不干脆用 group_size=128？——小 group 精度高但元数据线性增长；7B 模型 group=32 的元数据约 $7\times10^9/32\times5 \approx 1.09$ GB，group=64 约 0.55 GB，group=128 约 0.27 GB。显存吃紧时厂商会从 32 退到 64/128，这是在"最后一 GB 显存"上做的精度/体积权衡。

### 追问 2（meta defense_qa）：为什么非对称 4-bit 量化必须存 zero-point？什么时候退化、工程上怎么兜底？

**标准回答**：4-bit 只有 16 个电平。对称量化把真实零点强制绑在某个固定码字上，值域被约束成近似 $[-7s, 7s]$；对分布不对称的权重（如带强偏置、ReLU 后全正、或某通道整体偏移），会浪费一半动态范围。非对称量化用 min/max 把 $[w_{\min}, w_{\max}]$ 线性映射到 $[0,15]$，$z_g$ 记录真实零点对应的整数偏移，反量化时 $(q-z_g)s_g$ 才能还原原点。零点是"整数偏移"，不是浮点参数，所以以 `int8` 存；它必须落在 `[0,15]`，否则无符号码字无法表示。

**退化情形**：当整个 group 同号时，理论零点越界（全正 <0、全负 >15），只能 clamp 到 0 或 15。此时另一端饱和，误差上界不再是 0.5 LSB，而可能覆盖整个值域。**手算例子**：

- 跨零 group $[-1,1]$：$s=2/15=0.1333$，$-w_{\min}/s=7.5$，受 float32 舍入影响实际算出 $z=7$（若按精确数学 ties-to-even 会得到 8），此时码字覆盖 0~15，误差约 0.5 LSB；这提醒我们**浮点边界值不要靠心算精确值**，要以 float32 实现为准。
- 全正 group $[1,2]$：$s=1/15=0.06667$，理论 $z=\operatorname{round}(-15)=-15$，clamp 后 $z=0$；$q$ 全部饱和到 15；反量化 $(15-0)\times 0.06667=1.0$，最大误差 1.0 = 15 个量化步长。
- 全负 group $[-2,-1]$：$z=\operatorname{round}(30)=30$，clamp 后 15；$q$ 全部饱和到 0；反量化 $(0-15)\times 0.06667=-1.0$。

**工程兜底**：① group 足够小，使同号 group 概率降低；② 保留 outlier 通道/敏感层为 FP16（混合精度）；③ 改用 signed Int4（$[-8,7]$）或对称量化 + 额外 offset；④ 用更精细的量化格式（如 NF4 的 16 个非均匀电平、llama.cpp 的 Q4_K 分块）来缓解分布偏斜。注意：这些都不能保证无损，终点是精度/体积/算子复杂度的折中。

### 追问 3（进阶，meta 之外）：参考实现用 `repeat_interleave` 把 `scales/zeros` 展开成 `[N,K]`，这在真实 W4A16 kernel 里会带来什么代价？Triton 里如何避免？

**回答**：`repeat_interleave` 会为 `scales` 和 `zeros` 各分配一个 `[N,K]` 的 float32 临时张量。以 $N=K=4096$ 为例，每个临时张量是 $4096^2\times4 = 64$ MiB，两个就是 128 MiB；而原始元数据只有约 2.6 MB。这在 PyTorch 教学实现里可以接受（或作为对比基线），但在真实 kernel 里是灾难：它不仅多占显存，还把"读小表"变成了"读大表"，额外 HBM 流量可能吃掉 W4 的带宽收益。

正确做法是把展开留在寄存器里：Triton kernel 对每个 $k$ 计算 `g = k // group_size`，只加载 `scale[n, g]`（同一组的 lane 会命中同一缓存行/L1，实际上只读一次内存），反量化后立即与 `x[k]` 相乘并累加。`T4-04` 的参考 kernel 正是这么做的：它从 `scales[n * num_groups + g]` 读取 per-lane scale/zero，解包后的 FP16 权重从不写回 HBM。

**可核对数字**：每个展开表是 $4096^2\times4\ \text{B}=67{,}108{,}864$ B ≈ 67.11 MB，两个张量合计 134.22 MB；而 packed + 元数据整体才 11.01 MB。物化并读取这两张展开表，额外流量为"写 134.22 MB + 读 134.22 MB = 268.44 MB"，加上原始 11.01 MB，总量约 279.45 MB，压缩收益基本归零。所以"物化展开表"和"物化 FP16 权重"一样，都是必须避免的反模式。

## 7. 常见误区与边界清单

1. **有符号右移与掩码**：错误 `(packed.to(torch.int8) >> 4)`，或把有符号中间量直接 `>> 4` 后不掩码；正确 `((packed >> 4) & 0x0F)` 或 `(packed.to(torch.int32) >> 4) & 0x0F`。错误现象：奇数下标且高 4 位 ≥ 8 时，反量化结果整体偏移 $-16s$。
2. **打包/解包顺序**：写反高低位、用 `q[:, :K//2]` / `q[:, K//2:]` 切分、解包用 `torch.cat((low, high), dim=1)`，都会得到合法 shape/dtype 却错误配对的结果。正确：`q[:, 0::2]` / `q[:, 1::2]`、`low | (high << 4)`、`stack(dim=-1).reshape`；并验证 `packed.numel() == weight.numel() // 2`（显存严格减半）。
3. **zero-point 的 round 与 clamp**：`.to(torch.int8)` 是向零截断而非四舍五入（`torch.round` 是 ties-to-even）；漏 `round` 会让 `zeros` 差 1、`packed` 整体错位。漏 `clamp(0,15)` 会让同号 group 的零点越界甚至触发 `int8` 回绕（例：$-1499\to+37$），反量化出现整段 DC offset。正确：`torch.round(-w_min / scale).clamp(0, 15)`。跨零 group 的 min 映射到 $q=0$、max 映射到 $q=15$，误差 ≤1 个量化步长。
4. **先 cast 再 clamp**：`q` 在负值时就 `.to(torch.uint8)` 会发生无符号回绕；必须先在浮点域 `clamp(0, 15)`，再 cast 成 `uint8`。
5. **$K$ 的整除条件**：$K$ 必须为偶数且被 `group_size` 整除；`K=48, group_size=16` 合法，`K=48, group_size=32` 非法；`group_size` 大于 $K$ 也不合法（等于 $K$ 除外）。不要假设 $K$ 一定是 32 的倍数，`group` 索引按 $k // \text{group\_size}$ 计算。
6. **全 0 group 与常数 group**：全 0 group 在 `eps` 兜底后 `q=0`、`zero=0`、`dequant=0`，满足契约；常数非零 group 虽不除零，但零点会被 clamp、反量化无法还原原值，不要以为"加了 eps 什么常数都能还原"。
7. **非连续输入**：`weight` 可能是 transpose 后的视图；用 `.reshape`（必要时自动拷贝）而不是 `.view()`（对 transpose 张量会报错）；`packed/scales/zeros` 输出保持连续，`noncontiguous_weight` 用例会与连续版本逐位比较。
8. **dtype 契约**：`scales` 必须是 `float32`（即使输入 fp16/bf16）、`zeros` 必须是 `int8`、`packed` 必须是 `uint8`、`dequant` 必须是 `float32`；不要返回 fp16 的 `dequant` 或 int32 的 `zeros`。
9. **0.5 LSB 误差不是普适的**：它只在跨零 group 且端点未被 clamp 时成立；同号 group 的误差可达整个值域（`[1,2]` 整组映射到 1.0，误差 15 个量化步长）。`extreme ±8` 用例能通过 `1.05 step` 检查，是因为每个 group 的 min/max 跨零、动态范围被撑满。
10. **autograd 泄漏**：忘记 `torch.no_grad()` / `.detach()` 会让输出带梯度；本题要求即使输入 `requires_grad=True`，`packed/scales/zeros/dequant` 也全部 `requires_grad=False`。

## 8. 延伸与关联

**关联题目**

- **`T3-02`（W8A8 per-channel 动态量化）**：同样是"scale + 量化 + 反量化"，但 8-bit 用 int8 对称量化、按输出通道/per-token 分尺度，并强调 int32 累加避免溢出；与本题对比可理解"为什么 8-bit 可以整数矩阵乘、4-bit 却通常需要反量化回 FP16"。
- **`T4-04`（Triton W4A16 在线解包 GEMV）**：直接消费本题的 `packed_qweight/scales/zeros`，在 Triton 寄存器里完成 `nibble` 解包、group 索引 `k // group_size` 与点积归约，是本题的 GPU 落地版。
- **`T2-02`（LoRA 线性层合并）**：会追问"W4A16 基座 + LoRA 能否无损 merge"——答案是一般不能，因为 merge 需要把 FP16 增量加回 Int4 权重再重新量化，会引入二次量化误差；通常保留 LoRA 分支单独计算或先反量化基座。
- **`T3-04`（投机采样）**：与本题共同解释端侧 decode 的 memory-bound 本质：投机采样减少 target 权重读取次数，W4A16 减少单次读取字节数，两者可叠加。
- **`T1-01`（RMSNorm + SwiGLU 混合精度）**：共享"统计量在 float32 计算、输出还原输入 dtype"的混合精度铁律。

**论文与源码推荐**

- Frantar 等，*GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*（ICLR 2023）——group-wise 4-bit 权重量化与打包的工业起点。
- Lin 等，*AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*（MLSys 2024）——激活感知缩放与 4-bit 权重部署。
- Dettmers 等，*LLM.int8()* / *8-bit Optimizers* 相关工作，以及 bitsandbytes 的 NF4/FP4 文档——非均匀 4-bit 查表量化。
- llama.cpp 的 quantization 文档（`Q4_0`、`Q4_1`、`Q4_K` 等 block 格式说明）与 MLC-LLM 的 group quantization 文档——端侧 4-bit 存储与反量化实现。
- PyTorch 官方文档中 `torch.round` 的 ties-to-even 语义、`Tensor.to(torch.uint8)` 的截断/回绕行为、`torch.repeat_interleave` 与 `torch.stack` 的布局说明。

**下一题怎么学**

建议先把本题的 `pack_int4_weights` / `unpack_and_dequant_int4` 在空白模板里独立写一遍，用第 9 节的手算例子逐位核对 `packed` 字节；再自己加一个同号 group 的测试，观察 `zeros` 与误差的变化。确认 pass 后再进入 `T4-04`：把 `pack` 后的权重直接喂给 Triton kernel，重点体会"为什么不能把反量化后的 `[N,K]` 权重物化到 HBM"，以及 `k // group_size` 与 `k // 2` 的区别。**先独立手写，再对照本讲义**，否则白板模式下很容易在 `& 0x0F` 和 `round/clamp` 这些细节上翻车。

## 9. 自测题

**Q1（数值核算）** 取 `group_size=8`，权重 $W=[-1.6,-1.1,-0.7,-0.1,0.3,0.9,1.4,0.5]$，按参考实现（float32、`torch.round` ties-to-even）计算 `scale`、`zero`、8 个码字、4 个 packed 字节、反量化结果与最大误差。

**Q2（找错题）** 某个解包实现写成：

```python
low = (packed_qweight & 0x0F).to(torch.float32)
high = (packed_qweight.to(torch.int8) >> 4).to(torch.float32)
```

当 `packed_qweight[0, 0] = 0xC8`、`scales[0,0] = 0.5`、`zeros[0,0] = 2` 时，原实现算出的 `k=1` 位置的 `dequant` 是多少？它应当是多少？误差是多少？如果把 `0xC8` 换成 `0x38`，还会错吗？

**Q3（数值核算）** 某线性层 $N=K=4096$，权重以 W4A16 存储，`group_size=64`，`scales` 为 float32、`zeros` 为 int8，原始权重为 FP16。求：packed 体积、元数据体积、W4 总体积、相对 FP16 的压缩比；并按 50 GB/s 估算 FP16 与 W4 单次读取的下限耗时。

**Q4（设计取舍）** 有同学把打包写成 `packed = (q[:, ::2] | q[:, 1::2]) << 4`，把解包写成 `q = torch.cat((low, high), dim=1)`。这两处分别会出什么问题？形状、dtype 是否还能通过检查？为什么说它们是"静默"的？

**Q5（数值/边界）** 取一个全正 group $[1.0, 1.2, 1.5, 2.0, 1.1, 1.9, 1.3, 1.8]$，`group_size=8`。参考实现输出什么？反量化最大误差是多少？这是否违反 `post_check` 的 `1.05 * step` 误差上界？为什么测试套件仍然能通过？

<details>
<summary>参考答案（先自己做完再看）</summary>

**A1**：$w_{\min}=-1.6$，$w_{\max}=1.4$，$\Delta=3.0$，$s=3.0/15=0.2$，$z=\operatorname{round}(1.6/0.2)=8$。

| $k$ | $w$ | $w/s$ | round | $q$ | dequant |
|---:|---:|---:|---:|---:|---:|
| 0 | -1.6 | -8.0 | -8 | 0 | -1.6 |
| 1 | -1.1 | -5.5 | -6 | 2 | -1.2 |
| 2 | -0.7 | -3.5 | -4 | 4 | -0.8 |
| 3 | -0.1 | -0.5 | 0 | 8 | 0.0 |
| 4 | 0.3 | 1.5 | 2 | 10 | 0.4 |
| 5 | 0.9 | 4.5 | 4 | 12 | 0.8 |
| 6 | 1.4 | 7.0 | 7 | 15 | 1.4 |
| 7 | 0.5 | 2.5 | 2 | 10 | 0.4 |

码字 $[0,2,4,8,10,12,15,10]$；packed 字节：$(0,2)\to 0x20$、$(4,8)\to 0x84$、$(10,12)\to 0xCA$、$(15,10)\to 0xAF$；反量化 $[-1.6,-1.2,-0.8,0,0.4,0.8,1.4,0.4]$；最大误差 0.1（$=0.5s$）。

**A2**：`0xC8` 作为 `int8` 是 $-56$，$-56 \gg 4 = -4$，所以原实现 `high = -4`；真实高 4 位是 `0xC = 12`。`k=1` 位置：`dequant = (q - zero) * scale = (-4 - 2) * 0.5 = -3.0`；正确值 $(12-2)\times 0.5 = 5.0$；误差 $-8.0 = -16s$（$s=0.5$）。若换成 `0x38`：作为 `int8` 是 56，$56\gg 4 = 3$，与逻辑右移 $0x38\gg 4=3$ 相同，恰好不出错——再次说明**只有高 4 位 ≥ 8 的字节才触发符号扩展**。

**A3**：packed $=4096^2/2=8{,}388{,}608$ B ≈ 8.39 MB；组数 $=4096/64=64$；scales $=4096\times64\times4=1{,}048{,}576$ B ≈ 1.05 MB；zeros $=4096\times64\times1=262{,}144$ B ≈ 0.26 MB；元数据合计 ≈ 1.31 MB；W4 总体积 = $8.39+1.31=9.70$ MB；压缩比 $33.55/9.70\approx3.46\times$。50 GB/s 下：FP16 读 $33.55/50\approx0.671$ ms；W4 读 $9.70/50\approx0.194$ ms。

**A4**：`(q[:, ::2] | q[:, 1::2]) << 4` 把"按位或的结果"整体左移 4 位，偶数下标的低 4 位被丢掉（因为 `low` 占低 4 位，左移后 `low` 被推到高 4 位，与 `high` 混在一起），且所有字节都不会是期望的 `low | (high << 4)`；形状仍是 `[N, K/2]`、dtype 仍是 `uint8`，所以 shape/dtype 检查能过，但数值错。`torch.cat((low, high), dim=1)` 得到 `[N, K]` 但布局是"先全部偶数码字、再全部奇数码字"；形状/dtype/值域全合法，但权重顺序被重排，反量化结果与真实权重完全对不上。两者都不抛异常，只有逐元素比较或下游精度测试才会暴露，因此是静默错误。正确写法：`low | (high << 4)` 与 `torch.stack((low, high), dim=-1).reshape(N, K)`。

**A5**：该 group $w_{\min}=1.0$、$w_{\max}=2.0$、$\Delta=1.0$、$s=1/15=0.066667$；理论 $z=\operatorname{round}(-1.0/0.066667)=\operatorname{round}(-15)=-15$，clamp 后 $z=0$；$q=\operatorname{clamp}(\operatorname{round}(w/s)+0,0,15)$，由于 $w/s\in[15,30]$ 全部压到 15；反量化 $(15-0)\times 0.066667 = 1.0$，整组输出恒为 1.0；最大误差出现在 $w=2.0$ 处：$|1.0-2.0|=1.0$，即 15 个量化步长。它**确实会违反** `1.05 * step` 的上界，但测试套件里**没有**这种全正 group 用例：`degenerate_zero_weight` 全 0 得到 0（误差 0），`degenerate_extreme_range` 每个 group 都被注入 $+8$ 与 $-8/-5$，min/max 跨零，zero-point 不会被 clamp 到边界，因此误差 ≤ 1 步，`1.05 * step` 检查能通过。这也说明 `post_check` 的误差上界是**针对测试契约中的跨零/受限动态范围场景**，不是对所有可能权重的普适保证；真实量化库里同号 group 的精度问题需要用更细的 group、signed 量化或保留 FP16 通道来缓解。

</details>
