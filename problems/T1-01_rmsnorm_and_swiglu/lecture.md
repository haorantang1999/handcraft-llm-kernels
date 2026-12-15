# T1-01 · 混合精度安全版 RMSNorm 与 SwiGLU 前馈网络 · 教学讲义

> 难度：Easy ｜ 限时：20 min ｜ 考点：RMSNorm、SwiGLU、混合精度、dtype 契约、Memory-bound Roofline ｜ 工程场景：LLaMA / Qwen 等现代 LLM 的 Pre-Norm + FFN 基础块

## 0. 学习目标

- 能不看参考实现手写混合精度安全的 RMSNorm：统计量在 float32 中累加、`rsqrt` 稳定、权重乘法与输出 dtype 还原正确，并支持非连续输入。
- 能写出手写 SiLU 的 SwiGLU 前馈块（`gate` / `up` / `down` 三投影、无 bias、权重按 `nn.Linear` 的 `[out, in]` 布局），并保证前向与反向梯度正确。
- 能推导 RMSNorm 的前向/反向公式与 SwiGLU 的参数量配平（$h \approx \frac{8}{3}d$），并用 Roofline 解释 Decode 阶段为何是 Memory-bound、Prefill 阶段为何转为 Compute-bound。
- 能定位两类静默 Bug：FP16 平方溢出、输出 dtype 未还原；并能设计覆盖 `1e3` 激活、全 0 输入、非连续张量、梯度回传的测试。

## 1. 题目在考什么

**考点定位。** RMSNorm + SwiGLU 是 LLaMA、PaLM、Qwen 等现代 LLM 的标准积木。面试官看四件事：**第一，数值稳定性**。FP16 只有 5 bit 指数（最大有限值 65504），`x.pow(2)` 在 $|x| \ge 256$ 时直接溢出成 `Inf`，随后 `rsqrt(Inf)=0`，整条归一化分支被静默清零；BF16 指数范围与 FP32 相同不会溢出，但 7 bit 尾数会在归约中丢精度。所以统计量必须在 float32 中算。**第二，dtype 契约**。归一化结果与 SiLU 中间量要落回输入 dtype 再进 tensor-core 矩阵乘；若返回 float32，激活显存翻倍、下游 kernel dtype mismatch。**第三，手写 SiLU**。禁止 `F.silu`，要能写出 `x * torch.sigmoid(x)` 并说清它比 `x / (1 + exp(-x))` 稳在哪。**第四，工程细节**。权重布局 `[out, in]`、无 bias、非连续输入不依赖 `.view()`、默认 $h$ 的 8/3 对齐规则（`default_intermediate_size`）。这道题代码不到 50 行，但每一行都是真实 kernel 的缩影。

**与真实系统的对应。** LLaMA 系列采用 Pre-Norm 结构：`x = x + Attention(RMSNorm(x))`、`x = x + FFN(RMSNorm(x))`，FFN 用 SwiGLU；Qwen2 / Qwen2.5 同样使用 RMSNorm + SwiGLU。vLLM、TensorRT-LLM 等推理引擎为 RMSNorm 与 SwiGLU 提供融合 kernel（例如把 `RMSNorm + 残差相加` 融成一个 op，把 `SiLU(gate) * up` 融成一个 op），Triton 官方教程也有 fused LayerNorm/RMSNorm 示例，对应本项目的 **T4-03（Triton 融合 RMSNorm）** 与 **T4-01（Triton 融合 SwiGLU）**。本题的 `RMSNormSwiGLUBlock` 把 residual 与 attention 拿掉，只保留「归一化 → 三投影门控 FFN」这条计算链，方便逐行核对数值与 dtype。

**在 24 题体系中的位置。** 本题是 T1 的第 1 题，作为「Transformer 基础块」的入口。前置：T0 的数据结构题不直接依赖，但需要 PyTorch 的 tensor 广播、`nn.Linear`、autograd 基础；后续 **T1-03（Causal GQA）** 把注意力块与本块的 Pre-Norm 组合成完整层；**T2-02（LoRA）** 作用在 `gate/up/down` 这类线性层上；**T4-03 / T4-01** 把本块的 RMSNorm 与 SwiGLU 融合成 Triton kernel；**T1-06（Flamingo 式 tanh-Gated Cross-Attention）** 与 SwiGLU 共享「门控分支」思想。关联 **T1-02（RoPE）**：二者共同服务于注意力前的输入准备。

## 2. 数学推导

### 2.1 RMSNorm 的定义与数值稳定

对输入向量 $x \in \mathbb{R}^{D}$（实际是 $[B, S, D]$ 的每一行 $D$ 维向量），RMSNorm 定义：

$$
\operatorname{RMS}(x) = \sqrt{\frac{1}{D}\sum_{j=0}^{D-1} x_j^2 + \varepsilon},\qquad
y_j = \frac{x_j}{\operatorname{RMS}(x)} \cdot \gamma_j.
$$

等价地，令 $m = \frac{1}{D}\sum_j x_j^2$、$r = (m + \varepsilon)^{-1/2} = \operatorname{rsqrt}(m + \varepsilon)$，则 $y = x \cdot r \cdot \gamma$。与 LayerNorm 对比：

$$
\operatorname{LayerNorm}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} \odot \gamma + \beta,\qquad
\mu = \frac{1}{D}\sum_j x_j,\quad \sigma^2 = \frac{1}{D}\sum_j (x_j - \mu)^2.
$$

LayerNorm 需要先做一次全通道均值归约、再做一次方差归约，然后广播减法与除法；RMSNorm 只做一次平方均值归约，直接除以 RMS，去掉「减均值」与 bias。这省下一次全通道 reduction 与一次广播减法，kernel 更短、寄存器压力更低（RMSNorm 论文 *Root Mean Square Layer Normalization*，Zhang & Sennrich，NeurIPS 2019）。为什么去掉中心化仍能训稳？Transformer 的激活分布近似零均值，且后续线性层自带（或可由权重吸收）平移自由度；去掉中心化相当于只保留尺度归一化。注意 RMSNorm **不是平移不变**的：给 $x$ 加一个常数 $c$ 会改变 $m$，但在 Pre-Norm 结构里输入由上游残差流决定，实践中收敛与 LayerNorm 相当。

**$\varepsilon$ 的作用与位置。** $\varepsilon$ 必须加在**平方根里面**（$m + \varepsilon$ 再开方/取 rsqrt）：当 $x = 0$ 时 $m = 0$，若没有 $\varepsilon$，$r = 0^{-1/2} = \infty$，$0 \cdot \infty$ 产生 NaN；加上 $\varepsilon$ 后 $r = \varepsilon^{-1/2}$ 有限，$y = 0$。参考实现取 `eps=1e-6`，在 float32 中 $10^{-6}$ 有足够精度；若在 fp16 中加，$10^{-6}$ 是次正规数（约 $1.013\times 10^{-6}$），相对误差约 1.3%，且大 $m$ 时 $\varepsilon$ 会被完全吃掉。所以 $\varepsilon$ 运算也应在 float32 中完成。

**FP16 平方溢出（手算）。** FP16 最大有限值 65504，$\sqrt{65504} \approx 255.94$，所以 $|x| \ge 256$ 时 $x^2$ 溢出为 `Inf`。取 $x = (300, 1)$（fp16 可精确表示 300）：

- 错误（在 fp16 中统计）：$x^2 = (\text{Inf}, 1)$，均值 $m = \text{Inf}$，$r = \operatorname{rsqrt}(\text{Inf}) = 0$，$y = x \cdot 0 = (0, 0)$。注意只要**某一个**通道溢出，整行均值就变 Inf，整行被清零。
- 正确（在 fp32 中统计）：$x^2 = (90000, 1)$，$m = 45000.5$，$r = 1/\sqrt{45000.5} \approx 4.714\times 10^{-3}$，$y \approx (1.4142, 0.004714)$（$r$ 乘回后按 γ 缩放；若 γ=1）。

同一行里「干净的 1」被「溢出的 300」连累清零——这就是 `buggy_1` 在 `degenerate_fp16_extreme` 上输出趋近 0、与参考实现相差一个 SwiGLU 分支量级的原因。BF16 的 8 bit 指数与 FP32 同范围（最大约 $3.39\times 10^{38}$），$10^3$ 平方不会溢出；但 BF16 只有 7 bit 尾数（机器精度 $2^{-8} \approx 3.9\times 10^{-3}$），对 $D=4096$ 个平方项做归约会损失约 $10^{-2}$ 量级的相对精度，因此工业标准仍是「输入无论 FP16 还是 BF16，统一转 float32 计算 $m$ 与 $r$，再 cast 回原 dtype」。

### 2.2 SwiGLU 与 $8/3 d$ 配平

SwiGLU 的前馈计算（无 bias）：

$$
g = W_{\text{gate}}\, n,\qquad u = W_{\text{up}}\, n,\qquad
h = \operatorname{SiLU}(g) \odot u,\qquad y = W_{\text{down}}\, h,
$$

其中 $n = \operatorname{RMSNorm}(x) \in \mathbb{R}^{D}$，$W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{h \times D}$，$W_{\text{down}} \in \mathbb{R}^{D \times h}$，$\operatorname{SiLU}(z) = z \cdot \sigma(z)$，$\sigma(z) = \frac{1}{1 + e^{-z}}$。传统 GELU-FFN 只有两组投影（up、down），参数 $2 \cdot D \cdot 4D = 8D^2$；SwiGLU 有三组投影，参数 $3 \cdot D \cdot h$。若仍取 $h = 4D$，参数变成 $12D^2$，比原来多 50%。为了参数量与 FLOPs 基本持平：

$$
3Dh \approx 8D^2 \;\Longrightarrow\; h \approx \frac{8}{3}D.
$$

再按 Tensor Core / 向量化访存要求把 $h$ 对齐到 128 或 256 的倍数。参考实现 `default_intermediate_size` 的规则是：`raw = round(hidden_size * 8/3)`；`align = 128 if hidden_size >= 512 else 8`；向上取整到 `align` 的倍数，且至少为 `align`。于是：

- $D=4096 \Rightarrow \text{raw}=\operatorname{round}(10922.67)=10923$，对齐到 128 → $86 \times 128 = 11008$（LLaMA-2 7B 的实际取值，$=2.6875D$）；
- $D=3584 \Rightarrow \text{raw}\approx 9557$，对齐到 128 → $75\times 128=9600$（这是 8/3 规则的输出；注意 Qwen2/Qwen2.5-7B 实际用了 18944，见追问 1）；
- $D=64 \Rightarrow \text{raw}\approx 171$，$D<512$ 故按 8 对齐 → $22 \times 8 = 176$；$D=512 \Rightarrow \text{raw}=1365$，按 128 对齐 → $11\times 128=1408$。

**手算例子：前向全链路。** 取 $D=2$、$h=2$、$\varepsilon=10^{-6}$，$x = (3, 4)$，$\gamma = (1, 2)$，三个投影都取单位阵（`W_gate = W_up = W_down = I`）：

1. $m = (9 + 16)/2 = 12.5$；$r = \operatorname{rsqrt}(12.5 + 10^{-6}) \approx 0.2828427$；$n = x \cdot r \cdot \gamma = (0.8485281 \times 1,\; 1.1313709 \times 2) = (0.8485281,\; 2.2627416)$。
2. 单位阵投影：$g = u = n = (0.8485281,\; 2.2627416)$。
3. $\operatorname{SiLU}(g)$：$\sigma(0.8485281) = 1/(1+e^{-0.8485281}) \approx 0.7002583$，故第一项 $= 0.8485281 \times 0.7002583 \approx 0.5941888$；$\sigma(2.2627416) \approx 0.9057440$，第二项 $= 2.2627416 \times 0.9057440 \approx 2.0494645$。
4. $h = \operatorname{SiLU}(g) \odot u = (0.5941888 \times 0.8485281,\; 2.0494645 \times 2.2627416) = (0.5041859,\; 4.6374083)$。
5. 单位阵 $W_{\text{down}}$：$y = (0.5041859,\; 4.6374083)$。

这个例子把 RMSNorm 的缩放、γ 的逐通道缩放、SiLU 的非线性、门控逐元素乘、down 投影全串了一遍，数值都可手算复核。

### 2.3 Roofline：Decode 访存受限、Prefill 算力受限

整个 block 的参数量（无 bias）$= 3Dh$。取 $D=4096, h=11008$：

$$
N_{\text{params}} = 3 \times 4096 \times 11008 = 135{,}266{,}304 \approx 135.3\,M,\qquad
\text{权重字节} = 135.3M \times 2\,B = 270.5\,MB\ (\text{FP16}).
$$

每 token 前向 FLOPs（一次乘加算 2 FLOP）$= 2 \times 3Dh \approx 270.5\,MFLOPs$。Decode 阶段 $B \cdot S = 1$（每个请求每步 1 个 token）：

$$
\text{算术强度} = \frac{\text{FLOPs}}{\text{权重字节}} = \frac{2 \times 3Dh}{2 \times 3Dh} = 1\ \text{FLOP/byte}.
$$

**这里要修正 meta 的一处数字**：meta 的 `roofline` 写「算术强度 ≈ 2 FLOP/byte」，按 FP16 权重（2 B/参数）与「乘加各算 2 FLOP」的口径应为 **1 FLOP/byte**；如果按「MAC 算 1 次操作」且字节按权重算，才是 0.5 op/byte。无论哪种口径，都远低于 GPU 拐点。RTX 4090 的 FP16 Tensor Core 稠密算力约 165.2 TFLOPS、显存带宽约 1.008 TB/s，拐点约 $165.2/1.008 \approx 164$ FLOP/byte（FP32 CUDA core 约 82.6 TFLOPS，对应约 82 FLOP/byte，meta 的「~80」是 FP32 口径）。H100 SXM 的 FP16 稠密约 989 TFLOPS、HBM3 带宽约 3.35 TB/s，拐点约 295 FLOP/byte。Decode 的 1 FLOP/byte 比拐点低两个数量级，因此 **纯 Memory-bound**：理论下限 = 权重字节 / 带宽 $= 270.5\,MB / 3.35\,TB/s \approx 80.8\,\mu s$（meta 的「0.08 ms」一致）。当 $B \cdot S$ 增大时权重被复用，算术强度近似 $\approx B \cdot S$ FLOP/byte；Prefill $S=4096$ 时 FLOPs $= 4096 \times 270.5\,MFLOPs \approx 1.108\,TFLOPs$，按 H100 FP16 稠密 989 TFLOPS 的时间下限约 $1.12\,ms$，此时转为 Compute-bound。RMSNorm 本身只占不到 1% 的 FLOPs，但每层都要做；在 memory-bound 的 Decode 里它和 FFN 一样是「带宽税」，且 FP16 溢出一旦发生就会让整层输出作废，所以必须做对。

**RMSNorm 反向公式（防伪追问要用）。** 记上游梯度 $g_i = \partial L / \partial y_i$，$y_i = \gamma_i x_i r$，$r = (m + \varepsilon)^{-1/2}$，$m = \frac{1}{D}\sum_j x_j^2$。因为 $\partial m/\partial x_k = 2x_k/D$、$\partial r/\partial m = -\frac{1}{2}(m+\varepsilon)^{-3/2} = -\frac{1}{2}r^3$，所以 $\partial r/\partial x_k = -r^3 x_k / D$。于是

$$
\frac{\partial L}{\partial x_k} = \sum_i g_i \gamma_i \frac{\partial (x_i r)}{\partial x_k}
= g_k \gamma_k r - \frac{r^3 x_k}{D}\sum_j g_j \gamma_j x_j.
$$

手算校验：$x=(3,4)$、$\gamma=(1,2)$、$g=(1,1)$、$\varepsilon=10^{-6}$、$r \approx 0.2828427$、$r^3 \approx 0.0226274$，$\sum_j g_j \gamma_j x_j = 3 + 8 = 11$：

- $k=0$：$1\cdot 1\cdot 0.2828427 - (0.0226274 \times 3 / 2)\times 11 = 0.2828427 - 0.3733521 = -0.0905094$；
- $k=1$：$1\cdot 2\cdot 0.2828427 - (0.0226274 \times 4 / 2)\times 11 = 0.5656854 - 0.4978028 = 0.0678826$。

用 PyTorch autograd 对 `block.rms_norm(x)` 做 `y.backward(ones)` 得到 `[-0.0905, 0.0679]`，与公式一致。理解这个公式能解释为什么参考实现不需要任何自定义 `autograd.Function`：所有操作都是可微的 PyTorch 算子，`x32 = x.to(float32)`、`pow`、`mean`、`rsqrt`、乘法与 `.to(dtype)` 都会自动进入计算图。

## 3. 维度推演

**输入输出契约（与 `meta.yaml` 的 `io_contract` 一致）：**

| 对象 | 形状 / 类型 | 约束 |
|---|---|---|
| `x` | `[B, S, D]`，`D = hidden_size`，dtype 为 `float32 / float16 / bfloat16` | 必须支持非连续（transpose 后）张量；$D$ 轴是归一化轴 |
| `y` | `[B, S, D]`，dtype 与 `x` **严格一致** | 混合精度输入不得返回 float32 |

**参数表（`nn.Linear` 的 `[out_features, in_features]` 布局，无 bias）：**

| 参数 | 形状 | $D=64,h=96$ | $D=48,h=80$ | $D=4096,h=11008$ |
|---|---|---|---|---|
| `weight`（RMSNorm 的 $\gamma$） | `[D]` | 64 | 48 | 4096 |
| `gate_proj.weight` | `[h, D]` | `[96, 64]` | `[80, 48]` | `[11008, 4096]` |
| `up_proj.weight` | `[h, D]` | `[96, 64]` | `[80, 48]` | `[11008, 4096]` |
| `down_proj.weight` | `[D, h]` | `[64, 96]` | `[48, 80]` | `[4096, 11008]` |
| 合计参数量 | $D + 3Dh$ | $64 + 18{,}432 = 18{,}496$ | $48 + 11{,}520 = 11{,}568$ | $4096 + 135{,}266{,}304 = 135{,}270{,}400$ |

**常规 shape 走查（$B=2, S=16, D=64, h=96$，`normal_aligned`）：**

| 中间张量 | 形状 | dtype | 说明 |
|---|---|---|---|
| `x` | `[2, 16, 64]` | 输入 dtype | 归一化沿最后一维 |
| `x32` | `[2, 16, 64]` | float32 | 提升后的副本 |
| `mean_square` | `[2, 16, 1]` | float32 | 沿 $D$ 求均值、`keepdim=True` |
| `inv_rms` | `[2, 16, 1]` | float32 | `rsqrt(mean_square + eps)` |
| `normed`（返回） | `[2, 16, 64]` | 输入 dtype | `(x32 * inv_rms * γ32).to(dtype)` |
| `gate` / `up` | `[2, 16, 96]` | 输入 dtype | 两个 `[96, 64]` 线性层 |
| `gate32` | `[2, 16, 96]` | float32 | SiLU 前提升 |
| `activated` | `[2, 16, 96]` | 输入 dtype | `(gate32 * sigmoid(gate32)).to(dtype)` |
| `hidden` | `[2, 16, 96]` | 输入 dtype | `activated * up`（逐元素） |
| `y` | `[2, 16, 64]` | 输入 dtype | `down_proj(hidden)` |

**质数 / 非对齐 shape 走查（`prime_shape`：$B=1, S=37, D=48, h=80$）**：所有中间张量把 $S$ 换成 37、$D=48$、$h=80$ 即可；`S=37` 不是 2 的幂，用来防止实现里出现「按 2 的幂补零/切片」之类依赖对齐的假设。`hidden=80` 也不是 128 的倍数，但题目显式传入了 `intermediate_size=80`，所以 `default_intermediate_size` 的对齐逻辑不参与该用例——注意 `test_suite.py` 的所有 `CASE_SPECS` 都显式传入了 `hidden`（96 或 80），**默认 $h$ 分支并未被用例矩阵覆盖**，但它是公开 API 的一部分（例如 `test_reference_preserves_input_dtype` 用 `(32, 64)` 也是显式传参），自己练习时要单独测 `RMSNormSwiGLUBlock(4096)` 应得到 `intermediate_size == 11008`。

**非连续张量走查（`noncontiguous_view`：$B=3, S=11, D=64$）**：测试里先造 `base = randn((3, 64, 11))`（形状 `[B, D, S]`，stride `(704, 11, 1)`），再 `base.transpose(1, 2)` 得到形状 `[3, 11, 64]`、stride `(704, 1, 11)` 的非连续视图；`make_inputs` 里再 `.detach().clone().requires_grad_(True)`，`clone` 默认保持步长，所以送进模型时 `x.is_contiguous()` 仍为 `False`（已实测确认）。参考实现里没有任何 `.view()`：`x.to(float32)`、`pow`、`mean`、`*`、`nn.Linear`（内部 matmul）都按逻辑形状和步长工作，天然支持非连续。**哪里需要 `.contiguous()`？** 只有当你用 `.view(...)` 重新解释内存布局时才需要——例如 `x.transpose(1,2).view(B, S, -1)` 会因非连续报错，必须 `.contiguous().view(...)` 或直接用 `.reshape(...)`（后者会按需拷贝）。本实现全程用逐元素算子与线性层，不需要也不应滥用 `.contiguous()`，否则会多一次显存拷贝。

**dtype 流（fp16/bf16 输入）**：归一化统计与归一化乘法在 fp32 → cast 回输入 dtype → `gate/up` 线性层在输入 dtype（权重经 `make_entry` 的 `.to(dtype)` 已经是 fp16/bf16）→ `gate` 提升 fp32 算 SiLU → cast 回输入 dtype → 与 `up` 逐元素乘 → `down_proj` 在输入 dtype → 输出 dtype。也就是说，**进入矩阵乘的激活始终是输入 dtype**，整个 block 的输出也是输入 dtype。

## 4. 参考实现逐段精讲

`reference.py` 共 66 行，分四块：默认 $h$ 推导、构造、`rms_norm`、`forward`。

**① `default_intermediate_size`（`reference.py:18-23`）。**

```python
hidden_size = int(hidden_size)
raw = int(round(hidden_size * 8.0 / 3.0))
align = 128 if hidden_size >= 512 else 8
return max(align, ((raw + align - 1) // align) * align)
```

先按 $8/3$ 规则取整，再按 `align` 向上取整；`hidden_size < 512` 时用 8 对齐（小模型/测试里维度小，避免 $h$ 被抬得过大），$\ge 512$ 时用 128 对齐（贴合 Tensor Core 与显存合并访存）。`max(align, ...)` 保证结果至少是 `align`，避免极小 `hidden_size` 时算出 0。

**② `__init__`（`reference.py:29-47`）。**

```python
self.hidden_size = int(hidden_size)
self.intermediate_size = int(
    intermediate_size if intermediate_size is not None else default_intermediate_size(hidden_size)
)
self.eps = float(eps)
if self.hidden_size <= 0 or self.intermediate_size <= 0:
    raise ValueError("hidden_size / intermediate_size must be positive")

self.weight = nn.Parameter(torch.ones(self.hidden_size))
self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
```

- 参数校验放在最前，拒绝非正维度。
- `weight` 是形状 `[D]` 的 `nn.Parameter`，初始化为全 1（RMSNorm 的标准初始化：初始等价于不做逐通道缩放）。注意测试里的 `init_module` 会把所有非零参数重新随机成 `1 + 0.15 * randn`（`weight`）或 `0.15 * randn`（矩阵），所以用例并不依赖「weight=1」；但 **0 参数会被保留**（`preserve_zeros=True`），这里没有零初始化参数。
- 三个线性层都 `bias=False`：`gate_proj` / `up_proj` 把 $D \to h$，`down_proj` 把 $h \to D$；`nn.Linear` 的权重布局是 `[out_features, in_features]`，前向算 $x W^T$。若误写成 `[in, out]` 并自己转置/乘法，维度可能对不上（$D \ne h$ 时报错），但在 $D=h$ 时会静默出错——所以务必用 `nn.Linear(in, out)` 或在手写 matmul 时写清 `x @ W.T`。

**③ `rms_norm`（`reference.py:49-56`）。**

```python
dtype = x.dtype
x32 = x.to(torch.float32)
mean_square = x32.pow(2).mean(dim=-1, keepdim=True)
inv_rms = torch.rsqrt(mean_square + self.eps)
normed = x32 * inv_rms * self.weight.to(torch.float32)
return normed.to(dtype)
```

逐行要点：① 先存 `dtype`，最后原样还原；② `x32 = x.to(torch.float32)` 把平方与归约都放进 fp32；③ `mean(dim=-1, keepdim=True)` 归一化最后一维 $D$，`keepdim` 让 `[B,S,D] → [B,S,1]` 以便广播；④ `rsqrt(mean_square + self.eps)` 是「先加 eps 再开方取倒数」的稳定写法，等价于 $1/\sqrt{m+\varepsilon}$，比 `1 / torch.sqrt(...)` 少一次除法；⑤ `x32 * inv_rms * self.weight.to(torch.float32)` 全程在 fp32 中做，**权重也提升到 fp32**，避免「fp16 结果 × fp32 权重」被类型提升成 fp32 后再隐式丢精度；⑥ `.to(dtype)` 把结果还原为输入 dtype，这是混合精度落点的关键。注意函数名带 `rms_norm` 且被 `forward` 调用两次？不——`forward` 只调用一次并把结果复用给 `gate` 与 `up`。这是很重要的性能点：`RMSNorm(x)` 只算一次，`gate`、`up` 共享同一个归一化结果；若分别调用两次会多算一遍归一化（多一次 $O(BSD)$ 读写）。

**④ `forward`（`reference.py:58-66`）。**

```python
normed = self.rms_norm(x)
dtype = normed.dtype
gate = self.gate_proj(normed)
up = self.up_proj(normed)
gate32 = gate.to(torch.float32)
activated = (gate32 * torch.sigmoid(gate32)).to(dtype)
hidden = activated * up
return self.down_proj(hidden)
```

- `normed` 已经是输入 dtype；`dtype = normed.dtype` 记录后续要还原的精度（与 `x.dtype` 相同）。
- `gate`、`up` 两次矩阵乘在同一 `normed` 上；`up` 不经过非线性，最后与 `activated` 逐元素相乘（门控）。
- 手写 SiLU：`gate32 * torch.sigmoid(gate32)`，先提升到 fp32 再算 `sigmoid` 与乘，然后 `.to(dtype)` 落回输入 dtype。为什么在 fp32 算 SiLU？`sigmoid` 在 fp16 下对大负值会截断到 0、对大正值到 1，中间精度也低；fp32 算完再 cast 可以减小误差，并且保证 `activated` 与 `up` 同 dtype 才能逐元素相乘（PyTorch 虽然允许 fp16×fp32 类型提升，但结果会变 fp32，破坏后续 dtype 契约）。
- `hidden = activated * up` 在输入 dtype 中完成，`down_proj` 在输入 dtype 中做矩阵乘，返回输入 dtype。
- **没有残差连接**：starter 明确「无残差，输出维度 = 输入维度」，`y` 就是 FFN 输出，不要自作主张加 `x`。

**不变量 / 检查点：**

1. **dtype 契约**：`y.dtype == x.dtype` 且 `y.shape == x.shape`；fp16/bf16 输入不得返回 fp32。`post_check` 用 `post_check` 严格检查这两点；pytest `test_reference_preserves_input_dtype` 覆盖三种 dtype。
2. **零输入安全**：`x = 0` 时 `mean_square = 0`，`inv_rms = eps^{-1/2}` 有限，`y = 0`；`test_zero_input_returns_zero` 与 `degenerate_zero_input` 覆盖。若把 `eps` 写到 `sqrt` 外面或漏加，零输入会得到 `Inf/NaN`。
3. **归一化语义**：`rms_norm` 的输出（在权重为 1 时）满足 $\operatorname{RMS}(y)^2 = m/(m+\varepsilon) \approx 1$；`test_rmsnorm_matches_manual_math` 用 `x / sqrt(mean(x²)+eps) * weight` 逐元素比对 `rms_norm`。`weight` 为任意数时满足 `y / weight == x / sqrt(mean(x²)+eps)`。
4. **非连续一致性**：`block(x)` 与 `block(x.contiguous())` 数值一致（`test_noncontiguous_input_matches_contiguous`，rtol 1e-6）；实现不得依赖 `.view()`。
5. **数值有限性**：`fp16 + 1e3` 激活时 `rms_norm(x)` 与 `block(x)` 全部有限（`test_fp16_large_activation_does_not_overflow`）；`1e3` 平方在 fp32 中不溢出。
6. **梯度可达**：`loss = (block(x)**2).sum(); loss.backward()` 后 `x.grad` 与四个参数（`weight`、`gate_proj.weight`、`up_proj.weight`、`down_proj.weight`）的梯度都非 `None` 且有限（`test_gradients_reach_all_parameters`）。若在实现里用了 `torch.no_grad()` 或 `.detach()` 会断图；本题 `requires_grad=True`，**不要**加 `no_grad`。

## 5. 静默 Bug 复盘

| 变体 | 根因 | 触发条件 | 被哪个 case 抓到 | 判定 | 修复方式 |
|---|---|---|---|---|---|
| `buggy_1.py` | `rms_norm` 直接用输入 dtype 计算 `x.pow(2).mean(-1)`；FP16 下 $\lvert x\rvert\ge256$ 平方溢出为 `Inf`，`rsqrt(Inf)=0`，整行归一化结果清零 | 输入为 float16 且激活幅度大（如 `scale=1e3`）；fp32 输入或小幅度 fp16 完全正常 | `degenerate_fp16_extreme`（$B=2,S=7,D=64$，fp16，`scale=1e3`） | `NUMERICAL_FAIL`（Gate 3）：`max_abs_diff ≈ 5.21`，远超 `rtol=2e-2, atol=5e-3` | 在 `rms_norm` 开头 `x32 = x.to(torch.float32)`，平方/均值/rsqrt/权重乘全在 fp32 中做，最后 `.to(dtype)` |
| `buggy_2.py` | `rms_norm` 与 SiLU 均正确，但 `forward` 末尾 `return out.to(torch.float32)`，破坏「输出 dtype == 输入 dtype」 | 输入为 float16 或 bfloat16；fp32 输入下 `out` 本就是 fp32，行为与参考实现逐位一致 | `degenerate_fp16_extreme`（fp16 输入） | `SHAPE_ERROR`（Gate 2）：结构比较期望 `(2,7,64) torch.float16`，实际 `(2,7,64) torch.float32`；`post_check` 的 dtype 断言也会给出 `stage=shape` | 去掉末尾 `.to(torch.float32)`，直接 `return out`（或 `return out.to(dtype)`） |

**为什么它们是「静默」的。**

- `buggy_1`：所有 FP32 用例（`normal_aligned`、`prime_shape`、`degenerate_zero_input`、`noncontiguous_view`）与「正常幅度」的 FP16 输入都能通过，且没有异常、没有 NaN 检查告警；只有在低精度且大激活时，$x^2$ 溢出、`rsqrt(Inf)=0`、输出变成全 0（或部分通道被清零）。真实模型里激活幅度偶尔会冲到几百（尤其是训练初期、异常样本、或未做归一化前的残差流），一旦发生，这一层的 FFN 输出直接塌缩，loss 可能突然异常或生成质量骤降，却很难从「某个具体张量」定位。`buggy_1` 的 `rms_norm` 还顺手写成了 `x * inv_rms * self.weight`（全在 fp16 中），即使没有溢出，权重乘法也在低精度中做，误差更大。
- `buggy_2`：FP32 输入下 `out` 本来就是 float32，`.to(torch.float32)` 是 no-op，所以所有 FP32 用例（包括梯度检查）全部通过；一旦输入是 fp16/bf16，数值可能完全正确，但返回 dtype 变成 float32。在真实推理框架里，这会让激活常驻 fp32：显存翻倍、后续 fused kernel 出现 dtype mismatch 或隐式回退到慢路径；在训练里则可能让 `autocast` 的区域被意外扩大。它不抛异常，只有严格的 dtype 契约检查（或性能/显存回归）才能发现。

**修复的 diff 级说明。**

- `buggy_1`：

```python
def rms_norm(self, x):
    dtype = x.dtype
    x32 = x.to(torch.float32)
    mean_square = x32.pow(2).mean(dim=-1, keepdim=True)
    inv_rms = torch.rsqrt(mean_square + self.eps)
    normed = x32 * inv_rms * self.weight.to(torch.float32)
    return normed.to(dtype)
```

- `buggy_2`：

```python
out = self.down_proj(hidden)
return out          # 删除 out.to(torch.float32)
```

**测试套件如何抓住它们。** `CASE_SPECS` 的 `degenerate_fp16_extreme` 同时命中两个变体：对 `buggy_1` 是前向数值超差（Gate 3），对 `buggy_2` 是 dtype 结构不匹配（Gate 2，因为 `compare_outputs` 在结构/dtype 阶段就返回 `stage=shape`）。pytest 里的 `test_fp16_large_activation_does_not_overflow` 直接构造 `torch.full((1,4,64), 1000.0, dtype=torch.float16)` 并检查 `rms_norm` 与 `block` 输出有限，用参考实现跑会过、用 `buggy_1` 会挂；`test_reference_preserves_input_dtype` 检查三种 dtype 的输出 dtype；`test_noncontiguous_input_matches_contiguous` 检查非连续；`test_gradients_reach_all_parameters` 检查反向；`test_manual_silu_identity` 用独立 oracle `x / (1 + exp(-x))` 验证 `x * sigmoid(x)` 的等价性（真正禁用 `F.silu` 由 Gate 1 的 AST 检查 + `banned_calls` 负责）。

## 6. 面试防伪追问

### 追问 1（meta）：为什么 LLaMA / Qwen 系列把 FFN 中间维度从 $4d$ 调整为约 $8/3 d$（并对齐到 128/256 的倍数）？参数量与算力如何配平？

**回答。** SwiGLU 有三组投影（gate / up / down），传统 GELU-FFN 只有两组（up / down）。若仍取 $h = 4d$，参数量会从 $2 \cdot d \cdot 4d = 8d^2$ 变成 $3 \cdot d \cdot 4d = 12d^2$，多 50%。为了保持参数量与 MLP FLOPs 基本不变，需要 $3dh \approx 8d^2$，即 $h \approx (8/3)d$。同时 GPU 的 Tensor Core / 向量化访存要求维度对齐到 128 或 256 的倍数，因此向上取整。**需要纠正 meta 的一处归属**：meta 的 `defense_qa` 说「Qwen 系列多取 h=11008 或 14336」并不准确——11008 是 LLaMA-2 7B（$d=4096$，$h/d=2.6875$），14336 是 LLaMA-3 8B（$d=4096$，$h/d=3.5$）；Qwen2 / Qwen2.5-7B 的实际配置是 $d=3584$、$h=18944$（$h/d \approx 5.29$），远大于 $8/3$。这说明 $8/3$ 只是「等参数量」的起点，实际选型还会按模型容量、训练 token 数、推理算力预算调整（Qwen 选择更大的 FFN 宽度换取容量）。按本题的 `default_intermediate_size` 规则，$d=4096 \to 11008$、$d=3584 \to 9600$，这是教学用的简化规则。

**数字核算。** $d=4096$：

- 原 GELU-FFN：$2 \cdot d \cdot 4d = 2 \times 4096 \times 16384 = 134{,}217{,}728 \approx 134.2\,M$ 参数；
- SwiGLU 取 $h=11008$：$3 \times 4096 \times 11008 = 135{,}266{,}304 \approx 135.3\,M$ 参数；差 $135.27 - 134.22 = 1.05\,M$，占比 $0.78\%$，几乎持平（$<1\%$）；
- 每 token 前向 FLOPs 同为 $\approx 2 \times$ 参数量：SwiGLU $270.5\,MFLOPs$、GELU-FFN $268.4\,MFLOPs$；
- 对齐：$11008 = 86 \times 128$，$14336 = 112 \times 128$，$18944 = 148 \times 128$（都是 128 的倍数）。
- 附带一个可核对的推论：$d=4096$ 时 $8/3 d = 10922.67$，向上对齐到 128 得 11008，而不是 10923——对齐会带来约 0.8% 的参数增量，这就是题目默认规则的由来。

### 追问 2（meta）：为什么 RMSNorm 要去掉 LayerNorm 中的均值中心化？省下了什么？对训练稳定性有影响吗？

**回答。** LayerNorm 做 $(x-\mu)/\sigma$，需要先做一次全通道均值归约，再做一次方差归约（两次 reduce + 两次 elementwise pass），最后还要广播减均值；RMSNorm 只做一次平方均值归约，直接除以 $\operatorname{RMS}(x)$ 而不减均值，少了一次全通道 reduction 和一次广播减法。在 FP16/BF16 加速器上这让 kernel 更短、寄存器压力更低，且计算平方和可以在一次读入中完成（单 pass 归约），而 LayerNorm 若不用 Welford 之类的单 pass 算法就需要两次读 $x$。关于稳定性：Transformer 的激活分布近似零均值，且注意力/FFN 的线性层权重可以吸收平移自由度，去掉中心化在大量实验里几乎不影响收敛；RMSNorm 原论文报告在多项任务上训练速度与最终效果与 LayerNorm 相当甚至更好。需要注意 RMSNorm 不再是平移不变的（$x \to x + c$ 会改变 RMS），它只做尺度归一化；在 Pre-Norm 残差流里这通常不是问题。meta 里提到的「实测可省 10~30% norm 延迟」是经验区间，具体取决于是否融合、输入 dtype 与硬件；真正确定的收益是少一次 reduction 与其带来的同步/带宽。

**数字核算。** 以单 token、$D=4096$、FP16 为例：一行激活 $= 4096 \times 2\,B = 8\,KB$。LayerNorm 至少要把这行读两遍（一次求均值、一次求方差；除非用单 pass Welford，但寄存器/指令开销更高），RMSNorm 只需一次读入求平方和。若 RMSNorm 与后续线性层不做融合，它本身是 memory-bound：读 $8\,KB$、写 $8\,KB$，共 $16\,KB$；在 H100 3.35 TB/s 下单行理论约 $16\,KB / 3.35\,TB/s \approx 4.8\,ns$；而一个 $D=4096,h=11008$ 的 FFN 在 Decode 要读 270.5 MB 权重、约 80.8 µs。可见 RMSNorm 单看占比很小，但每层都要做、且不能出错（一次 FP16 溢出就可能让整层输出清零），所以「省掉一次 reduction」主要价值在 kernel 延迟与寄存器压力，而不是总 FLOPs。

### 追问 3（meta）：混合精度训练中，RMSNorm 的平方和在 FP16、BF16 下分别会怎样？工程上标准的做法是什么？

**回答。** FP16 的指数范围约 $[-65504, 65504]$，$|x| > 256$ 时 $x^2$ 就溢出为 `Inf`；BF16 的指数范围与 FP32 相同（8 bit 指数，最大约 $3.39\times 10^{38}$），不会因为平方溢出，但 BF16 只有 7 bit 尾数（机器精度 $2^{-8}\approx 3.9\times10^{-3}$），直接累加 $D$ 个平方项会损失精度（相对误差随累加项数增长，最坏 $O(D\varepsilon)$，随机误差约 $O(\sqrt{D}\varepsilon)$）。工业标准做法：无论输入是 FP16 还是 BF16，先把 $x$ 转成 float32 计算 $m$ 与 $r=\operatorname{rsqrt}(m+\varepsilon)$，做归一化与权重乘法，再 cast 回原 dtype 参与后续 matmul；这样既不会溢出，也不会拖慢 Tensor Core 的矩阵乘。PyTorch 的 `autocast` 通常也会把 norm 类算子放进 fp32；vLLM / TensorRT-LLM 的融合 RMSNorm kernel 内部同样用 fp32 累加统计量。$\varepsilon$ 也应加在 fp32 的 $m$ 上，不要在 fp16 中加。

**数字核算。** ① FP16：$x=300$，$x^2 = 90000 > 65504 \Rightarrow \text{Inf}$；$x=255$ 时 $x^2 = 65025 \le 65504$ 仍有限，所以临界点在 $\sqrt{65504} \approx 255.94$；meta 的「$|x|\ge256$」正确。② BF16：$x=10^3$，$x^2=10^6$ 完全在范围内；但若把 $D=4096$ 个约 $10^6$ 的平方项在 bf16 中累加，终值约 $4.1\times 10^9$，而相邻可表示值的间距约为 $4.1\times10^9 \times 2^{-7} \approx 3.2\times 10^7$，累加早期的小项会被吞掉，相对误差可达 $10^{-3}\sim10^{-2}$ 量级；fp32 的相对精度是 $2^{-24}\approx 6\times10^{-8}$，可忽略。③ 为什么「先 cast 回 fp16 再乘 fp32 权重」也危险：PyTorch 的类型提升会把 `fp16_normed * fp32_weight` 变成 fp32，于是 `gate_proj` 收到 fp32 激活，线性层权重却是 fp16（若没同步提升）会直接 dtype mismatch，或触发隐式转换把激活再转回 fp16；参考实现选择「在 fp32 中乘完权重再统一 cast 一次」，避免中间出现混合 dtype 的意外提升。

### 进阶追问（meta 之外）：RMSNorm 的反向传播怎么推？为什么参考实现不需要自定义 `autograd.Function` 也能通过梯度检查？

**回答。** 记 $y_i = \gamma_i x_i r$、$r = (m+\varepsilon)^{-1/2}$、$m = \frac{1}{D}\sum_j x_j^2$，上游梯度 $g_i = \partial L/\partial y_i$。由 $\partial m/\partial x_k = 2x_k/D$、$\partial r/\partial m = -\frac{1}{2}r^3$ 得 $\partial r/\partial x_k = -r^3 x_k/D$，因此

$$
\frac{\partial L}{\partial x_k} = g_k \gamma_k r - \frac{r^3 x_k}{D}\sum_j g_j \gamma_j x_j.
$$

第一项是「直接路径」（$y_k$ 对 $x_k$ 的偏导 $\gamma_k r$），第二项是「经由 RMS 的耦合路径」，它把所有通道的梯度通过 $\sum_j g_j\gamma_j x_j$ 耦合在一起。参考实现全部由 PyTorch 基础算子组成：`x.to(float32)`、`pow`、`mean`、`rsqrt`、逐元素乘、`Linear`、`sigmoid`，每个算子的反向都已实现且可微，cast 操作的反向是反向 cast，所以 autograd 自动建图并得到与公式一致的梯度。数值校验：$x=(3,4)$、$\gamma=(1,2)$、$g=(1,1)$、$\varepsilon=10^{-6}$：$r=0.2828427$、$r^3=0.0226274$、$\sum_j g_j\gamma_j x_j=11$；$k=0$ 得 $-0.0905094$，$k=1$ 得 $0.0678826$；与 autograd 结果 `[-0.0905, 0.0679]` 一致。实际优化时若要把 RMSNorm 写成一个融合 kernel，才需要手写这个反向（或者用 `torch.autograd.Function` + 保存 $r$ 与 $x$）；`SwiGLU` 的反向同理，只是链式法则穿过 $\operatorname{SiLU}(g)\odot u$ 与三个线性层，注意 `gate` 分支同时出现在 SiLU 与其导数里，`up` 分支只走乘法。

## 7. 常见误区与边界清单

1. **低精度统计量的两个坑**：FP16 下直接 `x.pow(2).mean(-1)`，$|x|\ge 256$ 时平方溢出 `Inf`、`rsqrt(Inf)=0`、整行清零（`buggy_1`），错误现象是「fp32 正常、fp16 小幅度正常、fp16 大幅度输出趋近 0」；BF16 不会平方溢出（8 bit 指数），但 7 bit 尾数累加会丢精度，仍应统一在 fp32 中算统计量。正确写法：先 `x32 = x.to(torch.float32)` 再统计、再乘权重、最后 `.to(dtype)`。`degenerate_fp16_extreme`（`scale=1e3`）覆盖 FP16；bf16 只由 `test_reference_preserves_input_dtype` 检查 dtype，建议自己补一个 bf16 大激活检查。
3. **输出 dtype 未还原**：`forward` 最后返回 fp32（`buggy_2`），或中间量提前变 fp32 后一路带下去。错误现象：fp32 输入完全正常，fp16/bf16 输入 dtype 契约失败（`SHAPE_ERROR`）、显存翻倍或下游 kernel mismatch。正确写法：进入矩阵乘的激活必须落回输入 dtype，最终输出也必须是输入 dtype。
4. **权重乘法顺序与混合 dtype**：若写成 `(x * inv_rms).to(dtype) * self.weight`（weight 仍是 fp32 参数），类型提升会把结果变 fp32，之后 `gate_proj` 收到 fp32 激活；参考实现把 weight 也 `.to(torch.float32)` 后在 fp32 中一次乘完、再统一 cast。注意 `make_entry` 对非 fp32 输入会调用 `block.to(dtype=dtype)`，把参数也迁到输入精度；`self.weight.to(torch.float32)` 在参数为 fp16 时是可微的 cast。
5. **非连续输入依赖 `.view()`**：`x` 可能是 `[B,D,S].transpose(1,2)` 的视图（stride `(D*S, 1, S)`）；`x.transpose(...).view(...)` 会报错。参考实现不用 `.view()`，用逐元素算子 + `nn.Linear`；若必须重排，用 `.reshape()` 或先 `.contiguous()`。`noncontiguous_view` 覆盖。
6. **`eps` 位置写错**：`torch.rsqrt(mean_square) + eps` 或 `x / (torch.sqrt(mean_square) + eps)` 都不是标准 RMSNorm；前者在零输入时 `rsqrt(0)=Inf`，`0*Inf=NaN`，在 `degenerate_zero_input` 直接失败；后者对很小的 $m$ 会给出完全不同的缩放。正确：`rsqrt(mean_square + eps)`。
7. **全 0 输入**：`x=0` 时 $m=0$、$r=\varepsilon^{-1/2}$ 有限、$y=0$；参考实现与 `degenerate_zero_input` 都要求输出全 0 且有限。不要因为「除以 RMS」就担心零输入会 NaN——前提是 `eps` 位置正确且在 fp32 中算。
8. **SiLU 用 `x / (1 + exp(-x))` 直接写**：对很大的负 $x$，`exp(-x)` 在 fp32 中会溢出为 `Inf`（例如 $x=-100$，$e^{100}\approx 2.7\times10^{43} > 3.4\times10^{38}$），得到 `-100/Inf = -0.0`，虽然结果近似正确但会产生 `Inf` 中间量；`x * torch.sigmoid(x)` 由 `sigmoid` 内部稳定实现，且是题目要求的手写形式。注意 `F.silu` 被禁用。
9. **结构契约与默认 `intermediate_size`**：本题三个线性层都 `bias=False`、无残差、输出与输入同维；`nn.Linear(in, out)` 的权重是 `[out, in]`，不要手工建 `[in, out]` 再忘记转置（$D=h$ 时会静默算错），`state_dict` 的键名 `weight`、`gate_proj.weight`、`up_proj.weight`、`down_proj.weight` 要与加载逻辑一致。默认 `h` 的规则是 `hidden_size < 512` 用 8 对齐、`>= 512` 用 128 对齐：`D=4096 → 11008`，`D=3584 → 9600`，`D=64 → 176`；本题 `CASE_SPECS` 都显式传 `hidden`（96/80），默认分支没有被用例矩阵覆盖，别因此忽略它；同时不要假设测试里 `weight=1`——`init_module` 会把权重随机化为约 $1+0.15\mathcal{N}(0,1)$。
10. **梯度断图与 fp16 下的 SiLU**：`requires_grad=True` 的题目里若在 `rms_norm` 或 `forward` 中包了 `torch.no_grad()`、用了 `.detach()` 或把参数转成 numpy，`Gate 3` 会报 `GRAD_FAIL`（梯度缺失/为 None）；参考实现没有 `no_grad`，所有参数都通过可微算子。另外 `gate32` 必须提升到 fp32 后算 `sigmoid` 与乘法、再 cast 回 dtype：若全程 fp16，`sigmoid` 中间精度更差，且 `activated` 若留在 fp32 会与 `up` 产生混合 dtype 张量；门控乘 `activated * up` 应在同一输入 dtype 中进行。

## 8. 延伸与关联

- **关联题目**：**T4-03（Triton 融合 RMSNorm 前向）**——把本题的 `rms_norm` 写成单 kernel，理解 fp32 统计量与向量化；**T4-01（Triton 融合 SwiGLU）**——把 `SiLU(gate) * up` 融成一个 kernel，对应本题 `forward` 的中间部分；**T1-03（Causal GQA）**——把 RMSNorm 与注意力组合成完整 Transformer 层（Pre-Norm）；**T2-02（LoRA 线性层）**——LoRA 作用在 `gate/up/down` 这类无 bias 线性层上；**T1-06（多模态 Gated Cross-Attention）**——门控分支（tanh gate）与 SwiGLU 的 gate 思想同源；**T3-02 / T3-03（量化）**——混合精度落点与 dtype 契约在量化线性层里同样关键。
- **论文 / 文档 / 源码**：Zhang & Sennrich，*Root Mean Square Layer Normalization*（NeurIPS 2019）；Shazeer，*GLU Variants Improve Transformer*（2020，SwiGLU 的提出）；Touvron 等，*LLaMA: Open and Efficient Foundation Language Models*（2023）与 *LLaMA 2*（2023，$d=4096, h=11008$）；Chowdhery 等，*PaLM: Scaling Language Modeling with Pathways*（2022，RMSNorm + SwiGLU）；Qwen2 / Qwen2.5 技术报告（RMSNorm + SwiGLU 配置）；vLLM 与 TensorRT-LLM 的 fused RMSNorm / SiLU-mul kernel 文档；Triton 官方教程 *05-layer-norm*（fused LayerNorm/RMSNorm 示例）。
- **下一题怎么学**：合上讲义先手写 `RMSNormSwiGLUBlock`，用「$x=(3,4)$ 手算例子」逐个中间量核对到小数点后 4 位；再自己构造 `torch.full((2,4,64), 1000.0, dtype=torch.float16)` 验证不溢出、用 `base.transpose(1,2)` 验证非连续、用 `loss.backward()` 验证梯度。之后去做 **T1-03**，把本块与注意力拼成一层；或者直接挑战 **T4-03 / T4-01**，把 fp32 统计量与手写 SiLU 变成 Triton kernel——你会看到本题的每一行 dtype 处理在 kernel 里对应哪一步。

## 9. 自测题

**Q1（数值核算）** $D=2$、$h=2$、$\varepsilon=10^{-6}$，$x=(3,4)$，`weight`（γ）$=(1,2)$，`gate_proj = up_proj = down_proj = I`（单位阵）。求 `rms_norm(x)` 的结果与最终输出 `y`（保留 4 位小数）。

**Q2（找错题）** 某实现写成：

```python
def rms_norm(self, x):
    mean_square = x.pow(2).mean(dim=-1, keepdim=True)
    inv_rms = (torch.rsqrt(mean_square) + self.eps).to(x.dtype)
    return x * inv_rms * self.weight
```

问：对全 0 输入（float32）会发生什么？对 float16 输入 $x=[[300.0, 1.0]]$（weight 全 1）会得到什么？正确结果是什么？请指出两处错误并修复。

**Q3（数值核算）** $D=4096$、$h=11008$、FP16。求：三个线性层的总参数量与权重字节数；Decode（$B\cdot S=1$）每 token 前向 FLOPs 与算术强度；在 H100 SXM（3.35 TB/s、FP16 稠密 989 TFLOPS）上的理论 Decode 时间下限；Prefill $S=4096$ 的 FLOPs 与理论时间下限。

**Q4（设计取舍）** 为什么归一化统计量、权重乘法、SiLU 都要在 float32 中算，却又要「算完立刻 cast 回输入 dtype」？如果为了省事把整个 `forward` 都留在 float32，会发生什么？反之如果全程 float16 又会怎样？

<details>
<summary>参考答案与解析</summary>

**Q1.** $m=(9+16)/2=12.5$；$r=\operatorname{rsqrt}(12.5+10^{-6})\approx 0.2828427$；$x\cdot r = (0.8485281, 1.1313709)$；乘 $\gamma=(1,2)$ 得 `rms_norm(x)` $=(0.8485281, 2.2627416)$。单位阵投影：$g=u=n$；$\operatorname{SiLU}(0.8485281)=0.8485281\times 0.7002583 \approx 0.5941888$，$\operatorname{SiLU}(2.2627416)=2.2627416 \times 0.9057440 \approx 2.0494645$；$h = \operatorname{SiLU}(g)\odot u = (0.5941888\times0.8485281,\; 2.0494645\times2.2627416) = (0.5041859, 4.6374083)$；`down_proj=I` 故 $y=(0.5042, 4.6374)$（4 位小数）。

**Q2.** 两处错误：① `eps` 加在 `rsqrt` 外面（`rsqrt(m) + eps`），标准应为 `rsqrt(m + eps)`；② 全程没有提升到 float32，`x.pow(2)` 与 `inv_rms` 都在输入 dtype 中算（且 `inv_rms` 还被 cast 回 `x.dtype`）。对全 0 输入：`mean_square = 0`，`rsqrt(0) = Inf`，`+ eps` 仍为 `Inf`，cast 后 `Inf`；`x * inv_rms = 0 * Inf = NaN`，再乘 weight 仍为 `NaN`——正确实现应输出全 0。对 fp16 的 $x=[[300,1]]$：`x.pow(2)` 在 fp16 中为 `[Inf, 1]`，均值为 `Inf`，`rsqrt(Inf)=0`，`+eps=1e-6` 转 fp16 约为 $1.013\times10^{-6}$，输出约 `[3.0e-4, 1.0e-6]`（几乎全 0）——正确实现（fp32 统计后再 cast 回 fp16）输出约 `[1.4141, 0.0047]`（fp32 精确值为 `[1.4142, 0.004714]`）。修复：`x32 = x.to(torch.float32); m = x32.pow(2).mean(-1, keepdim=True); inv_rms = torch.rsqrt(m + self.eps); return (x32 * inv_rms * self.weight.to(torch.float32)).to(x.dtype)`。

**Q3.** 参数量 $= 3 \times 4096 \times 11008 = 135{,}266{,}304$（再加 RMSNorm 的 4096，合计 135,270,400）；权重字节 $= 135{,}266{,}304 \times 2\,B = 270{,}532{,}608\,B \approx 270.5\,MB$。Decode FLOPs $= 2 \times 3 \times 4096 \times 11008 \approx 270.5\,MFLOPs$；算术强度 $= 270.5\,MFLOPs / 270.5\,MB = 1$ FLOP/byte（meta 写的 2 FLOP/byte 应按 FP16 权重口径修正为 1）。H100 理论 Decode 下限 $= 270.5\,MB / 3.35\,TB/s \approx 80.8\,\mu s$（meta 的 0.08 ms）。Prefill $S=4096$：FLOPs $= 4096 \times 270.5\,MFLOPs \approx 1.108\,TFLOPs$；按 989 TFLOPS 的理论时间下限 $= 1.108/989 \approx 1.12\,ms$（实际会因 MFU < 100% 更高）。结论：Decode 是 memory-bound，Prefill 是 compute-bound；拐点对应 $B\cdot S \approx 295$（H100 FP16 稠密口径）。

**Q4.** 在 float32 中算的原因：① 统计量（平方和、均值、rsqrt）需要大动态范围与高精度，避免 fp16 平方溢出（$|x|\ge256$）与 bf16 尾数不足导致的累加误差；② `eps=1e-6` 在 fp16 中只有约 1.3% 相对精度，且大 $m$ 时会被吞掉；③ SiLU 的 `sigmoid` 在 fp16 中中间精度差，先 fp32 再 cast 可减小误差。算完 cast 回输入 dtype 的原因：① 进入 `gate/up/down` 矩阵乘的激活必须是输入 dtype，才能走 Tensor Core 的 fp16/bf16 路径，否则会回退到 fp32 慢路径或 dtype mismatch；② 激活长期以 fp32 存放会让显存/带宽需求翻倍（$B \cdot S \cdot D$ 的激活与中间量）；③ 与下游 kernel 的 dtype 契约一致（本题 `y.dtype == x.dtype`）。如果整个 `forward` 都留在 float32：数值上安全，但 fp16/bf16 输入会返回 fp32，破坏 dtype 契约（Gate 2 `SHAPE_ERROR`），在真实模型里显存翻倍、Tensor Core 无法发挥、下游 fused kernel 报错。如果全程 float16：大激活直接溢出（`buggy_1`）、统计与 SiLU 精度不足、输出质量下降；BF16 虽不溢出但累加误差大。因此正确策略是「统计与非线性在 fp32，进入矩阵乘与输出落回输入 dtype」。

</details>
