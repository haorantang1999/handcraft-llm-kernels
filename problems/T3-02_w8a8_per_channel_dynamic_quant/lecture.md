# T3-02 · W8A8 对称 Per-Channel 权重量化与 Per-Token 激活量化线性层 · 教学讲义

> 难度 Medium ｜ 限时 25 min ｜ 标签：quantization / w8a8 / per-channel / per-token / int32 / sqnr ｜ 场景：把线性层 $Y=XW^\top$ 改写成"int8 量化 + int32 整数矩阵乘 + 外积 scale 反量化"，并用 SQNR 量化相对 FP32 基准的精度损失。

> 阅读建议：先自己写出量化/反量化公式与 `scale` 的 shape，再手写 `w8a8_quantized_matmul`；重点检查"权重量化轴是 N 还是 K"、"整数矩阵乘有没有提升到 int32"、"全 0 行有没有 eps 保护"。

## 0. 学习目标

学完本讲义后，你应当能够独立做到：

1. 写出对称 int8 量化（$qmax=127$、无 zero-point）的公式，解释权重量化为什么沿输出通道 N 轴（`[N,1]`）、激活为什么沿 token（`[B,S,1]`），以及尺度写反时为什么只能退回 fp32 反量化。
2. 独立核算一手小矩阵的 scale、量化整数、int32 累加、反量化输出与误差，并解释 `round-half-to-even`、`clamp(-127,127)` 与 `clamp_min(eps)` 的作用。
3. 说明整数矩阵乘必须提升到 int32 的原因与安全余量（$K=4096$ 时最坏累加 $6.6\times10^7$，int32 余量约 32 倍），并会计算 SQNR（dB）与全 0 输入的 0 dB 约定。
4. 识别两类静默 bug（int8 直接累加回绕、权重按 K 轴量化），并解释它们为什么"不报错、不产生 NaN"却让结果系统性错误。

## 1. 题目在考什么

**考点定位。** W8A8 是 LLM 推理量化的基础形态（8-bit 权重 + 8-bit 激活）。面试官爱问，因为它把量化里最容易写错的几件事放在一起：**量化轴**（per-channel 还是 per-tensor、沿 N 还是沿 K）、**对称量化与 zero-point**、**int8 累加必须升 int32**、**scale 的广播与反量化顺序**、以及**怎么衡量误差（SQNR 与逐元素比对）**。更关键的是：这些错误几乎都不抛异常——int8 溢出会静默回绕，量化轴写错会静默掉精度，只有靠数值比对才能发现。

**与真实系统的对应。**

- **TensorRT-LLM**：支持 INT8 W8A8（权重量化 per-channel、激活 per-tensor/per-token 动态量化，常配合 SmoothQuant 处理激活离群值）；其 int8 GEMM 用 tensor core 的 INT8 指令（int8 输入、int32 累加）。
- **vLLM / SGLang**：提供多种量化后端（INT8/FP8 等，含 W8A8 路径）；在 decode 阶段 W8A8 的收益主要来自权重与激活带宽减半。
- **SmoothQuant**（Xiao et al., 2023）：通过等价数学变换把激活离群通道的量化难度迁移到权重，是 W8A8 能落地大模型的关键前置技术。
- **cuBLASLt / Cutlass INT8 GEMM**、**PyTorch `torch.ao.quantization` / torchao**：整数矩阵乘与 scale 融合的工程实现；本题禁止 `torch.quantize_per_tensor` / `torch.quantize_per_channel` / `bitsandbytes`，要求手写量化与反量化。

**在 24 题体系中的位置。** 前置题：`T1-01`（RMSNorm/SwiGLU，激活统计特性来源）、`T2-02`（LoRA 与 QLoRA，理解"低秩增量 vs 低比特量化"两种参数压缩路线）。后续/关联题：`T3-03`（W4A16 group-wise 量化与 uint8 双 Int4 位打包，把 8-bit 推广到 4-bit 与 group scale）、`T4-04`（Triton W4A16 在线解包 GEMV，量化权重推理的 kernel 落地）、`T3-01`（FlashAttention，另一个 roofline 主题）、`T4-01/T4-02`（Triton 融合算子）。`T3-02` 是"量化数学"的入口，`T3-03/T4-04` 是它的 4-bit 与 kernel 延伸。

## 2. 数学推导

### 2.1 对称线性量化

对称量化没有 zero-point，零点固定在 0；对 int8 取 $q_{\max}=127$（不用 $-128$）。对张量 $V$ 的某个**量化组**（沿归约轴独立统计的一组元素），记该组绝对值最大值为 $a=\max\lvert v\rvert$，定义

$$s=\max\left(\frac{a}{127},\;\epsilon\right),\qquad q=\operatorname{clamp}\big(\operatorname{round}(v/s),\;-127,\;127\big)\in\mathbb{Z},$$

反量化为 $\hat v=s\cdot q$。为什么取 $q_{\max}=127$：`scale = amax/127` 保证 $|v|/s\le127$，量化值落在 $[-127,127]$ 的对称区间内；$-128$ 不参与，避免正负不对称带来的零点偏移，也让整数矩阵乘省掉 zero-point 修正项（若 activation 与 weight 都对称，$Y=\sum (s_x q_x)(s_w q_w)=s_x s_w\sum q_x q_w$，无需额外加减项）。

**误差来源。** 对一个均匀分布在 $[-a,a]$ 的量化组，步长 $s=a/127$，舍入误差近似均匀分布在 $[-s/2,s/2]$，RMS 误差 $s/\sqrt{12}$，最大误差 $s/2$。因此量化误差上限由该组的 `amax` 决定；**量化组越细（组内元素越少、越同质），有效精度越高**——这正是 per-channel / per-token 优于 per-tensor 的原因。

**用 $-\infty$ 之外的细节**：$\epsilon=10^{-8}$ 处理全 0 行/全 0 token：$a=0$ 时 $s=\epsilon$，$v/s=0$，$q=0$，不会出现 $0/0=\text{NaN}$；反量化仍是 0。若没有 eps，$0/0$ 会得到 `NaN`，并污染整条矩阵乘链。

### 2.2 量化轴：为什么权重按输出通道 N、激活按 token

矩阵乘是

$$Y[b,s,n]=\sum_{k=1}^{K}X[b,s,k]\,W[n,k].$$

若把权重按输出通道 $n$ 分组（per-output-channel），每组有独立 $s_w[n]$；把激活按 token $(b,s)$ 分组（per-token），每组有独立 $s_x[b,s]$。于是

$$Y[b,s,n]=s_x[b,s]\,s_w[n]\sum_{k=1}^{K}q_x[b,s,k]\,q_w[n,k].$$

**关键约束**：反量化时 $s_x[b,s]$ 与 $s_w[n]$ 必须能**提到求和号外**，而这要求同一个输出元素 $Y[b,s,n]$ 的 $K$ 个乘积项共享同一对 scale。权重的归约轴是 $K$，$s_w$ 只能随 $n$ 变化（形状 `[N,1]`）；激活的归约轴也是 $K$，$s_x$ 只能随 $(b,s)$ 变化（形状 `[B,S,1]`）。这也解释了为什么"权重按 $K$ 轴量化"是错的：若 $s_w$ 随 $k$ 变化（`[1,K]`），每个乘积项有自己的权重 scale，无法提取公因子，只能先把权重反量化回 fp32 再做浮点矩阵乘——整数矩阵乘的意义就没了，而且每个 scale 被所有输出通道共享，量化误差会变大。

**为什么激活要 per-token（动态）**：同一层的不同 token 可能来自完全不同的上下文，幅度差异大（离群 token 的 `amax` 可能是普通 token 的几十倍）。per-tensor 量化时所有 token 共享一个由最大离群值决定的 scale，正常 token 只剩几个量化格；per-token 动态量化让每个 token 用自己的 `amax`，互不污染，且 scale 在运行时根据当前激活现算（"dynamic"）。

**精度边界**：per-channel/per-token 只解决"组间"尺度差异；如果**单个 token 内部**存在少数幅度比普通通道大 100 倍的离群通道，该 token 的 scale 仍被离群通道撑大，普通通道只有约 1～2 bit 有效精度——这时需要 SmoothQuant 做通道级平滑（见第 6 节）。

### 2.3 整数矩阵乘与 int32 累加

量化后做整数矩阵乘：

$$\mathrm{Acc}[b,s,n]=\sum_{k=1}^{K}q_x[b,s,k]\,q_w[n,k]\quad(\text{int32}),\qquad \hat Y[b,s,n]=\mathrm{Acc}[b,s,n]\cdot s_x[b,s]\cdot s_w[n].$$

**为什么必须 int32**：int8 的表示范围是 $[-128,127]$，单次乘积最大 $127\times127=16129$，已经远超 int8 上限；$K$ 次累加后的最坏绝对值是 $K\times16129$。例如 $K=4096$ 时 $4096\times16129=66{,}064{,}384\approx6.6\times10^7$，而 int8 上限 127、int16 上限 32767 都远远不够；int32 上限 $2{,}147{,}483{,}647$，余量约 $2.15\times10^9/6.6\times10^7\approx32.5$ 倍，安全。硬件上 NVIDIA 的 INT8 tensor core（`mma.s8` / `imma`）天然输出 int32；PyTorch CPU 上必须显式 `.to(torch.int32)` 后再 `matmul`，否则 int8 结果按补码回绕（mod 256）。

**回绕示例（实测）**：`[[127, 100]] @ [[2],[3]]` 的真实内积是 $127\times2+100\times3=554$；PyTorch 对两个 int8 张量直接 `matmul` 得到 `tensor([[42]], dtype=torch.int8)`，因为 $554\bmod256=42$（$554-2\times256=42$）。`torch.matmul` 不报错、不警告。

**反量化顺序**：`acc.to(float32) * scale_x * scale_w.reshape(1,1,N)`。`acc` 是 int32，先转 fp32 再乘 scale；`scale_x` 形状 `[B,S,1]`、`scale_w` 形状 `[1,1,N]`，广播后得到 `[B,S,N]` 的 fp32 输出。不要先把 `scale_x` 与 `scale_w` 乘在一起（会广播成 `[B,S,N]` 再乘可，但多一次大张量读写；按外积顺序做更省）。

### 2.4 SQNR：手算与理论估计

定义

$$\mathrm{SQNR(dB)}=10\log_{10}\frac{\operatorname{mean}(Y_{\text{ref}}^2)}{\operatorname{mean}\big((\hat Y-Y_{\text{ref}})^2\big)},\qquad Y_{\text{ref}}=XW^\top\ (\text{fp32}).$$

分子分母加 $\epsilon=10^{-12}$：全 0 输入时 $0/0$ 被定义为 0 dB（$\log_{10}(1)=0$），避免 `NaN`；也避免噪声恰为 0 时 `log10(inf)`。

**手算例（单 token、$K=3$、$N=2$）。** 取

$$x=\begin{bmatrix}0.8&-1.6&0.4\end{bmatrix},\qquad W=\begin{bmatrix}0.3&-0.6&0.9\\0.1&0.2&-0.05\end{bmatrix}.$$

- 激活 per-token：$s_x=1.6/127=0.012598425$；$x/s_x=[63.5,\;-127.0,\;31.75]$。`torch.round` 采用 round-half-to-even：$63.5\to64$、$31.75\to32$、$-127\to-127$，故 $q_x=[64,-127,32]$。
- 权重 per-output-channel：$s_w=[0.9/127,\;0.2/127]=[0.007086614,\;0.001574803]$；
  $W_0$：$[0.3/0.007086614,\;-0.6/0.007086614,\;0.9/0.007086614]=[42.33,-84.67,127]\to[42,-85,127]$；
  $W_1$：$[63.5,127,-31.75]\to[64,127,-32]$。
- 整数累加：$\mathrm{Acc}_0=64\times42+(-127)(-85)+32\times127=2688+10795+4064=17547$；
  $\mathrm{Acc}_1=64\times64+(-127)\times127+32\times(-32)=4096-16129-1024=-13057$。
- 反量化：$\hat Y_0=17547\times0.012598425\times0.007086614=1.566599$；$\hat Y_1=-13057\times0.012598425\times0.001574803=-0.259051$。
- FP32 基准：$Y_{\text{ref},0}=0.3\times0.8+(-0.6)(-1.6)+0.9\times0.4=1.56$；$Y_{\text{ref},1}=0.1\times0.8+0.2(-1.6)+(-0.05)\times0.4=-0.26$。
- 误差：$[+0.006599,\;+0.000949]$；$\operatorname{mean}(Y_{\text{ref}}^2)=(1.56^2+0.26^2)/2=1.2506$；$\operatorname{mean}(\text{err}^2)=(0.006599^2+0.000949^2)/2=2.2225\times10^{-5}$；SQNR $=10\log_{10}(1.2506/2.2225\times10^{-5})\approx47.50\text{ dB}$。

**理论估计（随机高斯、$K=32$）。** 对 $K=32$ 个标准正态样本，每行 `absmax` 的期望约 $2.34\sigma$（200 组随机实验均值 2.344）。于是步长约 $2.344\sigma/127$，舍入 RMS 约步长 $/\sqrt{12}=\sigma/(127\sqrt{12}/2.344)\approx\sigma/187.7$，单侧相对误差约 $0.533\%$，对应 $20\log_{10}(187.7)\approx45.47\text{ dB}$。$X$ 与 $W$ 两侧独立量化，输出噪声功率近似为两者之和：

$$\frac{\operatorname{Var}(\text{err})}{\operatorname{Var}(Y)}\approx\left(\frac{\sigma_{\delta x}}{\sigma_x}\right)^2+\left(\frac{\sigma_{\delta w}}{\sigma_w}\right)^2\approx2\times(0.005329)^2,$$

即 $45.47-10\log_{10}2\approx42.46\text{ dB}$。测试 `normal_aligned`（$K=32$、$x\sim\mathcal{N}(0,1)$、$w\sim\mathcal{N}(0,0.15)$）实测 SQNR **42.19 dB**，与理论估计吻合，可作为实现是否正确的量级检查（注意：SQNR 正确不等于实现正确，见 5.2 的 `buggy_2`）。

## 3. 维度推演

### 3.1 输入输出契约

| 名称 | shape | dtype | 说明 |
| --- | --- | --- | --- |
| `x` | `[B, S, K]` | fp32 / fp16 / bf16 | 激活；最后一维 $K$ 是矩阵乘归约轴，也是 per-token 量化轴；支持非连续 |
| `weight` | `[N, K]` | fp32 / fp16 / bf16 | 线性层权重（`nn.Linear` 布局，无转置）；第 0 维 $N$ 是输出通道；支持非连续 |
| `y` | `[B, S, N]` | **float32** | int32 累加 + fp32 外积反量化 |
| `sqnr_db` | `()` | **Python float** | 相对 $Y_{\text{ref}}=XW^\top$ 的 SQNR（dB），有限、确定 |

注意 `post_check` 用 `isinstance(sqnr, float)` 检查，返回 0-dim Tensor 会失败；参考实现用 `float(...)` 转成 Python float。

### 3.2 中间张量

| 中间量 | shape | dtype | 说明 |
| --- | --- | --- | --- |
| `x32` / `w32` | `[B,S,K]` / `[N,K]` | float32 | 输入提升精度 |
| `w_absmax` | `[N, 1]` | float32 | `w32.abs().amax(dim=1, keepdim=True)`：沿 $K$ 取 max |
| `scale_w` | `[N, 1]` | float32 | `(w_absmax/127).clamp_min(1e-8)` |
| `wq` | `[N, K]` | int8 | `round(w32/scale_w).clamp(-127,127)` |
| `x_absmax` | `[B, S, 1]` | float32 | `x32.abs().amax(dim=-1, keepdim=True)`：沿 $K$ 取 max |
| `scale_x` | `[B, S, 1]` | float32 | `(x_absmax/127).clamp_min(1e-8)` |
| `xq` | `[B, S, K]` | int8 | `round(x32/scale_x).clamp(-127,127)` |
| `acc` | `[B, S, N]` | **int32** | `matmul(xq.int(), wq.int().T)` |
| `y` | `[B, S, N]` | float32 | `acc.float() * scale_x * scale_w.reshape(1,1,N)` |
| `reference` | `[B, S, N]` | float32 | `matmul(x32, w32.T)` |
| `signal` / `noise` | `()` | float32 | `reference.pow(2).mean()` / `(y-reference).pow(2).mean()` |

广播要点：`wq.to(int32).transpose(0,1)` 是 `[K,N]` 的 view（非连续），`matmul` 与 `[B,S,K]` 相乘得到 `[B,S,N]`；反量化时 `scale_x` 沿 $N$ 广播、`scale_w.reshape(1,1,N)` 沿 $B,S$ 广播。

### 3.3 常规与质数 shape、非连续布局

| case | B | S | K | N | 特殊构造 | 参考 SQNR |
| --- | --- | --- | --- | --- | --- | --- |
| `normal_aligned` | 2 | 8 | 32 | 64 | 标准正态 $x$、$w$ 缩放 0.15 | 42.19 dB |
| `prime_shape` | 1 | 3 | 17 | 37 | 质数 $K=17,N=37$ | 45.51 dB |
| `degenerate_zero_rows` | 2 | 4 | 16 | 8 | $x[0]=0$、$w[2]=0$ | 48.01 dB |
| `degenerate_extreme` | 1 | 5 | 24 | 16 | $x$ 幅度 $10^3$、$w$ 幅度 $10^{-3}$ | 43.31 dB |
| `noncontiguous_view` | 2 | 5 | 24 | 32 | $x$ 由 `[B,K,S].transpose(1,2)`、$w$ 由 `[K,N].transpose(0,1)` | 43.43 dB |

`prime_shape` 的维度推演：`x [1,3,17]` → `xq [1,3,17]`；`weight [37,17]` → `wq [37,17]` → `wq.T [17,37]`；`acc = [1,3,17]@[17,37] = [1,3,37]`；`scale_x [1,3,1]`、`scale_w [37,1]` → `scale_w.reshape(1,1,37)`；`y [1,3,37]`。质数维度不触发任何对齐假设，切片/广播都按逻辑 shape 工作。

**非连续布局**：`x` 来自 `[B,K,S].transpose(1,2)`（形状 `[B,S,K]`，最后一维 stride 为 $S$ 而非 1）；`weight` 来自 `[K,N].transpose(0,1)`（形状 `[N,K]`，$K$ 维 stride 为 $N$）。逐条结论：

- `x.to(float32)` 对 fp32 非连续输入是 no-op；`abs()`、`amax(dim=-1)`、逐元素除法、`round`、`.to(int8)` 都按逻辑 shape 工作，**无需** `.contiguous()`。
- `w32.abs().amax(dim=1, keepdim=True)` 在非连续 `[N,K]` 上按逻辑行归约，结果与连续版本逐位一致。
- `matmul(xq.int(), wq.int().T)` 中 `wq` 是连续 `[N,K]`（`round`/`to` 生成的新张量），转置是 view；`matmul` 支持非连续操作数。
- 测试 `test_noncontiguous_matches_contiguous` 用 `torch.equal` 断言 `y` 逐位一致、`sqnr` 完全相等——因为所有归约与舍入在相同顺序下进行，非连续不影响结果。
- 危险写法：对 transpose 后的张量做 `view(-1)` 或原地修改输入；参考实现全程生成新张量（`x32`、`xq` 等），不修改调用方数据。

## 4. 参考实现逐段精讲

### 4.1 入口校验与精度提升

```python
if x.dim() != 3:
    raise ValueError(...)
if weight.dim() != 2:
    raise ValueError(...)
if int(x.shape[-1]) != int(weight.shape[-1]):
    raise ValueError(...)
num_out, red_dim = (int(s) for s in weight.shape)
if num_out <= 0 or red_dim <= 0:
    raise ValueError(...)

x32 = x.to(torch.float32)
w32 = weight.to(torch.float32)
```

- 校验 `x` 三维、`weight` 二维、归约轴 $K$ 一致，避免广播把形状错误"算过去"。
- 统一升 fp32 再做 amax、除法、round：fp16 的 `abs/amax` 与除法会引入额外舍入；量化参数本身在 fp32 中更稳。输入是 fp16/bf16 时，反量化输出仍按契约返回 fp32。

### 4.2 权重 per-output-channel 量化

```python
w_absmax = w32.abs().amax(dim=1, keepdim=True)          # [N, 1]
scale_w = (w_absmax / 127.0).clamp_min(_EPS)
wq = torch.round(w32 / scale_w).clamp(-127.0, 127.0).to(torch.int8)
```

- `dim=1` 沿 $K$ 轴归约，`keepdim=True` 保留 `[N,1]`，正好与 `w32 [N,K]` 广播。
- `clamp_min(1e-8)`：全 0 输出通道（如 `degenerate_zero_rows` 的 `w[2]=0`）时 `scale_w=1e-8`，`w32/scale_w=0`，`wq=0`，反量化输出该通道精确为 0，不会 `NaN`。
- `torch.round` 是 round-half-to-even；`clamp(-127,127)` 防止浮点舍入把边界值推到 128（正常 `|v|/s ≤ 127`，仍是安全保险）。
- `.to(torch.int8)` 前先 clamp，避免 float→int8 溢出未定义行为。

### 4.3 激活 per-token 量化

```python
x_absmax = x32.abs().amax(dim=-1, keepdim=True)         # [B, S, 1]
scale_x = (x_absmax / 127.0).clamp_min(_EPS)
xq = torch.round(x32 / scale_x).clamp(-127.0, 127.0).to(torch.int8)
```

- `dim=-1` 沿 $K$ 轴归约，`keepdim=True` 得 `[B,S,1]`，每个 token 独立 scale。
- 与权重相同：eps 防全 0 token（`x[0]=0`）除零；`xq` 全 0，反量化输出精确 0。
- "动态"体现在 `scale_x` 由当前输入激活实时计算，不预先存成参数；权重 `scale_w` 则是静态/可预计算的。

### 4.4 整数矩阵乘

```python
acc = torch.matmul(xq.to(torch.int32), wq.to(torch.int32).transpose(0, 1))
```

- **两边都先转 int32**：`xq.to(int32)` 与 `wq.to(int32).transpose(0,1)`；若只转一边，PyTorch 的类型提升规则可能不按预期走；若两边都不转，int8×int8 累加按 mod 256 回绕。
- `wq.transpose(0,1)` 是 `[K,N]` 的 view；`matmul` 得到 `[B,S,N]` int32。
- 注意转置的是**权重**（$W^\top$），因为 `nn.Linear` 权重布局是 `[out, in] = [N, K]`，而矩阵乘需要 `[K, N]`；这与 `T2-02` 里 `F.linear` 隐含转置是同一件事。

### 4.5 反量化与 SQNR

```python
y = acc.to(torch.float32) * scale_x * scale_w.reshape(1, 1, num_out)

reference = torch.matmul(x32, w32.transpose(0, 1))
signal = reference.pow(2).mean()
noise = (y - reference).pow(2).mean()
sqnr_db = float(10.0 * torch.log10((signal + _POWER_EPS) / (noise + _POWER_EPS)))
return y, sqnr_db
```

- `acc.to(float32)` 后乘 `scale_x [B,S,1]` 与 `scale_w.reshape(1,1,N)`：外积反量化，输出 `[B,S,N]` fp32。
- 基准 `reference = x32 @ w32.T` 使用**原始的 fp32 输入**，不是量化后反量化的输入；SQNR 衡量的是整条 W8A8 流水线相对 fp32 线性层的误差。
- `signal`、`noise` 是 0-dim 张量；`_POWER_EPS=1e-12` 处理全 0 输入（`0/0` → 1 → 0 dB）与零噪声（避免 `log10(inf)`）。
- `float(...)` 转 Python float；全部算子确定性，同输入必得逐位一致的 `y` 与相同 `sqnr_db`。

### 4.6 不变量与检查点

1. **量化范围**：`wq`、`xq` 的值域为 `[-127, 127]`（不含 `-128`），dtype `int8`；全 0 行/通道的 scale 为 `1e-8`，量化值 0。
2. **整数累加**：`acc` 的 dtype 必须是 `int32`；满幅值 $K=64$ 全部 127 时 `acc=64×127×127=1{,}032{,}256`，在 int32 内远未溢出（若用 int8 会按 mod 256 回绕——因 $16129\bmod256=1$，结果只剩 64；int16 上限只有 32,767，同样会溢出）。
3. **零行精确性**：`x[0]=0` 时 `y[0]` 逐位为 0；`w[2]=0` 时 `y[:,:,2]` 逐位为 0；`sqnr` 有限。
4. **全 0 输入**：`x=0` 且 `w` 非零时 `y=0`、`reference=0`、SQNR 精确等于 `0.0` dB。
5. **尺度等变性**：把某个 token 的激活乘 2（2 的幂），其 `xq` 不变、`scale_x` 翻倍，`y` 精确翻倍且其他 token 不变；把某个输出通道的权重整行乘 2，`wq` 不变、`scale_w` 翻倍，对应输出列精确翻倍且其他列不变（`test_quantization_axis_scale_equivariance` 用 `torch.equal` 断言）。
6. **数值语义**：参考实现与测试套件里独立重写的 `_manual_w8a8` 逐位一致（`rtol=1e-6`、`sqnr` 差 $<10^{-4}$）；`sqnr_db` 严格等于定义式（`test_sqnr_matches_definition`）。
7. **非连续**：非连续输入与连续输入给出逐位相同的 `y` 与相等的 `sqnr_db`。
8. **int32 安全示例**：`test_int32_accumulation_avoids_overflow` 用 $K=64$、$x=1$、$w=0.15$：$xq=127$、$wq=127$、`acc=64×127×127=1,032,256`、$y\approx9.60000038$（期望 $64\times0.15=9.6$），SQNR 实测约 130 dB（远高于 60 dB 门槛）。

### 4.7 测试套件结构

- `post_check`：返回必须是 `(y, sqnr)` 二元组；`y` 是 Tensor、shape `[B,S,N]`、dtype float32、有限；`sqnr` 是 Python float 且有限（注意 `isinstance(sqnr, float)` 会拒绝 0-dim Tensor）。
- `compare_outputs`：候选与参考的 `y` 按 `rtol=1e-4, atol=1e-5` 比对，`sqnr` 也参与比对。
- pytest：`test_matches_manual_quantization`（独立实现交叉验证）、`test_sqnr_matches_definition`、`test_zero_rows_and_zero_channels_are_exact`、`test_quantization_axis_scale_equivariance`、`test_int32_accumulation_avoids_overflow`、`test_noncontiguous_matches_contiguous`、`test_prime_shape_sqnr_is_high`（$>30$ dB）。

## 5. 静默 Bug 复盘

### 5.1 变体 1：int8 整数矩阵乘未提升到 int32

**根因。** `buggy_1` 写的是

```python
acc = torch.matmul(xq, wq.transpose(0, 1))
```

其中 `xq`、`wq` 都是 int8。单次乘积最大 $127\times127=16129$，已远超 int8 上限；$K$ 次累加后按 mod 256 回绕。

**为什么静默。** `torch.matmul` 对 int8 张量在 CPU 上正常返回 int8 结果，不抛异常、不产生 `NaN`；回绕后的整数乘上正确的 scale，反量化得到的是"同量级但完全错乱"的浮点数。全 0 输入时累加恰好为 0（$0$ 回绕仍是 $0$），反而能通过；因此只看"是否有限/是否为零"的 smoke test 抓不住。实测各用例：

| case | 参考 SQNR | `buggy_1` SQNR | `buggy_1` 与参考 y 最大差 |
| --- | --- | --- | --- |
| `normal_aligned` | 42.19 dB | 0.0008 dB | 2.98076 |
| `prime_shape` | 45.51 dB | 0.0010 dB | 2.13063 |
| `degenerate_zero_rows` | 48.01 dB | 0.0052 dB | 2.03427 |
| `degenerate_extreme` | 43.31 dB | −0.0049 dB | 11.73316 |
| `noncontiguous_view` | 43.43 dB | 0.0018 dB | 2.41068 |

SQNR 掉到约 0 dB，说明"误差能量 ≈ 信号能量"，与正确实现 40+ dB 判若云泥。`post_check` 的 `y` 逐元素比对与 pytest `test_int32_accumulation_avoids_overflow`（要求 SQNR $>60$ dB）都会抓住；在 $K=64$、满幅值（$x=1,w=0.15$）数据上，真实累加 $64\times127\times127=1{,}032{,}256$，因 $16129\bmod256=1$，64 个乘积按 mod 256 回绕成 $64$，反量化后 `buggy_1` 的 `y` 只有约 $5.95\times10^{-4}$（正确值约 $9.6$，只剩约 $6\times10^{-5}$）；$K=32$ 时则回绕成 32，`y` 约 $2.98\times10^{-4}$。

**修复。** 两边提升到 int32：

```python
acc = torch.matmul(xq.to(torch.int32), wq.to(torch.int32).transpose(0, 1))
```

### 5.2 变体 2：权重按输入通道 K 轴做 per-channel 量化

**根因。** `buggy_2` 把权重的 `amax` 沿 `dim=0`（$N$ 轴）归约，得到 `[1, K]` 的 `scale_w`，即"每个输入通道一个 scale"而不是"每个输出通道一个 scale"；随后因为同一输出通道的 $K$ 个元素 scale 各不相同、无法提取公因子，只能先把权重反量化回 fp32 再做浮点矩阵乘：

```python
w_absmax = w32.abs().amax(dim=0, keepdim=True)     # BUG: 应为 dim=1
scale_w = (w_absmax / 127.0).clamp_min(_EPS)
wq = torch.round(w32 / scale_w).clamp(-127.0, 127.0).to(torch.int8)
w_dequant = wq.to(torch.float32) * scale_w         # [N, K] × [1, K]
y = torch.matmul(xq.to(torch.float32) * scale_x, w_dequant.transpose(0, 1))
```

**为什么静默。** 形状、dtype、有限性全部合法，`y` 与参考同量级；SQNR 甚至可能与参考接近，个别冷门用例（`degenerate_extreme`、`noncontiguous_view`）上 `buggy_2` 的 SQNR 还**略高于**参考（44.29 vs 43.31、43.99 vs 43.43 dB）——因为 SQNR 是全局聚合指标，per-K 粒度在某些随机实现上可能碰巧让总误差能量略小，但这不代表逐元素结果正确。真正抓住它的是 `y` 的逐元素比对（容差 `rtol=1e-4, atol=1e-5`）与"权重 scale 必须为 `[N,1]`"的语义检查：

| case | 参考 SQNR | `buggy_2` SQNR | `buggy_2` 与参考 y 最大差 | 是否超容差 |
| --- | --- | --- | --- | --- |
| `normal_aligned` | 42.19 dB | 42.00 dB | 0.02387 | 是（约 200 倍） |
| `prime_shape` | 45.51 dB | 44.85 dB | 0.01085 | 是 |
| `degenerate_zero_rows` | 48.01 dB | 46.35 dB | 0.00469 | 是 |
| `degenerate_extreme` | 43.31 dB | 44.29 dB | 0.08609 | 是 |
| `noncontiguous_view` | 43.43 dB | 43.99 dB | 0.01986 | 是 |

**为什么粒度错了误差更大。** 权重按 $K$ 轴量化时，每个输入通道 $k$ 的 scale 由所有输出通道中该列的最大值决定：若某列刚好被一个离群权重撑大，这一列的 scale 变大，导致所有行的该列元素精度下降；同时同一输出通道各行元素的 $K$ 项各有不同 scale，无法提出公因子，只能退回 fp32 乘加（丢掉了整数矩阵乘的意义与 2× 算力收益）。正确的 per-output-channel 量化让每行使用自己的 `amax`，行内 $K$ 项共享一个 `scale_w[n]`。

**修复。** 把归约轴改为 `dim=1`，并恢复整数矩阵乘：

```python
w_absmax = w32.abs().amax(dim=1, keepdim=True)     # [N, 1]
...
acc = torch.matmul(xq.to(torch.int32), wq.to(torch.int32).transpose(0, 1))
y = acc.to(torch.float32) * scale_x * scale_w.reshape(1, 1, num_out)
```

### 5.3 Bug 复盘表

| 变体 | 根因 | 为什么静默 | 触发条件 | 被哪个 case / 断言抓到 | 修复方式 |
| --- | --- | --- | --- | --- | --- |
| `buggy_1` | int8 × int8 直接 `matmul`，未升 int32，按 mod 256 回绕 | 不报错、无 NaN；全 0 输入累加为 0 反而正确；SQNR 掉到约 0 dB 但 loss/有限性检查看不出 | 任意非零内积且累加和超过 127 | 全部 5 个用例（`y` 逐元素超差，SQNR ≈ 0 dB）；pytest `test_int32_accumulation_avoids_overflow` | `xq.to(int32) @ wq.to(int32).T` |
| `buggy_2` | 权重 `amax` 沿 `dim=0`（K 轴），得到 `[1,K]`；粒度错且只能退回 fp32 反量化 | 形状/dtype/有限性合法，SQNR 与参考接近甚至个别更高；等长/常规检查看不出 | 任意输入；尤其权重行间幅度差异大时 | 全部 5 个用例（`y` 最大差 0.0047～0.086，远超 `1e-4/1e-5` 容差）；pytest `test_matches_manual_quantization`、`test_quantization_axis_scale_equivariance` | `amax(dim=1, keepdim=True)`，保留 int32 整数矩阵乘 |

**两个 bug 的捕获矩阵**：

| case | `buggy_1` | `buggy_2` |
| --- | --- | --- |
| `normal_aligned` | ✗ | ✗ |
| `prime_shape` | ✗ | ✗ |
| `degenerate_zero_rows` | ✗ | ✗ |
| `degenerate_extreme` | ✗ | ✗ |
| `noncontiguous_view` | ✗ | ✗ |

两者在全部用例上都失败，说明 W8A8 的数值比对（而非仅 SQNR 阈值）是必要的；`degenerate_zero_rows` 这类"看起来退化"的用例也仍有非零行/非零通道，能够暴露累加溢出与量化轴错误（真正的全 0 输入则会让 `buggy_1` 通过——这也是为什么测试不能只放全 0 数据）。

## 6. 面试防伪追问

### 追问 1（meta）：为什么大模型激活值往往存在固定通道的极端异常值（Outliers）？SmoothQuant 如何通过等价数学变换把激活量化难度转移给权重？

**离群值来源。** 预训练后的 LLM 在少数固定通道上出现系统性离群值（常见为普通通道的 20～100 倍），来源包括 LayerNorm/RMSNorm 后的通道尺度差异、以及 attention/FFN 中少数"巨型神经元"的累积。per-tensor 量化时 scale 由全局最大值决定，离群通道把 scale 撑大，正常通道只剩 1～2 bit 有效精度，量化误差剧增。**per-token 动态量化只能解决 token 之间的尺度差异；同一个 token 内部的通道离群仍会撑大该 token 的 scale**，所以需要 SmoothQuant。

**等价变换。** SmoothQuant 对每个输入通道 $j$ 取一个平滑因子 $s_j>0$，做

$$Y=XW^\top=\big(X\operatorname{diag}(s)^{-1}\big)\big(\operatorname{diag}(s)W^\top\big).$$

即把激活的第 $j$ 个通道除以 $s_j$、把权重对应列乘 $s_j$——乘回去结果严格不变（等价变换），但数值分布变了。平滑因子取

$$s_j=\frac{\max\lvert X_j\rvert^{\alpha}}{\max\lvert W_j\rvert^{1-\alpha}},\qquad \alpha\in[0,1],\ \text{常用 }0.5.$$

当激活侧离群严重、权重侧较平滑时，$\alpha=0.5$ 让两边最大幅度被拉平；激活的最大值下降、权重列被放大，而权重本来就更容易量化（per-output-channel 有独立 scale、分布更均匀），于是"量化难度"从激活迁移到权重。

**数字核算（meta 的 toy 例，补充核算）。** 设某离群输入通道 $j$ 的 $\max\lvert X_j\rvert=100$，同 token 其余通道幅度 $\approx1$；该通道权重的 $\max\lvert W_j\rvert=1$（其余权重幅度也约 1）。per-tensor 激活量化时：

- 变换前：scale $=100/127\approx0.787$；正常通道值 1 映射到 $\operatorname{round}(1/0.787)=1$ 个整数格，量化信噪比接近 0 dB。
- 取 $\alpha=0.5$：离群通道 $s_j=\sqrt{100}/\sqrt{1}=10$；正常通道（自身 $\max\lvert X\rvert=1$、$\max\lvert W\rvert=1$）$s=1$。变换后激活离群通道 $100/10=10$、正常通道仍为 1；per-tensor 最大值从 100 降到 10，scale $=10/127\approx0.0787$；正常通道值 1 可映射到约 $\operatorname{round}(1/0.0787)=13$ 个格。
- 有效精度提升：$\log_2(12.7)\approx3.67$ bit，对应 $3.67\times6.02\approx22$ dB；按 10 倍幅度改善估算约 $20\log_{10}10=20$ dB（meta 的 20 dB 是这一理想化估计）。
- **权重侧的真实代价（需说清）**：权重列 $j$ 乘 10 后，每行的 `absmax` 可能被该列抬高；按 per-output-channel 量化，`scale_w[n]` 会相应变大。被放大的这一列（值 10）映射到 127 格、相对误差仍小；但同一行里没被放大的列（值 1）可用的格数从 127 降到约 13——**激活正常通道从 1.27 格升到 12.7 格，权重正常列从 127 格降到 12.7 格**，两侧被"拉平"，总误差由激活主导变为两侧均衡。所以 +20 dB 是"激活量化误差"的理想改善量，端到端 SQNR 提升会小一些，且取决于 $\alpha$ 与层内分布；实际 SmoothQuant 需要在校准集上选 $\alpha$、并按层评估。

**【表述纠偏】** meta 写"第 $j$ 列乘 10 后 max=10，per-channel 量化时 `scale_w[j]` 同步放大 10 倍，相对量化误差保持不变"——这里 `scale_w` 是按**输出通道** $n$ 索引的（`[N,1]`），不是按输入通道 $j$；准确说法是"权重第 $j$ 列被放大 10 倍后，每一行的 `absmax` 被这一列抬高，`scale_w[n]` 相应变大；该列相对误差保持较小，代价是同行的其他列精度下降"。把这一点讲清楚，比背"难度转移"四个字更能体现理解。

### 追问 2（meta）：为什么整数矩阵乘必须先把 int8 提升到 int32 再累加？int8 / int16 累加会怎样？

**范围核算。** int8 表示范围 $[-128,127]$；单次乘积最大 $127\times127=16129$，已超出 int8 上限。$K$ 次累加的最坏绝对值是 $K\times16129$：

- $K=17$：$17\times16129=274{,}193$（已超 int16 上限 32767）；
- $K=4096$：$4096\times16129=66{,}064{,}384\approx6.6\times10^7$；
- 对比上限：int8 = 127（差约 2000 倍）、int16 = 32,767（差约 2000 倍）、int32 = $2{,}147{,}483{,}647$（余量约 32.5 倍）。

**溢出行为。** 整数溢出在硬件/库中通常按补码回绕（mod 256 / mod 65536），不抛异常、不产生 `NaN`——结果错误但完全静默，这是量化 kernel 里最危险的 bug 类型之一。实测 PyTorch CPU：`[[127,100]] @ [[2],[3]]` 的真实值 $127\times2+100\times3=554$，int8 `matmul` 得到 `42`（$554-512=42$），int32 得到 `554`。注意上述小例子里 int16 也能得到 554，但 $K=17$ 的最坏累加 274,193 已超出 int16，所以 int16 同样不可靠。

**正确做法。** int8 输入 → int32 累加（NVIDIA 的 `mma.s8`/`imma` 指令天然输出 int32）→ 乘 $(s_x\cdot s_w)$ 反量化回 fp32；若用 int32 做中间存储，$K=4096$ 最坏累加 6.6e7 仅占 int32 上限的约 3%，安全。

### 追问 3（meta）：为什么权重量化按输出通道（N 轴）、激活量化按 token（K 轴归约）？反过来会怎样？

**根本原因：scale 必须能提到求和号外。** 反量化公式

$$\hat Y[b,s,n]=s_x[b,s]\cdot s_w[n]\cdot\sum_k q_x[b,s,k]\,q_w[n,k]$$

要求同一个输出元素的 $K$ 个乘积共享同一对 scale。权重的归约轴是 $K$，所以 $s_w$ 只能随输出通道 $n$ 变化（`[N,1]`）；激活的归约轴也是 $K$，所以 $s_x$ 只能随 token $(b,s)$ 变化（`[B,S,1]`）。

**反过来会怎样。** (1) 权重按 $K$ 轴量化：同一输出通道的 $K$ 个元素 scale 各不相同，公因子提不出来，只能先把权重反量化回 fp32 再乘——整数矩阵乘的意义消失；且每个 scale 被所有输出通道共享，某个输出通道的 max 会被别的通道拉大，量化误差变差（`buggy_2` 即此）。(2) 激活若用 per-tensor 量化：所有 token 共享一个由最大离群 token 决定的 scale，正常 token 的绝对误差被放大；若激活按"通道"量化（per-channel $K$ 轴），每个 token 的 $K$ 个激活各有不同 scale，同样提不出公因子，只能退回 fp32。

**误差上界核算。** per-channel 对称量化的误差上限 $=s/2=\max\lvert W_{\text{row}}\rvert/(2\times127)$。若某输出通道的 $\max\lvert W\rvert$ 只有全局 max 的 $1/10$：per-tensor 量化时其绝对误差上限仍是全局 max 对应的 $s_{\text{global}}/2$，是该行自身 per-channel 量化误差上限的 10 倍（相对该行幅度从 0.39% 恶化到 3.9%）。实测随机 $W[N=64,K=32]$：正确 per-channel W8A8 的 SQNR ≈ 42.19 dB；`buggy_2`（per-K）在多数种子下降到约 42.0 dB、prime 上降到 44.85 dB（参考 45.51 dB），但逐元素最大差达 $10^{-2}$ 量级，远超 `1e-4` 容差——**粒度错误不会被"看起来合理"的 SQNR 稳定掩盖，却会在逐元素比对中暴露**；而个别用例上 `buggy_2` 的 SQNR 甚至高于参考，说明不能只用 SQNR 做正确性判据。

### 追问 4（meta 之外）：SQNR 40+ dB 是否意味着量化模型可以放心上线？为什么 SQNR 不能替代逐元素误差与下游评测？

**SQNR 是全局聚合指标。** 它把所有输出元素、所有 token 的误差能量加总后与信号能量相比，有三个盲区：

1. **误差分布**：少数元素的大误差会被大量小误差稀释。例如某层对个别 token/通道敏感，SQNR 仍 40 dB，但那些元素的相对误差可能超过 10%。
2. **粒度错配**：`buggy_2` 在 `degenerate_extreme` 上 SQNR 44.29 dB（高于参考 43.31 dB），却在 `y` 上最大差 0.086——因为它的 per-K 量化恰好让总误差能量略小，但逐元素误差分布与参考完全不同。测试套件正是用 `y` 的逐元素比对（容差 `1e-4/1e-5`）抓住它，而不是只查 SQNR。
3. **下游敏感性**：SQNR 不区分"被误差击中的是无关紧要的 logit 还是决定 argmax 的关键 logit"；量化误差经过多层与 softmax/attention 会累积放大，最终要看 perplexity、任务准确率、生成质量等端到端指标。

**实践做法。** 离线层校验用"逐元素误差 + 相对误差 + SQNR + 最坏元素"多个指标；校准阶段用校准集统计每层激活分布（决定 per-tensor/per-token/SmoothQuant 与 $\alpha$）；上线前做端到端评测与关键层敏感度分析；训练后量化失败时考虑量化感知训练（QAT）或混合精度（敏感层保留 FP16）。本题的测试以"与参考实现逐位/逐元素对齐"为判据，正是为了避免"SQNR 看起来不错但语义错了"。

### 追问 5（meta 之外）：为什么对称 int8 量化用 $[-127,127]$ 而不是 $[-128,127]$？对称量化与仿射（非对称）量化怎么选？

**为什么用 $[-127,127]$。** 对称量化令零点为 0，`scale = amax/127` 保证 $|v|/s\le127$，正负两侧各 127 个非零格。若强行用 $-128$，正负范围不对称（负侧多一格），要么让 scale 由 `max(amax_pos/127, amax_neg/128)` 决定——这会让零点不再精确为 0 或引入额外舍入；要么允许非对称量化并引入 zero-point。对称量化的最大好处是整数矩阵乘里 **zero-point 修正项消失**：

$$\sum_k (q_x-z_x)(q_w-z_w)=q_xq_w\ \text{（当 }z_x=z_w=0\text{）},$$

不需要额外的 $-\sum q_x z_w-\sum q_w z_x+K z_x z_w$ 项，硬件 GEMM 可以直接用带符号 int8 乘加并输出 int32。`-128` 这个格在对称量化里闲置，代价是约 0.8% 的动态范围（$\log_2(128/127)\approx0.011$ bit），但换来了实现简洁与硬件友好。

**对称 vs 仿射。** 对称量化（$z=0$）：实现简单、整数 GEMM 无修正项、适合权重近似零均值对称分布、以及激活经过 LayerNorm/RMSNorm 后近似零均值的情形；缺点是当数据分布明显偏斜或全正（如 ReLU 后）时，负半区被浪费。仿射/非对称量化（$z\ne0$、`scale=(max-min)/(qmax-qmin)`）：能贴合偏斜分布、动态范围利用更充分，但需要存 zero-point、整数 GEMM 要做 zero-point 修正（或把权重重排为对称、只让激活非对称）。W8A8 里权重通常用对称 per-channel，激活视框架支持用对称 per-token 或仿射 per-token（如 TensorRT-LLM 的 INT8 路径支持多种组合）；本题契约选择**对称**，因此 $qmax=127$、无 zero-point。

## 7. 常见误区与边界清单

1. **整数矩阵乘不升 int32**：`matmul(xq, wq.T)` 两个 int8，累加按 mod 256 回绕，不报错、无 NaN，SQNR 掉到约 0 dB；全 0 输入还会碰巧通过。正确：`xq.to(torch.int32) @ wq.to(torch.int32).T`。
2. **权重 amax 写错轴**：`w32.abs().amax(dim=0, keepdim=True)` 得到 `[1,K]`（per-input-channel），同一输出通道的 $K$ 项 scale 不同、无法提公因子；正确是 `dim=1, keepdim=True` 得 `[N,1]`。
3. **激活 amax 写错轴/漏 keepdim**：应为 `x32.abs().amax(dim=-1, keepdim=True)` 得 `[B,S,1]`；若漏 `keepdim` 变成 `[B,S]`，再除会广播错位（$K$ 与 $S$ 对齐错误）或直接报错。正确：沿最后一维、保留维度。
4. **全 0 行/全 0 token 未加 eps**：`scale = 0` 导致 `v/scale = 0/0 = NaN`，整条输出被污染。正确：`(absmax/127).clamp_min(1e-8)`；测试 `degenerate_zero_rows` 断言全 0 token 输出精确为 0、全 0 通道输出精确为 0、SQNR 有限。
5. **量化轴与反量化轴不一致**：`scale_w` 是 `[N,1]`，反量化时却写成 `scale_w` 直接乘 `[B,S,N]` 会广播失败（或错乘）；应 `scale_w.reshape(1,1,N)`。`scale_x` 是 `[B,S,1]`，直接与 `[B,S,N]` 广播正确。
6. **反量化顺序错**：先乘 `scale_x` 再乘 `scale_w` 与先合成大张量再乘都数学等价，但分子分母/广播时机不同容易把 `[N,1]` 与 `[B,S,1]` 搞混；按外积顺序 `acc.float() * scale_x * scale_w.reshape(1,1,N)` 最清晰。
7. **SQNR 分母/分子加 eps 缺失**：全 0 输入时 `0/0=NaN`；噪声恰为 0 时 `log10(inf)`。正确：`(signal+1e-12)/(noise+1e-12)`；全 0 输入定义为 0 dB。
8. **`sqnr_db` 返回 0-dim Tensor 而非 Python float**：`post_check` 用 `isinstance(sqnr, float)`，Tensor 会被判失败；正确：`float(10.0 * torch.log10(...))`。
9. **输出 dtype 错**：`y` 必须是 float32（即使输入是 fp16/bf16），`acc` 转 fp32 后再反量化；不要返回 int32/int8 或 fp16。
10. **非连续输入上做 `.view` / 原地修改**：`transpose` 后的 `x`/`weight` 直接用逻辑算子即可，不要 `.contiguous()` 也不必（多一次拷贝）；参考实现全程生成新张量。`wq.transpose(0,1)` 是 view，`matmul` 支持。
11. **`clamp` 遗漏或顺序错误**：应先 `round` 再 `clamp(-127,127)` 再 `.to(int8)`；若先 `.to(int8)` 再 clamp，溢出早已发生。`torch.round` 是 round-half-to-even，不是四舍五入，手算时 $63.5\to64$、$31.75\to32$、$-31.75\to-32$。
12. **只用一个 SQNR 阈值做正确性判据**：`buggy_2` 的 SQNR 可以接近甚至高于参考；必须同时做 `y` 的逐元素比对与尺度/轴/零行的语义断言。
13. **全 0 输入**：`y=0`、`reference=0`、SQNR=0.0 dB（不是 NaN）；`test_zero_rows...` 与 `_POWER_EPS` 覆盖；注意全 0 输入无法暴露 int8 溢出（累加为 0），所以退化用例里要保留非零行/通道。

### 7.1 对应 meta `edge_cases` 的覆盖核对

| meta edge_case | 本讲义的落点与验收 |
| --- | --- |
| 权重 `[N,K]` 按输出通道 per-channel、激活 `[B,S,K]` 按 per-token 量化到 `[-127,127]` int8 | 2.1、2.2、4.2、4.3；`test_quantization_axis_scale_equivariance`（行/列缩放等变）；`test_matches_manual_quantization` |
| 全 0 行/全 0 token 的 scale 加 eps 防除零（0/0 不得 NaN） | 2.1、4.2、4.3、4.6 不变量 3；`degenerate_zero_rows` 与 `test_zero_rows_and_zero_channels_are_exact` |
| int32 累加模拟整数矩阵乘 + 外积 `scale_x*scale_w` 反量化 + SQNR | 2.3、2.4、4.4、4.5；`test_sqnr_matches_definition`、`test_int32_accumulation_avoids_overflow`（SQNR>60 dB） |
| N/K 为质数（N=37, K=17）或非对齐维度 | 3.3、4.6；`prime_shape` 与 `test_prime_shape_sqnr_is_high`（>30 dB） |
| 非连续（transpose 得到的）x / weight 必须正确 | 3.3、4.6 不变量 7；`noncontiguous_view` 与 `test_noncontiguous_matches_contiguous`（`torch.equal`） |
| int8 整数矩阵乘必须提升 int32，禁止 int8/int16 回绕 | 2.3、5.1；`buggy_1` 全部用例失败；`test_int32_accumulation_avoids_overflow` |
| 输出 y 必须 float32 且确定；sqnr_db 有限 float（全 0 输入定义为 0 dB） | 3.1、4.5、4.6 不变量 4；`post_check` 类型/有限性检查；全 0 输入 SQNR=0.0 实测 |

## 8. 延伸与关联

**关联题目。**

- `T2-02`（LoRA 与 QLoRA）：QLoRA 在 4-bit 量化基座上训 LoRA；量化基座不能无损 merge 回低比特，而 W8A8 是"推理期权重量化"的另一条路线。两题对照可理解"低秩增量"与"低比特量化"的取舍。
- `T3-03`（W4A16 group-wise 量化与 uint8 双 Int4 位打包）：把 8-bit 推广到 4-bit、引入 group scale 与位打包/解包；`scale` 的分组思想与本题 per-channel/per-token 一脉相承。
- `T4-04`（Triton W4A16 在线解包 GEMV）：量化权重在 decode 阶段的 kernel 落地；本题的"读权重、反量化、乘加"在真实 kernel 里被融合以省 HBM 带宽。
- `T4-01/T4-02`（Triton 融合 SwiGLU / Row-wise Softmax）：练习 tile 与归约融合，理解算子级优化；`T3-01`（FlashAttention）则提供另一个 roofline 分析范例。
- `T1-01`（RMSNorm/SwiGLU）：激活幅度的层间差异与离群通道是量化误差的来源，理解归一化有助于设计 per-token 与 SmoothQuant。

**推荐资料（真实存在）。**

- 论文：*LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*（Dettmers et al., 2022，激活离群值与混合精度分解）；*SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*（Xiao et al., 2023）；*ZeroQuant: Efficient and Affordable Post-Training Quantization for Large-Scale Transformers*（Yao et al., 2022）；*GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*（Frantar et al., 2022）；*AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*（Lin et al., 2023）；*Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation*（Wu et al., 2020）。
- 框架/文档：NVIDIA TensorRT-LLM 的量化文档（INT8/FP8、per-channel/per-token、SmoothQuant 支持）；PyTorch `torch.ao.quantization` 与 torchao；Cutlass INT8 GEMM 示例；ONNX Runtime 量化文档。

**下一题怎么学。** 建议直接进入 `T3-03`（W4A16 group-wise 量化与位打包）：把本题的"per-channel scale + int32 累加"扩展到"per-group scale + 4-bit 打包 + uint8 双 Int4 解包"，会看到 scale 分组粒度与位操作的更多细节；若对 kernel 更感兴趣，可先做 `T4-04`（Triton W4A16 GEMV）。无论如何，先合上讲义把 2.4 的手算例独立算一遍，确认 `scale_w` 沿 `dim=1`、`scale_x` 沿 `dim=-1`、`acc` 是 int32。

## 9. 自测题

**题 1（数值核算）** 给定

$$x=\begin{bmatrix}0.8&-1.6&0.4\end{bmatrix},\qquad W=\begin{bmatrix}0.3&-0.6&0.9\\0.1&0.2&-0.05\end{bmatrix}.$$

按本题的对称 W8A8 规则计算：`scale_x`、`xq`、`scale_w`、`wq`、`acc`、`y`、FP32 基准与逐元素误差；并计算这两个输出元素上的 SQNR（dB）。

**题 2（int32 核算）**

1. 说明为什么 `[[127, 100]] @ [[2],[3]]` 用 int8 矩阵乘得到 42，而正确值是 554。
2. $K=4096$ 时最坏累加值是多少？int8、int16、int32 各自的余量如何？
3. 若用 int16 累加，$K=17$ 时是否可能溢出？给出最坏值。

**题 3（找错）** 下面两段代码各自包含一个静默 bug（A 段与 B 段来自不同实现，互不叠加）。分别指出根因、说明会被哪些用例或断言抓到，并解释"全 0 输入时 A 段的错误反而不暴露"的原因：

```python
# A 段：整数矩阵乘
acc = torch.matmul(xq, wq.transpose(0, 1))          # xq, wq 均为 int8
y = acc.to(torch.float32) * scale_x * scale_w.reshape(1, 1, num_out)

# B 段：权重量化与反量化（已正确使用 int32 整数矩阵乘）
w_absmax = w32.abs().amax(dim=0, keepdim=True)       # [1, K]
scale_w = (w_absmax / 127.0).clamp_min(1e-8)
wq = torch.round(w32 / scale_w).clamp(-127.0, 127.0).to(torch.int8)
w_dequant = wq.to(torch.float32) * scale_w           # [N, K] × [1, K]
y = torch.matmul(xq.to(torch.float32) * scale_x, w_dequant.transpose(0, 1))
```

**题 4（SQNR 核算）** $K=32$、$x\sim\mathcal{N}(0,1)$、$w\sim\mathcal{N}(0,0.15)$：

1. 每行 `absmax` 期望约 $2.34\sigma$，估算单侧量化相对误差与单侧 SNR（dB）；
2. 估算两侧量化合并后的 SQNR（dB）；
3. 实测 `normal_aligned` 的 SQNR 是多少？全 0 输入的 SQNR 按公式等于多少？为什么需要 `_POWER_EPS`？
4. 为什么 `buggy_2` 在 `degenerate_extreme` 上 SQNR 反而高于参考，却被判失败？

**题 5（边界与等变性）**

1. `x[0]` 全 0、`w[2]` 全 0 时，`scale_x[0]`、`scale_w[2]` 等于多少？对应的 `y[0]` 与 `y[:,:,2]` 精确等于什么？
2. 把某个 token 的 `x` 整体乘 2（2 的幂），`xq`、`scale_x` 与 `y` 如何变化？把某个输出通道的整行权重乘 2 呢？
3. 非连续输入与连续输入的 `y` 是否逐位一致？`sqnr_db` 是否完全相等？为什么？
4. 极端量级（$x\sim10^3$、$w\sim10^{-3}$）下 `y` 与 `sqnr` 是否仍有限？`int8` 量化是否溢出？

<details>
<summary>参考答案（点击展开）</summary>

**题 1**

- $s_x=1.6/127=0.012598425$；$x/s_x=[63.5,-127,31.75]$；round-half-to-even 得 $q_x=[64,-127,32]$。
- $s_w=[0.9/127,\;0.2/127]=[0.007086614,\;0.001574803]$；$W_0/s_w[0]=[42.33,-84.67,127]\to[42,-85,127]$；$W_1/s_w[1]=[63.5,127,-31.75]\to[64,127,-32]$。
- $\mathrm{Acc}_0=64\times42+(-127)(-85)+32\times127=2688+10795+4064=17547$；$\mathrm{Acc}_1=64\times64+(-127)\times127+32\times(-32)=4096-16129-1024=-13057$。
- $\hat Y_0=17547\times0.012598425\times0.007086614=1.566599$；$\hat Y_1=-13057\times0.012598425\times0.001574803=-0.259051$。
- FP32 基准：$[0.3(0.8)+(-0.6)(-1.6)+0.9(0.4),\;0.1(0.8)+0.2(-1.6)+(-0.05)(0.4)]=[1.56,\;-0.26]$；误差 $[+0.006599,\;+0.000949]$。
- $\operatorname{mean}(Y_{\text{ref}}^2)=(1.56^2+0.26^2)/2=1.2506$；$\operatorname{mean}(\text{err}^2)=(0.006599^2+0.000949^2)/2=2.2225\times10^{-5}$；SQNR $=10\log_{10}(1.2506/2.2225\times10^{-5})\approx47.50\text{ dB}$。

**题 2**

1. $127\times2+100\times3=254+300=554$；int8 按 mod 256 回绕：$554-2\times256=42$。单次乘积 $127\times100=12700$ 已超出 int8 上限 127，累加自然溢出。
2. $K=4096$ 最坏累加 $=4096\times127\times127=66{,}064{,}384\approx6.6\times10^7$。int8 上限 127（不足，差约 $5.2\times10^5$ 倍）、int16 上限 32767（不足，差约 2000 倍）、int32 上限 $2{,}147{,}483{,}647$（余量约 32.5 倍）。
3. 是。$17\times127\times127=17\times16129=274{,}193>32{,}767$，int16 会溢出回绕。

**题 3**

- **A 段（int8 累加回绕）**：`xq`、`wq` 都是 int8，`torch.matmul` 按 mod 256 回绕；单次乘积最大 16129 已溢出，$K$ 次累加后整数结果错乱，反量化后 `y` 同量级但完全错误。所有 5 个用例的 `y` 都与参考严重不符（最大差 2.03～11.73），SQNR 掉到约 0 dB；pytest `test_int32_accumulation_avoids_overflow`（要求 SQNR>60 dB）也会失败。修复：两边先 `.to(torch.int32)` 再 `matmul`。
- **全 0 输入为何不暴露**：全 0 token 的 `xq=0`，累加 $0\times q_w$ 的模 256 结果仍是 0，与真实值一致；因此只测全 0 数据看不出回绕。正确测试必须包含非零、且内积和超过 127 的数据（如 `normal_aligned`；`degenerate_zero_rows` 里也保留了非零行与非零通道）。
- **B 段（权重 amax 轴错误）**：`w32.abs().amax(dim=0, keepdim=True)` 沿 $N$ 轴归约，得到 `[1,K]`（per-input-channel），而正确应为 `dim=1, keepdim=True` 得 `[N,1]`（per-output-channel）。由于同一输出通道的 $K$ 个元素 scale 不同，无法提公因子，B 段只能把权重反量化回 fp32 再乘；粒度也从每输出通道一个 scale 退化为每输入通道一个 scale，误差变大。所有 5 个用例的 `y` 均超差（最大差 0.0047～0.086）；pytest `test_matches_manual_quantization`、`test_quantization_axis_scale_equivariance` 会失败。注意：B 段本身能跑（`w_dequant` 广播合法），所以是静默精度劣化，而不是报错；若把 B 段的 `scale_w` 拿去 `reshape(1,1,num_out)` 才会因元素数不匹配报错——这提醒我们"轴写错"有时会以 reshape 错误或静默劣化两种面貌出现，取决于后续代码写法。

**题 4**

1. 每行 `absmax` $a\approx2.344\sigma$；步长 $s=a/127$；舍入误差 RMS $=s/\sqrt{12}$；相对 RMS $=2.344/(127\times\sqrt{12})=2.344/439.94=0.005329$；单侧 SNR $=20\log_{10}(1/0.005329)=20\log_{10}(187.7)\approx45.47\text{ dB}$。
2. 两侧独立量化：噪声/信号 $\approx2\times(0.005329)^2$；SQNR $\approx45.47-10\log_{10}2\approx42.46\text{ dB}$。
3. 实测 `normal_aligned` 为 **42.19 dB**，与估算吻合。全 0 输入：signal=0、noise=0，公式 $(0+10^{-12})/(0+10^{-12})=1$，SQNR $=10\log_{10}1=0.0\text{ dB}$。`_POWER_EPS` 避免 $0/0$ 得到 `NaN`，也避免零噪声时出现 `log10(inf)`，同时保证 SQNR 始终有限。
4. `degenerate_extreme` 上 `buggy_2` 的 SQNR 44.29 dB、参考 43.31 dB：SQNR 是全局误差能量比，per-K 量化在该随机种子上总误差能量略小是可能的；但它的逐元素误差分布与参考完全不同，`y` 最大差 0.08609，远超 `rtol=1e-4, atol=1e-5` 的容差，因此被 `y` 的逐元素比对判失败。这说明 SQNR 不能单独作为正确性判据。

**题 5**

1. `scale_x[0]` 与 `scale_w[2]` 都等于 `clamp_min(1e-8)` 即 $10^{-8}$；`xq`/`wq` 对应行/通道为 0；`y[0]` 精确为全 0、`y[:,:,2]` 精确为全 0（乘法链中该项为 0），SQNR 仍有限。
2. 激活 token 乘 2：`scale_x` 精确翻倍、`xq` 不变（$(2v)/(2s)=v/s$，2 的幂除法精确）、`acc` 不变，故 `y` 对该 token 精确翻倍，其他 token 逐位不变。权重整行乘 2：`scale_w[n]` 精确翻倍、`wq[n]` 不变、`acc` 不变，故 `y[:,:,n]` 精确翻倍、其他通道逐位不变。`test_quantization_axis_scale_equivariance` 用 `torch.equal` 验证这一点（由于输入原本是 fp32 且乘 2 精确，`torch.equal` 能通过）。
3. 逐位一致，`sqnr_db` 完全相等（`test_noncontiguous_matches_contiguous` 用 `torch.equal` 与 `==` 断言）。原因：所有归约（`amax(dim=-1)`/`amax(dim=1)`）与逐元素运算都按逻辑 shape、在相同顺序下执行，非连续只影响内存布局与 stride，不改变数值；反量化与 matmul 也不依赖输入连续性。
4. 均有限。$x\sim10^3$ 时 `scale_x` 约 $3\times10^3/127\approx24$；$w\sim10^{-3}$ 时 `scale_w` 约 $3\times10^{-3}/127\approx2.4\times10^{-5}$；$|x|/s_x\le127$、$|w|/s_w\le127$，量化仍在 `[-127,127]` 内，不会溢出；`y` 量级约 $K\times10^3\times10^{-3}\sim O(10)$，SQNR 约 43 dB（实测 43.31 dB），有限。

</details>
