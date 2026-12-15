# T2-01 · 多轮对话 SFT Shift-Logits 交叉熵 Loss (手写 LogSumExp 数值稳定版) · 教学讲义

> 难度 Medium / 限时 20 min / 考点 `sft`、`cross-entropy`、`logsumexp`、`numerical-stability`、`masking`、`memory-bound` / 对应场景：多轮图文 SFT 微调（LLaVA / InternVL / TRL SFTTrainer），只有 Assistant 回答 token 参与 loss，System/User prompt、图像 patch、padding 全部置 `-100`。

## 0. 学习目标

- 能手写正确 shift 的自回归交叉熵：`logits[:, :-1, :]` 预测 `labels[:, 1:]`，并说明“位置 $t$ 的 logits 不能预测位置 $t$ 自己的 label”是防标签泄露的硬约束。
- 能手写数值稳定 logsumexp（先减行最大值、指数参数恒 $\le0$、FP32 归约），在 logits 同时含 $\pm1000$ 时输出有限且等于解析值。
- 能用 `gather` 以 $O(1)$ 额外内存取目标 logit（而不是 one-hot 乘 $O(V)$），并正确处理 `ignore_index=-100`：分母是有效 token 数、全 ignore 返回与计算图相连的 0.0、梯度只从有效位置回传。
- 能定位“分母用 $B(S-1)$”和“忘记 shift”两类静默 bug，准确说明前者在单 batch 内只是全局缩放、跨 batch 才体现为有效学习率漂移。

## 1. 题目在考什么

### 考点定位

SFT 交叉熵是每个 LLM/VLM 后训练工程师都会写、但最容易写错的 loss，面试官通常沿四条线追问：

1. **Shift 对齐（防标签泄露）**。自回归语言模型在位置 $t$ 的输出预测 $t+1$ 的 token；训练时必须把 logits 左移一位、labels 右移一位。若直接拿 `logits[:, t]` 去拟合 `labels[:, t]`，模型在真实生成时（训练输入含当前 token 的因果注意力）可以“抄当前输入”，loss 降到接近 0，但 next-token 预测能力完全没训练——这就是最经典的 label leakage。
2. **Masked mean 的分母**。SFT 一条样本里只有 Assistant 回答 token 是监督目标，prompt/图像 patch/padding 的 labels 都是 `-100`。分母必须是有效 token 数 $N_{valid}$，不是总位置数 $B(S-1)$；否则 loss 被系统性缩小（或无谓放大），有效学习率随 prompt 占比漂移。
3. **LogSumExp 的数值稳定**。词表 $V$ 可达 15 万，logits 动态范围很大；手写 `log(exp(logits).sum())` 在 logits 稍大时就溢出为 `inf`、稍负就下溢成 0。稳定写法是先减行最大值再 exp，并把归约放在 float32。
4. **Memory-bound 与融合 kernel**。logits 本身是 $[B,S,V]$ 的巨张量（$B=32,S=2048,V=152064$、FP16 约 19.9 GB），而计算量只有 40 GFLOP 量级；工业实现（Liger Kernel 的 FusedLinearCrossEntropy、Apple 的 Cut Cross-Entropy）都把“LM head 投影 + 交叉熵”融合，避免物化完整 logits，或至少只对有效行做归约。

### 与真实系统的对应

- **HuggingFace Transformers `ForCausalLM`**：内部做 `shift_logits = logits[..., :-1, :].contiguous()`、`shift_labels = labels[..., 1:].contiguous()`，再调用带 `ignore_index=-100` 的交叉熵；`labels` 中 prompt/padding 位置设为 `-100`。
- **TRL `SFTTrainer` / LLaVA / InternVL 的 SFT**：多模态样本构造时，图像占位 token、system/user 轮次全部 mask 成 `-100`，只保留 assistant 回复；图像数量与文本长度都随样本变化，所以分母必须按有效 token 统计。
- **Liger Kernel `FusedLinearCrossEntropy`**：把 LM head 的 `[B,S,D] × [V,D]^T` 与 logsumexp/CE 融合成 Triton kernel，避免把 `[B,S,V]` 写回 HBM；同时用 chunked 方式在寄存器/SRAM 内做 online logsumexp。
- **Apple Cut Cross-Entropy（Wijmans et al., 2024）**：利用 logits 是“hidden × 词表权重”的低秩结构，不物化 logits、按块计算 logsumexp，专门解决大词表 CE 的显存瓶颈。
- **Megatron-LM 的词表并行 CE**：词表切分到多张卡时，logsumexp 需要跨卡 all-reduce；分母的有效 token 数也要跨卡/跨梯度累积步同步——否则等价于本题的“分母写错”。

### 在 24 题体系中的位置

- **前置**：T1-01 到 T1-07（Transformer/VLM 前向：模型产出 logits 之后，本题负责把它变成 loss）、T1-04（自回归生成：推理时的 next-token 预测与训练时的 shift 语义一致）。
- **后续**：T2-03（DPO：对同一套 shift logits 取 log-prob，做偏好对比较）、T2-04（GRPO：per-token log-prob 与 KL）、T2-05（采样器：消费同一条 LM head 输出做温度/Top-K/Top-P）。
- **关联**：T0-04（left-padding 组批：padding 位置必须在 labels 里置 `-100` 并配合 position ids）、T1-05/T1-06（视觉 token 位置不参与 CE 监督）、T3-01（online softmax 与分块 logsumexp）。

## 2. 数学推导

### 2.1 自回归分解与 shift

长度为 $S$ 的序列 $x_0,\dots,x_{S-1}$，自回归模型最大化

$$
\log p_\theta(x_0,\dots,x_{S-1})=\sum_{t=0}^{S-2}\log p_\theta(x_{t+1}\mid x_{\le t}).
$$

模型在位置 $t$ 输出 logits $z_t\in\mathbb{R}^{V}$，经 softmax 得 $p_\theta(\cdot\mid x_{\le t})=\operatorname{softmax}(z_t)$。因此第 $t$ 个位置的 logits 负责预测**第 $t+1$ 个位置**的 label：

$$
\text{shift\_logits}=\text{logits}[:, :-1, :]\in\mathbb{R}^{B\times(S-1)\times V},\qquad
\text{shift\_labels}=\text{labels}[:, 1:]\in\mathbb{R}^{B\times(S-1)}.
$$

两个边界直接由此而来：

- 位置 0 的 label（`labels[:, 0]`）没有前驱 logits 来预测，永远不参与 loss；
- 位置 $S-1$ 的 logits 没有后继 label，永远不产生梯度（测试 `test_gradients_are_finite_and_reach_every_valid_logit` 断言 `logits.grad[:, -1, :]` 全 0）。

特别提醒一个容易算错的点：**Assistant 的第一个 token 通常是被监督的**。若 prompt 占位置 $0\dots p-1$，Assistant 从位置 $p$ 开始，那么位置 $p$ 的 label 由位置 $p-1$（prompt 最后一个 token）的 logits 预测，它属于 `labels[:, 1:]`，因此算有效 token。真正被 shift 丢掉的只有位置 0 的 label。

### 2.2 逐 token 交叉熵与 masked mean

对有效位置 $(b,t)$（$t$ 是 shift 后的下标，$y=\text{shift\_labels}[b,t]\neq\text{ignore\_index}$），目标 logit 为 $z_{b,t,y}$，token loss 为

$$
\ell_{b,t}=-\log\frac{e^{z_{b,t,y}}}{\sum_{v=0}^{V-1}e^{z_{b,t,v}}}
=\underbrace{\log\sum_{v}e^{z_{b,t,v}}}_{\operatorname{LSE}(z_{b,t})}-z_{b,t,y}\ \ge 0.
$$

记有效掩码 $m_{b,t}=\mathbb{1}[\text{shift\_labels}[b,t]\neq -100]$、$N_{valid}=\sum_{b,t}m_{b,t}$，则

$$
\mathcal{L}=\frac{1}{N_{valid}}\sum_{b,t}m_{b,t}\,\ell_{b,t}.
$$

- **为什么是 $N_{valid}$**：每个有效 token 应等权，权重 $1/N_{valid}$。`ignore_index` 位置的 $\ell$ 被置 0 后**不参与分母**。
- **$N_{valid}=0$ 的边界**：整个 batch 没有任何有效 token 时，$0/0$ 会得到 NaN；参考实现提前返回 `logits.sum() * 0.0`——值为 0、形状 0 维、且仍与计算图相连。

### 2.3 数值稳定 LogSumExp

设某行 logits 为 $z\in\mathbb{R}^{V}$，$M=\max_v z_v$。恒等变形：

$$
\operatorname{LSE}(z)=\log\sum_v e^{z_v}
=M+\log\sum_v e^{z_v-M}.
$$

因为 $z_v-M\le0$，指数参数全部落在 $(-\infty,0]$，$\exp$ 结果落在 $(0,1]$，求和落在 $[1,V]$（至少最大项贡献 $e^0=1$），**既不会上溢，也不会出现 log(0)**。最后把 $M$ 加回来即可。若不减 $M$：FP32 下 $e^{88.72}\approx3.40\times10^{38}$ 已是上界，$e^{100}\approx2.69\times10^{43}$ 直接溢出为 `inf`；FP16 更早，$e^{11.09}\approx65500$ 就是上限。溢出后 `log(inf)=inf` 或 `inf/inf=NaN`，整条 loss 作废。

**手算例子 1**：$z=[1000,0,-1000]$。$M=1000$，$z-M=[0,-1000,-2000]$；FP32 下 $e^{-1000}=0$、$e^{-2000}=0$（下溢到 0 无害），$\sum=1$，$\log1=0$，故 $\operatorname{LSE}=1000$。若目标 logit 为 $-1000$，则 $\ell=1000-(-1000)=2000$。整个过程没有出现任何 Inf/NaN；而朴素写法 `exp(1000)=inf`、`log(inf)=inf` 直接失败。

**手算例子 2**：某行 logits $[2,0,-1]$，$M=2$，$e^2+e^0+e^{-1}=7.3891+1+0.3679=8.7569$，$\operatorname{LSE}=\ln(8.7569)=2.16985$；若目标为词表下标 0（logit 2），则 $\ell=2.16985-2=0.16985$。

### 2.4 手算例子 3：shift 对齐与标签泄露对比

取 $B=1,S=4,V=3$：

$$
\text{logits}=\begin{bmatrix}[2,0,-1]\\[0,2,1]\\[-2,1,3]\\[1,1,1]\end{bmatrix},\qquad
\text{labels}=[2,0,1,2].
$$

正确 shift：`shift_logits` 取前 3 行，`shift_labels` 取 `labels[1:]=[0,1,2]`：

| 位置 $t$ | logits 行 | 预测 label | $\operatorname{LSE}$ | token loss |
|---|---|---|---|---|
| 0 | $[2,0,-1]$ | labels[1]=0 | $\ln8.7569=2.16985$ | $2.16985-2=0.16985$ |
| 1 | $[0,2,1]$ | labels[2]=1 | $\ln(1+7.3891+2.7183)=\ln11.1073=2.40761$ | $2.40761-2=0.40761$ |
| 2 | $[-2,1,3]$ | labels[3]=2 | $\ln(0.1353+2.7183+20.0855)=3.13285$ | $3.13285-3=0.13285$ |

$\mathcal{L}=(0.16985+0.40761+0.13285)/3=0.71030/3=0.23677$。

错误做法（不 shift，位置 $t$ 预测自己的 label）：行 0 目标 labels[0]=2 → $\ell=2.16985-(-1)=3.16985$；行 1 目标 labels[1]=0 → $2.40761$；行 2 目标 labels[2]=1 → $3.13285-1=2.13285$；行 3 $[1,1,1]$ 目标 labels[3]=2 → $\ln3=1.09861$；均值 $=(3.16985+2.40761+2.13285+1.09861)/4=2.20223$。与正确值差 1.965，两者都可被 Gate 3 的数值比对区分（测试 `test_shift_alignment_matches_manual_causal_ce` 正是这么构造的）。

### 2.5 分母写错的真实影响

设有效 token 数 $N_{valid}$，总错位位置数 $T=B(S-1)$。错误实现返回

$$
\mathcal{L}_{wrong}=\frac{\sum m\ell}{T}=\frac{N_{valid}}{T}\cdot\mathcal{L}_{correct}.
$$

**在单个 batch 内**，$N_{valid}/T$ 是与样本、位置无关的常数，所有有效 token 的梯度被同一个因子缩放；相对权重并没有改变。因此更准确的说法是：**分母写错等价于把有效学习率乘上 $N_{valid}/T$**；当不同 batch / 梯度累积微批的 ignore 比例不同时，这个因子逐批变化，才会表现为“有效学习率漂移 + 不同 prompt 占比的数据集被隐式重加权”。

以 $S=1024$ 为例：

- 样本 A：User prompt 300、图像 patch 256、Assistant 回答 468 → 有效 token $N_{valid}=468$（468 个回答 label 都落在 `labels[:,1:]` 内），$T=1023$，错误缩放因子 $=468/1023=0.4575$，loss 被缩小 2.19 倍；
- 样本 B：prompt 100、无图像、Assistant 回答 924 → $N_{valid}=924$，错误因子 $=924/1023=0.9032$；
- 若 A、B 分别成批训练，错误实现的梯度尺度之比约 $0.9032/0.4575\approx1.97$，相当于两批数据用了不同的有效学习率；正确实现下每批都按各自的 $N_{valid}$ 归一，per-token 权重一致。

> **meta 勘误**：`meta.yaml` 的 `defense_qa` 写 “$N_{valid}=468-1\approx467$、短样本 $N_{valid}=59$、权重比 $467:59\approx7.9:1$，而正确实现是 $1:1$”。这里有两处偏差：(1) 468 个回答 label 全部在 `labels[:,1:]` 里（见 2.1 节），$N_{valid}=468$，不是 467；短样本 60 个回答对应 $N_{valid}=60$；权重比 $468:60=7.8:1$。(2) 正确实现是“每个 token 等权 $1/N_{valid}$”，因此样本级总权重本来就正比于各自有效 token 数（468:60=7.8:1），并不是 1:1；`buggy_1` 同样保留这个 7.8:1 的相对比例，它改变的是整体缩放因子。`silent_bugs` 中“loss 被系统性缩小 $N_{valid}/(B(S-1))$ 倍、等价于有效学习率随 prompt 占比漂移”是准确的。

### 2.6 Roofline 与显存

SFT CE 是典型 Memory-bound 算子。以 $B=32,S=2048,V=152064$、FP16 logits 为例：

- logits 体积 $=32\times2048\times152064\times2\text{B}=19{,}931{,}410{,}432\text{B}\approx19.93$ GB；
- 读取一遍在 H100（3.35 TB/s）上需 $19.93/3.35\approx5.95$ ms；
- FLOPs 约 $B(S-1)V\times4=32\times2047\times152064\times4\approx3.98\times10^{10}=39.8$ GFLOP，在约 1000 TFLOPS 下仅 $0.04$ ms；两者相差约 150 倍；
- 每个 logit 约 3~4 次运算（exp、加法、比较/gather 等）、FP16 占 2 Byte，算术强度约 $3.5/2\approx1.75$ FLOP/Byte，远低于 H100 的 $\sim300$ FLOP/Byte 脊点。

结论：性能上限 $=$ logits 字节数 / HBM 带宽。工业实现因此走“不物化完整 logits + 融合 logsumexp”的路线（Liger、Cut Cross-Entropy）。另一个可优化点是 **ignore 行**：参考实现为了语义清晰，对所有 $B(S-1)$ 行都算了 LSE，再对 ignore 行用 `torch.where` 归零；若 ignore 比例是 55%，先按 `valid_mask` 过滤行、只对有效行算 LSE 能省下约一半的 exp/归约工作量（但 gather 有效行的实现更复杂，且要保留梯度路径）。`meta.yaml` 中“算术强度 ≈3~4 FLOPs/byte”把“每 logit 的 FLOPs”与“每 Byte 的 FLOPs”混在一起；按 FP16 2 Byte/logit 应为约 1.5~2 FLOP/Byte，结论（Memory-bound）不变。

## 3. 维度推演

### 3.1 输入输出契约（与 `meta.yaml` 的 `io_contract` 一致）

| 名称 | shape | dtype | 约束 |
|---|---|---|---|
| `logits` | `[B, S, V]` | float32（低精度输入内部提升到 float32 计算） | 支持非连续（transpose 后）；$S$ 为序列位置、$V$ 为词表轴 |
| `labels` | `[B, S]`，与 logits 的 `(B,S)` 一致 | `torch.int64` | 取值 $\in[0,V)$ 为监督 token，`-100` 表示不参与 loss（prompt/padding/图像 patch） |
| `ignore_index` | 标量 int，默认 `-100` | int | 自定义时同样生效 |
| 输出 `loss` | 0 维标量 `()` | float32 | 对有效 token 求平均；全 ignore 时恰为 0.0；与 logits 计算图相连 |

注意：输出必须是 **0 维 float32 标量**；即使 logits 是 FP16/BF16，内部也要先提升到 float32 再做 logsumexp 与 gather，最终 loss 为 float32。

### 3.2 五个测试用例

| case | `B,S,V` | ignore 比例 / 特殊构造 | 有效 token 数 $N_{valid}$ | 总错位位置 $B(S-1)$ | 参考 loss | `buggy_1` | `buggy_2` |
|---|---|---|---|---|---|---|---|
| `normal_shift_aligned` | 2,16,32 | 0% ignore，有梯度 | 30 | 30 | 3.98249 | 3.98249（通过） | 3.66707（失败） |
| `prime_partial_ignore` | 2,37,53 | 55% ignore；`labels[-1]` 整行 -100；有梯度 | 16 | 72 | 4.30104 | 0.95579（失败） | 4.39230（失败） |
| `degenerate_all_ignore` | 2,9,16 | 100% ignore | 0 | 16 | 0.0 | 0.0（通过） | 0.0（通过） |
| `degenerate_extreme_logits` | 2,11,24 | 30% ignore；每行 `logits[...,0]=+1000`、`logits[...,1]=-1000` | 12 | 20 | 1082.85095 | 649.71057（失败） | 1076.86597（失败） |
| `noncontiguous_view` | 3,13,40 | 20% ignore；logits 由 `[B,V,S].transpose(1,2)`、labels 由 `[S,B].transpose(0,1)` 构造，均非连续；有梯度 | 28 | 36 | 4.18251 | 3.25306（失败） | 4.03609（失败） |

- `prime_partial_ignore` 的 `all_ignore_sample=True` 把最后一条样本整行置 `-100`：该样本不贡献任何 loss，但不影响其余样本的均值（`test_denominator_is_valid_token_count_not_total_positions` 验证“整批含全 ignore 样本”与“只喂有效样本”结果一致）。
- `normal_shift_aligned` 没有 ignore，$N_{valid}=B(S-1)=30$，所以 `buggy_1` 的分母恰好正确，完全通过——这正是它的静默之处。
- `degenerate_all_ignore` 两者都返回 0.0：`buggy_1` 没有显式 early-return，但 `token_loss` 全 0，除以总位置仍得 0.0；`buggy_2` 有 early-return，也返回 0.0。

### 3.3 `normal_shift_aligned` 的关键中间张量（`B=2,S=16,V=32`）

| 步骤 | 表达式 | shape | 说明 |
|---|---|---|---|
| 输入 | `logits` / `labels` | `[2,16,32]` / `[2,16]` | labels 为 int64 |
| shift labels | `labels[:, 1:]` | `[2,15]` | 丢掉位置 0 的 label |
| 有效掩码 | `shift_labels.ne(-100)` | `[2,15]` bool | 全 True（本 case）；32→30 个位置 |
| 有效计数 | `int(valid_mask.sum().item())` | 标量 | 30 |
| shift logits | `logits[:, :-1, :].to(float32)` | `[2,15,32]` | 丢掉位置 $S-1$ 的 logits |
| 行最大值 | `max(dim=-1, keepdim=True).values` | `[2,15,1]` | 数值稳定用 |
| exp 和 | `exp(shift_logits - row_max).sum(-1)` | `[2,15]` | 每项 $\in(0,1]$，和 $\in[1,32]$ |
| LSE | `log(sum) + row_max.squeeze(-1)` | `[2,15]` | 与输入 logits 同行 |
| safe labels | `masked_fill(~valid_mask, 0)` | `[2,15]` | 防止 gather 越界 |
| 目标 logit | `gather(shift_logits, -1, safe_labels.unsqueeze(-1)).squeeze(-1)` | `[2,15]` | 额外内存 $O(B(S-1))$，远小于 one-hot 的 $O(B(S-1)V)$ |
| token loss | `LSE - target`，再 `where(valid, ·, 0)` | `[2,15]` | 无效位置严格 0 |
| 输出 | `token_loss.sum() / 30.0` | `()` | 0 维 float32 |

### 3.4 非连续输入（`noncontiguous_view`：`B=3,S=13,V=40`）

- `logits` 由 `randn((3, 40, 13)).transpose(1, 2)` 得到：逻辑 `[3,13,40]`，stride 为 `(520, 1, 13)`，非连续；
- `labels` 由 `[13,3]` 的随机 token/掩码转置得到：逻辑 `[3,13]`，非连续；
- 切片 `logits[:, :-1, :]`、`labels[:, 1:]` 仍是非连续视图；`.to(torch.float32)` 在 dtype 已匹配时是 no-op（不复制）；`max`、`exp`、`sum`、`gather`、`where` 都直接支持任意 stride，所以无需 `.contiguous()`；
- 输出 0 维标量；实测与连续版本数值一致（`test_noncontiguous_input_matches_contiguous`）。

### 3.5 退化边界

- **全 ignore**：`shift_labels` 全 `-100`，`valid_count=0` → 直接返回 `logits.sum() * 0.0`（0 维 float32，与计算图相连）；不进入 logsumexp，避免任何 0/0。
- **$S=1$**：`shift_labels = labels[:, 1:]` 形状 `[B,0]`，`valid_count=0` → 同样走 early-return，返回 0.0（可能是 `-0.0` 但数值为 0）；不会因空张量报错。
- **极端 logits**：`degenerate_extreme_logits` 每行同时有 `+1000` 与 `-1000`，稳定 logsumexp 必须能处理。注意该 case 的参考 loss 高达 1082.85——因为有些位置的目标 token 落在 logit `-1000` 或普通值上，与 `+1000` 的最大值形成约 1000~2000 的差距，这是完全合理的有限大 loss。
- **自定义 `ignore_index`**：参考实现用 `shift_labels.ne(ignore_index)`；`safe_labels = masked_fill(~valid_mask, 0)`，因此 `ignore_index` 可以是 `-1`、`-100` 等任意值，只要不落在 `[0,V)` 里当有效 token。

## 4. 参考实现逐段精讲

### 4.1 形状校验与 shift 优先

```python
if logits.dim() != 3:
    raise ValueError(f"logits must be [B, S, V], got shape {tuple(logits.shape)}")
if labels.shape != logits.shape[:2]:
    raise ValueError(f"labels must be [B, S] = {tuple(logits.shape[:2])}, got {tuple(labels.shape)}")

shift_labels = labels[:, 1:]
valid_mask = shift_labels.ne(ignore_index)
valid_count = int(valid_mask.sum().item())
```

- 先校验 `logits` 三维、`labels` 的形状恰为 `(B,S)`；`labels` 的 dtype 在契约里是 int64（`gather` 要求 int64 索引，若传 int32 会报错）。
- **先 shift labels 再算 mask**：有效位置取决于“预测目标”是否被 ignore，而不是“当前位置”是否被 ignore。例如位置 $t$ 的 label 被 ignore、但位置 $t+1$ 的 label 有效时，位置 $t$ 的 logits 仍需预测位置 $t+1$ 的 label，位置 $t$ 是有效的。若误用 `labels.ne(-100)` 不 shift，就会把“当前 token 是否被 supervise”与“该行是否产生 loss”错位。
- `int(valid_mask.sum().item())` 会把一个标量从设备同步回 CPU（一次 sync）。在单卡训练里这通常可接受；在 CUDA Graph / 编译图里会打断捕获，生产实现会把分母作为设备端张量参与除法，或在融合 kernel 内归约。

### 4.2 全 ignore 的安全返回

```python
if valid_count == 0:
    return logits.sum() * 0.0
```

- 若直接 `token_loss.sum() / 0.0`，会得到 `0/0 = NaN` 或 `x/0 = inf`；全 ignore 的 batch 在真实训练里会出现（例如某条样本只有系统提示、或 collator 出错），必须安全返回。
- `logits.sum() * 0.0` 而不是 `torch.tensor(0.0)`：前者仍与 `logits` 的计算图相连，`loss.requires_grad=True`、`loss.backward()` 可行（所有梯度为 0），对 DDP/FSDP 的“必须 backward 同一计算图”要求友好；后者会断开计算图，在某些 trainer 里触发 `element 0 of tensors does not require grad` 或 DDP 报错。注意 `logits.sum()` 会读一遍所有 logits（额外带宽），生产实现可用 `logits.new_zeros(())` 配合 `logits.requires_grad` 的判断或 `torch.zeros` 加 `logits.sum()*0` 的轻量写法；本题参考实现为了“一定连图”选了最直接的方式。
- 由于先 `sum()` 再乘 0，若 logits 含 `inf/NaN`，`sum` 可能变成 `inf`、`inf * 0 = NaN`；正常训练输入有限，若担心极端值，可改为 `(logits * 0).sum()` 或只取有限部分。本题测试的全 ignore 用例输入为普通有限值。

### 4.3 数值稳定 logsumexp

```python
shift_logits = logits[:, :-1, :].to(torch.float32)
row_max = shift_logits.max(dim=-1, keepdim=True).values
logsumexp = torch.log(torch.exp(shift_logits - row_max).sum(dim=-1)) + row_max.squeeze(-1)
```

- 先切片再 `.to(float32)`：避免把无用的最后一个位置 $S-1$ 也拷贝/计算；低精度输入在这里统一提升到 FP32。
- `row_max` 形状 `[B,S-1,1]`，广播相减后每行指数参数 $\le0$；`sum(dim=-1)` 得 `[B,S-1]`，取值 $\in[1,V]$；`log` 安全；`+ row_max.squeeze(-1)` 还原回原量级。
- 这正是 `torch.logsumexp` 的内部逻辑；参考实现手写出来，一是满足“禁止 `F.cross_entropy` / `nn.CrossEntropyLoss` / `F.log_softmax`”的要求，二是把“减 max”这一步显式展示给读者。
- 对比“不稳定写法”：`torch.log(torch.exp(shift_logits).sum(-1))` 在 logits 含 1000 时直接 `exp(1000)=inf`；`torch.logsumexp` 虽然安全，但手写能证明你理解了稳定性的来源。

### 4.4 目标 logit 的 gather 与掩码

```python
safe_labels = shift_labels.masked_fill(~valid_mask, 0)
target_logits = torch.gather(shift_logits, -1, safe_labels.unsqueeze(-1)).squeeze(-1)
token_loss = logsumexp - target_logits
token_loss = torch.where(valid_mask, token_loss, torch.zeros_like(token_loss))
```

- 为什么先 `masked_fill`：`gather` 的索引必须落在 `[0,V)`，而 `shift_labels` 在 ignore 位置是 `-100`（或自定义 ignore 值），直接 `gather` 会触发越界错误。把无效位置替换成 0（合法下标）后 `gather` 不会越界；这些位置的结果随后会被 `where` 置 0，因此“取了哪个 token 的 logit”无关紧要。
- `gather(shift_logits, -1, safe_labels.unsqueeze(-1))`：沿最后一维（词表）按索引取数，输出 `[B,S-1,1]`，`.squeeze(-1)` 得 `[B,S-1]`。与 one-hot 相乘相比：`one-hot [B,S-1,V] × logits` 需要额外 $O(B(S-1)V)$ 内存与 $O(B(S-1)V)$ 次乘加，而 `gather` 只读 $B(S-1)$ 个数。
- `torch.where(valid_mask, token_loss, zeros)`：无效位置严格置 0（不是乘 0，避免 `0*inf` 之后仍可能产生 NaN 的边界），且反向时无效位置梯度为 0。
- 注意：`token_loss = logsumexp - target_logits` 在数值上应 $\ge0$（因为 target logit $\le$ LSE）；FP32 下可能出现 $-10^{-7}$ 量级的舍入负值，但在本实现中 `where` 与均值后不影响非负性断言（测试容差 `loss < -1e-6` 才算失败）。若严格要求非负，可在最后 `.clamp_min(0)`，但会改变梯度语义，一般不额外 clamp。

### 4.5 用有效 token 数作分母

```python
return token_loss.sum() / float(valid_count)
```

- `token_loss.sum()` 是 0 维 float32；除以 Python float `valid_count` 保持 float32；返回 0 维标量。
- 分母必须是 `valid_count`，不是 `logits.shape[0] * (logits.shape[1] - 1)`。`buggy_1` 的错误正是后者。
- 注意 `valid_mask` 是在 shift 之后、按 `ignore_index` 统计的；不要在 shift 之前统计（会把位置 0 的 label 也算进去；若位置 0 的 label 是有效 token，会多算 1）。
- 分布式/梯度累积时，分母要跨卡、跨累积步求和再除（等价于全局有效 token 数）；否则每一步的有效学习率仍会随 local ignore 比例漂移。这也是“分母”语义在工程上最重要的延伸。

### 4.6 不变量与检查点

1. **Shift 对齐**：位置 $t$ 的 logits 预测 `labels[:, t+1]`；`logits[:, -1, :]` 梯度严格为 0（`test_gradients_are_finite_and_reach_every_valid_logit`）。
2. **分母语义**：含部分 ignore 时，loss 等于“只对有效 token 求和 / 有效 token 数”；一条样本整行 ignore 不改变结果（`test_denominator_is_valid_token_count_not_total_positions`）。
3. **全 ignore**：返回精确 0.0，无 NaN，且（正常路径下）形状 0 维 float32。
4. **数值稳定**：logits 含 $\pm1000$ 时有限；用手算例 $[1000,0,-1000]$、目标 $-1000$ 得到 2000.0。
5. **非连续**：非连续 logits/labels 与连续版本一致。
6. **输出契约**：0 维、float32、非负、有限；存在有效 token 时 `> 0`；`logits.requires_grad=True` 时 `loss.requires_grad=True`。
7. **梯度有限且可达**：每个有效位置的 logits 都会收到梯度；无效位置与最后一个位置为 0。

## 5. 静默 Bug 复盘

### 5.1 变体 1：分母用了总 Token 数 $B(S-1)$ 而非有效 Token 数

- **注入的根因**：`buggy_1.py` 的 shift、logsumexp、gather、mask 全部正确，只在最后一行：
```python
total_positions = logits.shape[0] * (logits.shape[1] - 1)
return token_loss.sum() / float(total_positions)
```
  注意 `buggy_1` 也没有 `valid_count == 0` 的 early-return，但全 ignore 时 `token_loss` 全 0、除以总位置仍得 0.0，所以全 ignore 用例同样通过。
- **为什么静默**：没有 ignore 位置的 `normal_shift_aligned` 中 $N_{valid}=B(S-1)=30$，错误分母与正确分母恰好相等，loss 完全一致（3.98249）；`degenerate_all_ignore` 两者都返回 0.0。只有存在 `-100` 的 case 才暴露，且 loss 仍有限、shape/dtype 合法、梯度照常回传，只是整体被缩放。
- **暴露数据**：`prime_partial_ignore`（$N_{valid}=16$、$B(S-1)=72$，缩放因子 $16/72=0.2222$）：参考 4.30104 → buggy 0.95579，最大绝对差 3.34526；`degenerate_extreme_logits`（$12/20=0.6$）：1082.85095 → 649.71057，差 433.14；`noncontiguous_view`（$28/36=0.7778$）：4.18251 → 3.25306，差 0.929446。
- **最小修复**：把分母换成 `float(valid_mask.sum().item())`（或先算 `valid_count` 再除）；同时补上 `valid_count == 0` 的安全返回（或确认 `token_loss.sum()/max(valid_count,1)` 在语义上可接受，但推荐显式返回 0）。
- **测试如何抓住**：Gate 3 在 `prime_partial_ignore` 上最大绝对差 3.34526 → `NUMERICAL_FAIL`；`degenerate_extreme_logits` 与 `noncontiguous_view` 同样失败；`normal_shift_aligned` 与 `degenerate_all_ignore` 通过。pytest 的 `test_denominator_is_valid_token_count_not_total_positions` 直接用“整批含全 ignore 样本 vs 只喂有效样本”构造对比，并断言与 $B(S-1)$ 分母的版本差 $>10^{-3}$。

### 5.2 变体 2：忘记做 `:-1` / `1:` 的 shift 错位（标签泄露）

- **注入的根因**：`buggy_2.py` 把 `shift_logits = logits`、`shift_labels = labels`（都取完整的 `[B,S]`），mask 与分母都按完整 `[B,S]` 统计；其余 logsumexp、gather、`where`、early-return 全部正确。
- **为什么静默**：形状、dtype、有限性、梯度、全 ignore 返回 0.0 全部合法，不抛异常；它甚至“内部自洽”（分母 $N_{valid}$ 与 token_loss 的 $S$ 个位置一致），单看 loss 数值无法发现错误。`degenerate_all_ignore` 仍返回 0.0。
- **后果与测试表现**：在真实文本训练中，位置 $t$ 的 hidden state 经因果注意力已经包含 token $t$ 本身，模型可以“抄当前输入”，所以 loss 会明显低于正确值、训练后完全不能 next-token 生成。在测试的随机 logits/labels 上，差异方向不固定：`normal_shift_aligned` 参考 3.98249 vs buggy 3.66707（差 0.315427）；`prime_partial_ignore` 参考 4.30104 vs buggy 4.39230（差 0.091257）；`degenerate_extreme_logits` 1082.85095 vs 1076.86597（差 5.98499）；`noncontiguous_view` 4.18251 vs 4.03609（差 0.146415）。这也说明“loss 看起来合理”绝不能作为 shift 写对的证据。
- **最小修复**：恢复错位：
```python
shift_labels = labels[:, 1:]
shift_logits = logits[:, :-1, :].to(torch.float32)
```
  并保证 `valid_mask` 由 `shift_labels` 统计、分母用 `shift_labels` 的有效数。
- **测试如何抓住**：Gate 3 在 `normal_shift_aligned` 上最大绝对差 0.315427 → `NUMERICAL_FAIL`；`prime_partial_ignore`、`degenerate_extreme_logits`、`noncontiguous_view` 均失败；`degenerate_all_ignore` 通过。pytest 的 `test_shift_alignment_matches_manual_causal_ce` 用手工构造的 4×3 logits 对比 shift 与 unshift 两种均值；`test_gradients_are_finite_and_reach_every_valid_logit` 断言最后一个位置的梯度为 0，也能直接识别“没有 shift”。

### 5.3 Bug 复盘总表

| 变体 | 根因 | 触发条件 | 被哪个 case 抓到（Gate 3 数值） | 修复方式 |
|---|---|---|---|---|
| `buggy_1.py` | 分母用 $B(S-1)$，把 ignore 位置也计入平均 | 存在 `-100` 且比例 $\neq0$；无 ignore 或全 ignore 时不可见 | `prime_partial_ignore`（3.34526）、`degenerate_extreme_logits`（433.14）、`noncontiguous_view`（0.929446）；`normal_shift_aligned`、`degenerate_all_ignore` 通过 | 分母改为 `valid_mask.sum()`；补 `valid_count==0` 安全返回 |
| `buggy_2.py` | 未做 `logits[:, :-1, :]` 与 `labels[:, 1:]` 错位 | 任何 $S\ge2$ 的输入；全 ignore 时不可见 | `normal_shift_aligned`（0.315427）、`prime_partial_ignore`（0.091257）、`degenerate_extreme_logits`（5.98499）、`noncontiguous_view`（0.146415）；`degenerate_all_ignore` 通过 | 恢复 shift，并用 `shift_labels` 统计 mask 与分母 |

## 6. 面试防伪追问

### 追问 1：在多轮图文 VLM SFT 微调中，图像 Patch 位置和 User Prompt 位置的 labels 应该设为什么？哪些位置真正参与梯度回传？

**标准回答**：只有“模型需要生成的 Assistant 回答 token”位置保留真实 token id；System Prompt、User 轮次、图像占位符（`<image>` / 连续的 image patch token）、以及 batch 内的 padding 位置，labels 一律置 `ignore_index=-100`。计算时先 shift：位置 $t-1$ 的 logits 预测位置 $t$ 的 label；因此序列首 token（位置 0）的 label 天然不参与 loss，Assistant 的第一个 token 仍由它前一个位置（prompt 末尾）的 logits 预测而受到监督。梯度只会从“`labels[t] != -100` 且 $t\ge1$”的有效 token 回传：它对应位置 $t-1$ 的 logits，再经 LM head 回传到位置 $t-1$ 的 hidden state。图像 patch 本身通过视觉编码器前向参与计算，但它们的输出位置不承担 CE 监督（不产生 loss 梯度）；只有后续文本 token 的注意力回看图像时，才把梯度间接传回视觉侧（若视觉塔未冻结）。这和 T1-06 的 cross-attn / T1-05 的 patch 投影是同一套监督语义。

**数字核算**：设一条样本 $S=1024$ token：User prompt 300、图像 patch 256、Assistant 回答 468。468 个回答 label 全部位于位置 556..1023，均在 `labels[:, 1:]` 内，故 $N_{valid}=468$；错位位置总数 $B(S-1)=1023$；若误用总位置数作分母，loss 被缩小 $468/1023=0.4575$ 倍（相当于有效学习率只有 0.4575）。若同一 batch 里另一条短样本只有 60 个回答 token（$N_{valid}=60$），在正确实现下每个 token 权重都是 $1/(468+60)=1/528$，样本级总权重比 468:60=7.8:1；`buggy_1` 下每个 token 权重 $1/(2\times1023)=1/2046$，样本级总权重比仍是 468:60=7.8:1，但整体多乘了 $528/2046=0.258$——所以单个 batch 内它是全局缩放，跨 batch（如 prompt 占比不同）才表现为有效学习率漂移。注意 `meta.yaml` 写的“$N_{valid}=467$、权重比 467:59、正确实现 1:1”有误：应为 468、60、7.8:1（详见 2.5 节勘误）。

### 追问 2：为什么 SFT 的交叉熵要在 float32 里手写 logsumexp？直接 `exp(logits)` 再 `log` 会怎样？

**标准回答**：logits 的动态范围可以远超 FP16/BF16 的指数范围：长上下文、温度缩放或未归一化 LM head 下，单个位置最大 logit 到 60~100 很常见。FP16 的 `exp(11.09)` 就接近 65504 上限，`exp(100)` 直接溢出为 `Inf`；而 `exp(-1000)` 下溢成 0。若先 `exp` 再 `log`，会出现“溢出 `Inf` → `Inf/Inf` 或 `log(Inf)=Inf`”以及“所有项下溢 → `sum=0` → `log(0)=-Inf`”两类 NaN 来源。稳定写法先减行最大值 $M$，指数参数全部 $\le0$，求和落在 $[1,V]$，不会溢出，也不会出现 log(0)；最后加回 $M$。BF16 只有 7 位尾数，归约必须在 FP32 中做；目标 logit 用 `gather` 取出（$O(1)$ 额外内存），而不是对 one-hot 做乘法（$O(V)$）。

**数字核算**：以某行 logits $[1000,0,-1000]$ 为例：不稳定写法 `exp(1000)=Inf → sum=Inf → log(Inf)=Inf`，loss 出现 Inf/NaN；稳定写法 $M=1000$，指数参数 $[0,-1000,-2000]$，$\sum\exp=1+0+0=1$，$\log(\sum)=0$，$\operatorname{LSE}=1000+0=1000$。若目标 logit 为 $-1000$，token loss $=1000-(-1000)=2000$，全程有限，误差只取决于最大 logit 与其它项的间隙。FP32 上溢阈值约 $\ln(3.4028\times10^{38})\approx88.72$；FP16 约为 $\ln65504\approx11.09$。

### 追问 3：为什么全 ignore 要返回 0.0 而不是 NaN？`logits.sum() * 0.0` 与 `torch.tensor(0.0)` 有什么区别？

**标准回答**：全 ignore 时 $N_{valid}=0$，若按公式直接除会得到 $0/0=\mathrm{NaN}$（或 `x/0=inf`）；NaN 一旦进入 DDP/优化器会污染所有参数，所以必须提前返回 0。返回 `logits.sum() * 0.0` 而不是常量张量 `torch.tensor(0.0)` 的原因：前者仍挂在 `logits` 的计算图上，`loss.requires_grad=True`，可以直接 `loss.backward()`（所有梯度为 0），满足 DDP/FSDP“每个 rank 必须对同一计算图做一次 backward”的约束；后者是叶子常量、`requires_grad=False`，调用 backward 会报 `element 0 of tensors does not require grad`，或者在有梯度累积的 trainer 里造成逻辑分支不一致。代价是 `logits.sum()` 会读一遍全张量；更轻量的写法可用 `logits.new_zeros(())` 并让调用方在 `requires_grad` 场景下特殊处理，或 `(logits * 0.0).sum()`（同样读一遍，但避免大值求和后再乘 0 的 `inf*0` 风险）。

**数字核算**：设全 ignore 的 batch $B=2,S=4$，`buggy_1` 把 `token_loss=0` 除以 $B(S-1)=6$ 得 0.0，也安全；但若分母实现成“先 `valid_mask.sum()` 再除”且不 early-return，则 $0/0=\mathrm{NaN}$。测试 `test_all_ignore_returns_exactly_zero` 用含 $+1000$ 与 $-1000$ 的 logits、全 `-100` labels，断言 `float(loss)==0.0` 且有限；参考实现走 early-return，值为 `logits.sum()*0.0`。

### 追问 4（meta 之外）：$B=32,S=2048,V=152064$、FP16 的 logits 有 19.9 GB，为什么说这个 loss 是 Memory-bound？融合 kernel 怎么做？词表并行时又要注意什么？

**标准回答**：logits 体积 $19.93$ GB，读取一遍在 3.35 TB/s 上约 5.95 ms；而计算量只有约 40 GFLOP，在约 1000 TFLOPS 下约 0.04 ms，相差约 150 倍；每 logit 约 3~4 次运算、FP16 2 Byte，算术强度约 1.5~2 FLOP/Byte，远低于 H100 约 300 FLOP/Byte 的脊点，所以瓶颈是 HBM 带宽。融合 kernel（Liger 的 FusedLinearCrossEntropy、Cut Cross-Entropy）的核心是**不把 `[B,S,V]` 完整 logits 写回 HBM**：在分块循环里对每个 vocab chunk 算 `hidden @ W_chunk^T`，在线更新每行的运行最大值与 sum-exp（online logsumexp），最后用目标 logit 与 LSE 得 loss，整个前向只需保存每行的 LSE（或少量统计量）供反向使用；反向时再按块重算/重读。词表并行（Megatron-LM 式）时，logits 按词表切分到多卡：LSE 需要跨卡 all-reduce（或等价的 log-sum-exp 合并），分母 $N_{valid}$ 需要跨卡、跨梯度累积步求和；否则每个 rank 的分母只统计本地有效 token，等价于本题“分母写错”，而且不同卡的 ignore 比例不同时，梯度尺度不一致。另外可以先按 `valid_mask` 过滤行：ignore 比例 55% 时，只对 45% 的有效行做 LSE 可省约一半归约量；参考实现为了语义清晰没有做这一优化。

## 7. 常见误区与边界清单

1. **忘记 shift 或 shift 方向写反**。错误写法：`shift_logits = logits`、`shift_labels = labels`（标签泄露）；或 `logits[:, 1:]` 配 `labels[:, :-1]`（用后一个位置预测前一个位置，方向反了）。正确写法：`logits[:, :-1, :]` 配 `labels[:, 1:]`。现象：无异常、loss 看似合理，但模型学会“抄当前输入”，不能生成；`logits[:, -1, :]` 梯度不为 0 也是信号。对应 edge case：严格执行 `logits[..., :-1, :]` 与 `labels[..., 1:]` 错位预测对齐。
2. **全 ignore 时 0/0 产生 NaN**。错误写法：先算 `valid_count = valid_mask.sum()` 再直接 `token_loss.sum() / valid_count`，不判断 0；或返回 `torch.tensor(0.0)` 切断计算图。正确写法：`if valid_count == 0: return logits.sum() * 0.0`。对应 edge case：全部 token 被 ignore 时返回 0.0 而非 NaN。
3. **logsumexp 不先减最大值**。错误写法：`torch.log(torch.exp(logits).sum(-1))`。现象：logits 含 ±1000 时 `exp(1000)=inf`、loss 变 inf/NaN；FP16 下更早溢出（>11.09）。正确写法：`row_max = logits.max(-1, keepdim=True).values; lse = torch.log(torch.exp(logits - row_max).sum(-1)) + row_max.squeeze(-1)`；或直接用 `torch.logsumexp`。对应 edge case：logits 含极值 $[-1000,1000]$。
4. **分母用 $B(S-1)$ 而不是有效 token 数**。错误写法：`token_loss.sum() / (B * (S - 1))`。现象：无 ignore 时完全正确；有 ignore 时 loss 被缩小 $N_{valid}/(B(S-1))$ 倍（`prime_partial_ignore` 为 16/72→loss 从 4.30 变 0.956）；单 batch 内是全局缩放，跨 batch 变成有效学习率漂移。正确写法：`token_loss.sum() / float(valid_mask.sum().item())`；分布式/梯度累积时跨卡、跨步求和分母。对应 edge case：分母必须是有效非 -100 token 数量。
5. **用 `labels.ne(-100)` 在 shift 之前统计 mask**。错误写法：`valid_mask = labels.ne(-100)` 再与 `logits[:, :-1]` 配；会把“当前位置是否被监督”与“该行是否产生 loss”错位（位置 $t$ 的行预测的是 $t+1$ 的 label）。正确写法：先 `shift_labels = labels[:, 1:]`，再 `valid_mask = shift_labels.ne(ignore_index)`。
6. **gather 时直接用含 -100 的 labels**。错误写法：`torch.gather(shift_logits, -1, shift_labels.unsqueeze(-1))`；`-100` 越界直接报 `index out of bounds`。正确写法：`safe_labels = shift_labels.masked_fill(~valid_mask, 0)` 再 gather，最后用 `where` 将无效位置置 0。自定义 `ignore_index` 同理（不能假设它是 -100 或 0）。
7. **用 one-hot 乘 logits 取目标**。错误写法：`torch.nn.functional.one_hot(shift_labels.clamp(min=0), V) * shift_logits`；会多出 $[B,S-1,V]$ 的临时张量与 $O(B(S-1)V)$ 次乘法，违背 memory-bound 场景的优化目标。正确写法：`gather` 取目标 logit，额外内存 $O(B(S-1))$。
8. **非连续 logits/labels 依赖 `.view()`**。错误写法：对 `logits.transpose(1,2)` 或转置后的 labels 调 `.view()`；会报 stride 错误。正确写法：切片、`max`、`exp`、`sum`、`gather`、`where` 都直接支持非连续；需要展平时用 `reshape` 或先 `.contiguous()`。对应 edge case：非连续 logits/labels 必须能直接处理。
9. **dtype 处理错误**。错误写法：FP16 输入直接在 FP16 下 `exp`、或 `gather` 后返回 FP16 标量；会出现溢出或违反“输出 float32 标量”。正确写法：`shift_logits = logits[:, :-1, :].to(torch.float32)`；`token_loss.sum()` 为 float32；除以 Python float 仍为 float32。`labels` 必须是 int64（gather 要求），不要转 float。
10. **破坏计算图**。错误写法：在 loss 计算里 `.item()`、`.detach()`、`torch.tensor(float(loss))`；导致 `loss.requires_grad=False` 或某些参数梯度缺失。正确写法：只在统计 `valid_count` 时用 `.item()`（一次设备同步），loss 主体保持张量运算；全 ignore 分支用 `logits.sum()*0.0` 连图。
11. **边界 $S=1$ 或全 ignore 样本**。错误写法：假设 $S\ge2$；$S=1$ 时 `logits[:, :-1, :]` 为空，若未走 early-return 会除 0。正确写法：先统计 `valid_count`（shift 后），为 0 直接返回连图的 0.0；单条样本全 ignore 不强制整批返回 0，只让它贡献 0 且不计入分母。
12. **性能陷阱**：对所有行（含 ignore 行）都算 LSE 再屏蔽；`valid_mask.sum().item()` 在 CUDA Graph 内同步；`logits.sum()` 在 all-ignore 路径读全张量；在 CPU 上用 Python 循环逐 token 计算。面试时能指出“先过滤有效行 / 融合 LM head 与 CE / 避免 `.item()` 同步”会是明显加分项。

## 8. 延伸与关联

### 关联题目

- **T2-03 · Direct Preference Optimization (DPO)**：DPO 在同一套 shift logits 上取 `log p(y|x)` 的序列求和，再比较偏好/非偏好与参考模型的对数比；本题的 shift、mask、log-prob 计算是 DPO 的前置。
- **T2-04 · GRPO 组内相对优势与 KL 惩罚**：GRPO 需要 per-token log-prob（同样是 shift logits + gather）与参考模型 KL；忽略 prompt token 的做法与本题一致。
- **T2-05 · 自回归推理采样器**：采样器消费同一条 LM head 输出（`[B,V]` 或 `[V]`），与本题在训练侧的 CE 形成“训练/推理同一分布”的对照。
- **T1-04 · KV Cache Prefill/Decode**：推理时位置 $t$ 的 logits 预测 $t+1$，与训练 shift 语义必须一致；KV Cache 错位或 RoPE 偏移会直接表现为“训练正常、推理崩”。
- **T1-05 / T1-06 · 视觉 token 与多模态适配**：图像 patch 位置在 SFT labels 中置 `-100`；视觉 token 数量影响序列长度与 $N_{valid}$ 之外的计算量。
- **T0-04 · Left-Padding 动态组批与 Position IDs**：padding 位置必须在 labels 中置 `-100`；left-padding 下还要保证 shift 后的有效范围与 position ids 正确。

### 推荐论文与源码

- **Liger Kernel**：LinkedIn, *Liger Kernel: Efficient Triton Kernels for LLM Training*, 2024（FusedLinearCrossEntropy 等融合算子）。
- **Cut Cross-Entropy**：Wijmans et al., *Cut Your Losses in Large-Vocabulary Language Models*, 2024（不物化 logits 的分块 CE）。
- **PyTorch 文档**：`torch.nn.functional.cross_entropy`（`ignore_index` 语义）、`torch.logsumexp`、`torch.gather`、`torch.Tensor.diagonal`。
- **HuggingFace Transformers 源码**：`ForCausalLM` 的 `shift_logits` / `shift_labels` 实现；**TRL** 的 `SFTTrainer` / `DataCollatorForCompletionOnlyLM`（把 prompt 位置 label 置 `-100`）。
- **Megatron-LM**：词表并行交叉熵与跨卡 logsumexp 的工程实现（`vocab_parallel_cross_entropy`）。
- **LLaVA / InternVL**：多模态 SFT 数据构造中图像 token 的 label mask 处理。

### 下一题怎么学

先独立在 `starter.py` 实现 `causal_sft_loss`，写完后用三条自检：手算 4×3 例子是否得 0.23677；`logits` 含 ±1000 时是否有限且等于 2000；全 ignore 时是否恰为 0.0 且 `loss.requires_grad` 符合预期。通过后学 T2-03（DPO）：把本题的 `log p(token)` 按序列求和，观察“shift + mask + gather”如何复用在偏好损失里；或者学 T2-05 采样器，理解训练时的 CE 与推理时的温度/Top-K/Top-P 如何共享同一组 logits。

## 9. 自测题

**Q1（数值核算）** 对 $B=1$、$S=4$、$V=3$ 的 logits $\begin{bmatrix}[2,0,-1]\\[0,2,1]\\[-2,1,3]\\[1,1,1]\end{bmatrix}$ 与 labels $[2,0,1,2]$：按参考实现手算 loss；若不 shift 直接预测自身 label，loss 是多少？

**Q2（找错题）** 下面实现有至少四处错误，请指出并修复：

```python
logits = logits.to(torch.float32)
valid = labels.ne(-100)
row_max = logits.max(dim=-1, keepdim=True).values
lse = torch.log(torch.exp(logits).sum(dim=-1))
target = torch.gather(logits, -1, labels.unsqueeze(-1)).squeeze(-1)
token_loss = torch.where(valid, lse - target, torch.zeros_like(lse))
return token_loss.sum() / (logits.shape[0] * logits.shape[1])
```

**Q3（数值核算）** 设某行 logits 为 $[1000,0,-1000]$，目标 token 的 logit 为 $-1000$。写出稳定 logsumexp 的计算过程与最终 loss；说明朴素写法在哪一步溢出，FP32 与 FP16 的 `exp` 上溢阈值分别是多少。

**Q4（设计题）** $S=1024$：样本 A 有 User prompt 300、图像 patch 256、Assistant 回答 468；样本 B 有 prompt 100、无图像、Assistant 回答 924。分别计算正确实现与 `buggy_1` 实现下每个有效 token 的权重、两批梯度尺度之比，并据此说明“分母写错”到底改变了什么。

<details>
<summary>参考答案（先独立做完再看）</summary>

**A1**：正确 shift 后：位置 0 的 logits $[2,0,-1]$ 预测 labels[1]=0，LSE $=\ln(e^2+1+e^{-1})=\ln8.7569=2.16985$，loss $=2.16985-2=0.16985$；位置 1 的 $[0,2,1]$ 预测 labels[2]=1，LSE $=\ln(1+e^2+e)=\ln11.1073=2.40761$，loss $=2.40761-2=0.40761$；位置 2 的 $[-2,1,3]$ 预测 labels[3]=2，LSE $=\ln(e^{-2}+e+e^3)=\ln22.9391=3.13285$，loss $=3.13285-3=0.13285$；$N_{valid}=3$，$\mathcal{L}=(0.16985+0.40761+0.13285)/3=0.23677$。不 shift：行 0 目标 labels[0]=2（logit $-1$）→ $3.16985$；行 1 目标 labels[1]=0（logit 0）→ $2.40761$；行 2 目标 labels[2]=1（logit 1）→ $2.13285$；行 3 目标 labels[3]=2（logit 1）→ $\ln3=1.09861$；均值 $(3.16985+2.40761+2.13285+1.09861)/4=2.20223$。

**A2**：四处错误（外加两处可改进点）。
1. 未做 shift：`valid` 用完整 labels，`logits` 也是完整 $S$；应改为 `shift_labels = labels[:, 1:]`、`shift_logits = logits[:, :-1, :].to(torch.float32)`，并基于 `shift_labels` 计算 `valid`。
2. logsumexp 没有减行最大值：`torch.log(torch.exp(logits).sum(dim=-1))` 在 logits=±1000 时溢出为 inf；应改为 `lse = torch.log(torch.exp(shift_logits - row_max).sum(dim=-1)) + row_max.squeeze(-1)`，其中 `row_max = shift_logits.max(dim=-1, keepdim=True).values`。
3. `gather` 直接用 `labels`：`-100` 会越界；应 `safe_labels = shift_labels.masked_fill(~valid, 0)` 再 `gather(shift_logits, -1, safe_labels.unsqueeze(-1)).squeeze(-1)`。
4. 分母用了 `B*S`：应为有效 token 数 `valid.sum()`；同时补 `if valid_count == 0: return logits.sum() * 0.0`。
（可改进：先 shift 再 `.to(float32)` 省掉最后一个位置；`where` 的零张量应与 `lse` 同 dtype/device；`token_loss` 在无效位置已置 0，但 `valid.sum()` 要基于 shift 后的 mask。）

**A3**：$M=\max(1000,0,-1000)=1000$；$z-M=[0,-1000,-2000]$；FP32 下 $e^{-1000}=0$、$e^{-2000}=0$，$\sum\exp=1+0+0=1$；$\log1=0$；$\operatorname{LSE}=1000+0=1000$；目标 logit 为 $-1000$，故 $\ell=1000-(-1000)=2000$。朴素写法 `exp(1000)` 在 FP32 下超过 $3.4028\times10^{38}$ 直接为 `inf`，随后 `sum=inf`、`log(inf)=inf`（或 `inf/inf=NaN`）。FP32 的上溢阈值约 $\ln(3.4028\times10^{38})\approx88.72$；FP16 的最大有限值约 65504，阈值约 $\ln65504\approx11.09$。

**A4**：样本 A：468 个回答 label 均在 `labels[:,1:]` 内 → $N_{valid}=468$；样本 B：$N_{valid}=924$。
- **正确实现**：若 A、B 同批（$N_{valid}=468+924=1392$），每个有效 token 权重 $=1/1392$；A 样本总权重 $468/1392=33.6\%$，B 为 $924/1392=66.4\%$（正比于有效 token 数）。若各自成批，A 内每 token 权重 $1/468$、B 内 $1/924$，两批梯度尺度在同一“每 token 平均”语义下可比（每批都归一化为 1）。
- **`buggy_1` 实现**：每批分母 $T=B(S-1)=1023$（若各自成批 $B=1$），A 内每 token 权重 $1/1023$，B 内每 token 权重 $1/1023$；相对 A 的正确权重被乘 $468/1023=0.4575$，相对 B 被乘 $924/1023=0.9032$。
- 两批梯度尺度之比：若 A、B 各自成批、且各自的正确梯度量级相同，错误实现下 A 批的梯度只有 B 批的 $0.4575/0.9032\approx0.507$ 倍（相对各自正确值分别缩水 0.4575 与 0.9032，相差约 1.97 倍），即**有效学习率随 prompt 占比变化**；若 A、B 同批，错误实现把两者都乘同一因子 $1392/2046=0.680$（正确的每 token 权重是 1/1392，错误是 1/2046），批内每个 token 仍等权，只是整体缩小到 0.680。正确实现下两批各自归一化，各自 loss 尺度与梯度尺度一致；错误实现下，prompt 占比越高的一批，有效学习率越小。因此“分母写错”在单批内是全局缩放，在跨批/跨梯度累积步时才是隐式重加权与有效学习率漂移。

</details>
