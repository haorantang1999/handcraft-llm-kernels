# T1-03 · 带 Causal Mask 的 Grouped-Query Attention (GQA) · 教学讲义

> 难度 Medium / 限时 25 min / 考点 `attention`、`gqa`、`causal-mask`、`kv-cache`、`grouped-query-attention` / 对应场景：手写 LLaMA-2/3、Mistral、Qwen 一类 decoder-only LLM 的注意力前向与反向，是所有推理内核（vLLM / FlashAttention / FlashInfer）的语义基线。

## 0. 学习目标

- 能手推 GQA 的 head 映射关系，并在 `[B, H_q, S, D_h]` 张量上用 `repeat_interleave` 正确扩展 KV 头，同时说清为什么 `repeat/tile` 在 `group > 1` 时必然配错组。
- 能独立写出 FP32 累加的 scaled dot-product attention：给定 `q/k/v` 分头结果，一步步写出 `scores → mask → softmax → 加权和 → 合并头 → o_proj`，并解释 `1/sqrt(D_h)` 的方差依据。
- 能构造 causal 与 padding 叠加的布尔 mask，在 softmax 之前用 `-inf` 施加；能验证“每行概率和为 1、下三角之外为 0、S=1 时为 1、全 1 mask 等价于 None”这些不变量。
- 能在不运行代码的情况下判断 `repeat` 配错组、漏乘 `1/sqrt(D_h)` 两类静默 bug 会在哪些 shape 下暴露、哪些 case 下伪装通过，并说明最小修复。

## 1. 题目在考什么

### 考点定位

面试官爱考这道题，原因有三层：

1. **它是 Transformer 里唯一 O(S²) 的算子**。投影层的 FLOPs 是 O(S·D²)，注意力本体是 O(S²·D)；上下文一长，后者直接主导 Prefill 的算力与二者共同的显存（注意力矩阵 `[B, H_q, S, S]`）。能不能写出 9 行左右、无广播错误、无明显数值坑的 attention，是区分“会调库”和“懂底层”的第一道分水岭。
2. **GQA 是现代 LLM 的默认配置**。LLaMA-2 70B 用 64 个 Q 头 + 8 个 KV 头，Mistral 7B 与 Llama-3 8B 用 32 个 Q 头 + 8 个 KV 头，Qwen2-7B 用 28 个 Q 头 + 4 个 KV 头。面试官会顺着问“KV Cache 省了多少”“为什么不直接 MQA”“kernel 里真的会物化扩展后的 K 吗”这一整条推理链。
3. **mask 顺序决定训练/推理一致性**。causal mask 是否在 softmax 之前用 `-inf` 施加、padding 是否作为 key 被屏蔽、S=1 Decode 时对角线是否保留，这些细节写错时形状与 dtype 全部合法、不抛异常，只让 loss 或生成质量悄悄劣化。这正是“静默 bug”类面试题最喜欢的素材。

### 与真实系统的对应

- **LLaMA / Mistral / Qwen 的 decoder block**：本题的 `CausalGQA` 就是这些模型 self-attention 的完整骨架（只差外部传入的位置编码；RoPE 在 T1-02 / T1-04 里出现）。
- **vLLM / SGLang / FlashAttention / FlashInfer 的 GQA kernel**：生产实现不会像本题参考实现那样先 `repeat_interleave` 把 K/V 复制 `group` 份再算，而是在 kernel 内用 `kv_head = q_head // group` 直接索引共享的 KV 块，既省 HBM 带宽又省临时显存。本题为了把语义考清楚才选择物化，见第 6 节的核算。
- **推理侧 KV Cache**：GQA 的全部工程价值集中在 Decode——KV Cache 的体积与读取量都正比于 `H_kv`，从 `H_q` 降到 `H_kv` 就是线性降本。T1-04 会把本题扩展成带 RoPE 与增量缓存的版本。
- **SDPA 禁令的意义**：`F.scaled_dot_product_attention` / `nn.MultiheadAttention` 会把 mask 语义、分头、融合内核全部藏起来；手写一遍才能理解每个 `[B, H, S, S]` 中间量从哪来、在什么精度下算、mask 在 softmax 的哪一侧。

### 在 24 题体系中的位置

- **前置**：T1-01（RMSNorm + SwiGLU，构成 Transformer block 的另一半）、T1-02（1D RoPE，负责把位置信息注入 Q/K）。
- **后续**：T1-04（在本题基础上加入 KV Cache、RoPE 位置偏移与矩形右对齐 causal mask，是 Prefill/Decode/Chunked Prefill 的统一视角）、T3-01（Online Softmax 与 FlashAttention 分块，把 `[B, H_q, S, S]` 从显存里消灭）。
- **关联**：T1-06（cross-attention：同样是手写 QKᵀ + mask + softmax，但 Q 来自文本、K/V 来自视觉且**不能**加 causal mask）、T3-04（投机采样，KV Cache 的增量写入语义）、T2-01（attention 输出接 LM head 后做 SFT loss）。

## 2. 数学推导

### 2.1 从定义出发：Scaled Dot-Product Attention

记输入 $x\in\mathbb{R}^{B\times S\times D}$，$D=H_q\cdot D_h$。投影权重按 `nn.Linear` 的 `[out, in]` 排布：$W_q\in\mathbb{R}^{D\times D}$，$W_k,W_v\in\mathbb{R}^{(H_{kv}D_h)\times D}$，$W_o\in\mathbb{R}^{D\times D}$。对第 $h$ 个 Q 头，定义

$$
Q_h = X W_{q,h}^{\top}\in\mathbb{R}^{S\times D_h},\qquad
K_{g(h)} = X W_{k,g(h)}^{\top}\in\mathbb{R}^{S\times D_h},\qquad
V_{g(h)} = X W_{v,g(h)}^{\top}\in\mathbb{R}^{S\times D_h},
$$

其中 $g(h)=\lfloor h / \text{group}\rfloor$，$\text{group}=H_q/H_{kv}$。注意力分数、mask、softmax 与输出分别为

$$
s_{ij}=\frac{Q_{h,i}\cdot K_{g(h),j}}{\sqrt{D_h}},\qquad
A_{ij}=\mathbb{1}[j\le i]\ \wedge\ \mathbb{1}[\text{valid}_j],
$$

$$
p_{ij}=\frac{\exp(s_{ij})\,\mathbb{1}[A_{ij}]}{\sum_{k=1}^{S}\exp(s_{ik})\,\mathbb{1}[A_{ik}]},\qquad
O_{h,i}=\sum_{j=1}^{S}p_{ij}V_{g(h),j}.
$$

最后把 $H_q$ 个头的 $O_h$ 拼回 `[B, S, D]`，再乘 $W_o^{\top}$。这里“$\mathbb{1}[A_{ij}]$”在实现中被等价地写成：把不满足 $A_{ij}$ 的 score 先置为 $-\infty$，因为 $\exp(-\infty)=0$，分母自动只累计允许位置。

### 2.2 为什么缩放因子必须是 $1/\sqrt{D_h}$

设 $q,k$ 的每个分量近似独立、均值 0、方差 1。点积 $z=\sum_{t=1}^{D_h}q_tk_t$ 是 $D_h$ 个独立乘积之和，因此

$$
\mathbb{E}[z]=0,\qquad \operatorname{Var}(z)=\sum_{t=1}^{D_h}\operatorname{Var}(q_tk_t)=D_h.
$$

所以 $z$ 的标准差是 $\sqrt{D_h}$。除以 $\sqrt{D_h}$ 后，logits 的标准差回到 1，softmax 的“温度”不随 head 宽度漂移。若不除：

- $D_h=8$ 时 logits 被放大 $\sqrt{8}\approx 2.83$ 倍（本题 `normal_gqa_8x2` 正是 $D=64,H_q=8\Rightarrow D_h=8$）；
- $D_h=128$ 时放大 11.3 倍，几十个 key 的 logits 极差轻易超过 20，softmax 输出退化成 one-hot，梯度 $\partial p_i/\partial s_j = p_i(\delta_{ij}-p_j)$ 趋近 0，训练信号消失。

写成 $1/D_h$ 也不对：$D_h=8$ 时额外多除了 $\sqrt{8}$，温度过高、分布过平，输出趋近均值。唯一正确的是 $1/\sqrt{D_h}$。

### 2.3 GQA 的分组映射：`repeat_interleave` 而不是 `repeat`

GQA 的语义是**连续分组**：把 $H_q$ 个 Q 头按顺序切成 $H_{kv}$ 组，每组 $\text{group}$ 个 Q 头共享同一个 KV 头。$H_q=8,H_{kv}=2,\text{group}=4$ 时：

| Q 头下标 $h$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| 正确：$h\bmod 4$（即 $\lfloor h/4\rfloor$） | kv0 | kv0 | kv0 | kv0 | kv1 | kv1 | kv1 | kv1 |
| 错误：tile repeat 的 $h\bmod 2$ | kv0 | kv1 | kv0 | kv1 | kv0 | kv1 | kv0 | kv1 |

`k.repeat_interleave(group, dim=1)` 在每个 head 后连续复制 `group` 份，正好给出 `[kv0,kv0,kv0,kv0,kv1,kv1,kv1,kv1]`；`k.repeat(1, group, 1, 1)` 则是把整个 head 块平铺 `group` 次，给出 `[kv0,kv1,kv0,kv1,...]`。两者输出 shape 都是 `[B, H_q, S, D_h]`，**只有 `group == 1`（纯 MHA）时才逐位相同**；只要 $H_q\neq H_{kv}$，不同 KV 头的投影不同，attention 分数与输出就不同。

### 2.4 手算例子 1：mask 必须在 softmax 之前施加

设某个 query 对 4 个 key 的 logits 为 $[2.0,1.0,1.0,1.0]$，因果约束只允许前 2 个 key。

正确做法（先 mask 成 $[2,1,-\infty,-\infty]$）：

$$
e^2=7.3891,\quad e^1=2.7183,\quad \text{分母}=10.1074,\quad p=[0.7311,\ 0.2689,\ 0,\ 0],
$$

行和为 1.0000。

错误做法（先 softmax 再乘 0 掩码）：

$$
\text{分母}=e^2+3e^1=7.3891+8.1548=15.5439,\quad
p_{\text{raw}}=[0.4753,\ 0.1749,\ 0.1749,\ 0.1749],
$$

再把后两位置 0 得到 $[0.4753,0.1749,0,0]$，**行和只有 0.6502**——允许位置的输出被整体缩水约 35%。更严重的是反向传播：未来位置的概率虽然被乘了 0，但 `softmax` 的分母里仍含有它们，梯度会沿着被 mask 的路径回传，等价于训练时偷看了一点点未来。这正是训练 loss 看似正常、推理质量却掉点的原因。

### 2.5 手算例子 2：带缩放的 softmax

取 $D_h=2$，$q=[1,0]$，$k_1=[1,0]$，$k_2=[0,1]$。则 $q\cdot k_1=1$，$q\cdot k_2=0$，缩放后 $s=[1/\sqrt{2},\,0]\approx[0.7071,\,0]$。于是

$$
p_1=\frac{e^{0.7071}}{e^{0.7071}+e^{0}}= \frac{2.0281}{3.0281}\approx 0.6698,\qquad
p_2=\frac{1}{3.0281}\approx 0.3302.
$$

若漏掉缩放，$s=[1,0]$，$p=[e/(e+1),1/(e+1)]=[0.7311,0.2689]$，和正确值差 6 个百分点；head 维越大，差距越夸张。`buggy_2` 在 `normal_gqa_8x2` 上的最大绝对输出偏差是 1.87475，量级正是这么来的。

### 2.6 KV Cache 的体积公式

Decode 时每个 token 只需为每层缓存 K 和 V 两份，每份是 $H_{kv}\times D_h$ 个元素：

$$
\text{KV Bytes}=2\,(\text{K、V})\times L\times H_{kv}\times D_h\times S\times \text{bytes\_per\_elem}.
$$

以 7B 配置 $L=32$、$D=4096$、$H_q=32$、$H_{kv}=4$、$D_h=128$、FP16（2 Byte）、$S=8192$ 为例：

$$
2\times 32\times 4\times 128\times 8192\times 2
=536{,}870{,}912\ \text{Byte}
=512\ \text{MiB}.
$$

若改成 MHA（$H_{kv}=32$），KV 头数 ×8，得到 4 GiB；GQA 把它砍到 1/8，这也是 7B 模型能在 24 GB 卡上并发多路长上下文的根本原因。

### 2.7 Roofline 与两个容易被写错的数值口径

设 $B=1$、序列长 $S$、隐层 $D$、$L$ 层。单个注意力层的 FLOPs 分两块：

- 投影（q/k/v/o 合计）：$4\cdot B\cdot S\cdot D^2$；
- 注意力本体（$QK^\top$ 与 $AV$ 各一次乘加）：$4\cdot B\cdot H_q\cdot S^2\cdot D_h=4\cdot B\cdot S^2\cdot D$。

Prefill 且 $S\gg D$ 时 $S^2$ 项主导；当 $S=D=4096$ 时两块**恰好相等**：

$$
4\times1\times4096\times4096^2=4\times1\times4096^2\times4096=2.7488\times10^{11}\ \text{FLOP}\approx2.75\times10^{11},
$$

每层合计约 $5.5\times10^{11}$ FLOP。若取 $S=2048$，注意力本体为 $4\times2048^2\times4096=2.75\times10^{11}$ FLOP/层，32 层约 8.8 TFLOP；在 H100（FP16 约 1000 TFLOPS）上纯算力下限约 8.8 ms，而读 14 GB 权重约 4.2 ms——Prefill 是 Compute-bound。

Decode（$T=1$）时注意力本体只有 $4\cdot B\cdot S^2\cdot D$ 中的 $S=1$ 部分，约等于 0；每层只剩 $2\times4D^2=8D^2$ FLOPs（q/k/v/o 四个线性层，每参数 2 FLOPs），却要读 $4D^2$ 个 FP16 权重。以 $D=4096$ 计：FLOPs $=8\times4096^2\approx1.34\times10^8$，字节数 $=4\times4096^2\times2\approx1.34\times10^8$，**算术强度 $=1$ FLOP/Byte**；整模型 7B 权重 14 GB 在 3.35 TB/s 上需约 4.2 ms，而 14 GFLOP 在 1000 TFLOPS 上仅 0.014 ms，算力利用率约 0.33%。这正是 Decode 要做 GQA/MQA、量化权重、投机解码的根本原因：瓶颈是“读字节”，不是“算”。

> **meta 勘误**：`meta.yaml` 的 `roofline` 写 “$S=4096,D=4096$ 时 $4\cdot B\cdot S^2\cdot D\approx2.75\times10^{14}$ FLOP”，实际是 $2.75\times10^{11}$（差了 $10^3$）；并且该配置下投影项与注意力项相等，说“$S^2$ 项主导”只在 $S\gg D$ 时成立。另外 meta 写 Decode “算术强度 $\approx2$ FLOP/Byte”，按 FP16 权重“每参数 2 FLOP、2 Byte”应为约 **1 FLOP/Byte**（若把 FLOP 定义为每参数 2，则字节也要按 2 算）。结论（Prefill 算力受限、Decode 带宽受限）不变。

## 3. 维度推演

### 3.1 输入输出契约（与 `meta.yaml` 的 `io_contract` 完全一致）

| 名称 | shape | dtype | 约束 |
|---|---|---|---|
| `x` | `[B, S, D]`，$D=H_q\cdot D_h$ | 测试为 float32；实现按输入 dtype 返回 | 必须支持非连续（transpose 后）`[B, S, D]`；`S=1` 必须正确 |
| `attention_mask` | `Optional[Tensor]`，`[B, S]` | bool（True=有效）或浮点/整型（非 0=有效） | `None` 表示全有效；padding 位置作为 key 必须被 `-inf` 屏蔽 |
| 输出 `y` | `[B, S, D]` | 与 `x.dtype` 严格一致 | 反向必须回传到 `x` 与四个投影权重 |

`CausalGQA.__init__(hidden_size, num_q_heads, num_kv_heads, bias=False)` 要求 `hidden_size % num_q_heads == 0` 且 `num_q_heads % num_kv_heads == 0`，`head_dim = hidden_size // num_q_heads`，`num_groups = num_q_heads // num_kv_heads`，`kv_dim = num_kv_heads * head_dim`。

### 3.2 常规 shape：`B=2, S=16, D=64, H_q=8, H_kv=2`（`normal_gqa_8x2`）

这里 $D_h=8$、$\text{group}=4$、`kv_dim=16`。关键中间张量：

| 步骤 | 表达式 | shape | 内存布局 / 备注 |
|---|---|---|---|
| 输入 | `x` | `[2, 16, 64]` | 连续 |
| Q 投影 | `q_proj(x)` | `[2, 16, 64]` | `nn.Linear(64, 64)` |
| Q 分头 | `reshape(2,16,8,8).transpose(1,2).contiguous()` | `[2, 8, 16, 8]` | transpose 后非连续，必须 contiguous |
| K/V 投影 | `k_proj(x)` / `v_proj(x)` | `[2, 16, 16]` | `kv_dim=2×8=16` |
| K/V 分头 | `reshape(2,16,2,8).transpose(1,2).contiguous()` | `[2, 2, 16, 8]` | 仅 2 个 KV 头 |
| GQA 扩展 | `repeat_interleave(4, dim=1)` | `[2, 8, 16, 8]` | 连续 4 份，顺序 `[kv0×4, kv1×4]` |
| 打分 | `q32 @ k32.T * scale` | `[2, 8, 16, 16]` | 在 float32 中做；`scale=8^-0.5≈0.35355` |
| causal | `ones(16,16).tril()` | `[16, 16]` | 广播到 `[2,8,16,16]` |
| padding 掩码 | `valid[:, None, None, :]` | `[B, 1, 1, 16]` | `None` 时跳过 |
| softmax | `softmax(scores, dim=-1)` | `[2, 8, 16, 16]` | float32；每行和为 1 |
| 概率还原 dtype | `.to(v.dtype)` | `[2, 8, 16, 16]` | 与 V 相乘前 cast 回输入 dtype |
| 加权和 | `probs @ v` | `[2, 8, 16, 8]` | 每头输出 |
| 合并头 | `transpose(1,2).contiguous().reshape(2,16,64)` | `[2, 16, 64]` | 拼回 `H_q×D_h` |
| 输出投影 | `o_proj(out)` | `[2, 16, 64]` | 最终 `y` |

### 3.3 质数 / 非对齐 shape：`B=1, S=37, D=48, H_q=6, H_kv=2`（`prime_seq37_gqa_6x2`）

这里 $D_h=48/6=8$、$\text{group}=6/2=3$、`kv_dim=16`。`q_proj` 为 `48→48`，`k/v_proj` 为 `48→16`，`o_proj` 为 `48→48`。

| 张量 | shape |
|---|---|
| `q` | `[1, 6, 37, 8]` |
| `k` / `v` | `[1, 2, 37, 8]` |
| `k_rep` / `v_rep` | `[1, 6, 37, 8]`，映射 `[kv0,kv0,kv0,kv1,kv1,kv1]` |
| `scores` | `[1, 6, 37, 37]` |
| `causal` | `[37, 37]` |
| `probs` | `[1, 6, 37, 37]` |
| 输出 | `[1, 37, 48]` |

`S=37` 是质数，不能假设任何“按 2 的幂切块”“S 能被 8/16 整除”的捷径；所有 reshape/transpose 只用 `(B, H, S, D_h)` 的实际维度，整个实现里不应出现任何常数化的长度。

### 3.4 退化边界

- **`S=1` Decode（`degenerate_decode_s1`，`B=2,S=1,D=32,H_q=8,H_kv=2`）**：$D_h=4$，`scores` 形状 `[2, 8, 1, 1]`；`causal = ones(1,1).tril()` 恰为 `[[True]]`（`tril` 默认 `diagonal=0`，保留对角线）。softmax 对单元素恒为 1，输出严格等于 `o_proj(repeat_interleave(v))`。若误写成 `triu` 或 `tril(diagonal=-1)`，唯一位置被自己屏蔽，整行 $-\infty$，softmax 得到 NaN。
- **causal + padding 叠加（`degenerate_causal_padding`，`B=2,S=7,D=32`，`pad_lengths=[7,4]`）**：第 1 条样本 7 个位置全有效，第 2 条只有下标 0..3 有效，有效 key 数分别为 `[7, 4]`。padding 掩码是 `valid[:, None, None, :]`，只屏蔽 **key 维**（最后一维）；query 维不屏蔽。由于测试用的是**右 padding**，任何 query 行 $i$ 至少能看到 $j=0$（因为 $j=0\le i$ 且位置 0 有效），所以不会出现整行 $-\infty$。这一点是参考实现能直接 `softmax` 的前提：**如果换成左 padding，第 0 行（padding query）会看到的所有 key 都被屏蔽，整行 $-\infty$ → NaN**；要支持左 padding，还需要把 padding query 行单独处理（例如行结果置 0 后再交给 loss mask 或后续层）。
- **纯 MHA（`degenerate_mha_no_grouping`，`H_q=H_kv=4`）**：`num_groups=1`，`repeat_interleave(1)` 是恒等操作，`k_proj/v_proj` 输出维度等于 `D`。该用例附带 `pad_lengths=[5,3]`。
- **非连续输入（`noncontiguous_view`）**：测试构造 `randn((2, 64, 11)).transpose(1, 2)`，逻辑形状 `[2, 11, 64]`，但 stride 为 `(64*11, 1, 11)`，`is_contiguous() == False`。`nn.Linear` 对任意 stride 的输入都正确；`_split_heads` 里的 `reshape` 在需要时会自动做一次连续化拷贝，再 `transpose + contiguous`。输出始终是连续的 `[B, S, D]`。

### 3.5 非连续张量与 `.contiguous()` 到底发生在哪

- 分头：`t.reshape(B,S,H,Dh)` 得到**连续**的 `[B,S,H,Dh]`；`.transpose(1,2)` 后变成 stride 为 `(S*H*Dh, Dh, H*Dh, 1)` 的视图（S、H 两轴交换，不再连续）。参考实现立刻 `.contiguous()`，把它变成真正按 `[B,H,S,Dh]` 排布的内存。
- 合并头：`out` 是 `[B,H,S,Dh]`（由 `probs @ v` 产生，连续）。`.transpose(1,2)` 得到 `[B,S,H,Dh]` 视图，同样非连续；必须 `.contiguous()` 再 `reshape(B,S,H*Dh)`。
- 为什么不能省 `.contiguous()`：`reshape` 对非连续输入会“必要时复制”，结果正确但复制发生的位置不可控；如果自认为连续而用 `.view()`，会直接报 `view size is not compatible with input tensor's size and stride`。更隐蔽的是，某些下游算子对非连续输入会走 slow path 或产生额外临时张量，性能不可控。所以契约里明确要求“transpose 之后必须 `.contiguous()` 再 reshape 回 `[B,S,D]`”。
- 输入本身非连续时，参考实现不强制先 `.contiguous()`，而是依赖 `nn.Linear` 与 `reshape` 的自动处理；这也是测试 `noncontiguous_view` 验证的内容。

## 4. 参考实现逐段精讲

### 4.1 掩码收敛函数 `_valid_token_mask`

```python
if attention_mask.dtype == torch.bool:
    valid = attention_mask
else:
    valid = attention_mask != 0
return valid.to(device=device)
```

这段做三件事：拒绝非张量、校验 shape 恰为 `[B, S]`、把 bool / 浮点 / 整型统一收敛成 bool 的“有效 token”掩码（True=有效）。测试 `test_bool_and_float_mask_agree` 用同一模式的 bool mask 与 float mask 验证两者输出一致。注意它**不会**把 `[B,S]` 自动 broadcast 成 4 维，而是留给 forward 里显式 `valid[:, None, None, :]`——把“有效 token”与“key 维”两个语义分清楚，读者更容易检查广播是否正确。

### 4.2 构造与参数

```python
self.head_dim = hidden_size // num_q_heads
self.num_groups = num_q_heads // num_kv_heads
self.scale = self.head_dim ** -0.5
kv_dim = self.num_kv_heads * self.head_dim
```

`scale` 在 `__init__` 里算好，避免每次 forward 重复开方；这是小优化，但更重要的是把“缩放因子是 `head_dim**-0.5`”沉淀成一个命名属性，bug 变体 2 恰恰是这里算对了却没乘上去。四个 `nn.Linear` 的 `bias` 默认 `False`（与 starter 的参数命名严格一致，判题引擎用同一套确定性初始化驱动 reference 与 buggy）。构造时校验 `hidden_size % num_q_heads == 0`、`num_q_heads % num_kv_heads == 0`；GQA 的整数分组语义依赖后者。

### 4.3 分头 `_split_heads`

```python
return t.reshape(batch, seq, num_heads, self.head_dim).transpose(1, 2).contiguous()
```

`reshape` 把 `[B,S,H*Dh]` 拆成 `[B,S,H,Dh]`——注意这里假设线性层输出按“头连续、头内维度连续”排列，即第 `h` 个头占通道 `[h*Dh:(h+1)*Dh]`，这是 `nn.Linear` 加 `reshape` 的标准语义。`transpose(1,2)` 把 S、H 两轴交换后立刻 `contiguous()`。

### 4.4 forward 主干

```python
q = self._split_heads(self.q_proj(x), batch, seq, self.num_q_heads)
k = self._split_heads(self.k_proj(x), batch, seq, self.num_kv_heads)
v = self._split_heads(self.v_proj(x), batch, seq, self.num_kv_heads)
k = k.repeat_interleave(self.num_groups, dim=1)
v = v.repeat_interleave(self.num_groups, dim=1)
scores = (q.to(torch.float32) @ k.to(torch.float32).transpose(-1, -2)) * self.scale
```

- `repeat_interleave` 在 head 维上连续复制，而不是 `repeat` 平铺；这是 GQA 语义的核心。
- 打分在 float32 中做：`q.to(torch.float32) @ k.to(torch.float32).transpose(-1,-2)`。即使输入是 fp16/bf16，点积也在 fp32 中累积，再乘 `scale`。这一步是为了数值稳定与与 FlashAttention 的 FP32 累加语义对齐；本题测试只有 FP32，但代码按混合精度契约写。
- 注意 `.transpose(-1, -2)` 只交换最后两维（S、D_h），得到 `[B,H,D_h,S]`，不调用 `.contiguous()`——因为紧接着就是矩阵乘，PyTorch 的 `matmul` 能直接消费转置视图。

```python
causal = torch.ones(seq, seq, dtype=torch.bool, device=x.device).tril()
scores = scores.masked_fill(~causal, float("-inf"))
valid = _valid_token_mask(attention_mask, batch, seq, x.device)
if valid is not None:
    scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
```

- `causal` 在 `x.device` 上创建，避免 CPU/GPU 混用；`tril()` 默认保留对角线（`diagonal=0`），这是 `S=1` 不 NaN 的关键。
- 两个 `masked_fill` 都发生在 softmax **之前**，填充值是 `float("-inf")`，不是 0、也不是 `-1e9`。`-inf` 让 `exp` 严格等于 0，且不会因为 fp16 下溢边界的不同而产生“近似 0 但仍有梯度”的路径。
- padding 只作用在 key 维：`~valid[:, None, None, :]` 广播到 `[B,1,1,S]`，对所有 query 行、所有 head 一致。

```python
probs = torch.softmax(scores, dim=-1).to(v.dtype)
out = probs @ v
out = out.transpose(1, 2).contiguous().reshape(batch, seq, hidden)
return self.o_proj(out)
```

- softmax 在 float32 中完成，再 `.to(v.dtype)` 回到输入 dtype，与 V 相乘；这样混合精度下“概率矩阵”不会被低精度截断，而输出仍是输入 dtype。
- `probs @ v` 的 `v` 是扩展后的 `v_rep`，形状 `[B,H_q,S,D_h]`，输出 `[B,H_q,S,D_h]`。
- 合并头：`transpose(1,2).contiguous().reshape(B,S,D)`，再 `o_proj`。
- 全程没有 `torch.no_grad()`：本题 `requires_grad=True`，梯度必须能回传到 `x`、四个投影以及所有中间量。

### 4.5 不变量与检查点

1. **mask 形状不变量**：`causal[i, j]` 为 True 当且仅当 `j <= i`；`scores` 在 `j > i` 处严格为 `-inf`，softmax 后严格为 `0.0`。
2. **概率归一化**：对任意样本、任意 head、任意 query 行 $i$，在右 padding 前提下至少存在有效 key（$j=0$），故 $\sum_j p_{ij}=1$ 且所有 $p_{ij}\ge 0$。
3. **S=1 退化**：`scores` 只有一列，`p=1`，输出严格等于 `o_proj(repeat_interleave(v))`；测试 `test_decode_single_token_matches_value_path` 正是用这条不变量核对。
4. **全 1 mask 等价性**：`attention_mask = ones(B,S)` 与 `None` 必须逐位接近（`post_check` 在 `normal_gqa_8x2` 里验证，容差 `rtol=1e-5, atol=1e-6`）。
5. **因果前缀性**：只扰动位置 $\ge k$ 的输入 token，前 $k$ 个输出位置必须完全不变（`test_causal_prefix_only_depends_on_past`）。
6. **padding key 不可见**：把某个被 padding 的 key 位置数值改成任意大，都不应影响输出（padding mask 必须精确屏蔽）。

## 5. 静默 Bug 复盘

### 5.1 变体 1：KV 头扩展用了 `repeat(tile)` 而非 `repeat_interleave`

- **注入的根因**：`buggy_1.py` 把 `k = k.repeat_interleave(self.num_groups, dim=1)` 换成 `k = k.repeat(1, self.num_groups, 1, 1)`（v 同理）。head 维语义从“连续分组”变成“整块平铺”，Q 头 $h$ 读到的是 KV 头 $h \bmod H_{kv}$，而不是 $\lfloor h/\text{group}\rfloor$。
- **为什么静默**：输出 shape、dtype、有限性、mask 全部合法，没有任何异常；`group=1` 时 `repeat(1,1,1,1)` 是恒等操作，因此纯 MHA 用例 `degenerate_mha_no_grouping` 完全通过。只有真正的 GQA（`H_q != H_kv`）才暴露。
- **最小修复**：把两处 `repeat(1, self.num_groups, 1, 1)` 改回 `repeat_interleave(self.num_groups, dim=1)`（一行改两处）。
- **测试如何抓住**：Gate 3 的前向数值比对在 `normal_gqa_8x2` 上最大绝对偏差 4.00047（容差 `rtol=1e-4, atol=1e-5`）→ `NUMERICAL_FAIL`；`prime_seq37_gqa_6x2`（1→2.19216）、`degenerate_causal_padding`（1.88413）、`degenerate_decode_s1`、`noncontiguous_view` 同样失败。pytest 侧 `test_grouped_attention_matches_manual_loop` 用手算 `h // group` 逐头比对，`test_tile_repeat_grouping_is_observably_wrong` 显式验证 `h % H_kv` 的 tile 版本与正确输出在 `rtol=1e-4` 下可区分。

### 5.2 变体 2：注意力分数漏乘 $1/\sqrt{D_h}$

- **注入的根因**：`buggy_2.py` 中 `self.scale` 仍被正确计算为 `head_dim ** -0.5`，但打分行写成 `scores = q.to(float32) @ k.to(float32).transpose(-1, -2)`，漏掉了 `* self.scale`。
- **为什么静默**：形状、mask 顺序、softmax、输出 dtype 全部正确，无异常、无 NaN。`S=1` 时 softmax 只有一个元素，恒为 1，输出与参考实现逐位一致（实测差 0.0），所以 `degenerate_decode_s1` 通过；而 `S>1` 时温度随 $D_h$ 变化，注意力分布变尖，输出静默偏离。
- **最小修复**：打分后乘回 `self.scale`：`scores = (q32 @ k32.transpose(-1, -2)) * self.scale`。
- **测试如何抓住**：Gate 3 在 `normal_gqa_8x2` 上最大偏差 1.87475 → `NUMERICAL_FAIL`；`prime_seq37_gqa_6x2`（1.71179）、`degenerate_causal_padding`（0.533364）、`degenerate_mha_no_grouping`、`noncontiguous_view` 均失败。pytest 的 `test_grouped_attention_matches_manual_loop` 中手算使用 `/ math.sqrt(head_dim)`，`test_decode_single_token_matches_value_path` 则刻意只验证不依赖 softmax 温度的路径，方便识别这类 bug 的“S=1 盲区”。

### 5.3 Bug 复盘总表

| 变体 | 根因 | 触发条件 | 被哪个 case 抓到 | 修复方式 |
|---|---|---|---|---|
| `buggy_1.py` | `repeat` 平铺替代 `repeat_interleave`，Q 头按 $h\bmod H_{kv}$ 配对 | `group > 1`（$H_q\neq H_{kv}$） | `normal_gqa_8x2`（4.00047）、`prime_seq37_gqa_6x2`、`degenerate_causal_padding`、`degenerate_decode_s1`、`noncontiguous_view`；`degenerate_mha_no_grouping` 通过 | 两处 `k/v = k/v.repeat_interleave(self.num_groups, dim=1)` |
| `buggy_2.py` | 打分漏乘 `self.scale = D_h ** -0.5` | `S > 1` 且 `D_h` 非 1 的任意输入；`S=1` 时不可见 | `normal_gqa_8x2`（1.87475）、`prime_seq37_gqa_6x2`、`degenerate_causal_padding`、`degenerate_mha_no_grouping`、`noncontiguous_view`；`degenerate_decode_s1` 通过 | 打分后 `* self.scale` |

> 两个变体都在 `normal_gqa_8x2` 的 Gate 3 前向比对中第一时间暴露；`normal_gqa_8x2` 同时是最先报错的 case。阅读 `test_suite.py` 时建议先看 `post_check`，再看 pytest：前者是契约级断言（shape/dtype/有限性/全 1 mask 等价），后者是面向人的性质测试。

## 6. 面试防伪追问

### 追问 1：7B 模型 32 层，`hidden_size=4096`，`H_q=32`，`H_kv=4`，FP16、上下文 8192，单个请求 KV Cache 多少 MiB？

**标准回答**：KV Cache 只按 KV 头数存，每层每个 token 存 K、V 两份。

1. $D_h = 4096/32 = 128$。
2. 每 token 每层元素数 $=2\times H_{kv}\times D_h = 2\times4\times128 = 1024$（K 512 + V 512）。
3. FP16 每元素 2 Byte → 每 token 每层 $1024\times2=2048$ Byte $=2$ KiB。
4. 32 层 → 每 token $2\text{ KiB}\times32=64$ KiB。
5. 8192 token → $64\text{ KiB}\times8192=524{,}288$ KiB $=512$ MiB。

等价整式：$2\times32\times4\times128\times8192\times2=536{,}870{,}912$ Byte $=512$ MiB（537 MB）。若换成 MHA（$H_{kv}=32$），KV 头数 ×8 → 4096 MiB = 4 GiB，GQA 把它压到 1/8。

### 追问 2：GQA 的 KV 头扩展为什么必须用 `repeat_interleave` 而不是 `repeat/tile`？工程实现真的会物化扩展后的 KV 吗？

**标准回答**：`repeat_interleave` 表达连续分组：第 $h$ 个 Q 头读第 $\lfloor h/\text{group}\rfloor$ 个 KV 头；`repeat(1, group, 1, 1)` 是整块平铺：第 $h$ 个 Q 头读第 $h\bmod H_{kv}$ 个 KV 头。二者只在 `group=1`（纯 MHA）时等价；只要 `group>1` 且各 KV 头投影不同，输出就不同。工程上（vLLM / SGLang / FlashAttention）**不会物化**扩展后的 K/V，kernel 内直接用 `kv_head_idx = h // group` 去 gather KV 块，把扩展开销从 $O(H_q)$ 降到 $O(1)$，同时避免 $H_q/H_{kv}$ 倍的 HBM 读写放大。

**数字核算**：以 $H_q=8,H_{kv}=2,\text{group}=4,S=8192,D_h=128$、FP16、单请求单层计：

- 物化后的 K：$1\times8\times8192\times128\times2=16{,}777{,}216$ Byte $=16$ MiB；
- 真正 KV Cache 里的 K：$1\times2\times8192\times128\times2=4{,}194{,}304$ Byte $=4$ MiB；
- 多花 $16-4=12$ MiB/层/请求；32 层就是 384 MiB 的额外瞬时带宽。

所以生产实现选择在 kernel 内索引共享 KV，而不是先复制再算。本题参考实现之所以物化，是为了让 `repeat_interleave` 的分组语义在普通 PyTorch 代码里可读、可测。

### 追问 3：Causal mask 为什么必须在 softmax 之前用 `-inf` 施加？先 softmax 再乘 0 会怎样？

**标准回答**：正确分布是“只在允许集合上归一化”的 softmax；先置 `-inf` 后 $\exp(-\infty)=0$，分母只累计允许位置，概率严格归一。先 softmax 再乘 0 时，分母已经把未来位置计入，允许位置的概率被整体稀释（行和小于 1），输出变成“被未来 token 污染后再打折”的加权和；反向时被 mask 位置仍有梯度路径，等价于训练时偷看未来。

**数字核算**：logits $[2,1,1,1]$，只允许前 2 个：正确分母 $e^2+e^1=7.3891+2.7183=10.1074$，$p=[0.7311,0.2689,0,0]$，行和 1.0000；错误做法分母 $e^2+3e^1=15.5439$，$p_{\text{raw}}=[0.4753,0.1749,0.1749,0.1749]$，乘 0 后 $[0.4753,0.1749,0,0]$，行和 0.6502，允许位置被缩水约 35%。另外，S=1 时必须用 `tril(diagonal=0)` 保留对角线；若误用 `triu` 或 `tril(diagonal=-1)`，唯一位置把自己屏蔽掉，整行 $-\infty$ → 分母 0 → NaN。

### 追问 4（meta 之外）：GQA、MQA、MHA 怎么取舍？为什么 LLaMA-2 70B 选 8 个 KV 头而不是 1 个？

**标准回答**：MHA（$H_{kv}=H_q$）质量最好、KV Cache 最大；MQA（$H_{kv}=1$）把 KV Cache 压到最小、Decode 最快，但所有 Q 头共享同一组 K/V，表达容量下降，质量与训练稳定性通常有损失。GQA 是两者的插值：用 $H_q/H_{kv}$ 控制“共享程度”，大多数学术与工业消融显示 8:1 左右能在几乎不掉点的前提下拿到接近 MQA 的 Decode 收益。LLaMA-2 70B 选 $H_q=64,H_{kv}=8$（8:1），正是质量/带宽的折中；$H_{kv}$ 还必须整除 $H_q$，否则分组语义不成立。

**数字核算**（LLaMA-2 70B 量级：$L=80$、$D=8192$、$H_q=64$、$H_{kv}=8$、$D_h=128$、FP16、$S=4096$）：

- GQA：$2\times80\times8\times128\times4096\times2=1{,}342{,}177{,}280$ Byte $=1.25$ GiB；
- MHA（$H_{kv}=64$）：KV 头数 ×8 → $10$ GiB；
- 若 MQA（$H_{kv}=1$）：再 ÷8 → $160$ MiB。

1.25 GiB 的 KV Cache 相比 MHA 的 10 GiB 少了 8.75 GiB，这正是 70B 模型能在单机多卡上服务长上下文并发的前提；而 MQA 的 160 MiB 虽然更小，却要付出质量代价。

## 7. 常见误区与边界清单

1. **分组用 `repeat`（tile）而不是 `repeat_interleave`**。错误现象：`H_q=8,H_kv=2` 时 Q 头 1 读到 kv1（应为 kv0），输出偏差 4.0 量级；`H_q==H_kv` 时反而完全正确。正确写法：`k.repeat_interleave(group, dim=1)`，对应 $h\mapsto\lfloor h/\text{group}\rfloor$。要按 meta 的 edge case 核对：`H_q=8,H_kv=2` 的组顺序为 `[kv0,kv0,kv0,kv0,kv1,kv1,kv1,kv1]`。
2. **S=1 时 mask 写反**。错误写法：`triu(ones(S,S))` 或 `tril(ones(S,S), diagonal=-1)`，会把唯一位置自己也屏蔽掉 → 整行 $-\infty$ → softmax NaN。正确写法：`ones(S,S).tril()`（默认 `diagonal=0` 保留对角线）；S=1 时 softmax 单元素恒为 1。此外 `scores` 里若在 softmax 前整行全为 `-inf`，任何 S 都会 NaN，所以掩码叠加后要保证每行至少一个有效 key。
3. **causal 与 padding 叠加顺序 / 填充值错误**。错误写法：`probs = softmax(scores); probs = probs * mask`（行和 < 1、梯度泄漏），或把 padding 用 0 加到 logits 上（`+0` 不起屏蔽作用）。正确写法：两次 `masked_fill(..., float("-inf"))` 都在 softmax 之前；padding 掩码沿 key 维广播 `[B,1,1,S]`。注意本题参考实现假设**右 padding**：这样每行至少能看到 $j=0$；若输入是左 padding，padding query 行会整行 $-\infty$，需要额外把该行输出置 0 或把 padding query 单独跳过。
4. **`transpose(1,2)` 后未 `.contiguous()` 就 reshape/view**。错误现象：`view` 报 stride 不兼容；或虽然 `reshape` 碰巧复制成功，但内存布局与预期不符、后续算子走慢路径。正确写法：`out.transpose(1, 2).contiguous().reshape(batch, seq, hidden)`；分头同理 `reshape(...).transpose(1,2).contiguous()`。
5. **缩放因子写成 `1/head_dim` 或漏除**。错误现象：`head_dim=8` 时用 `1/8=0.125` 代替 `1/sqrt(8)≈0.3536`，温度过高；漏除则 logits ×2.83，softmax 过尖、梯度消失。正确写法：`scale = head_dim ** -0.5`，且乘在 `scores` 上。
6. **不支持非连续输入**。错误现象：对 `x.transpose(1,2)` 直接 `.view()` 或假设 `x.is_contiguous()`，报错或读到错位数据。正确写法：用 `reshape`（必要时自动复制）或先 `.contiguous()`；参考实现全程不依赖输入连续。
7. **requires_grad 被破坏**。错误现象：在 forward 里写 `with torch.no_grad():`、对 `x` 或权重 `.detach()`、或把概率矩阵替换成常数，导致 `x.grad` / 权重梯度为 None 或梯度不匹配。正确写法：全程保持可微；`torch.softmax`、`masked_fill`、`matmul`、`o_proj` 都可微。测试 `test_gradients_reach_input_and_all_parameters` 检查 `x` 与全部参数都有有限梯度。
8. **把 `-inf` 换成 `-1e9` 或 `float("-inf")` 之外的值**。FP32 下 `exp(-1e9)=0` 看似等价，但若后续有梯度/加法（例如还要加别的 mask 或 bias），`-1e9` 的梯度路径与 `-inf` 不同；并且低精度下 `-1e9` 直接变 `-inf`。用 `-inf` 语义最干净。
9. **忽略布尔/数值 mask 的类型约定**。`attention_mask` 为 bool 时 True=有效；为浮点/整型时非 0=有效；`None` 表示全有效。错误现象：把 `0` 当作有效、`1` 当作屏蔽（常见于“padding=1”的另一种约定），或把 `[B,S]` 当成 `[B,1,S]`。正确写法：先按契约收敛成 bool 的 valid，再 `~valid` 做 `masked_fill`。
10. **`scores` 在低精度下计算**。错误现象：输入 FP16 时直接 `q @ k.T`，点积在 FP16 中累加，长序列/大方差下精度不足；正确写法：先 `.to(torch.float32)` 再 matmul，softmax 也在 FP32，最后把概率 cast 回输入 dtype 再乘 V。

## 8. 延伸与关联

### 关联题目

- **T1-02 · 1D 文本 RoPE 与 2D 动态分辨率视觉 RoPE**：本题没有位置编码；RoPE 作用在 Q/K 上，是 Decode 时必须按绝对位置偏移正确施加的量，T1-04 会直接用上。
- **T1-04 · 支持 Prefill 与增量 Decode 的 KV Cache 自回归注意力**：把本题的“完整序列 attention”拆成“只算新 token + 拼接历史 K/V + 矩形右对齐 mask”，是 GQA 在真实推理中的形态。
- **T1-06 · 多模态对齐 MLP Projector 与 Flamingo 式 tanh-Gated Cross-Attention**：同样是手写 QKᵀ + mask + softmax，但 Q 来自文本、K/V 来自视觉，且视觉分支**不能**加 causal mask；可与本题的 causal 语义对照学习。
- **T3-01 · 单趟分块 Online Softmax 与 FlashAttention 在线重缩放原型**：本题的 `probs [B,H,S,S]` 显式物化；FlashAttention 用 online softmax 避免物化，复杂度仍是 O(S²) 但显存降到 O(S)。
- **T2-01 · 多轮对话 SFT Shift-Logits 交叉熵 Loss**：attention 的输出经 LM head 得到 logits 后进入 loss；mask 语义（padding / ignore）在两个题目里是同一套思想。

### 推荐论文与源码

- **GQA 原论文**：Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*, 2023。
- **MQA 原论文**：Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need*, 2019。
- **FlashAttention**：Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, 2022；以及 FlashAttention-2（Dao, 2023）。
- **PagedAttention / vLLM**：Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, 2023。
- **LLaMA-2**：Touvron et al., *Llama 2: Open Foundation and Fine-Tuned Chat Models*, 2023（GQA 在 70B 上的工程配置）。
- **PyTorch 文档**：`torch.Tensor.repeat_interleave`、`torch.Tensor.tril`、`torch.nn.functional.scaled_dot_product_attention` 的语义与形状说明。

### 下一题怎么学

建议先关掉这份讲义，独立在 `starter.py` 里写一遍 `CausalGQA`，重点检查三处：`repeat_interleave` 的维度、`tril` 的对角线、`transpose` 后的 `contiguous`。跑通 `T1-03` 后再学 T1-04：把 `k_proj/v_proj` 的输出按 token 追加进 cache，把方阵 `tril(S,S)` 改写成 `tril(diagonal=past_len)` 的矩形右对齐版本，并给新 K 加上从 `past_len` 开始的 RoPE。最后用 T3-01 的 online softmax 思考：如果 `S=8192`，`[B,H,S,S]` 的注意力矩阵要占多少显存，如何不物化它。

## 9. 自测题

**Q1（数值核算）** 设 70B 级模型 $L=80$、$D=8192$、$H_q=64$、$H_{kv}=8$、$D_h=128$、FP16、上下文 $S=4096$。求单个请求的 KV Cache 占用（MiB / GiB）；若改成 MHA（$H_{kv}=64$）又是多少？

**Q2（找错题）** 下面是一段 GQA attention 的核心代码，请找出所有会改变数值语义的错误，并给出修复：

```python
k = k.repeat(1, self.num_groups, 1, 1)
v = v.repeat(1, self.num_groups, 1, 1)
scores = q.to(torch.float32) @ k.to(torch.float32).transpose(-1, -2)
scores = scores.masked_fill(~causal, -1e9)
probs = torch.softmax(scores, dim=-1)
probs = probs * causal.unsqueeze(0).unsqueeze(0)
```

**Q3（手算题）** 某 query 行的 logits 为 $[0,1,2,3]$，因果约束只允许前 3 个 key。写出正确的 softmax 结果；若先对全部 4 个 key 做 softmax、再把第 4 个位置乘 0，允许位置的概率之和是多少？

**Q4（设计取舍）** 若 `H_q=8`、`H_kv=3`（不整除），GQA 的“连续分组”语义会遇到什么问题？参考实现会怎样处理？如果业务上确实需要 8 个 Q 头配 3 个 KV 头，有哪些工程替代方案？

<details>
<summary>参考答案（先独立做完再看）</summary>

**A1**：KV 元素数 $=2\times L\times H_{kv}\times D_h\times S=2\times80\times8\times128\times4096=671{,}088{,}640$ 个；FP16 ×2 Byte $=1{,}342{,}177{,}280$ Byte。除以 $2^{20}$ 得 $1280$ MiB $=1.25$ GiB（除以 $10^6$ 约 1342 MB）。MHA 时 $H_{kv}=64$，KV 头数 ×8 → $10$ GiB；若 MQA（$H_{kv}=1$）则 $160$ MiB。这里每个 epoch 都不用重算：Prefill 时一次写入、Decode 时只追加。

**A2**：错误有四处。
1. `k.repeat(1, group, 1, 1)`：`repeat` 是 tile 平铺，配对变成 $h\bmod H_{kv}$；应改为 `k.repeat_interleave(group, dim=1)`（v 同理）。
2. `scores` 漏乘 `self.scale = head_dim ** -0.5`：应改为 `scores = (q32 @ k32.transpose(-1,-2)) * self.scale`。
3. `-1e9` 建议改成 `float("-inf")`：语义上要求被 mask 位置的 $\exp$ 严格为 0、梯度路径干净；`-1e9` 在 FP32 下虽近似，但低精度会变成 `-inf`，且与其他加法组合时语义脆弱。
4. `probs = probs * causal` 是在 softmax 之后乘 0：错误。分母已经包含了未来位置，行和会小于 1、梯度会泄漏；正确做法是第 3 步前就用 `-inf` 施加 mask，然后删除这一步“事后乘 0”。

**A3**：正确做法：只对前 3 个做 softmax。$e^0=1$，$e^1=2.7183$，$e^2=7.3891$，分母 $=11.1073$，$p=[0.0900,\ 0.2447,\ 0.6652,\ 0]$，和为 1。错误做法（全 4 个 softmax 再乘 0）：分母 $=1+2.7183+7.3891+20.0855=31.1929$，$p_{\text{raw}}=[0.0321,\ 0.0872,\ 0.2369,\ 0.6439]$，第 4 位乘 0 后允许位置之和 $=0.03206+0.08714+0.23688=0.35609$（约 35.6%），比正确值小约 64%。

**A4**：`group = H_q / H_kv = 8/3` 不是整数，$h\mapsto\lfloor h/\text{group}\rfloor$ 无法把 8 个 Q 头均匀分成 3 组（例如会多出无法整除的边界）；参考实现在 `__init__` 里直接校验 `num_q_heads % num_kv_heads == 0`，不满足就 `ValueError`。工程替代方案：(1) 取最近的合法配置，如 $H_{kv}=4$ 或 $H_{kv}=2$；(2) 若要严格 3 组，可让部分 KV 头被更多 Q 头共享（需要 kernel 支持非均匀映射，并明确边界规则）；(3) 用 MQA（$H_{kv}=1$）或 GQA 的推广形式，但会改变预训练权重的形状，不能直接复用 checkpoint。面试时回答“先检查整除性、再谈非均匀映射的语义与权重迁移成本”即可。

</details>
