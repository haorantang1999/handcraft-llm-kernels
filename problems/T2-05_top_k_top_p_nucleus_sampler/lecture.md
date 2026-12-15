# T2-05 · 自回归推理采样器：Temperature + Top-K + Top-P (Nucleus) 联合过滤 · 教学讲义

> 难度 Medium ｜ 限时 25 min ｜ 标签：sampling / top-k / top-p / nucleus / decode / memory-bound ｜ 场景：每个 decode step 对 `[B, V]` logits 做温度缩放、Top-K/Top-P 过滤后采样下一个 token，且必须可按 generator 逐位复现。

> 阅读建议：先自己写出"温度 → 排序 → Top-K → Top-P 掩码 → scatter 回词表 → multinomial"的流程，再对照本讲义；特别检查 Top-P 掩码是否"右移了一位"，以及返回值是不是原始词表索引。

## 0. 学习目标

学完本讲义后，你应当能够独立做到：

1. 手写 `sample_next_token`：温度缩放、Top-K、Top-P（nucleus）联合过滤、scatter 回原始词表、`torch.multinomial`，输出 `[B]` `int64` 且落在 `[0, V)`。
2. 对给定分布手算 softmax、降序累计概率与 nucleus 集合，并解释"右移一位"掩码 $keep_i=(\text{cumsum}_i-p_i\le top\_p)$ 为何至少保留 argmax、为什么必须在 $T=0$ 时短路。
3. 说清为什么"先 softmax 再除以 $T$"是错的、为什么过滤后要 scatter 回词表再采样、以及同 generator 种子下逐位一致的条件。
4. 识别两类静默 bug（Top-P 掩码未右移、排序空间采样未映射回词表），并说明它们为何在默认参数与单 token nucleus 下隐身。

## 1. 题目在考什么

**考点定位。** 采样是 decode 路径的最后一步，直接决定生成质量与可复现性。它看似只有"softmax + multinomial"，实际坑很多：温度缩放的位置、Top-K 与 Top-P 的执行顺序、nucleus 掩码的边界语义、排序空间与词表空间的索引映射、$T=0$ 的除零、随机源隔离。面试官爱问，是因为这些错误通常**不报错**：代码能跑、能出 token，只是分布悄悄变差、或者 token_id 系统性错位。它同时考察对 Memory-bound 算子的性能直觉（全排序 vs partial selection、多次 kernel launch）。

**与真实系统的对应。**

- **HuggingFace Transformers**：`TemperatureLogitsWarper`、`TopKLogitsWarper`、`TopPLogitsWarper`（`transformers.generation.logits_process`）逐级处理 logits，最终由 `multinomial` 采样；`generate(..., do_sample=True, temperature=..., top_k=..., top_p=...)` 即串联这些 warper。
- **vLLM**：`Sampler` 与 `SamplingParams` 支持 `temperature / top_p / top_k / seed`；采样在 logits processor 链之后、按请求的 RNG 状态完成，要求同 seed 可复现。vLLM 还会对 top-k/top-p 做 GPU 侧优化与 kernel 融合。
- **SGLang / TensorRT-LLM**：同样把 temperature/top-k/top-p 与 multinomial 作为 decode 尾部的融合算子。
- 论文：Holtzman 等人的 **Nucleus Sampling**（ICLR 2020）提出按累计概率截断的 top-p 采样，是当今 LLM 默认解码策略之一。

**在 24 题体系中的位置。** 前置题：`T1-04`（Prefill 与增量 Decode 的 KV Cache，理解 logits 从哪来）、`T2-01`（log-softmax / logp）、`T0-02`（最小堆流式 Top-K，理解 partial selection 的算法侧）、`T0-04`（left-padding 动态组批，理解 batch 内请求的 padding 布局）。关联/后续题：`T3-04`（投机采样的接受/拒绝与残差重采样，直接复用本节的分类分布采样与概率重归一化）、`T2-04`（GRPO 的 rollout 依赖采样器）、`T4-02`（Triton fused softmax，可把采样前的归约融合）。`T2-05` 是"训练/解码"分界线上最后一环，也是理解投机采样的前置。

## 2. 数学推导

### 2.1 温度缩放：必须作用在 logits 上

设第 $i$ 个 token 的 logit 为 $z_i$，温度为 $T>0$。正确的分布是

$$p_i=\frac{\exp(z_i/T)}{\sum_j \exp(z_j/T)}=\operatorname{softmax}(z/T)_i.$$

等价写法：若已有 $p=\operatorname{softmax}(z)$，则 $\operatorname{softmax}(z/T)=\operatorname{softmax}(\log p/T)$，即可以在 log-prob 空间除以 $T$。生产采样器常利用这一等价式，把过滤与采样都放在 log 空间，避免重复归一化。

**错误写法**：先算 $p=\operatorname{softmax}(z)$，再算 $p/T$。$p/T$ 既不再归一化（和为 $1/T$），也不是任何温度下的 softmax。手算 $z=[2,1,0]$、$T=0.5$：

- 正确：$z/T=[4,2,0]$，$\operatorname{softmax}=[54.598,\;7.389,\;1]/62.987=[0.866813,\;0.117310,\;0.015876]$；
- 错误：$\operatorname{softmax}(z)=[0.665241,\;0.244728,\;0.090031]$，除以 0.5 得 $[1.330482,\;0.489457,\;0.180061]$，和为 2.0，根本不是概率分布。

**【核算纠偏】** meta 的 `defense_qa` 中把 $\operatorname{softmax}([4,2,0])$ 写成 $[0.981,0.018,0.0003]$，这是错的；正确值是 $[0.8668,\;0.1173,\;0.0159]$。$[0.981,0.018,0.0003]$ 对应的是 $\operatorname{softmax}([4,0,-4])$（$e^4:e^0:e^{-4}=54.598:1:0.0183$）。本讲义以重算值为准。

**$T=0$ 的处理。** 数学上 $T\to0^+$ 时 $\operatorname{softmax}(z/T)$ 收敛到 $\operatorname{onehot}(\arg\max z)$，采样退化为确定性贪心。但直接把 0 代入 $z/T$ 会得到 $\pm\infty$ 或 $0/0$：例如 $z=[3,1,0]$、$T=10^{-3}$ 时 $z/T=[3000,1000,0]$，fp32 的 $\exp(3000)$ 溢出为 `inf`，$\operatorname{softmax}$ 得到 `inf/inf=nan`。因此必须在做除法**之前**短路为 `torch.argmax(logits, dim=-1)`；$T=1$ 时同一 logits 的分布是 $[0.8438,\;0.1142,\;0.0420]$。短路还顺带省掉排序与采样开销（$O(V)$ 扫描 vs $O(V\log V)$ 排序）。

### 2.2 Top-K

把 logits 按降序排列为 $z_{(1)}\ge z_{(2)}\ge\cdots\ge z_{(V)}$，Top-K 只保留前 $K$ 个，其余置 $-\infty$ 后重新 softmax。约定：`top_k=0` 表示关闭；`top_k>=V` 等价于关闭。注意用 $-\infty$ 而不是 0 来屏蔽：如果置 0，剩余 token 的 logit 变成 0，$\exp(0)=1$，它们仍会分到概率；置 $-\infty$ 才能让被屏蔽项概率精确为 0。

### 2.3 Top-P（Nucleus）：右移一位的掩码

设 $p_{(1)}\ge p_{(2)}\ge\cdots\ge p_{(V)}$ 为降序概率，定义累计和 $C_i=\sum_{j=1}^{i}p_{(j)}$。Nucleus 是**最小的前缀集合**，其累计概率首次达到 `top_p`：

$$k=\min\Big\{i:\;C_i\ge top\_p\Big\},\qquad \text{nucleus}=\{(1),\dots,(k)\}.$$

等价掩码写作"第 $i$ 个 token 之前的前缀和不超过阈值"：

$$\text{keep}_i=\Big(\sum_{j<i}p_{(j)}\le top\_p\Big)\iff \big(C_i-p_{(i)}\big)\le top\_p.$$

**为什么必须右移一位。** 让累计概率首次跨过 `top_p` 的那个 token 本身属于 nucleus；$C_k\ge top\_p$，但它之前的前缀 $C_{k-1}<top\_p$，所以 $C_k-p_{(k)}=C_{k-1}\le top\_p$ 成立，边界 token 被保留。如果写成 `keep = C_i <= top_p`（直接拿包含自身的累计概率比较），就会把第一个跨越阈值的 token 误杀。并且当 $p_{(1)}>top\_p$ 时，`C_1 <= top_p` 不成立，若没有额外保护整行都会被置 $-\infty$，softmax 出 `NaN`；而右移掩码在 $i=1$ 时用 $C_1-p_{(1)}=0\le top\_p$ 恒成立，**天然至少保留 argmax**，不需要特判。

手算例 1：$p=[0.45,0.44,0.11]$、$top\_p=0.5$。$C=[0.45,0.89,1.00]$：

- 正确（右移）：$C-p=[0,\;0.45,\;0.89]\le0.5\Rightarrow[\text{True},\text{True},\text{False}]$，nucleus $=\{0,1\}$，重归一化概率 $[0.45/0.89,\;0.44/0.89]=[0.5056,\;0.4944]$；
- 错误（未右移）：$C\le0.5\Rightarrow[\text{True},\text{False},\text{False}]$，nucleus 只剩 $\{0\}$，概率 0.44 的边界 token 1 被误杀。

手算例 2：$p=[0.98,0.01,0.01]$、$top\_p=0.9$。$C=[0.98,0.99,1.00]$：右移掩码 $C-p=[0,0.98,0.99]\le0.9\Rightarrow[\text{True},\text{False},\text{False}]$，保留 argmax；错误掩码 $C\le0.9\Rightarrow[\text{False},\text{False},\text{False}]$，整行 $-\infty$，softmax 产生 `NaN`（`buggy_1` 用 `keep[...,0]=True` 做了防御，但边界语义仍然是错的）。

**精确等于阈值的小边界。** 若某前缀和恰好等于 `top_p`，则 $C_{k}=top\_p$ 且 $C_{k+1}-p_{(k+1)}=top\_p\le top\_p$，第 $k+1$ 个 token 也会被保留。这是掩码定义的直接结果，在连续概率下是零测集；工业实现通常不特判。HuggingFace 的 `TopPLogitsWarper` 采用等价的升序前缀和写法（对升序累计概率与 $1-top\_p$ 比较，再 scatter 回原词表），与上式只可能在严格/非严格不等号上差一个零测集边界。

**过滤后必须重新归一化。** 屏蔽后对剩余 logits 再做一次 softmax，保证概率和为 1。`reference` 在 `top_p < 1` 时先算一次 `sorted_probs` 用于累计和，mask 之后又重新算一次 softmax——第二次是必要的，因为被 mask 掉的概率质量需要重新分配。

### 2.4 采样与索引映射

最终从分类分布 $\operatorname{Categorical}(p\odot\mathbf{1}[\text{nucleus}])$ 采样。关键工程点：

- 排序后概率处于**排序空间**，第 $i$ 个位置对应原始词表索引 `sorted_index[i]`；必须把概率 scatter 回原始词表位置（`probs.scatter_(1, sorted_index, sorted_probs)`），或先得到排名再 `sorted_index.gather(1, rank)` 映射回 token_id。
- 但"排序空间采样再 gather"与"先 scatter 再采样"**分布相同、同种子下的具体 token 可能不同**：`torch.multinomial` 用同一个均匀随机数 $u$ 去切概率向量的累积区间，向量顺序不同，$u$ 落到的 token 就不同。本测试要求与参考实现**逐位一致**，所以必须像参考实现那样先 scatter 回词表、再 `multinomial`。实测 `normal_aligned` 用例：参考输出 `[38, 2]`，而"排序空间采样 + gather"输出 `[20, 28]`（分布相同，采样结果不同）。
- `generator` 必须显式传入：生产推理需要可复现解码（请求重放、审计、回归测试），不能让多请求共享全局 RNG 流。

### 2.5 复杂度与 roofline

单个 decode step 的采样：

- 访存：读 `[B, V]` logits。以 $B=32$、$V=152064$（Qwen 系词表）、fp32 为例，$32\times152064\times4=19{,}464{,}192\text{ B}=19.46\text{ MB}$（约 18.56 MiB）；按 3.35 TB/s 只需 $19.46\times10^6/3.35\times10^{12}\approx5.8\text{ µs}$（若按 MiB 口径为 5.5 µs）。若 $B=1$，访存只有约 0.61 MB，瓶颈变成 kernel launch（每个 ~3～5 µs）。
- 计算：温度缩放 + softmax + cumsum 约 $O(V)$ 逐元素算子，算术强度 $\approx 3\text{ FLOP}/4\text{ B}=0.75\text{ FLOP/B}$，远低于 H100 约 80 FLOP/B 的拐点 → **纯 Memory-bound**。
- 排序：比较次数约 $V\log_2 V\approx152064\times17.21\approx2.62\times10^6$；若用大小 $K$ 的最小堆/桶做 partial selection，约 $V\log_2 K\approx152064\times5.64\approx8.58\times10^5$（$K=50$ 时约少 3 倍），随后 Top-P 的 cumsum 只需在筛选出的 $K$ 个候选上做。
- 工程优化方向：把 temperature/top-k/top-p/multinomial 融合成 1～2 个 kernel；在 log 空间过滤；partial selection 替代全排序；把排序与阈值判断合并。

## 3. 维度推演

### 3.1 输入输出契约

| 名称 | shape | dtype | 说明 |
| --- | --- | --- | --- |
| `logits` | `[B, V]` | float32 / float16 / bfloat16 | 必须支持非连续（transpose 后） |
| `temperature` | 标量 | Python float | `=0` 退化为逐行 argmax；`>0` 时先除 |
| `top_k` | 标量 | Python int | 0 关闭；`>=V` 等价关闭 |
| `top_p` | 标量 | Python float | `1.0` 关闭；`0<top_p<1` 启用 nucleus |
| `generator` | `torch.Generator` 或 None | CPU generator | 同种子必须逐位一致 |
| `tokens` | `[B]` | `torch.int64` | 每行一个真实 `token_id ∈ [0, V)` |

### 3.2 中间张量

| 中间量 | shape | dtype | 说明 |
| --- | --- | --- | --- |
| `scaled = logits.float() / T` | `[B, V]` | float32 | 温度缩放，不修改输入 |
| `sorted_logits` | `[B, V]` | float32 | 降序排列后的 logits |
| `sorted_index` | `[B, V]` | int64 | 排序位置 → 原始词表索引 |
| `sorted_probs` | `[B, V]` | float32 | softmax（Top-P 前/后各算一次） |
| `cumulative` | `[B, V]` | float32 | 沿 `dim=-1` 的累计概率 |
| `keep` | `[B, V]` | bool | `(cumulative - sorted_probs) <= top_p` |
| `probs` | `[B, V]` | float32 | scatter 回原始词表后的概率 |
| `tokens` | `[B, 1]` → `[B]` | int64 | `multinomial(num_samples=1).squeeze(1)` |

所有形状变换都只沿最后一维（词表维）进行；`scatter_(1, sorted_index, sorted_probs)` 的 `index` 与 `src` 都是 `[B, V]`，`dim=1`。

### 3.3 常规与质数 shape

| case | B | V | 模式 | temperature | top_k | top_p | 参考输出 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `normal_aligned` | 2 | 64 | random | 1.0 | 0 | 1.0 | `[38, 2]` |
| `prime_shape` | 1 | 37 | peak_last | 0.8 | 5 | 0.95 | `[36]` |
| `degenerate_greedy` | 4 | 13 | random | 0.0 | 3 | 0.9 | argmax |
| `degenerate_top_p_first_token` | 3 | 17 | peak_mid（5 号 logit=12） | 1.0 | 0 | 0.2 | `[5, 5, 5]` |
| `degenerate_top_p_boundary` | 32 | 16 | two_horse | 1.0 | 0 | 0.5 | 17 个 token 0 + 15 个 token 1 |
| `degenerate_top_k_gt_vocab` | 2 | 11 | peak_last | 0.7 | 100 | 1.0 | `[10, 10]` |
| `noncontiguous_view` | 3 | 19 | noncontig_peak_last | 1.0 | 0 | 0.9 | `[18, 18, 18]` |

`peak_last` 把最后一个 token 的 logit 设为 8.0，其余是 `N(0, 0.5)`，因此峰值几乎必然被采到；`peak_mid` 把 `vocab // 3`（17//3=5）位置设为 12.0；`peak_last` 在 `prime_shape` 中峰值是 token 36，`noncontig_peak_last` 中峰值是 token 18（原始 `[V, B]` 的 `base[-1, :] = 8.0`，transpose 后对应第 18 列）。

`two_horse` 的构造值得单独看：`probs = [0.45, 0.44] + [0.03/14]×14`，这 16 个数之和是 **0.92** 而不是 1；随后 `logits = torch.log(probs)` 再送入采样器，softmax 会重新归一化：

$$p_0=\frac{0.45}{0.92}=0.48913,\quad p_1=\frac{0.44}{0.92}=0.47826,\quad p_{\text{tail}}=\frac{0.03/14}{0.92}\approx0.002329.$$

前两个累计概率为 $C_0=0.48913$、$C_1=0.96739$；`top_p=0.5` 时右移掩码 $C-p=[0,\;0.48913,\;0.96739,\dots]\le0.5$，nucleus $=\{0,1\}$；重归一化后 token 1 的概率为 $0.47826/0.96739=0.49438$，32 行期望命中约 $15.8$ 次。测试实际得到 17 个 token 0、15 个 token 1。

### 3.4 非连续输入

`noncontiguous_view` 的 logits 由 `[19, 3].transpose(0, 1)` 得到 `[3, 19]`，非连续。处理要点：

- `logits.to(torch.float32)` 对已是 fp32 的非连续张量返回同一 view；`torch.sort`、`torch.argmax`、`torch.softmax`、`torch.cumsum` 都按逻辑布局工作，**不需要** `.contiguous()`。
- 不要对输入做原地操作（如 `logits /= temperature`），否则会修改调用方张量；参考实现用 `scaled = logits.to(torch.float32) / temperature` 生成新张量。
- `torch.sort` 对非连续输入内部可能先拷贝再排序，这是性能细节，不影响正确性；`scatter_` 的目标 `probs` 是 `torch.zeros_like(sorted_probs)`，形状 `[B, V]`、连续。
- 常见错误是对 transpose 后的张量做 `.view(-1)` 或假设最后一维连续；这里最后一维（词表维）的 stride 为 3（转置后），逻辑算子完全没问题。

## 4. 参考实现逐段精讲

### 4.1 参数校验与 $T=0$ 短路

```python
if logits.dim() != 2:
    raise ValueError(...)
vocab = int(logits.shape[-1])
if vocab <= 0:
    raise ValueError(...)
temperature = float(temperature)
if temperature < 0.0:
    raise ValueError("temperature 必须 >= 0")
top_k = int(top_k)
top_p = float(top_p)
if not 0.0 <= top_p <= 1.0:
    raise ValueError("top_p 必须落在 [0.0, 1.0] 区间")

if temperature == 0.0:
    return torch.argmax(logits, dim=-1).to(torch.int64)
```

- 显式校验维度、词表大小、温度非负、`top_p ∈ [0,1]`；`top_k` 在后续用 `0 < top_k < vocab` 处理，`top_k <= 0` 等价于关闭，`top_k >= V` 等价于关闭，不会越界。
- $T=0$ 的第一条判断在任何除法之前；返回 `argmax`（已 `int64`），并忽略 `top_k/top_p`——贪心不需要过滤，过滤也不会改变 argmax（在 `top_p` 语义下 argmax 必在 nucleus 中）。
- `argmax` 对非连续输入直接工作，无需 contiguous。

### 4.2 温度缩放与排序

```python
scaled = logits.to(torch.float32) / temperature
sorted_logits, sorted_index = torch.sort(scaled, dim=-1, descending=True)
```

- 先 `.to(torch.float32)`：fp16/bf16 logits 在排序/softmax/cumsum 中容易损失精度（尤其 $1/T$ 放大后），统一升 fp32；输入 dtype 只影响读取。
- 一次 `torch.sort` 同时服务 Top-K 与 Top-P；`sorted_index` 记录每个排序位置对应的原词表下标。
- 注意排序按 **logits** 降序等价于按概率降序（softmax 单调），且先排序再 softmax 与先 softmax 再排序得到的概率一致（数值上会有求和顺序差异，但排序的结果相同）。

### 4.3 Top-K

```python
if 0 < top_k < vocab:
    sorted_logits = sorted_logits.clone()
    sorted_logits[..., top_k:] = float("-inf")
```

- 条件 `0 < top_k < vocab` 同时处理"关闭"（`top_k=0`）与"超过词表"（`top_k >= V`），不会出现 `[..., 100:]` 之类越界（切片本身不越界，但语义会变成"没截断"——条件判断更清晰）。
- `sorted_logits` 是 `torch.sort` 新返回的张量，`clone()` 是防御性写法（避免后续若对 `sorted_logits` 原地修改时产生别名问题）；这里即使不 clone 也不会改到输入。
- 用 `-inf` 屏蔽；随后 softmax 会让这些位置概率为 0。

### 4.4 Top-P 右移掩码与重归一化

```python
if top_p < 1.0:
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    keep = (cumulative - sorted_probs) <= top_p
    sorted_logits = sorted_logits.masked_fill(~keep, float("-inf"))

sorted_probs = torch.softmax(sorted_logits, dim=-1)
probs = torch.zeros_like(sorted_probs)
probs.scatter_(1, sorted_index, sorted_probs)
```

- `cumulative - sorted_probs` 就是"第 $i$ 位之前的前缀和"（因为 `cumulative[i]` 含当前项）。
- `keep` 为 bool；`masked_fill(~keep, -inf)` 把被排除位置置 $-\infty$。
- Top-K 与 Top-P 的顺序：**先 Top-K 再 Top-P**。Top-K 先把候选截到 $K$ 个，Top-P 的累计概率只在这 $K$ 个上计算（被 Top-K 置 $-\infty$ 的位置 softmax 后概率为 0，累计和不再增长），阈值语义更稳定、计算量也小。反过来先 Top-P 会让 nucleus 包含长尾，计算量大且阈值受长尾影响。
- 第二次 softmax 是重归一化；随后 `scatter_` 把排序空间概率写回词表空间。`probs` 初始化为全 0，所以被屏蔽位置保持 0。
- 若 `top_p == 1.0`，跳过 Top-P，直接对（可能经过 Top-K 的）`sorted_logits` 做 softmax，再 scatter。

### 4.5 采样与返回

```python
tokens = torch.multinomial(probs, num_samples=1, generator=generator)
return tokens.squeeze(1).to(torch.int64)
```

- `probs` 是 `[B, V]`、非负、每行和为 1；`multinomial` 每行独立抽 1 个样本，返回 `[B, 1]`（int64），`squeeze(1)` 得 `[B]`。
- `generator` 直接透传；同一 generator 状态与同一概率向量顺序 ⇒ 逐位一致的 token。
- `num_samples=1` 时 `multinomial` 的行为等价于按累积分布取一个均匀随机数；概率为 0 的 token 永远不会被采到。

### 4.6 不变量与检查点

1. **T=0**：输出 `== torch.argmax(logits, dim=-1)`（`torch.int64`），不受 `top_k/top_p` 影响；pytest `test_temperature_zero_is_argmax` 与 `post_check` 的 `degenerate_greedy` 断言。
2. **输出契约**：shape `[B]`、dtype `int64`、值域 `[0, V)`、有限；`post_check` 每个 case 都查。
3. **`top_k=1`**：nucleus 只剩 argmax，返回值必须是真实词表下标。pytest `test_top_k_one_returns_argmax_token_id` 把 `logits[:, 4]` 设为 6.0，断言返回 `[4,4,4]`（不是 0）。
4. **`p_max > top_p`**：nucleus 只剩 argmax；`test_top_p_first_token_above_threshold_keeps_argmax` 用 `logits[:,6]=10`、`top_p∈{0.1,0.5,0.9}` 断言返回 6。
5. **边界 token 保留**：`two_horse` 上参考 32 行采到 17 个 0、15 个 1；pytest `test_top_p_boundary_token_is_kept` 断言结果集合 $\subseteq\{0,1\}$ 且至少出现一个 1。
6. **`top_k >= V`**：等价于关闭 Top-K；`test_top_k_larger_than_vocab_is_noop` 断言峰值 token 10 被采到。
7. **scatter 映射**：`test_scatter_maps_back_to_vocab_index` 把 15 号 token 设为峰值、`top_p=0.5`，断言返回 15 而不是排名 0。
8. **非连续**：`test_noncontiguous_matches_contiguous` 断言非连续与连续输入同种子下逐位一致。
9. **可复现**：`test_same_generator_seed_is_reproducible` 断言同种子两次调用 `torch.equal`。

### 4.7 测试套件里几个关键构造

- 采样种子：`generator = rng(case.seed + 20260501)`，与 logits 构造种子错开，避免随机流耦合；候选与参考各自拿一个同种子 generator，只有概率分布逐位一致时采样结果才逐位一致。
- `compare` 重写为"精确整数 + 逐位一致"：`rtol=0, atol=0`，任何 1 个 token 不同都失败，并给出不匹配数量与首个位置。
- `post_check` 检查 shape/dtype/范围，对 `degenerate_greedy` 额外断言 argmax。
- `peak_last` 与 `peak_mid` 让大多数测试 case 的 nucleus 退化为单 token，**只有 `two_horse` 真正暴露 Top-P 掩码 bug**；这也是为什么 `buggy_1` 只在这个 case 上失败。

## 5. 静默 Bug 复盘

### 5.1 变体 1：Top-P 累计概率掩码未右移一位

**根因。** `buggy_1` 写的是

```python
keep = cumulative <= top_p
keep[..., 0] = True  # 防御：至少保留 argmax
sorted_logits = sorted_logits.masked_fill(~keep, float("-inf"))
```

它直接拿包含自身的累计概率比较，第一个让累计概率跨过 `top_p` 的边界 token 被错误地置 $-\infty$；`keep[..., 0]=True` 只保证整行不全为 $-\infty$，没有修复语义。

**为什么静默。** 在以下四类情形下，错误掩码与正确掩码结果完全相同：

- `top_p=1.0`：分支根本不执行（`normal_aligned`、`degenerate_top_k_gt_vocab`）；
- $T=0$：直接 argmax 短路（`degenerate_greedy`）；
- $p_{\max}>top\_p$：正确实现只剩 argmax，错误实现虽然先把边界外全置 False，但 `keep[0]=True` 又救回 argmax，两者一致（`degenerate_top_p_first_token` 的 $p_{\max}\approx0.9999$、`prime_shape` 与 `noncontiguous_view` 的峰值概率均超过阈值）；
- nucleus 只有一个 token 的任何情形。

只有当 nucleus 至少含 2 个 token、且第 2 个 token 的累计概率超过阈值但前缀和不超过阈值时，bug 才显形。`degenerate_top_p_boundary`（`two_horse`，$top\_p=0.5$）正是为此构造：正确实现保留 $\{0,1\}$，错误实现只剩 $\{0\}$。实测参考 32 行采到 17 个 0、15 个 1；`buggy_1` 全部采到 0，**15/32 个位置不一致**；pytest `test_top_p_boundary_token_is_kept` 也因"没有任何 token 1"失败。

**修复。**

```python
keep = (cumulative - sorted_probs) <= top_p
```

等价地，也可以写成 `keep = cumulative <= top_p` 后右移一位（`keep[..., 1:] = keep[..., :-1].clone(); keep[..., 0] = True`）——注意这里右移的是 `cumulative <= top_p` 的结果，与参考公式等价；但直接写 `(cumulative - sorted_probs) <= top_p` 最不容易错。修复后可保留 `keep[...,0]=True` 作为冗余防御（此时它恒为 True），但不要再依赖它掩盖错误。

### 5.2 变体 2：排序空间采样后忘记映射回原始词表索引

**根因。** `buggy_2` 把采样拆成两条路径：无过滤（`top_k=0` 且 `top_p=1.0`）时直接 `softmax(scaled)` 后采样，完全正确；一旦启用过滤，它在 `sorted_logits` 上做 softmax 后直接 `multinomial(sorted_probs)` 并返回结果，**返回的是排序名次 rank 而不是真实 token_id**。注释里写了应做 `tokens = sorted_index.gather(1, tokens)`，但代码没有做；参考实现则是先 `scatter_` 回词表再采样。

**为什么静默。** 默认参数走快速路径（`normal_aligned` 通过，实测参考 `[38,2]`、`buggy_2` `[38,2]`）；$T=0$ 走更早的 argmax 返回（`degenerate_greedy` 通过）；`degenerate_top_p_boundary` 中 nucleus 恰为 $\{0,1\}$，排序置换 `sorted_index` 的前两位正好是 `[0,1]`，于是"排名"与"真实 token"碰巧相同，`buggy_2` 在该用例上也能通过。其余启用过滤的用例全部系统性失败：

| case | 参考输出 | `buggy_2` 输出 | 现象 |
| --- | --- | --- | --- |
| `prime_shape` | `[36]` | `[0]` | 峰值在词表尾部 36，返回排名 0 |
| `degenerate_top_p_first_token` | `[5,5,5]` | `[0,0,0]` | 峰值 5 号，返回排名 0 |
| `degenerate_top_k_gt_vocab` | `[10,10]` | `[0,0]` | 峰值 10 号，返回排名 0 |
| `noncontiguous_view` | `[18,18,18]` | `[0,0,0]` | 峰值 18 号，返回排名 0 |

症状是"只要启用过滤，返回值就落在 `[0, top_k)` 的名次空间，峰值 token 通常返回 0，词表尾部 token 永远采不到"。在真实推理中这会让生成结果完全乱套（模型输出词表前几个 token），且因为 `top_k=0/top_p=1.0` 的默认路径正常，快速验证很难发现。

**修复。** 二选一，但推荐第一种以与参考逐位对齐：

```python
# 方案 A（参考实现）：先 scatter 回词表，再在词表空间采样
probs = torch.zeros_like(sorted_probs)
probs.scatter_(1, sorted_index, sorted_probs)
tokens = torch.multinomial(probs, num_samples=1, generator=generator)
return tokens.squeeze(1).to(torch.int64)

# 方案 B：排序空间采样后再 gather（统计分布相同，但同种子采样结果未必逐位一致）
tokens = torch.multinomial(sorted_probs, num_samples=1, generator=generator)
tokens = sorted_index.gather(1, tokens)
```

方案 B 在 `prime_shape`、`degenerate_top_p_first_token`、`degenerate_top_k_gt_vocab`、`noncontiguous_view` 这些"nucleus 只剩一个 token"的用例上恰好与参考一致，但在 `normal_aligned` 上实测参考 `[38,2]`、排序空间采样 `[20,28]`——分布相同、种子相同，token 却不同。因此如果测试要求与参考实现逐位一致，必须采用方案 A（或至少与参考采用同一种采样顺序）。

### 5.3 Bug 复盘表

| 变体 | 根因 | 为什么常规输入能过 | 触发条件 | 被哪个 case / 断言抓到 | 修复方式 |
| --- | --- | --- | --- | --- | --- |
| `buggy_1` | `keep = cumulative <= top_p`，未右移一位；`keep[0]=True` 只是防御 | `top_p=1` 不触发；$T=0$ 短路；单 token nucleus 时结果相同 | nucleus 至少 2 个 token 且第 2 个跨越阈值 | `degenerate_top_p_boundary`：15/32 个 token 不一致；pytest `test_top_p_boundary_token_is_kept` | `keep = (cumulative - sorted_probs) <= top_p` |
| `buggy_2` | 过滤分支在排序空间 `multinomial` 后直接返回排名 | 默认参数走无过滤快速路径；$T=0$ 短路；边界用例的 `sorted_index[:2]=[0,1]` 碰巧名次=token | 启用 `top_k` 或 `top_p<1` 且峰值不在词表头部 | `prime_shape`、`degenerate_top_p_first_token`、`degenerate_top_k_gt_vocab`、`noncontiguous_view` 确定性不一致；pytest `test_scatter_maps_back_to_vocab_index`、`test_top_k_one_returns_argmax_token_id` | 先 `scatter_` 回词表再采样（或 `sorted_index.gather`，但注意逐位复现） |

**捕获矩阵**（✓=通过，✗=被抓）：

| case | `buggy_1` | `buggy_2` |
| --- | --- | --- |
| `normal_aligned` | ✓ | ✓ |
| `prime_shape` | ✓ | ✗ |
| `degenerate_greedy` | ✓ | ✓ |
| `degenerate_top_p_first_token` | ✓ | ✗ |
| `degenerate_top_p_boundary` | ✗ | ✓（巧合） |
| `degenerate_top_k_gt_vocab` | ✓ | ✗ |
| `noncontiguous_view` | ✓ | ✗ |

## 6. 面试防伪追问

### 追问 1（meta）：先做 Softmax 再按温度缩放，和先将 Logits 除以温度 $T$ 再做 Softmax 等价吗？Top-K 与 Top-P 谁应该先执行？

**不等价。** 温度必须作用在 softmax 之前的 logits 上：$\operatorname{softmax}(z/T)_i=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}}$。若先算 $p=\operatorname{softmax}(z)$ 再除以 $T$，得到的 $p_i/T$ 和为 $1/T$，既不是概率分布，也不是任何温度下的 softmax。等价写法是 $\operatorname{softmax}(z/T)=\operatorname{softmax}(\log p/T)$，在 log-prob 空间除以温度——vLLM 等实现利用这一点把过滤放在 log 空间。

**顺序：先 Top-K 再 Top-P。** Top-K 先把候选截到 $K$ 个，Top-P 的累计概率只在这 $K$ 个上计算，阈值语义稳定且计算量从 $O(V)$ 降到 $O(K)$；反过来先 Top-P 会让 nucleus 包含长尾，计算量大且阈值行为受长尾影响。HuggingFace / vLLM 的默认顺序也是 top-k → top-p。

**数字核算（纠偏后）。** $z=[2,1,0]$、$T=0.5$：正确 $\operatorname{softmax}([4,2,0])=[0.866813,\;0.117310,\;0.015876]$；错误 $\operatorname{softmax}(z)/0.5=[1.330482,\;0.489457,\;0.180061]$，和 2.0。复杂度：$V=152064$、$K=50$ 时，全排序比较次数约 $V\log_2V\approx2.62\times10^6$；维护大小 $K$ 的最小堆做 partial selection 约 $V\log_2K\approx8.58\times10^5$，少约 3 倍；之后 Top-P 的 cumsum 只需 $O(K)$。

**【核算纠偏】** meta roofline 写"logits 共 32 × 152064 × 4B ≈ 18.6MB，H100 3.35TB/s 只需 ≈ 5.5µs"：实际字节数 $32\times152064\times4=19{,}464{,}192\text{ B}$，按十进制是 19.46 MB（按 MiB 是 18.56 MiB）；按十进制字节除以 3.35 TB/s 约 5.8 µs（按 MiB 口径才是 5.5 µs）。口径差异不影响"Memory-bound、µs 级"的结论。另注意排序比较次数 $V\log_2V\approx2.62\times10^6$、$K=50$ 时 partial selection 约 $8.58\times10^5$，两个数字复核无误。

### 追问 2（meta）：Top-P 的掩码为什么必须右移一位（`cumsum - p_i`），而不是直接 `cumsum > top_p`？两者差在哪里？

**定义出发。** nucleus 是"按概率降序的最小前缀集合，其累计概率首次达到 `top_p`"，因此让累计概率跨过阈值的那个 token 本身属于 nucleus，必须保留。正确掩码 $keep_i=(\sum_{j<i}p_j\le top\_p)$ 等价于 $cumsum_i-p_i\le top\_p$，即把"累计概率已经超过 top_p"的掩码右移一位。错误写法 $keep_i=(cumsum_i\le top\_p)$ 会丢掉边界 token；更严重的是当 $p_{\max}>top\_p$ 时它会把 argmax 也 mask 掉，整行 $-\infty$ 导致 softmax `NaN`、`multinomial` 报错。所以工业实现除了右移掩码，还会显式保证至少保留 argmax（右移掩码本身已保证；也可再加一道 `keep[...,0]=True` 的防御）。

**数字核算。** $p=[0.45,0.44,0.11]$、$top\_p=0.5$：$C=[0.45,0.89,1.00]$。正确掩码 $C-p=[0,\;0.45,\;0.89]\le0.5\Rightarrow[True,True,False]$，nucleus $\{0,1\}$，重归一化 $[0.505618,\;0.494382]$；错误掩码 $C\le0.5\Rightarrow[True,False,False]$，nucleus 只剩 $\{0\}$，0.44 质量的 token 1 被误杀。再看 $p=[0.98,0.01,0.01]$、$top\_p=0.9$：正确掩码得到 $[True,False,False]$，保留 argmax；错误掩码得到 $[False,False,False]$，整行 $-\infty$。在 `two_horse` 测试用例中（softmax 后 $p_0=0.48913$、$p_1=0.47826$、$C_1=0.96739$），正确实现 token 1 的条件概率为 $0.47826/0.96739=0.49438$，32 行中实测命中 15 次；错误实现命中 0 次。

### 追问 3（meta）：`temperature=0` 时为什么必须直接 argmax，而不能把 0 代入 `logits/T`？采样器为什么必须显式接收 `generator`？

**$T=0$ 必须短路。** 数学上 $T\to0^+$ 时 $\operatorname{softmax}(z/T)$ 收敛到 one-hot(argmax)，采样退化为确定性贪心；直接把 0 代进 $z/T$ 会得到 $\pm\infty$ 或 $0/0$。例如 $z=[3,1,0]$、$T=10^{-3}$：$z/T=[3000,1000,0]$，fp32 中 $e^{3000}$ 溢出为 `inf`，$\operatorname{softmax}$ 变成 `inf/inf=nan`；而 $T=1$ 时分布是 $[0.8438,0.1142,0.0420]$。短路为 argmax 既正确又省掉排序/softmax/采样，耗时约 $O(V)$ 一次扫描，而完整采样路径至少包含 sort（$O(V\log V)$）+ 两次 softmax + multinomial 多次全量扫描。

**为什么必须显式 receiver `generator`。** 生产推理需要可复现解码：同一次请求重放、线上问题审计、回归测试都要求同 seed 给出逐位一致的 token。若依赖全局 RNG，同一 seed 下多请求并发会互相消费随机数，结果不可复现；多卡/多 worker 下更难对齐。因此采样 API 显式接收 `torch.Generator`，测试里每个 case 用 `rng(case.seed + 20260501)` 构造独立 generator，候选与参考各持一个同种子实例，只有概率分布逐位一致才可能得到相同 token。

### 追问 4（meta 之外）：为什么"排序空间采样再 gather"与"先 scatter 回词表再采样"分布相同，却可能给出不同 token？工程上如何选？

**为什么分布相同。** 两种写法都是从同一个离散分布 $\{p_i\}$ 采样，只是把"概率向量的排列顺序"改变了；`multinomial` 用均匀随机数 $u$ 切累积区间，排列不改变各 token 的真实概率。

**为什么 token 可能不同。** 具体采样结果取决于 $u$ 落在哪个累积区间，而区间的排布顺序由概率向量顺序决定。设 $p=[0.45,0.44,0.11]$：

- 词表顺序累积：$[0.45,0.89,1.0]$，若 $u=0.5$ 落在第二个区间 → token 1；
- 降序排列恰好也是 $[0.45,0.44,0.11]$，此例相同；但若 $p=[0.11,0.45,0.44]$：词表顺序累积 $[0.11,0.56,1.0]$，$u=0.5$ 落在 token 1；降序排列为 $[0.45,0.44,0.11]$，$u=0.5$ 落在排序第 1 位（对应原 token 1）——也是 token 1，但换成 $u=0.2$：词表顺序落在 token 1（$0.11<0.2<0.56$），降序排列落在排序第 0 位（原 token 1）——仍相同。真正不同的例子来自"降序排列与词表顺序的累积区间边界不同"：$p=[0.5,0.1,0.4]$，词表顺序累积 $[0.5,0.6,1.0]$，降序排列为 $[0.5,0.4,0.1]$、累积 $[0.5,0.9,1.0]$；$u=0.55$ 时词表顺序落 token 1（0.1 的概率），降序排列落排序第 1 位（原 token 2，0.4 的概率）——**同一 $u$ 映射到不同 token**。
- 实测 `normal_aligned` 用例：参考（scatter 后采样）输出 `[38, 2]`，排序空间采样 + gather 输出 `[20, 28]`；分布一致，但同种子下 token 不同。

**工程选择。** 若需要与既有实现/测试逐位复现，采用与参考相同的采样顺序（本题是 scatter 回词表后 `multinomial`）；若只要求统计正确，且希望省掉一次 $[B,V]$ scatter（用 gather 只取 $[B,1]$），排序空间采样 + gather 在性能上更优。生产系统通常采用前者（在词表空间做 multinomial，因为 logits processor 链与惩罚项都在词表空间），并明确 RNG 语义与测试基线。**不要在同一系统里混用两种顺序后声称"同 seed 可复现"**。

### 追问 5（meta 之外）：生产推理采样器为什么普遍采用 partial selection、log 空间过滤和 kernel 融合？瓶颈到底在哪？

**瓶颈是访存与 launch，不是 FLOPs。** 以 $B=32$、$V=152064$、fp32 为例：logits 共 $19.46\text{ MB}$，H100 3.35 TB/s 读一遍仅约 5.8 µs；算子本身算术强度约 0.75 FLOP/B，远低于拐点，是纯 Memory-bound。真正拖慢延迟的是：（1）全排序 $O(V\log V)\approx2.62\times10^6$ 次比较；（2）softmax / sort / cumsum / scatter / multinomial 多个 kernel 的 launch 开销（每个约 3～5 µs，小 batch 时主导延迟）。

**优化手段。** (1) 用大小 $K$ 的最小堆/桶做 partial selection，把比较量降到 $O(V\log K)$（$K=50$ 时约少 3 倍）；(2) 温度、top-k、top-p 全部在 log 空间完成（利用 $\operatorname{softmax}(z/T)=\operatorname{softmax}(\log p/T)$），避免重复归一化；(3) 把过滤与采样融合成 1～2 个 kernel（vLLM 的采样器、TensorRT-LLM 的 fused sampling），把 $[B,V]$ 中间张量尽量留在 SRAM/寄存器，只写回最终 token；(4) 小 batch decode 时合并多个请求的采样、减少 launch 次数。目标是把每步采样从几十 µs 压到约 10 µs 以内。

## 7. 常见误区与边界清单

1. **$T=0$ 未短路**：`logits / 0` 产生 `±inf`，softmax 后 `NaN`。正确：进入函数先判断 `temperature == 0.0`，直接 `argmax`，不执行除法与排序。
2. **先 softmax 再除 $T$**：和变为 $1/T$，不是概率分布。正确：`scaled = logits.float() / temperature`，再排序/softmax；或等价地 `log_softmax(z) / T`。
3. **Top-P 掩码未右移**：`keep = cumsum <= top_p` 误杀第一个跨越阈值的 token；$p_{\max}>top\_p$ 时还可能整行 $-\infty$ 产生 `NaN`。正确：`keep = (cumsum - p) <= top_p`；至少保留 argmax 由右移掩码天然保证。
4. **在排序空间直接返回采样结果**：返回排名而不是 token_id，峰值 token 常返回 0，词表尾部永远采不到。正确：先 `probs.scatter_(1, sorted_index, sorted_probs)` 再 `multinomial`；或采样后 `sorted_index.gather(1, tokens)`（注意逐位复现问题）。
5. **用 0 而不是 $-\infty$ 屏蔽 logits**：被屏蔽 token 的 logit 为 0，$\exp(0)=1$，仍会分到概率。正确：`masked_fill(~keep, float("-inf"))`；并且 mask 后要做第二次 softmax 重新归一化。
6. **`top_k >= V` 处理不当**：若直接 `logits[..., top_k:] = -inf`，切片越界不报错但语义可能变成全屏蔽或未按预期；若用 `min(top_k, V)` 也要小心。正确：条件 `0 < top_k < vocab` 才截断；`top_k=0` 与 `top_k>=V` 都视为关闭。
7. **非连续输入被原地修改或假设 stride**：`logits /= temperature` 会改写调用方张量且对非连续布局不友好；`.view(-1)` 可能报错。正确：用新张量 `scaled = logits.to(float32) / temperature`，只用逻辑算子。
8. **不传/错传 `generator`**：依赖全局 RNG 会导致同 seed 不可复现、多请求互相污染；候选与参考必须各拿独立但同种子的 generator。正确：显式透传 `generator` 给 `multinomial`。
9. **输出 dtype/shape 不对**：返回 `[B, 1]`、`int32` 或 Python list 都违反契约；必须 `[B]`、`torch.int64`、每个值在 `[0, V)`。正确：`tokens.squeeze(1).to(torch.int64)`。
10. **边界参数**：`top_p=0` 时保留集合为 `{argmax}`（只有 argmax 的前缀和为 0）；`top_p=1` 关闭；`top_p>1` 或 `<0` 应报错；`temperature<0` 应报错；`top_k<0` 在参考实现里等价于关闭（`0 < top_k < V` 为假），生产代码建议显式校验 `top_k >= 0`。
11. **忽视"前缀和恰好等于 top_p"**：此时下一个 token 的前缀和等于阈值，也会被保留（掩码语义的直接结果），连续概率下几乎不发生；若要严格"最小前缀"，需要额外处理，但 HF/vLLM 常规实现不做特判。

### 7.1 对应 meta `edge_cases` 的覆盖核对

| meta edge_case | 本讲义的落点与验收 |
| --- | --- |
| `temperature=0.0` 退化为确定性贪心，且不得执行 `logits/0` | 2.1、4.1；`degenerate_greedy` 与 `test_temperature_zero_is_argmax` 断言输出等于 argmax |
| 首 token 概率已大于 `top_p` 时至少保留 argmax，不可全置 $-\infty$ | 2.3、4.6 不变量 4；`degenerate_top_p_first_token` 与 `test_top_p_first_token_above_threshold_keeps_argmax` |
| 排序过滤后的掩码必须 scatter 回原始词表索引，返回真实 token_id | 2.4、4.4、5.2；`prime_shape` 等多用例；`test_scatter_maps_back_to_vocab_index`、`test_top_k_one_returns_argmax_token_id` |
| `top_k >= V` 等价于关闭，不得越界或报错 | 2.2、4.3；`degenerate_top_k_gt_vocab` 与 `test_top_k_larger_than_vocab_is_noop` |
| 非连续（transpose）logits 必须能正确采样 | 3.4、4.6 不变量 8；`noncontiguous_view` 与 `test_noncontiguous_matches_contiguous` |
| 同一 generator 种子下候选与参考逐位一致 | 2.4、3.1、4.5；所有 case 的 `rtol=0, atol=0` 逐位比对与 `test_same_generator_seed_is_reproducible` |
| 输出必须是 `int64` 且 token_id 落在 `[0, V)` | 3.1、4.6 不变量 2；`post_check` 对每个 case 检查 shape/dtype/范围 |

## 8. 延伸与关联

**关联题目。**

- `T0-02`（流式 Top-K 最小堆）：从算法角度实现 $O(V\log K)$ 的 Top-K，正是本讲义"partial selection 替代全排序"的前置练习；两题对照可把"堆维护"与"采样过滤"打通。
- `T3-04`（投机采样）：草稿 token 的接受/拒绝与残差重采样直接依赖本节的分类分布采样、概率重归一化与可复现 RNG；理解 top-p 掩码与 scatter 映射后再看接受准则会顺很多。
- `T2-04`（GRPO）：rollout 阶段就是用采样器生成 G 条回答；采样温度、top-p 与种子管理直接影响 RL 探索与训练稳定性。
- `T1-04`（KV Cache Decode）：logits 来自最后一层隐状态与 LM head 的矩阵乘；理解 decode 的访存结构才能理解为什么采样器是"Memory-bound 尾巴"。
- `T4-02`（Triton fused softmax）：把 softmax 归约融合进单个 kernel 的思路，与"把过滤+采样融合"同源，是采样器性能优化的下一站。

**推荐资料（真实存在）。**

- 论文：Holtzman 等人的 **Nucleus Sampling** 论文（ICLR 2020，提出 top-p 采样）；*Typical Decoding for Natural Language Generation*（Meister et al., 2022，可对比的另一种截断思路）。
- 框架源码/文档：HuggingFace Transformers 的 `transformers.generation.logits_process`（`TemperatureLogitsWarper`、`TopKLogitsWarper`、`TopPLogitsWarper`）；vLLM 的 `vllm/model_executor/layers/sampler.py` 与 `SamplingParams` 文档；PyTorch `torch.multinomial` 与 `torch.Generator` 文档。
- 工程阅读：vLLM 的 `Sampler` 实现（top-k/top-p 的 GPU 优化与 seeded RNG）。

**下一题怎么学。** 建议先做 `T3-04`（投机采样）：它把本节的"从分布采样"升级为"用草稿分布采样 + 用目标分布做接受/拒绝"，是采样器知识的最自然延伸；若更想补训练侧，则回到 `T2-04`（GRPO），观察采样温度与 top-p 如何影响 rollout 多样性与优势估计。无论如何，先自己默写一遍 `sample_next_token` 的 6 步流程，再对照本讲义。

## 9. 自测题

**题 1（数值核算）**

1. $z=[2,1,0]$、$T=0.5$：正确分布与"先 softmax 再除以 $T$"的结果分别是多少？后者为什么错？
2. $p=[0.45,0.44,0.11]$、$top\_p=0.5$：正确 nucleus 集合与重归一化概率是多少？错误掩码（未右移）会得到什么？

**题 2（找错）** 下面这段采样器（省略了前面的温度缩放、`torch.sort` 与 Top-K 截断）有两个静默 bug，分别指出，并说明测试套件里哪些 case 能抓住它们：

```python
if top_p < 1.0:
    p = torch.softmax(sorted_logits, dim=-1)
    c = torch.cumsum(p, dim=-1)
    keep = c <= top_p
    keep[..., 0] = True
    sorted_logits = sorted_logits.masked_fill(~keep, float("-inf"))
p = torch.softmax(sorted_logits, dim=-1)
tok = torch.multinomial(p, 1, generator=generator)
return tok.squeeze(1).to(torch.int64)
```

**题 3（数值核算）** `degenerate_top_p_boundary` 的 logits 为 `log([0.45, 0.44, 0.03/14, …, 0.03/14])`（16 个元素），`top_p=0.5`、`B=32`。求 softmax 后的 $p_0, p_1$、累计概率 $C_0, C_1$、正确 nucleus、token 1 的条件概率与 32 行的期望命中次数；并解释为什么"未右移"实现 32 行全部采到 token 0。

**题 4（边界）** 分别说明以下参数组合下参考实现的行为：

1. `temperature=0.0, top_k=3, top_p=0.9`；
2. `top_k=1, top_p=1.0` 且峰值在 token 4；
3. `top_k=100, V=11`；
4. `top_p=0.0`；
5. `p_max=0.98, top_p=0.9`。

**题 5（设计）** "排序空间采样再 gather"与"先 scatter 回词表再采样"在统计上是否等价？为什么同 generator 种子下可能给不同 token？若测试要求与参考逐位一致，应该选哪种？各自的性能取舍是什么？

<details>
<summary>参考答案（点击展开）</summary>

**题 1**

1. $z/T=[4,2,0]$，$\operatorname{softmax}([4,2,0])=[0.866813,\;0.117310,\;0.015876]$。错误做法 $\operatorname{softmax}(z)=[0.665241,\;0.244728,\;0.090031]$，除以 0.5 得 $[1.330482,\;0.489457,\;0.180061]$，和为 2.0，不是概率分布——温度必须作用在 softmax 之前的 logits 上。
2. $C=[0.45,0.89,1.00]$，$C-p=[0,0.45,0.89]\le0.5\Rightarrow[True,True,False]$，nucleus $=\{0,1\}$，重归一化 $[0.45/0.89,\;0.44/0.89]=[0.505618,\;0.494382]$。错误掩码 $C\le0.5\Rightarrow[True,False,False]$，nucleus 只剩 $\{0\}$。

**题 2**

- **bug A**：`keep = c <= top_p` 未右移一位（应改为 `keep = (c - p) <= top_p`）。只在 nucleus 含至少 2 个 token 且第 2 个跨越阈值时暴露；本套件中由 `degenerate_top_p_boundary` 抓住（`buggy_1` 全部采到 token 0，参考有 15 个 token 1，15/32 不一致）；pytest `test_top_p_boundary_token_is_kept` 也会失败。其余启用过滤的用例因 $p_{\max}>top\_p$ 或单 token nucleus，`keep[...,0]=True` 使结果碰巧正确。
- **bug B**：排序空间采样后直接返回 `tok`，忘记 `scatter_` 回词表或 `sorted_index.gather(1, tok)`。按这段代码，**所有**没有提前返回的用例都返回排名：`normal_aligned`（参考 `[38,2]`，这里会返回排序名次而非真实 token）、`prime_shape`（0 而非 36）、`degenerate_top_p_first_token`（0 而非 5）、`degenerate_top_k_gt_vocab`（0 而非 10）、`noncontiguous_view`（0 而非 18）都会失败；pytest `test_scatter_maps_back_to_vocab_index` 与 `test_top_k_one_returns_argmax_token_id` 也会失败。只有 `degenerate_greedy`（$T=0$ 提前返回 argmax）与 `degenerate_top_p_boundary`（`sorted_index[:2]=[0,1]`，名次恰好等于 token）会碰巧通过。注意 `buggy_2` 另外实现了"无过滤快速路径"，所以它在 `normal_aligned` 上能通过；这段混合了两个 bug 的代码没有快速路径，`normal_aligned` 也会暴露问题。

**题 3**

- 权重和为 $0.45+0.44+0.03=0.92$；softmax 按 `log(probs)` 计算等价于按权重归一化：$p_0=0.45/0.92=0.489130$，$p_1=0.44/0.92=0.478261$。
- $C_0=0.489130$，$C_1=0.489130+0.478261=0.967391$。
- 正确掩码：$C_0-p_0=0\le0.5$、$C_1-p_1=0.489130\le0.5$、$C_2-p_2=0.967391>0.5$ → nucleus $=\{0,1\}$。
- token 1 条件概率 $=p_1/(p_0+p_1)=0.478261/0.967391=0.494382$；32 行期望命中 $32\times0.494382\approx15.82$ 次。实际参考实现得到 15 次（17 个 token 0）。
- 未右移实现：$C_0=0.48913\le0.5$ 为 True，$C_1=0.967391\le0.5$ 为 False，其余也 False → 只剩 token 0，32 行全部采到 0；`keep[0]=True` 不起作用（它本来就 True）。

**题 4**

1. `temperature=0.0` 在除法前短路为逐行 `argmax(logits)`，完全忽略 `top_k=3` 与 `top_p=0.9`。
2. `top_k=1` 时 Top-K 只保留 argmax（token 4）的 logit，其余 $-\infty$；`top_p=1.0` 跳过 Top-P；softmax 后 token 4 概率为 1，采样必返回 4（真实 token_id，不是排名 0）。
3. `top_k=100 >= V=11`：`0 < top_k < vocab` 为假，Top-K 视为关闭；`top_p=1.0` 也关闭；对完整分布 softmax 后采样，峰值 token 10 以接近 1 的概率被采到。
4. `top_p=0.0`：`top_p < 1` 进入分支，keep 条件为 $C-p\le0$，只有 $i=0$ 满足（$C_0-p_0=0$；其余位置前缀和 $>0$）→ nucleus 只剩 argmax，等价于 `top_k=1` 的确定性 argmax（假设 logits 有限、$p_0>0$）。
5. $p_{\max}=0.98>0.9$：右移掩码 $i=0$ 恒 True，$i\ge1$ 的前缀和 $\ge0.98>0.9$ → 只剩 argmax，不会整行 $-\infty$，采样必返回 argmax。

**题 5**

- **统计上等价**：两种写法都从同一个离散分布 $p$ 采样，只是概率向量的排列顺序不同，token 的边际概率相同。
- **同种子下 token 可能不同**：`multinomial` 用均匀随机数切累积区间，区间位置随向量顺序变化；例如 $p=[0.5,0.1,0.4]$，词表顺序累积 $[0.5,0.6,1.0]$，降序排列为 $[0.5,0.4,0.1]$、累积 $[0.5,0.9,1.0]$；$u=0.55$ 在词表顺序落 token 1，在降序顺序落排序第 1 位（原 token 2）。实测 `normal_aligned`：参考 `[38,2]` vs 排序空间采样 `[20,28]`。
- **逐位一致选哪种**：与参考实现一致——先 `probs.scatter_(1, sorted_index, sorted_probs)` 再在词表空间 `multinomial`。若用排序空间采样 + gather，需接受同种子结果可能不同（除非测试基线也按同样顺序生成）。
- **性能取舍**：排序空间直接采样省掉一次 `[B,V]` 的 scatter/写回，只需对 `[B,1]` 排名做 gather，访存更省；scatter 方案多一次 $[B,V]$ 写与一次 $[B,V]$ 读，但能直接复用词表空间已存在的 logits processor 链与惩罚项，并保持与主流实现/RNG 语义一致。小 batch decode 下两者都在几 µs 量级，融合进单个 kernel 后差距进一步缩小；是否采用 gather 方案取决于是否需要跨实现逐位复现。

</details>
