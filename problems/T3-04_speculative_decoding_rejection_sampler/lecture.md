# T3-04 · 投机采样（Speculative Decoding）无损接受/拒绝准则与残差重采样 · 教学讲义

> 难度 **Hard** · 限时 30 min · 考点：speculative-decoding / sampling / rejection-sampling / memory-bound / edge-deployment · 真实场景：vLLM、SGLang、TensorRT-LLM 等推理引擎的 draft-then-verify 解码调度。

## 0. 学习目标

学完本节，你应该能独立做到：

1. 从定义出发完整推导：为什么"按 $\min(1, p_{\text{target}}/p_{\text{draft}})$ 接受 + 首次拒绝时从残差分布 $\operatorname{normalize}((p_{\text{target}}-p_{\text{draft}})_+)$ 重采样"能让输出分布**严格等于** target 分布，并用 $V=2$ 的数值例子逐项验算。
2. 手写 `speculative_verify_step`，正确处理"全部接受追加 bonus""首次拒绝重采样并截断""$u=0$ / $u=1$ 边界""草稿概率为 0""残差和为 0 的数值兜底""非连续 probs"等全部边界。
3. 独立计算给定接受率 $\alpha$、草稿长度 $K$、target/draft 权重体积与带宽下的期望产出 token 数、单步耗时与端到端加速比，并判断投机采样何时会变成负优化。
4. 看到"发生拒绝时输出 token 不对"或"全部接受时长度少 1"时，能定位到残差分布或 bonus token 缺失，并说清它为什么属于无损性/契约错误而不是普通精度误差。

## 1. 题目在考什么

### 1.1 考点定位

这道题是"概率算法 + 推理系统"的交叉题，面试官主要考察三种能力：

- **概率论与拒绝采样（rejection sampling）**：能否写出边缘分布恒等式，理解"接受部分 $+$ 拒绝后残差补偿 $=$ 目标分布"的核心思想。很多候选人会背"投机采样是无损的"，但写不出 $\min(p,q)$ 与 $(q-p)_+$ 的配对关系。
- **精确的边界与契约**：`u_i < a_i` 是严格小于；$u=0$ 和 $u=1$ 的行为完全相反；`p_draft=0` 时除法要特判；首次拒绝后必须**立即截断**；全部接受时必须从 `target_probs[K]` 追加 bonus。这些都是"少写一行就改变输出长度或分布"的地方。
- **系统吞吐账本**：能把"接受率 $\alpha$、草稿长度 $K$、draft/target 权重比、HBM 带宽"换算成 ms/token、加速比和盈亏平衡点；能说出端侧/延迟敏感场景的取舍。

### 1.2 与真实系统的对应

- **Leviathan 等（2023）** *Fast Inference from Transformers via Speculative Decoding*（ICML 2023）与 **Chen 等（2023）** *Accelerating Large Language Model Decoding with Speculative Sampling* 给出了标准算法：draft 模型自回归生成 $K$ 个候选，target 模型对 $K+1$ 个位置并行打分，逐位置做接受/拒绝，首次拒绝时用残差分布修正，全部接受则额外采样一个 bonus token。
- **vLLM** 的 speculative decoding（draft model / n-gram / Medusa / EAGLE 等草稿来源）在调度层实现同构的"verify + rejection sampling"：一次 target forward 覆盖 `num_spec_tokens + 1` 个位置，然后按概率比接受/拒绝、回滚 KV、追加 bonus。**TensorRT-LLM**、**SGLang** 也有对应实现；不同框架的差异主要在草稿生成方式、KV Cache 管理、贪婪 vs 随机采样分支，以及 batch 内请求的调度，而本题的逐位置数学准则是共同的。
- 本题是**单序列、单步 verify 的算法内核**：不涉及 KV Cache 分配、batch 调度与多请求 RNG 状态，但把"无损性"与"RNG 可复现"这两个最容易被面试官追问的点完整暴露出来。

### 1.3 在 24 题体系中的位置

- **前置题**：`T2-05`（Temperature + Top-K + Top-P 采样器）建立了"从分布采样、用 generator 保证可复现"的基本操作；`T1-04`（KV Cache 增量 Decode）解释了为什么 K 个草稿位置需要一次并行 verify。
- **关联题**：`T3-03` / `T4-04`（端侧量化与 W4A16 GEMV）解释"为什么投机采样能加速"——decode 是 memory-bound，减少 target 权重读取次数就等于减少耗时；`T3-01`（online softmax / FlashAttention 原型）对应长上下文 verify 时的 attention 开销；`T1-03`（causal GQA）是 verify 前向的计算核心。
- **后续**：投机采样本身没有"下一题"，但它是"端侧推理加速"主题的收束：量化（字节更少）与投机（读权重次数更少）是两条正交的优化路径，可以在 `T4-04` 之后一起做端到端核算。`mock_fit` 为 `["T2", "T3"]`。

## 2. 数学推导

### 2.1 问题设定与记号

设 prompt 之后已经生成了前缀 $x_{<i}$。草稿模型在位置 $i$ 给出分布

$$
p_i = p_{\text{draft}}(\cdot \mid x_{<i}) \in \Delta^{V-1},
$$

大模型在同一位置给出分布

$$
q_i = p_{\text{target}}(\cdot \mid x_{<i}) \in \Delta^{V-1}.
$$

草稿已经按 $p_i$ 采出了候选 token $x_i$。大模型在并行 verify 时，除了前 $K$ 个位置，还会给出第 $K+1$ 个位置的分布 $q_K$（即 `target_probs[K]`），供"全部接受"时额外采样一个 bonus token。

对每个位置，算法是：

1. 计算接受概率
   $$
   a_i = \min\!\left(1,\ \frac{q_i(x_i)}{p_i(x_i)}\right);
   $$
2. 取 $u_i \sim \mathrm{Uniform}[0,1)$（本题由入参 `uniform_rands[i]` 显式给出）；
3. 若 $u_i < a_i$，接受 $x_i$，继续处理位置 $i+1$；
4. 否则首次拒绝：从残差分布
   $$
   r_i = \frac{(q_i - p_i)_+}{\sum_j (q_i(j) - p_i(j))_+}, \qquad (z)_+ = \max(z,0)
   $$
   采样一个替换 token $x'_i$，并**立即截断**后续草稿，返回 $[x_0, \dots, x_{i-1}, x'_i]$；
5. 若 $K$ 个全部被接受，从 $q_K$ 采样 $x_{\text{bonus}}$，返回 $[x_0, \dots, x_{K-1}, x_{\text{bonus}}]$。

### 2.2 无损性证明：逐位置边缘分布严格等于 $q_i$

先看单个位置。设"拒绝"事件为 $R$。对任意 token $t \in \{0,\dots,V-1\}$：

$$
\Pr(\text{输出}=t)
= \Pr(\text{草稿采到 }t)\Pr(\text{接受}\mid t)
+ \Pr(R)\Pr(\text{残差采样}=t \mid R).
$$

第一项：草稿采到 $t$ 的概率是 $p_i(t)$，给定草稿 token 为 $t$ 时的接受概率是

$$
a_i(t) = \min\!\left(1, \frac{q_i(t)}{p_i(t)}\right),
$$

所以

$$
p_i(t)\,a_i(t) = \min\!\big(p_i(t), q_i(t)\big).
$$

第二项：所有 token 的加权接受概率之和为

$$
\alpha_i := \sum_{j} p_i(j)\,a_i(j) = \sum_j \min\!\big(p_i(j), q_i(j)\big),
$$

这正是"给定草稿采样后，平均而言能接受的概率"。于是总拒绝概率为

$$
\Pr(R) = 1 - \alpha_i = \sum_j \big(q_i(j) - p_i(j)\big)_+,
$$

最后一个等号成立是因为 $\sum_j q_i(j) = \sum_j p_i(j) = 1$，而

$$
\sum_j (q_i(j) - p_i(j))_+
= \sum_j \max(q_i(j), p_i(j)) - \sum_j p_i(j)
= 1 - \sum_j \min(p_i(j), q_i(j)).
$$

因此 $\Pr(R)$ 恰好等于残差分布未归一化的质量和 $\sum_j (q_i(j)-p_i(j))_+$；归一化后 $r_i$ 就是合法的概率分布。把它代回：

$$
\Pr(\text{输出}=t)
= \min(p_i(t), q_i(t)) + \Pr(R)\cdot \frac{(q_i(t)-p_i(t))_+}{\Pr(R)}
= \min(p_i(t), q_i(t)) + (q_i(t)-p_i(t))_+.
$$

分两种情况：

- 若 $q_i(t) \le p_i(t)$，则 $\min = q_i(t)$，$(q_i(t)-p_i(t))_+ = 0$，和为 $q_i(t)$；
- 若 $q_i(t) > p_i(t)$，则 $\min = p_i(t)$，$(q_i(t)-p_i(t))_+ = q_i(t)-p_i(t)$，和为 $q_i(t)$。

所以

$$
\Pr(\text{输出}=t) = q_i(t), \qquad \forall t.
$$

这就是"无损"的含义：**每个位置的输出边缘分布严格等于 target 分布**。对序列而言，因为每一步都条件于已接受前缀，且前缀的分布也与 target 自回归一致，归纳可得整条序列的联合分布与直接用大模型逐 token 解码完全一致。

两个重要推论：

1. **总变差距离**：$\mathrm{TV}(p_i, q_i) = \frac{1}{2}\sum_j |p_i(j)-q_i(j)| = 1 - \alpha_i$。也就是说，平均接受率越高，两个分布越接近；$\alpha_i=1$ 当且仅当 $p_i=q_i$。
2. **$p_i(t)=0$ 的边界**：如果草稿概率为 0，严格来说 $q_i(t)/p_i(t)$ 是 $+\infty$，按极限应取 $a_i(t)=1$。实现里必须特判 `p_draft_token > 0`，否则会除零得到 `inf`/`nan`。参考实现把 `p_draft == 0` 视为必接受，这是数学极限的正确实现。

### 2.3 数值稳定与残差分布

残差分布必须满足两个性质：

- **非负**：$(q_i - p_i)_+$ 先 `clamp(min=0)`，避免浮点误差产生 $-10^{-9}$ 之类的负概率（`torch.multinomial` 遇到负值会报错或行为未定义）。
- **支撑集**：$r_i(t) > 0 \iff q_i(t) > p_i(t)$。也就是说，重采样**只能落在 target 概率严格大于 draft 概率的 token 上**；对 $q_i(t) < p_i(t)$ 的 token，残差概率为 0，不会被采到。这一点在测试里用 one-hot 残差验证：其余位置要么 $q=p$（差为 0），要么 $q<p$（被 clamp 成 0），唯一正残差的位置概率被归一化成 1。

**精度问题**：`draft_probs` 和 `target_probs` 允许是 `float16`。如果直接在 fp16 里做 $q_i - p_i$，两个接近的概率相减会发生严重抵消：例如 $q=0.00101$、$p=0.00100$，真实差 $10^{-5}$，而 fp16 在 $10^{-3}$ 量级的步长约 $10^{-6}$，相对误差可达 10%；更小的概率甚至可能下溢成 0，导致残差和为 0。参考实现统一在 `_as_float_tensor` 里 `.to(torch.float32)`，正是为了保住残差的质量。与 `T1-01`、`T3-03` 一样，这是混合精度铁律的又一实例。

**数值退化兜底**：理论上"发生拒绝"意味着 $(q-p)_+$ 的质量和 $\Pr(R) > 0$（否则 $\alpha_i=1$，任何 $u_i<1$ 都会接受）。但如果调用方传入 $u_i=1.0$（超出 $[0,1)$ 的测试边界）、且恰好 $p_i=q_i$，就会进入"拒绝但残差和为 0"的退化分支。参考实现此时回退到 `target_probs[step]` 再归一化（实际上就是 $q_i$），保证永远返回合法 token，不产生 `NaN`，也不抛异常。

### 2.4 手算数字例子一：$V=2$ 的接受/拒绝与残差补偿

设

$$
p = [0.9,\ 0.1], \qquad q = [0.4,\ 0.6].
$$

**接受/拒绝参数**：

- 若草稿 token 是 0：$a(0)=\min(1, 0.4/0.9) = 4/9 \approx 0.4444$；
- 若草稿 token 是 1：$a(1)=\min(1, 0.6/0.1) = 1$。

**平均接受率**：

$$
\alpha = \sum_j \min(p_j, q_j) = \min(0.9,0.4) + \min(0.1,0.6) = 0.4 + 0.1 = 0.5.
$$

**拒绝概率**：$1-\alpha = 0.5$。

**残差分布**：

$$
(q-p)_+ = [\max(0, 0.4-0.9),\ \max(0, 0.6-0.1)] = [0,\ 0.5],
$$

归一化（和正好 0.5）得

$$
r = [0,\ 1].
$$

**验证输出分布**：

- $\Pr(\text{输出}=0) = \min(p_0,q_0) + 0.5\cdot r_0 = 0.4 + 0 = 0.4 = q_0$；
- $\Pr(\text{输出}=1) = \min(p_1,q_1) + 0.5\cdot r_1 = 0.1 + 0.5 = 0.6 = q_1$。

**对照 buggy 版本**（拒绝后直接从 $q$ 采样）：

- $\Pr(\text{输出}=0) = 0.4 + 0.5\times 0.4 = 0.6 \ne q_0$；
- $\Pr(\text{输出}=1) = 0.1 + 0.5\times 0.6 = 0.4 \ne q_1$。

buggy 版本把高概率 token 重复补偿了一次，输出分布被拉向 $q$ 的"平方偏置"方向；更直观地说，它可能采到残差概率为 0 的 token（本例中 token 0 的残差为 0，但 buggy 仍有 0.4 的概率采到 0）。这就是"看起来还在采样、shape/dtype 全对，但统计分布已经错了"的静默错误。

### 2.5 手算数字例子二：测试套件里的"必然拒绝行"

理解测试用例的关键是区分两个不同的概率：

- **给定草稿 token 的接受概率** $a_i = \min(1, q_i(x_i)/p_i(x_i))$；
- **平均接受率** $\alpha_i = \sum_j \min(p_i(j), q_i(j))$，它是对草稿 token 的分布取期望。

测试套件构造的拒绝行（以 $V=16$ 为例）是：

- 除 token 1 和 token 15 外，draft 与 target 的其余 14 个位置都等于 `shared`；
- `draft[1]=0.80`、`draft[15]=0.001`；`target[1]=0.795`、`target[15]=0.006`；
- `shared = (1 - 0.80 - 0.001) / (16 - 2) = 0.199/14 ≈ 0.014214`。

草稿 token 固定为 $x_i=1$，于是

$$
a_i = \min\!\left(1, \frac{0.795}{0.80}\right) = 0.99375.
$$

传入 $u_i = 0.999$，因为 $0.999 < 0.99375$ 不成立，所以**必然拒绝**。残差：

$$
(q-p)_+ = [\underbrace{0,\dots,0}_{14\text{ 个共享位置}},\ 0,\ 0.005],
$$

因为共享位置 $q=p$、token 1 处 $q<p$，只有 token 15 处 $q>p$，差为 $0.006-0.001=0.005$。归一化后是 one-hot 在 token 15 上，所以重采样必然得到 **15**。

注意这里的残差和是 0.005，而"给定 token 1 时的拒绝概率"是 $1-0.99375=0.00625$；两者不相等，因为残差质量 $\sum(q-p)_+ = 1-\alpha_i$，而 $\alpha_i = 0.995$（14 个共享位置贡献 $14\times 0.014214 \approx 0.199$，token 1 贡献 0.795，token 15 贡献 0.001，合计 0.995）。在测试里 token 已经固定为 1，所以只看 $a_i$；而残差分布是全局量，与"这次具体采到哪个草稿 token"无关。把这两个量分清，是读懂算法与测试的关键。

### 2.6 期望产出长度与加速比账本

设每个位置的平均接受率为 $\alpha$（为简化先假设各位置独立同分布）。单步输出长度 $L$ 的分布为：

- $L = j$（$1 \le j \le K$）：前 $j-1$ 个接受、第 $j$ 个拒绝，概率 $(1-\alpha)\alpha^{j-1}$；
- $L = K+1$：前 $K$ 个全部接受，概率 $\alpha^K$。

利用"尾部概率求和"：

$$
\mathbb{E}[L] = \sum_{j=1}^{K+1} \Pr(L \ge j)
= \sum_{j=1}^{K+1} \alpha^{j-1}
= \frac{1-\alpha^{K+1}}{1-\alpha} \qquad (\alpha \ne 1).
$$

当 $\alpha=1$ 时 $\mathbb{E}[L]=K+1$。

**手算**（$K=4$）：

| $\alpha$ | $\alpha^5$ | $1-\alpha^5$ | $E=(1-\alpha^5)/(1-\alpha)$ |
|---:|---:|---:|---:|
| 0.8 | 0.32768 | 0.67232 | 3.3616 |
| 0.5 | 0.03125 | 0.96875 | 1.9375 |
| 0.2 | 0.00032 | 0.99968 | 1.2496 |

**加速比**：设 target 一次并行 verify（覆盖 $K+1$ 个位置）的耗时约为 $T_t$，draft 一次前向耗时 $T_d$（端侧 decode 受权重读取主导，$T_d/T_t$ 近似等于 draft/target 权重体积比 $r$）。标准解码每 token 耗时 $T_t$；投机一步耗时 $K T_d + T_t$（采样开销忽略），产出 $E$ 个 token，因此

$$
\text{加速比} \approx \frac{E\cdot T_t}{T_t + K T_d} = \frac{E}{1 + K r}.
$$

**数字例**（来自 meta，已逐项复核）：7B target 的 FP16 权重 14 GB、0.5B draft 的权重 1 GB，HBM 有效带宽 1 TB/s：

- 标准解码 1 token：$14\text{ GB}/1\text{ TB/s} = 14$ ms；
- $K=4$ 投机一步：$4\times(1\text{ GB}/1\text{ TB/s}) + 14$ ms $= 4+14 = 18$ ms；
- $\alpha=0.8$：$E=3.3616$，$18/3.3616 \approx 5.35$ ms/token，加速比 $14/5.35 \approx 2.62\times$；
- $\alpha=0.5$：$E=1.9375$，$18/1.9375 \approx 9.29$ ms/token，加速比 $14/9.29 \approx 1.51\times$；
- $\alpha=0.2$：$E=1.2496$，$18/1.2496 \approx 14.40$ ms/token，加速比 $14/14.40 \approx 0.97\times$——已经**负优化**（比不用投机还慢）；
- 若 draft 换成 2B（$T_d=4$ ms）：$K=4$ 一步 $= 16+14=30$ ms，$\alpha=0.8$ 时 $30/3.3616 \approx 8.92$ ms/token，加速比仅 $14/8.92 \approx 1.57\times$。

**盈亏平衡条件**：$E > 1 + K r$。在 $K=4$、$r=1/14 \approx 0.0714$ 时，$1+Kr = 1.2857$；由 $E=1+\alpha+\alpha^2+\alpha^3+\alpha^4$ 解 $E=1.2857$，得 $\alpha \approx 0.223$。也就是说，接受率低于约 22.3% 时，投机采样在纯带宽模型下已经亏本；再考虑小模型 kernel launch、attention verify 的额外算力、KV 管理开销，工程阈值通常取得更高（例如 $\alpha<0.5$ 就动态退化）。

**进阶**：如果各位置接受率不等，记 $\alpha_0,\dots,\alpha_{K-1}$，则

$$
E = 1 + \alpha_0 + \alpha_0\alpha_1 + \alpha_0\alpha_1\alpha_2 + \cdots + \prod_{i=0}^{K-1}\alpha_i.
$$

边际收益是逐项乘积，递减；$K$ 越大，多出的 draft 前向耗时线性增长，而期望收益的增量却越来越小，所以 $K$ 通常取 3~5。这个公式也解释了为什么"首位置接受率"特别重要：它乘在每一项上。

## 3. 维度推演

### 3.1 输入输出契约

| 名称 | shape | dtype | 说明 |
|---|---|---|---|
| `draft_tokens` | `[K]` | `torch.int64` | 草稿模型生成的 K 个候选 token id |
| `draft_probs` | `[K, V]` | float32 / float16 | 草稿模型在每个位置的 next-token 分布，行内和为 1；支持非连续 |
| `target_probs` | `[K+1, V]` | float32 / float16 | 前 K 行对应草稿 K 个位置，最后一行 `target_probs[K]` 用于 bonus token |
| `uniform_rands` | `[K]` | float32 | 接受判定随机数 $u_i \in [0,1)$；显式传入以保证判题可复现 |
| `generator` | 标量 | `torch.Generator \| None` | 残差重采样与 bonus 采样的 RNG |
| 返回 | `list[int]`，长度 $\in [1, K+1]$ | Python int 列表 | 全部接受为 $K+1$；首次拒绝在 $i$ 为 $i+1$ |

### 3.2 中间张量/标量 shape 推演

| 步骤 | 表达式 | shape | dtype |
|---|---|---|---|
| 输入校验 | `_as_float_tensor(...)` | 保持 `[K,V]` / `[K+1,V]` / `[K]` | float32 |
| 草稿 token 列表 | `draft_tokens.detach().to(torch.long).tolist()` | `list[int]`，长度 K | Python int |
| 逐位置标量 | `p_draft_token`、`p_target_token` | `()` 标量 | Python float |
| 接受概率 | `accept_prob` | `()` 标量 | Python float |
| 残差 | `torch.clamp(target_probs[step] - draft_probs[step], min=0.0)` | `[V]` | float32 |
| 残差和 | `residual.sum()` | `()` 标量 | Python float |
| 归一化概率 | `residual / residual_sum` | `[V]` | float32 |
| 采样结果 | `torch.multinomial(..., num_samples=1)` | `[1]` | int64（取 `.item()` 后为 Python int） |
| bonus 分布 | `target_probs[k_steps]` | `[V]` | float32 |
| 输出 | `output` | 长度 $1\sim K+1$ | Python `list[int]` |

### 3.3 常规 shape 与质数 shape 的走查

**常规（`normal_mixed_path`）**：$K=5, V=16$。`draft_tokens [5]`、`draft_probs [5,16]`、`target_probs [6,16]`、`uniform_rands [5]`。构造上位置 0、1 接受，位置 2 首次拒绝，输出长度 $2+1=3$。

**质数维度（`prime_all_accept_bonus`）**：$K=7, V=13$。`draft_tokens [7]`、`draft_probs [7,13]`、`target_probs [8,13]`。强制 $u_i=0$ 且所有行 $p=q$，因此全部接受；`target_probs[7]` 是 one-hot 在 token 11 上，最终输出长度 $K+1=8$。

**边界（`degenerate_u_one_first_reject`）**：$K=4, V=16$，$u_i=1.0$ 全为 1；位置 0 的接受概率 $a_0=0.99375<1$，所以 $1 < 0.99375$ 为假，位置 0 必然拒绝；残差 one-hot 在 token 15，输出长度 1。

**边界（`degenerate_u_zero_all_accept`）**：$K=3, V=5$，$u_i=0$ 全为 0，所有行 $p=q$，$a_i=1$，$0<1$ 全部接受；bonus 行 one-hot 在 token 2，输出长度 4。

**非连续（`noncontiguous_probs`）**：测试把 `[K,V]` 先 `.t().contiguous().t()`，得到 strides 为 `(1, K)` 的非连续视图。具体影响：

- `_as_float_tensor` 中 `value.detach().to(torch.float32)`：输入已是 float32 时 `.to` 返回同一个非连续张量（不会自动 contiguous）。
- `draft_probs[step]`：取出一行，是 stride 为 `(1,)`？注意 `[K,V]` 非连续视图 strides 是 `(1, K)`（因为它是从 `[V,K]` 连续布局转置而来），第 `step` 行是一个长度为 $V$、步长为 1？实际上 `draft_probs[step]` 的 base 偏移为 `step*1`，沿第 1 维步长为 `K`，所以这一行是**非连续的 1D 视图**（stride `K`）。
- `target_probs[step] - draft_probs[step]`：PyTorch 逐元素减法支持任意 strides，输出是新分配的连续 `[V]` 张量；随后 `clamp`、`sum`、除法都在连续张量上完成，`torch.multinomial` 拿到的是连续概率向量。
- bonus 分支直接调用 `torch.multinomial(target_probs[k_steps], ...)`，传入的是一维非连续行；PyTorch 的 `multinomial` 接受该输入（必要时内部拷贝）。参考实现没有手动 `.contiguous()`，但正确性由 PyTorch 算子保证。编写自己的采样 kernel 时就要显式处理 stride。
- 标量读取 `float(draft_probs[step, token])` 只访问单元素，与布局无关。

### 3.4 其它维度细节

- `K=0`：`draft_tokens` 为空、`draft_probs` 形状 `[0,V]`、`target_probs` 形状 `[1,V]`。参考实现的循环不执行，直接从 `target_probs[0]` 采 bonus，返回长度 1。`io_contract` 要求长度 $\in [1,K+1]$，$K=0$ 时退化为 1，逻辑自洽；测试矩阵没有覆盖 $K=0$，但实现天然支持。
- `V=1`：`p_draft`、`p_target` 都是 `[1]` 的 one-hot；接受概率 1；残差和为 0；若强制 $u=1$ 会走兜底；`multinomial` 对单元素概率 1 返回 0。实现应能处理，但测试未覆盖。
- 非连续 `draft_tokens` / `uniform_rands`：`[K]` 一维张量若来自切片可能非连续；`.tolist()` 和逐元素索引 `float(uniform_rands[step])` 都按逻辑下标工作，无需 contiguous。
- 输出类型：必须是 Python `list[int]`，且元素是 `int` 而不是 `bool`（`post_check` 显式排除了 `bool`）；`torch.tensor`、`numpy.int64` 都不合格。`int(sampled.item())` 是标准写法。

## 4. 参考实现逐段精讲

### 4.1 入口校验与 dtype 统一

```python
draft_probs = _as_float_tensor("draft_probs", draft_probs, 2)
target_probs = _as_float_tensor("target_probs", target_probs, 2)
uniform_rands = _as_float_tensor("uniform_rands", uniform_rands, 1)
```

`_as_float_tensor` 做三件事：类型检查、维度检查、`detach().to(torch.float32)`。注意这里没有 `.contiguous()`，原因见 3.3：后续操作要么是逻辑索引，要么是 PyTorch 支持 stride 的逐元素/归约算子。`detach()` 保证即使输入带梯度也不会构建图（本题输出是 Python list，本来也没有梯度，但避免 `.item()` 等操作触发同步/报错，保持契约干净）。

随后校验形状：`draft_probs` 必须是 `(K,V)`，`target_probs` 必须是 `(K+1,V)`，`uniform_rands` 必须是 `(K,)`。`K` 来自 `draft_tokens.numel()`，`V` 来自 `draft_probs.shape[1]`；如果 `draft_probs` 的第二维与 `target_probs` 不一致，后面逐元素相减会广播出错或直接报错，所以提前检查更清晰。

`draft_token_list = [int(token) for token in draft_tokens.detach().to(torch.long).tolist()]` 把 token 统一成 Python int 列表；先 `.to(torch.long)` 是为了兼容 int32 输入（虽然契约写 int64）。

### 4.2 接受判定：`min(1, p_target/p_draft)` 与严格小于

```python
token = draft_token_list[step]
p_draft_token = float(draft_probs[step, token])
p_target_token = float(target_probs[step, token])
if p_draft_token > 0.0:
    accept_prob = min(1.0, p_target_token / p_draft_token)
else:
    accept_prob = 1.0
if float(uniform_rands[step]) < accept_prob:
    output.append(token)
    continue
```

几个必须讲清的点：

- **`min(1.0, ...)` 不能省**：当 $q_i(x_i) > p_i(x_i)$ 时，比值大于 1。虽然对 $u_i \in [0,1)$ 而言，$u_i < 1.2$ 和 $u_i < 1.0$ 都成立，但测试会用 $u_i = 1.0$ 探测严格小于边界。如果忘了 `min`，$a_i=1.2$，则 $1.0 < 1.2$ 会错误地**接受**，违反"$u=1$ 必然拒绝"的契约。
- **严格小于 `<`**：$u_i$ 是连续均匀分布，取到某个精确值的概率为 0，所以 `<` 与 `<=` 对真实采样几乎等价；但测试显式传 $u_i=0$ 和 $u_i=1$ 两个边界。$u=0$ 时，只要 `accept_prob > 0`（即 $p_{\text{target}}>0$），$0<a$ 成立，必须接受；$u=1$ 时，因为 $a \le 1$，$1<a$ 永远不成立，必然拒绝。若写成 `<=`，$u=1$ 且 $a=1$ 时会错误接受，破坏"$u=1$ 必拒"。
- **`p_draft_token == 0` 特判**：如果草稿概率为 0 但草稿 token 却是它（理论上不可能发生，除非输入造假），按极限 $a=1$ 处理，避免除零；如果写成 `p_target / p_draft`，会得到 `inf` 或 `nan`；`min(1.0, inf)=1.0` 看似也对，但 `0/0` 会得到 `nan`，`nan < accept_prob` 为假，行为不稳定。显式特判最稳。
- **`p_target_token == 0` 且 `p_draft_token > 0`**：`accept_prob = 0`。此时 $u=0$ 也满足 $0<0$ 为假，所以**拒绝**；这符合"$u=0$ 时只要 $p_{\text{target}}>0$ 必须接受"的边界——$p_{\text{target}}=0$ 时不在"必须接受"的范围内。

### 4.3 首次拒绝：残差分布 + 立即截断

```python
residual = torch.clamp(target_probs[step] - draft_probs[step], min=0.0)
residual_sum = float(residual.sum())
if residual_sum <= 0.0:
    residual = target_probs[step]
    residual_sum = float(residual.sum())
probabilities = residual / residual_sum
sampled = torch.multinomial(probabilities, num_samples=1, generator=generator)
output.append(int(sampled.item()))
return output
```

- `clamp(min=0.0)` 保证非负；`residual_sum` 用 Python float 接收，便于判断和归一化。
- `residual_sum <= 0.0` 是数值退化兜底。正常情况下拒绝意味着 $1-\alpha_i>0$；但若 $u_i$ 被人为设为 1.0 且 $p_i=q_i$，残差和为 0，此时除以 0 会产生 `NaN`。回退到 `target_probs[step]` 后仍可能和不为 1（如果调用方传了未归一化的 probs）；`torch.multinomial` 对概率和不为 1 的输入行为是不保证的（可能报错或按比例处理），本题契约要求 probs 行和为 1，因此回退后归一化即可。
- `torch.multinomial(probabilities, num_samples=1, generator=generator)`：显式传 `generator` 才能保证同 seed 可复现；`num_samples=1` 返回形状 `[1]` 的 int64 张量，`.item()` 转 Python int。
- **立即 `return output`**：首次拒绝意味着后面的草稿 token 已经失效，必须截断；如果继续循环、把后面的草稿也 append 进去，输出长度和分布都错。返回时 `output` 已经包含 `[x_0, ..., x_{i-1}]`（前面接受的）加上新采样的 $x'_i$，长度 $i+1$。

### 4.4 全部接受：追加 bonus token

```python
bonus = torch.multinomial(target_probs[k_steps], num_samples=1, generator=generator)
output.append(int(bonus.item()))
return output
```

循环正常结束意味着 $K$ 个草稿全部被接受，此时 `output` 长度是 $K$，内容为 `[x_0, ..., x_{K-1}]`。大模型在 verify 时已经顺便算出了第 $K+1$ 个位置的分布 `target_probs[K]`，从它采样一个 bonus token 追加，输出长度 $K+1$。这是"白送"的一个 token，也是投机采样单步吞吐上限的体现；漏掉它，单步产出从 $K+1$ 降到 $K$，虽然算法在"发生拒绝"的路径上看起来完全正常，但全接受路径的长度契约被破坏。

### 4.5 不变量与检查点

1. **长度不变量**：设首次拒绝位置为 $r$（$0\le r\le K-1$），则 `len(output) == r+1`；若不存在拒绝，`len(output) == K+1`。`test_suite` 的 `_first_reject_index` 独立重算 $r$，`post_check` 用它校验输出长度。
2. **前缀不变量**：被接受的前缀必须与 `draft_tokens` 逐位相等；拒绝位置上的 token 必须落在残差支撑集 $\{j: q_i(j)>p_i(j)\}$ 内；bonus token 必须落在 `target_probs[K]` 的支撑集内。
3. **分布不变量（理论）**：对任意输入分布，输出 token 的边缘分布等于 target；单测用 one-hot 残差把它变成确定性断言。
4. **类型不变量**：返回 `list[int]`，元素不是 `bool`、不是 tensor；token 值域 $[0,V)$。
5. **可复现不变量**：同一组输入 + 同一 seed 的 generator，两次调用结果逐元素相同；非连续 probs 与连续版本结果相同。

## 5. 静默 Bug 复盘

### 5.1 变体 1：`buggy_1.py` —— 拒绝后从原始 `p_target` 重采样

**根因**：首次拒绝分支写成：

```python
# buggy_1.py（错误）
sampled = torch.multinomial(target_probs[step], num_samples=1, generator=generator)
# 参考实现（正确）
residual = torch.clamp(target_probs[step] - draft_probs[step], min=0.0)
...
sampled = torch.multinomial(residual / residual.sum(), num_samples=1, generator=generator)
```

漏掉了"先减去草稿已经覆盖的概率，再归一化"这一步，直接把 $q_i$ 当作重采样分布。

**无损性为何被破坏**：正确公式是

$$
\Pr(\text{输出}=t)=\min(p_i(t),q_i(t)) + (1-\alpha_i)\cdot r_i(t)=q_i(t),
$$

而 buggy 版本是

$$
\Pr_{\text{buggy}}(\text{输出}=t)=\min(p_i(t),q_i(t)) + (1-\alpha_i)\cdot q_i(t).
$$

对 $q_i(t)>p_i(t)$ 的 token，第一项是 $p_i(t)$，buggy 多加了 $(1-\alpha_i)q_i(t)$；对 $q_i(t)<p_i(t)$ 的 token，第一项是 $q_i(t)$，又额外加了 $(1-\alpha_i)q_i(t)$。结果是高概率 token 被重复补偿、输出分布整体偏向 $q_i$ 的高概率区域，且**可能采到残差概率为 0 的 token**。

用 2.4 的 $V=2$ 数值例子：$p=[0.9,0.1]$、$q=[0.4,0.6]$、$\alpha=0.5$，buggy 输出分布为 $[0.6,0.4]$，而 target 是 $[0.4,0.6]$，完全反了。测试构造的拒绝行同理：正确残差 one-hot 在 token 15，buggy 从 target 行采样，很大概率采到 token 1（$q_1=0.795$），实际探针得到 `[0,7,1]` 而不是 `[0,7,15]`。

**为什么是"静默"的**：接受路径、截断逻辑、bonus 路径全部正确；发生拒绝时仍然返回合法长度的 `list[int]`，元素也在词表范围内；不抛异常、不产生 NaN。只有在"发生拒绝"的路径上，输出 token 与参考不同。若测试只覆盖全接受路径（如 `u=0` 的用例），buggy 版本会完全通过。

**测试套件哪类断言能抓住它**：

- `normal_mixed_path`（$K=5,V=16$，位置 2 首次拒绝）：参考输出 `[0,7,15]`，buggy 输出 `[0,7,1]` → Gate 3 数值不匹配；
- `degenerate_u_one_first_reject`（位置 0 拒绝）：参考 `[15]`，buggy `[1]`；
- `noncontiguous_probs`（位置 1 拒绝）：参考 `[1,15]`，buggy `[1,1]`；
- `prime_all_accept_bonus` 与 `degenerate_u_zero_all_accept` 不含拒绝，buggy 版本与参考一致，抓不住它。

**最小修复**：在 `multinomial` 之前插入残差构造与归一化（3 行）：

```diff
- sampled = torch.multinomial(target_probs[step], num_samples=1, generator=generator)
+ residual = torch.clamp(target_probs[step] - draft_probs[step], min=0.0)
+ probabilities = residual / residual.sum()
+ sampled = torch.multinomial(probabilities, num_samples=1, generator=generator)
```

### 5.2 变体 2：`buggy_2.py` —— 全部接受时漏掉 bonus token

**根因**：`for` 循环结束后直接 `return output`，漏掉了：

```python
bonus = torch.multinomial(target_probs[k_steps], num_samples=1, generator=generator)
output.append(int(bonus.item()))
```

**为什么是"静默"的**：所有"发生拒绝"的路径（接受判定、残差重采样、截断）与参考实现完全一致；只有"全部接受"路径返回长度 $K$ 而不是 $K+1$。函数不抛异常，返回的仍是合法 `list[int]`；如果下游只是逐个 token 消费，不会发现少了一个；但吞吐上限白白丢掉了 1 个 token/步。`post_check` 会独立重算首次拒绝位置并比较长度，因此这是**结构性契约错误**（Gate 2 SHAPE_ERROR）。

**测试套件哪类断言能抓住它**：

- `prime_all_accept_bonus`：参考输出长度 $K+1=8$（`[0,2,8,9,5,5,7,11]`），buggy 输出长度 7（`[0,2,8,9,5,5,7]`）→ `post_check` 的 `len(out) != expected_length` 直接失败；
- `degenerate_u_zero_all_accept`：参考长度 4（`[0,1,1,2]`），buggy 长度 3（`[0,1,1]`）；
- 含拒绝的 `normal_mixed_path`、`degenerate_u_one_first_reject`、`noncontiguous_probs` 上 buggy 与参考一致，抓不住它。

**最小修复**：循环结束后补采 bonus：

```diff
- return output
+ bonus = torch.multinomial(target_probs[k_steps], num_samples=1, generator=generator)
+ output.append(int(bonus.item()))
+ return output
```

### 5.3 Bug 复盘总表

| 变体 | 根因 | 触发条件 | 被哪个 case 抓到 | 修复方式 |
|---|---|---|---|---|
| `buggy_1.py` | 首次拒绝后直接从 `target_probs[step]` 采样，漏掉残差 $\operatorname{normalize}((q-p)_+)$ | 任意发生拒绝的输入（$u_i \ge a_i$） | `normal_mixed_path`（Gate 3 数值）；`degenerate_u_one_first_reject`、`noncontiguous_probs` 同样失败 | 先 `clamp(q-p, 0)` 归一化再 `multinomial` |
| `buggy_2.py` | 全部接受时直接返回，漏掉从 `target_probs[K]` 采样的 bonus token | 所有 $K$ 个草稿均被接受（$u_i < a_i$ 全部成立） | `prime_all_accept_bonus`（Gate 2 形状/长度）；`degenerate_u_zero_all_accept` 同样失败 | 循环后从 `target_probs[K]` 采样并 append |

**探针实测输出对照**（按测试套件输入、相同 generator seed 复算）：

| 用例 | draft tokens | 首次拒绝位置 | 参考输出 | `buggy_1` 输出 | `buggy_2` 输出 |
|---|---|---:|---|---|---|
| `normal_mixed_path` | `[0,7,1,1,6]` | 2 | `[0,7,15]` | `[0,7,1]` | `[0,7,15]` |
| `prime_all_accept_bonus` | `[0,2,8,9,5,5,7]` | 无 | `[0,2,8,9,5,5,7,11]` | 同参考 | `[0,2,8,9,5,5,7]` |
| `degenerate_u_one_first_reject` | `[1,1,6,3]` | 0 | `[15]` | `[1]` | `[15]` |
| `degenerate_u_zero_all_accept` | `[0,1,1]` | 无 | `[0,1,1,2]` | 同参考 | `[0,1,1]` |
| `noncontiguous_probs` | `[1,1,3,15]` | 1 | `[1,15]` | `[1,1]` | `[1,15]` |

这张表很能说明问题：两个 bug 各自只污染"一半路径"，常规单路径测试很容易漏掉。写测试时必须同时覆盖"全接受"与"首次拒绝"两类路径，并覆盖拒绝发生在位置 0、中间、末尾（末尾拒绝时长度 = $K$，与全接受的 $K+1$ 只差 1，最容易混淆）。

## 6. 面试防伪追问

### 追问 1（meta defense_qa）：投机采样能保证最终生成的 token 分布与原大模型单独解码 100% 严格一致吗？请推导。

**标准回答**：能，前提是严格按接受/拒绝与残差公式实现。对每个位置，草稿以 $p$ 采出 $x$，target 以 $a=\min(1,q(x)/p(x))$ 接受；于是"该位置输出 $t$"的概率为

$$
p(t)\min\!\left(1,\frac{q(t)}{p(t)}\right)
+ \left(1-\sum_j \min(p(j),q(j))\right)\cdot
\frac{(q(t)-p(t))_+}{\sum_j (q(j)-p(j))_+}.
$$

第一项等于 $\min(p(t),q(t))$；第二项因为分母 $\sum_j(q(j)-p(j))_+ = 1-\sum_j\min(p(j),q(j))$ 恰好抵消，等于 $(q(t)-p(t))_+$。两项相加，无论 $q(t)\le p(t)$ 还是 $q(t)>p(t)$，都等于 $q(t)$。由于每一步都条件于已接受前缀、且前缀分布与 target 一致，整条序列的联合分布也与 target 自回归解码严格一致——这是**无损加速**，不是贪心近似。

**可核对数字（$V=2$）**：$p=[0.9,0.1]$，$q=[0.4,0.6]$。

- 接受质量 $\sum_j\min(p_j,q_j)=\min(0.9,0.4)+\min(0.1,0.6)=0.4+0.1=0.5$；
- 拒绝概率 $1-0.5=0.5$；
- 残差 $(q-p)_+=[0,0.5]$，归一化 $r=[0,1]$；
- $\Pr(\text{输出 }0)=0.4+0.5\times 0=0.4=q_0$；
- $\Pr(\text{输出 }1)=0.1+0.5\times 1=0.6=q_1$。

反例（拒绝后直接从 $q$ 采样）：$\Pr(0)=0.4+0.5\times0.4=0.6\ne0.4$，$\Pr(1)=0.1+0.5\times0.6=0.4\ne0.6$，分布偏置，无损性被破坏。

**追问**：如果 target 采样用 temperature/top-k/top-p，还能无损吗？——能，但 draft 和 target 必须使用**同一套变换后**的分布（相同温度、相同 top-k/top-p 截断与重归一化），否则 $p$ 与 $q$ 不是同一解码策略下的分布，接受/拒绝公式证明的前提不成立。工程上通常先对 logits 做温度缩放、top-k/top-p 过滤与归一化，再进入 verify。

### 追问 2（meta defense_qa）：端侧部署时，什么情况下投机采样反而会变慢？如何选择 $K$、draft 模型大小与接受率阈值？

**标准回答**：加速比近似 $E/(1+Kr)$，其中 $E=(1-\alpha^{K+1})/(1-\alpha)$、$r=T_d/T_t$（draft 与 target 的权重体积比）。会负优化的情形：

1. **接受率 $\alpha$ 太低**：$E$ 趋近 1，target verify 的开销（一次完整权重读取）几乎白花；
2. **draft 模型太大**：$K$ 次串行 draft 前向的累计延迟超过 target 一次 decode；
3. **端侧固定开销占比高**：$K$ 次 draft 是串行自回归，小模型 kernel launch / 调度开销占比更高；长上下文时 verify 的 attention 成本上升；树状草稿/多候选场景还要考虑内存与调度；
4. **batch 较大 / prefill 阶段**：decode 变成 compute-bound 或大 batch，权重读取不再是一次性的瓶颈，投机收益下降。

**工程选择**：draft 通常取 target 的 1/10~1/20 大小（如 7B 配 0.5B），$K$ 取 3~5；在线统计近窗接受率，$\alpha$ 低于阈值（如 0.5）时动态退化为普通解码；或用"每步产出 token 数 / 耗时"的在线指标自适应调整 $K$。

**可核对数字**（7B target 14 GB、0.5B draft 1 GB、带宽 1 TB/s）：

| $\alpha$ | $E$（$K=4$） | 单步耗时 | ms/token | 加速比 |
|---:|---:|---:|---:|---:|
| 0.8 | 3.3616 | 18 ms | 5.35 | 2.62× |
| 0.5 | 1.9375 | 18 ms | 9.29 | 1.51× |
| 0.2 | 1.2496 | 18 ms | 14.40 | 0.97×（负优化） |

若 draft 放大到 2B（$T_d=4$ ms）：单步 $4\times4+14=30$ ms；$\alpha=0.8$ 时 $30/3.3616=8.92$ ms/token，加速比降到 1.57×。盈亏平衡：$E>1+Kr$；$K=4, r=1/14$ 时 $E>1.2857$，解得 $\alpha \gtrsim 0.223$。

### 追问 3（meta defense_qa）：为什么必须把 `uniform_rands` 作为显式入参，而不是在函数内部自己 `torch.rand`？

**标准回答**：这是判题可复现性与工程可测试性的共同要求。接受/拒绝判定依赖随机数；如果函数内部自己采样，同一个实现两次调用、候选侧与参考侧就无法逐位对齐，判题会变成概率性的（偶发通过/失败）；调试时也无法复现线上某次拒绝的具体路径。把 $u$ 作为入参，相当于把算法变成"纯函数 + 注入随机源"，可以确定性地覆盖三类路径：全接受、位置 $i$ 拒绝、$u=0/u=1$ 边界。

工业实现里（如 vLLM、TensorRT-LLM）同样会把 RNG 状态（Philox/curand state、per-request seed）显式管理，保证 batch 内每个请求的采样流可复现、可重放；否则同一个请求在重试、抢占、重调度后可能得到不同输出，影响测试、审计与用户体验。本题只把残差重采样与 bonus 采样交给 `generator`，接受判定完全由 `uniform_rands` 决定，因此同 seed generator 下结果完全确定。

**可核对数字/事实**：`normal_mixed_path` 的 `uniform_rands` 为 `[0.5,0.5,0.999,0.5,0.5]`；前两个位置 $a=1$，$0.5<1$ 接受；位置 2 的 $a=0.99375$，$0.999<0.99375$ 为假，拒绝；位置 3、4 不会被处理（截断）。如果内部自己生成随机数，就无法保证 $u_2$ 恰好大于 0.99375，测试会变成概率性通过。

### 追问 4（进阶，meta 之外）：当各位置接受率不等时，单步期望产出是多少？$K$ 是否越大越好？残差分布为什么是 $(q-p)_+$ 而不是别的形式？

**第一问**：设各位置平均接受率为 $\alpha_0,\dots,\alpha_{K-1}$，则输出长度 $L$ 满足

$$
\Pr(L \ge j) = \prod_{i=0}^{j-2}\alpha_i \quad (1\le j\le K+1),
$$

所以

$$
\mathbb{E}[L] = 1 + \alpha_0 + \alpha_0\alpha_1 + \cdots + \prod_{i=0}^{K-1}\alpha_i.
$$

例如 $\alpha=0.8$ 时，$K=1,2,3,4,5$ 对应的期望长度分别为 1.8、2.44、2.952、3.3616、3.689；边际增量分别为 0.8、0.64、0.512、0.4096、0.3277，逐渐递减。而单步耗时近似 $T_t + K T_d$ 随 $K$ 线性增长，所以 $K$ 过大会让"多出的 draft 前向"换不回足够的期望产出；最优 $K$ 由边际收益与边际成本相等决定，通常在 3~5。

**第二问**：残差分布必须是 $(q-p)_+$ 的原因在于**逐 token 配平**。正确公式要求

$$
\min(p(t),q(t)) + (1-\alpha)\,r(t) = q(t),\quad \forall t.
$$

因为 $1-\alpha=\sum_j(q(j)-p(j))_+$，且 $\sum_j(q(j)-p(j))_+=0$，逐项比较可知 $r(t)$ 必须正比于 $(q(t)-p(t))_+$。如果改用 $|q-p|/2$ 归一化，对 $q(t)<p(t)$ 的 token 会分配正概率，导致这些 token 的输出概率超过 $q(t)$；如果像 buggy 那样直接用 $q$，则高概率 token 被重复补偿。$(q-p)_+$ 是唯一同时满足"支撑集只在 $q>p$ 处"与"质量恰好补足 $1-\alpha$"的选择。

**可核对数字**：$V=3$，$p=[0.6,0.3,0.1]$，$q=[0.3,0.3,0.4]$。$\alpha=0.3+0.3+0.1=0.7$，拒绝概率 0.3；$(q-p)_+=[0,0,0.3]$，归一化 $r=[0,0,1]$；输出分布：token0 $0.3+0.3\times0=0.3$，token1 $0.3+0=0.3$，token2 $0.1+0.3=0.4$，恰等于 $q$。若错误地用 $|q-p|/2=[0.15,0,0.15]$ 归一化成 $[0.5,0,0.5]$，则 token0 的输出概率变成 $0.3+0.3\times0.5=0.45\ne0.3$。

## 7. 常见误区与边界清单

1. **拒绝后残差分布写错**：错误是直接从 `target_probs[step]` 采样；正确是 `residual = clamp_min(target - draft, 0)`、`probabilities = residual / residual.sum()` 再 `multinomial`。顺序不能颠倒；忘记 `clamp_min(0)` 可能让 `multinomial` 遇到负概率，忘记归一化会让采样分布不可控。
2. **边界比较与 `min(1, ·)`**：必须是严格小于 `u_i < a_i`，且 `a_i = min(1, p_target/p_draft)`。写成 `<=` 或漏掉 `min`，在 $u_i=1$ 且 $p_{\text{target}}>p_{\text{draft}}$ 时会错误接受，违反"$u=1$ 必拒"；$u=0$ 且 $p_{\text{target}}>0$ 时必须接受。
3. **`p_draft=0` / `p_target=0` 的边界**：`p_draft=0` 按极限视为必接受（`a=1`），否则除零得到 `inf`/`nan`；`p_target=0` 且 `p_draft>0` 时 `a=0`，此时 $u=0$ 也满足 $0<0$ 为假，应当拒绝。
4. **全接受忘记 bonus**：循环结束后必须从 `target_probs[K]`（第 $K+1$ 个位置）采样并 `append`；漏掉会让输出长度变成 $K$ 而非 $K+1$（`buggy_2`）。bonus 不是从 `target_probs[K-1]` 采样；首次拒绝时也不能再采 bonus。
5. **截断与长度混淆**：首次拒绝在位置 $i$ 时必须立即 `return`，输出长度 $i+1$；中间拒绝（如 $i=2$）长度 3，末尾拒绝（$i=K-1$）长度 $K$，全接受长度 $K+1$——后两者只差 1，测试要分别构造，不能只测"全接受"或只测"位置 0 拒绝"。
6. **在 fp16 里算残差**：两个接近的概率相减会严重抵消甚至下溢成 0；`draft_probs/target_probs` 允许 fp16 输入，但内部必须升到 float32 再做减法、归一化与采样。
7. **非连续 probs**：`draft_probs[step]` 可能是非连续 1D 行；PyTorch 的逐元素减法与 `multinomial` 能处理 stride，但自写采样 kernel 必须显式处理 stride 或先 `.contiguous()`；不要对 transpose 视图做 `.view(-1)` 之类的展平假设。
8. **输出类型与可复现性**：返回必须是 Python `list[int]`（不是 tensor、numpy 整数或 `bool`）；残差与 bonus 采样必须传入 `generator`，不要在函数内部 `torch.rand`——否则同一输入两次调用/候选与参考无法逐位对齐，判题会变成概率性的；本题无 autograd 需求。
9. **`residual_sum=0` 的数值兜底**：当 $p=q$ 且 $u=1$（测试边界）时会进入"拒绝但残差为 0"的分支，直接除零会 NaN；参考实现回退到 `target_probs[step]` 并重新归一化，保证返回合法 token。
10. **平均接受率与给定 token 接受概率混淆**：$a_i=\min(1,q_i(x_i)/p_i(x_i))$ 是给定草稿 token 的接受概率；$\alpha_i=\sum_j\min(p_i(j),q_i(j))$ 是平均接受率，残差质量和为 $1-\alpha_i$。测试拒绝行里 $a_i=0.99375$，而残差和是 0.005，两者用途不同，不要互相代入。

## 8. 延伸与关联

**关联题目**

- **`T2-05`（Temperature + Top-K + Top-P 联合过滤）**：投机采样中的 $p_i,q_i$ 应当是经过同一套温度/截断变换后的分布；如果 draft 与 target 变换不一致，无损性不成立。本题的 `torch.multinomial(..., generator=...)` 与采样器的 RNG 管理同源。
- **`T3-03` / `T4-04`（W4A16 量化与 GEMV）**：decode 是 memory-bound，投机采样减少 target 权重读取次数，W4A16 减少单次读取字节数；两者叠加时，draft 模型往往也量化到 4-bit，但量化误差会降低接受率 $\alpha$，需要在加速比与接受率之间联合权衡。
- **`T1-04`（KV Cache 增量 Decode）**：verify 一次并行处理 $K+1$ 个位置，需要为这些位置分配/复用 KV；被拒绝的草稿位置要回滚 KV 与 block table，这是框架实现投机采样时最复杂的工程点之一。
- **`T3-01`（Online Softmax / FlashAttention 原型）**：长上下文下 verify 的 attention 成本上升，$K$ 个草稿位置虽然并行，但 QK^T 与 AV 的算力/带宽开销仍随 $K$ 增长；需要与 target 权重读取的节省做联合核算。
- **`T1-03`（Causal GQA）**：verify 前向的核心计算，$K+1$ 个位置之间的因果掩码与 KV 对齐是正确性的前提。

**论文与源码推荐**

- Yaniv Leviathan, Matan Kalman, Yossi Matias, *Fast Inference from Transformers via Speculative Decoding*（ICML 2023）——标准算法与无损性证明、加速比分析。
- Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper, *Accelerating Large Language Model Decoding with Speculative Sampling*（2023）——独立提出的投机采样与接受/拒绝准则。
- Tianle Cai 等, *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*（2024）与 Yuhui Li 等, *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty*（2024）——多候选/特征级草稿的工程演进。
- vLLM 文档中 speculative decoding 章节与 `rejection_sampler` 相关实现；TensorRT-LLM 的 speculative decoding 文档；SGLang 的 EAGLE 集成——了解真框架如何处理 KV 回滚、batch 内 per-request RNG 与贪婪/随机分支。

**下一题怎么学**

建议先在空白模板里手写 `speculative_verify_step`，用第 9 节的 $V=2$ 例子和"全部接受/位置 0 拒绝/位置 2 拒绝"三种路径自测；再刻意制造 $u=0$、$u=1$、$p_{\text{draft}}=0$、$p=q$ 且 $u=1$ 四个边界，确认返回值、长度与有限性。之后升级到 `T4-04`：把 target 模型换成 W4A16 GEMV，实际估算"权重读取次数减少 × 单次读取字节减少"的联合加速。**先独立手写，再对照本讲义**。

## 9. 自测题

**Q1（数值核算 + 找错）** 设 $V=2$，$p_{\text{draft}}=[0.9,0.1]$，$p_{\text{target}}=[0.4,0.6]$，（a）求草稿 token 0 与 token 1 各自的接受概率 $a(0)$、$a(1)$；（b）求平均接受率 $\alpha$ 与残差分布 $r$；（c）验证正确实现下 $\Pr(\text{输出}=0)$ 与 $\Pr(\text{输出}=1)$；（d）若把拒绝分支写成"直接从 $p_{\text{target}}$ 采样"，输出分布变成什么？说明它为什么不是无损的。

**Q2（数值核算）** 7B target 权重 14 GB、0.5B draft 权重 1 GB，带宽 1 TB/s，$K=4$。求 $\alpha=0.8,0.5,0.2$ 时的期望产出 $E$、单步耗时、每 token 耗时与加速比；并求 $K=4$ 时的盈亏平衡接受率（$T_d=1$ ms、$T_t=14$ ms）。

**Q3（找错题）** 某实现写成：

```python
if p_draft_token > 0.0:
    accept_prob = p_target_token / p_draft_token
else:
    accept_prob = 1.0
if float(uniform_rands[step]) <= accept_prob:
    output.append(token)
    continue
```

在"$p_{\text{target}}[i,x_i] > p_{\text{draft}}[i,x_i]$"且 $u_i=1.0$ 的输入下会发生什么？它违反了哪条边界契约？最小修复是什么？

**Q4（设计题）** 测试套件为什么把拒绝行的残差构造成 one-hot，而不是用随机分布？如果残差不是 one-hot，判题会遇到什么可复现性问题？请结合 `post_check` 的断言说明。

**Q5（边界）** 若某次调用传入 $p_{\text{draft}}$ 与 $p_{\text{target}}$ 完全相同（逐元素相等）、但 `uniform_rands` 全为 $1.0$，参考实现会怎么走？输出长度是多少？残差和为多少？为什么不会产生 NaN？

<details>
<summary>参考答案（先自己做完再看）</summary>

**A1**：

- （a）$a(0)=\min(1,0.4/0.9)=4/9\approx0.4444$；$a(1)=\min(1,0.6/0.1)=1$。
- （b）$\alpha=\min(0.9,0.4)+\min(0.1,0.6)=0.4+0.1=0.5$；$(q-p)_+=[0,0.5]$，归一化 $r=[0,1]$。
- （c）$\Pr(\text{输出 }0)=\min(0.9,0.4)+0.5\times0=0.4$；$\Pr(\text{输出 }1)=\min(0.1,0.6)+0.5\times1=0.1+0.5=0.6$，恰好等于 $q$。
- （d）buggy：$\Pr(0)=0.4+0.5\times0.4=0.6$，$\Pr(1)=0.1+0.5\times0.6=0.4$，与 target 的 $[0.4,0.6]$ 相反；原因是高概率 token 被 $(1-\alpha)q$ 重复补偿，且可能采到残差概率为 0 的 token 0，逐 token 配平被破坏。

**A2**：标准解码 1 token $=14/1=14$ ms；投机单步 $=4\times1+14=18$ ms。

| $\alpha$ | $E=(1-\alpha^5)/(1-\alpha)$ | ms/token $=18/E$ | 加速比 $=14/(18/E)$ |
|---:|---:|---:|---:|
| 0.8 | $0.67232/0.2=3.3616$ | 5.354 | 2.615× |
| 0.5 | $0.96875/0.5=1.9375$ | 9.290 | 1.507× |
| 0.2 | $0.99968/0.8=1.2496$ | 14.405 | 0.972× |

盈亏平衡：$E>1+Kr=1+4/14=1.285714$。$E=1+\alpha+\alpha^2+\alpha^3+\alpha^4$；$\alpha=0.2$ 时 $E=1.2496<1.2857$，$\alpha=0.25$ 时 $E=1+0.25+0.0625+0.015625+0.003906=1.3320>1.2857$，解得 $\alpha\approx0.223$。即接受率低于约 22.3% 时负优化。

**A3**：当 $q>p$ 时 `accept_prob = q/p > 1`，且比较写成 `<=`；$u_i=1.0$ 时 `1.0 <= 1.2` 成立，于是位置 $i$ 被**错误接受**，违反"$u_i=1$ 时（严格小于比较）必然拒绝"的边界契约；若 $q=p$，`accept_prob=1.0`，`1.0<=1.0` 也会错误接受。正确写法是 `accept_prob = min(1.0, p_target_token / p_draft_token)` 且 `if u < accept_prob`（严格小于）。修复后 $u=1$ 时 $1<a$ 恒假（因 $a\le1$），必然拒绝；$u=0$ 时只要 $p_{\text{target}}>0$ 则 $a>0$，必然接受。

**A4**：拒绝行构造为 one-hot 残差，是为了让"残差重采样"的结果与浮点细节、张量内存布局、RNG 抽样顺序无关：无论 `multinomial` 内部如何实现，只要概率向量是 one-hot，采样结果必然是该 token，判题可以 100% 确定地比对 `list[int]`。如果残差是随机分布，候选与参考各自调用 `multinomial`，即使同 seed，也可能因实现细节（是否内部 contiguous、浮点求和顺序、采样算法版本）产生不同 token，导致偶发失败；`post_check` 只能验证"长度正确、前缀等于草稿、token 在词表内"，无法验证"分布正确"，`post_check` 也明确只检查结构性不变量；因此需要 one-hot 来把概率正确性转成确定性 token 断言。测试另设 `test_residual_sampling_never_lands_outside_support`，用随机残差检查"采样结果落在 $\{q>p\}$ 支撑集内"这个不依赖具体 RNG 结果的性质。

**A5**：此时所有位置 $p_i=q_i$，故 $a_i=\min(1,1)=1$；但 $u_i=1.0$，`1.0 < 1.0` 为假，所以位置 0 立即拒绝。残差 $(q-p)_+$ 全为 0，`residual_sum=0.0`，触发兜底：回退到 `target_probs[0]` 并重新归一化，然后 `multinomial` 采样，`return output`。输出长度是 **1**（位置 0 的拒绝重采样 token），不是 $K+1$。因为兜底避免了 `0/0` 的除法，且回退分布行和为 1，所以不会产生 NaN。这说明"$p=q$ 时一定全接受"只在 $u_i<1$ 的正常采样下成立；测试用 $u=1$ 探测边界时会进入这个退化分支。

</details>
