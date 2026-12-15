# T2-04 · GRPO 组内相对优势函数与无偏 Schulman KL 惩罚项 · 教学讲义

> 难度 Hard ｜ 限时 30 min ｜ 标签：grpo / rlhf / reinforcement-learning / advantage / ppo-clip / kl-estimator / masking ｜ 场景：数学/推理 RL 训练中，同一个 prompt 采 G 条回答，用组内相对奖励做优势，配合 PPO clip 与 KL 正则更新策略。

> 阅读建议：先独立写出"组内标准化优势 → PPO clipped surrogate → KL 项 → mask 归约"四段公式，再对照本讲义；特别注意 `std` 是用 `unbiased=False` 还是默认值、以及分母是 `mask.sum()` 还是 `B*T`。

## 0. 学习目标

学完本讲义后，你应当能够独立做到：

1. 从 PPO/RLHF 目标出发解释 GRPO 为什么用"组内均值/标准差"替代 Critic，并写出 $A_{g,i}=\frac{r_{g,i}-\bar r_g}{\operatorname{std}_g+\epsilon}$，说明 `unbiased=False`、`std≈0` 归零、`group_size=1` 的数值理由。
2. 手写按 token 掩码的 PPO clipped surrogate 与 Schulman 无偏 KL 估计，正确处理 `response_mask`、全 0 mask、`ratio` 溢出保护与 `expm1`。
3. 定量核算组内优势、mask 分母、7B 模型下 PPO 与 GRPO 的显存差距，并解释 $\beta_{kl}$ 与梯度尺度。
4. 识别并修复两类静默 bug："跨 batch 全局归一化"与"漏 mask 归约"，说清它们为什么在等长/同分布 batch 上完全隐身。

## 1. 题目在考什么

**考点定位。** GRPO 由 DeepSeekMath 提出、随 DeepSeek-R1 广为人知，是当前推理模型 RL 训练的主流算法之一。面试官爱问它，因为这道题把强化学习里最容易翻车的几件事集中在 ~60 行代码里：组内 baseline 的语义、PPO clip 的 `min` 逻辑、KL 估计器的无偏性与非负性、变长序列的 mask 归约、以及 `std=0`/`group_size=1` 的数值安全。任何一处写错都不会抛异常，只会让奖励曲线"看起来能跑"而策略悄悄学歪。

**与真实系统的对应。**

- **DeepSeekMath / DeepSeek-R1**：GRPO 作为 PPO 的轻量替代，用同 prompt 的 G 条采样奖励估计 baseline；DeepSeek-R1 的 RL 阶段使用 GRPO 与规则奖励（正确性、格式）。
- **TRL `GRPOTrainer`**、**verl**、**OpenRLHF**：都实现了 GRPO 的 loss 与 rollout 编排；loss 里逐 token 计算 `ratio`、`clip`、KL，再按 `completion_mask` 归约。
- **vLLM / SGLang**：负责高吞吐 rollout 采样；GRPO 的真实瓶颈在生成与 logp 计算，loss 本身是纯逐元素算子（见 roofline 分析）。

本题只要求 `compute_grpo_loss`：输入是已经算好的 `logps / old_logps / ref_logps / rewards / response_mask`，不包含 rollout、reward 打分与模型前向。

**在 24 题体系中的位置。** 前置题：`T2-03`（DPO 的隐式奖励、`ref` 锚点与 β KL，理解"参考模型"从哪来）、`T2-01`（logp 与 LogSumExp）、`T2-05`（采样器，rollout 的生成环节）、`T1-04`（KV Cache decode，决定 rollout 成本）。后续/关联：`T2-02`（LoRA 训练策略）、`T3-02`（W8A8 量化推理加速 rollout）、`T3-01`（FlashAttention 加速长序列训练）、`T4` 系列（kernel 融合）。`T2-04` 是"离线偏好对齐（DPO）→ 在线 RL（GRPO）"的第二步。

## 2. 数学推导

### 2.1 从 PPO 到 GRPO：为什么可以不要 Critic

PPO 的策略梯度目标（逐 token）是

$$\mathcal{L}_{\text{PPO}}=-\mathbb{E}\left[\min\left(r_t(\theta)A_t,\;\operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)A_t\right)\right],\qquad r_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\text{old}}}(a_t\mid s_t)}=\exp(\log\pi_\theta-\log\pi_{\text{old}}).$$

其中 $A_t$ 是优势估计；PPO 用 GAE 需要一个 **Critic/Value 网络** $V_\phi(s)$ 来算 $A_t=\hat R_t-V_\phi(s_t)$。GRPO 的洞察是：**同一个 prompt 采 G 条回答时，组内平均奖励天然就是一个 baseline**，不需要额外学一个价值函数。设第 $g$ 个 prompt 的第 $i$ 条回答奖励为 $r_{g,i}$：

$$\bar r_g=\frac{1}{G}\sum_{i=1}^{G}r_{g,i},\qquad \operatorname{std}_g=\sqrt{\frac{1}{G}\sum_{i=1}^{G}(r_{g,i}-\bar r_g)^2},$$

$$A_{g,i}=\frac{r_{g,i}-\bar r_g}{\operatorname{std}_g+10^{-4}},\qquad \text{若 }\operatorname{std}_g\le10^{-6}\text{ 则 }A_{g,i}=0.$$

关键性质与设计理由：

- **组内归零**：$\sum_i(r_{g,i}-\bar r_g)=0$，所以 $\sum_i A_{g,i}=0$（在 std 不归零时严格成立）。组内优势之和为零，意味着"组内一半以上的回答被认为优于组平均、其余劣于组平均"，天然把奖励标准化到 $O(1)$。
- **`unbiased=False`（总体标准差）**：PyTorch 的 `torch.std` 默认 `unbiased=True`，当 $G=1$ 时分母 $G-1=0$，返回 `NaN`。用总体标准差后 $G=1$ 时 $\operatorname{std}=0$，再配合 `std > 1e-6` 的 `where` 归零，既避免 `0/0` 也避免 `NaN` 传播。
- **`std≈0` 归零**：奖励全相同（数学题全对或全错）时，组内没有任何相对信息可学；若只加 $\epsilon$ 直接除，浮点噪声会让 $A$ 放大到 $10^8$ 量级，策略被偶然抖动带飞。显式归零（`where(group_std > 1e-6, ..., 0)`）才是正确语义，$\epsilon=10^{-4}$ 只是第二道保险。
- **优势是序列级常数**：$A_{g,i}$ 对整条回答的所有 token 共享（reshape 成 `[B, 1]` 广播到 `[B, T]`）。这与 GAE 的逐 token 优势不同：GRPO 把 credit assignment 粗化为"整条回答好/坏"，方差更低但时间分辨率更粗。
- **组内 baseline 是有偏的**：$\bar r_g$ 与 $\operatorname{std}_g$ 都由同组样本估计，$G$ 越小偏差/方差越大；$G=2$ 时奖励 $[1,0]$ 给出优势 $\pm0.9998$（接近 $\pm1$），方差估计误差最大。实践中 $G$ 常取 8～64。

### 2.2 手算：优势与组内标准化

| 组内奖励 | $G$ | $\bar r_g$ | $\operatorname{std}_g$ | 优势 $A$ |
| --- | --- | --- | --- | --- |
| `[1,0,1,0]` | 4 | 0.5 | 0.5 | `[+0.9998, -0.9998, +0.9998, -0.9998]` |
| `[1,0,2]` | 3 | 1.0 | $\sqrt{2/3}\approx0.8165$ | `[0, -1.2246, +1.2246]` |
| `[1,1,1,1,1,1,1,0]` | 8 | 0.875 | 0.33072 | `[0.3779 ×7, -2.645]`，和为 0 |
| `[1,0.5,0.3]` | 1 | 每组自身 | 0 | `[0, 0, 0]` |
| 全 1 | 4 | 1.0 | 0 | 全 0 |

以 `[1,0,2]` 为例：偏差为 `[0,-1,1]`，平方和 $0+1+1=2$，除以 $G=3$ 得 $2/3$，开方 $0.816497$；$A=[0/0.8166,\;-1/0.8166,\;1/0.8166]=[0,\;-1.2246,\;+1.2246]$。

### 2.3 PPO ratio 与 clip 的 `min` 语义

记 $r_t=\exp(\log\pi_\theta-\log\pi_{\text{old}})$，$A$ 为该回答的优势。目标项是

$$s_t=\min\big(r_t A,\;\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)\,A\big),\qquad \mathcal{L}_{pg}=-\frac{\sum_t m_t s_t}{\sum_t m_t}.$$

为什么 `min` 能自动处理 $A$ 的正负：

- **$A>0$**：希望提高该 token 的概率。若 $r>1+\epsilon$（更新过猛），$rA>(1+\epsilon)A$，`min` 选裁剪项 $(1+\epsilon)A$，梯度被截断；若 $r<1-\epsilon$，$rA<(1-\epsilon)A$，`min` 选未裁剪项 $rA$（此时 $r$ 小、$A$ 正，目标本来就偏低，要允许梯度把它拉回来）。
- **$A<0$**：希望降低该 token 的概率。若 $r<1-\epsilon$（已经降得太多），$(1-\epsilon)A<rA$（因为 $A<0$ 且 $1-\epsilon>r$），`min` 选裁剪项，阻止继续猛降；若 $r>1+\epsilon$，$rA<(1+\epsilon)A$，`min` 选未裁剪项 $rA$（越负越要拉回）。
- 概括：**clip 只在"继续优化会让未裁剪目标更大"时生效**，这是 PPO 的悲观（pessimistic）下界，防止单步更新把策略推离旧策略太远。

`reference` 里对 `log_ratio` 做了 `clamp(min=-20, max=20)` 再 `exp`：这是防 `exp` 溢出的数值护栏（`exp(20)≈4.85e8`）。对 $A>0$ 且 $r$ 很大时，`min` 本来就选裁剪分支、梯度为 0，clamp 不改变语义；对 $A<0$ 且 `log_ratio>20` 的极端情形，未裁剪分支会被选中，clamp 会把这一段梯度截断为 0——这是用"极端病态样本上的梯度精度"换"绝不溢出"，实际训练中 `ratio` 远离 1 超过 $e^{20}$ 已属数值事故，可以接受。

### 2.4 Schulman 无偏 KL 估计

GRPO 的总损失是

$$\mathcal{L}=\mathcal{L}_{pg}+\beta_{kl}\,\mathcal{L}_{kl},\qquad \mathcal{L}_{kl}=\frac{\sum_t m_t\,\mathrm{KL}_t}{\sum_t m_t}.$$

`reference` 使用的逐 token KL 是

$$x_t=\operatorname{ref}_t-\operatorname{cur}_t=\log\frac{\pi_{\text{ref}}(a_t\mid s_t)}{\pi_\theta(a_t\mid s_t)},\qquad \mathrm{KL}_t=e^{x_t}-x_t-1=\operatorname{expm1}(x_t)-x_t.$$

**性质 1：逐点非负。** 由 $e^x\ge 1+x$，对任意实数 $x$ 有 $e^x-x-1\ge0$，等号当且仅当 $x=0$（即 $\pi_\theta=\pi_{\text{ref}}$）。因此它不会像 $k_1=-\log r$ 那样出现负的 KL 估计。

**性质 2：无偏。** 若样本 $y\sim\pi_\theta$，令 $r=\pi_{\text{ref}}/\pi_\theta=e^{x}$，则

$$\mathbb{E}_{\pi_\theta}[e^{x}-x-1]=\sum_y\pi_\theta(y)\frac{\pi_{\text{ref}}(y)}{\pi_\theta(y)}-1-\sum_y\pi_\theta(y)\log\frac{\pi_{\text{ref}}(y)}{\pi_\theta(y)}=1-1+\mathrm{KL}(\pi_\theta\|\pi_{\text{ref}}).$$

**与 k1/k2/k3 的关系（术语纠偏）。** meta 把这叫作"一阶 KL 估计（k1）"。按 Schulman 原始笔记的记号（$r=\pi_{\text{ref}}/\pi_\theta$）：$k_1=-\log r$ 无偏但可负；$k_2=\tfrac12(\log r)^2$ 非负但有偏；$k_3=(r-1)-\log r$ 非负且无偏、方差通常低于 $k_1$。本题的 $e^x-x-1$ 正是 $k_3$ 形式。不同资料编号不统一（很多 RL 代码直接叫它 `approx_kl` 或 `low_var_kl`），**背公式与两条性质即可**。另外严格说样本来自 $\pi_{\text{old}}$ 而不是当前 $\pi_\theta$，所以它是在"$\pi_\theta\approx\pi_{\text{old}}$"下的近似无偏；这也是 PPO 每轮只做少量更新、并在 KL 过大时早停的原因。

### 2.5 掩码归约：分母是 $\sum_t m_t$ 而不是 $B\cdot T$

变长回答用 padding 对齐成 `[B, T]`，`response_mask` 为 1 表示真实 token、0 表示 padding。正确的归约是

$$\mathcal{L}_{pg}=-\frac{\sum_{b,t}m_{b,t}s_{b,t}}{\sum_{b,t}m_{b,t}},\qquad \mathcal{L}_{kl}=\frac{\sum_{b,t}m_{b,t}\mathrm{KL}_{b,t}}{\sum_{b,t}m_{b,t}}.$$

若写成 `.mean()`，分母变成 $B\cdot T$，padding 上的垃圾 logp 会同时进入分子与分母：既稀释真实 token 的权重，又把伪 KL 的梯度回传到不该更新的位置。测试的 `prime_variable_mask` 用例就故意在 padding 上塞入极端值：`logps=-4, old=0, ref=4`，使 padding 位置的单 token KL 达到

$$e^{4-(-4)}-(4-(-4))-1=e^{8}-8-1=2980.958-9=2971.958.$$

**手算对比（prime 用例）**：$B=6$、$T=13$、mask 总数 58、padding 20 个。mask 正确时 $\mathcal{L}_{pg}=0.038303$、$\mathcal{L}_{kl}=0.003933$，总损失 $0.038303+0.04\times0.003933=0.038460$。漏 mask 时 $\mathcal{L}_{pg}=0.101541$、$\mathcal{L}_{kl}=762.043$，总损失 $0.101541+0.04\times762.043=30.583$——比参考值大近 800 倍。注意 padding 的 KL 单项就贡献 $20\times2971.958/78\approx762$，这是"padding 不是中性的 0、而是被计入的伪信号"的直观体现。

### 2.6 全 0 mask 与组内全同奖励的退化

- **全 0 mask**：`token_count <= 0` 时返回 `current.sum() * 0.0`。返回 0.0 而不是 `torch.tensor(0.0)`，是为了**保留与 `logps` 的计算图连接**：若候选返回常量，`loss.requires_grad` 为 False，门禁的 grad 检查会失败；真实训练里也能避免"空 batch 反向报错"。数值上 `0.0` 与参考一致。
- **组内全同奖励**：$A=0$，政策梯度项为 0（无论 ratio 多少），loss 退化为 $\beta_{kl}\mathcal{L}_{kl}$。以 `degenerate_all_equal_rewards` 为例：`old_logps = logps` ⇒ ratio=1，`ref_logps = logps + 0.5` ⇒ $x=0.5$，$\mathrm{KL}_t=e^{0.5}-1-0.5=0.148721$，$\mathcal{L}=0.04\times0.148721=0.005949$。
- **`group_size=1`**：总体 std 为 0，优势归零，loss 只剩 KL 项（测试参考 loss 为 0.000148）。若用默认 `unbiased=True`，std 是 `NaN`，`where` 比较 `NaN > 1e-6` 为 False 会把优势置 0，但 `(r-mean)/(NaN+1e-4)` 已经产生 `NaN` 中间量；虽然 `where` 可能"救回来"，依赖这种巧合很脆弱，正确做法是直接 `unbiased=False`。

## 3. 维度推演

### 3.1 输入输出契约

| 名称 | shape | dtype | 语义与注意点 |
| --- | --- | --- | --- |
| `logps` | `[B, T]`，$B=\text{num\_prompts}\times G$ | float32（低精度提升） | 当前策略逐 token 对数概率，`requires_grad` 叶子 |
| `old_logps` | `[B, T]` | float32 | 采样时旧策略 logp，ratio 的分母，必须 detach |
| `ref_logps` | `[B, T]` | float32 | 冻结参考模型 logp，KL 用，必须 detach |
| `rewards` | `[B]` | float32 | 每个回答的终局标量奖励，按 `[num_prompts, group_size]` 行优先展平 |
| `response_mask` | `[B, T]` | float32 或 bool/int | 1=真实 token，0=padding；逐 token 生效 |
| `group_size` | Python int $G$ | int | 必须整除 $B$ |
| `clip_eps` | Python float，默认 0.2 | float | PPO 裁剪半径 |
| `kl_beta` | Python float，默认 0.04 | float | KL 惩罚系数 |
| `loss` | `()` 0-dim | float32 | 策略梯度项 + $\beta_{kl}$·KL 项；全 0 mask 返回 0.0 |

### 3.2 中间张量

| 中间量 | shape | 说明 |
| --- | --- | --- |
| `reward_group` | `[num_prompts, G]` | `rewards.detach().reshape(...)` |
| `group_mean` / `group_std` | `[num_prompts, 1]` | 沿 `dim=1`，`unbiased=False` |
| `advantage` | `[num_prompts, G]` → `[B, 1]` | `where(std>1e-6, ..., 0)`，再 reshape 广播到 `[B, T]` |
| `log_ratio = current - old` | `[B, T]` | clamp 到 `[-20, 20]` 后 `exp` 得 `ratio` |
| `surrogate` | `[B, T]` | `minimum(ratio*A, clip(ratio, 1-ε, 1+ε)*A)` |
| `mask` | `[B, T]` | detach 后转 float32 |
| `token_count` | `()` 标量 | `mask.sum()`，即 $\sum m_t$ |
| `log_ref_ratio` | `[B, T]` | `clamp(reference - current, -20, 20)` |
| `kl_per_token` | `[B, T]` | `expm1(log_ref_ratio) - log_ref_ratio` |
| `pg_loss` / `kl_loss` | `()` | 各自按 `token_count` 加权平均 |
| `loss` | `()` | `pg_loss + kl_beta * kl_loss` |

### 3.3 常规 shape、质数 shape 与非连续布局

| case | P | G | T | B=P·G | mask 情况 | rewards |
| --- | --- | --- | --- | --- | --- | --- |
| `normal_group_matched` | 2 | 4 | 8 | 8 | 全 1 | `[1,0,1,0,1,0,1,0]` |
| `prime_variable_mask` | 2 | 3 | 13 | 6 | 长度 `[13,9,13,7,11,5]`，共 58/78 | `[1,0,2,1,0,2]` |
| `degenerate_all_equal_rewards` | 2 | 4 | 6 | 8 | 全 1 | 全 1 |
| `degenerate_group_size_one` | 3 | 1 | 5 | 3 | 全 1 | `[1,0.5,0.3]` |
| `noncontiguous_view` | 2 | 2 | 7 | 4 | 全 1 | `[1,0,1,0]` |

`prime_variable_mask` 的 padding 位置被故意写成垃圾值（`logps=-4, old_logps=0, ref_logps=4`），真实 token 位置仍是随机 logp；`noncontiguous_view` 的 `logps/old_logps/ref_logps` 都由 `[T, B].transpose(0, 1)` 构造，形状 `[B, T]` 但 stride 不连续（`old_logps = (base + noise).transpose(0,1)` 等）。

非连续布局下：`rewards` 是 1-D 无 stride 问题；`current = logps.to(torch.float32)` 对 fp32 非连续输入返回同一 view；逐元素 `-`、`exp`、`clamp`、`minimum`、乘 mask、求和均支持非连续输入，**无需** `.contiguous()`。真正需要注意的只有 `reshape`：`rewards.reshape(num_prompts, group_size)` 对 1-D 连续输入是 view 操作，安全；若未来对非连续张量做 `reshape`，PyTorch 会在必要时复制，语义仍正确，但不要用 `.view()` 假设不复制。

### 3.4 为什么 `advantage` 要 reshape 回 `[B, 1]`

`reward_group` 是 `[P, G]`，展平顺序必须与 `logps` 的 batch 维一致。测试与契约约定 `B = num_prompts * group_size` 且 `rewards` 按 `[num_prompts, group_size]` 行优先展平，因此 `rewards.reshape(P, G)[g, i]` 对应第 `g*G + i` 行 `logps`。`advantage.reshape(B, 1)` 后与 `[B, T]` 的 `ratio` 广播：每行的所有 token 共享同一个优势。这里一旦把 reshape 顺序写错（例如先 `[G, P]` 再转置），"组内"就变成"跨组同位置"，是另一类隐蔽错误。

## 4. 参考实现逐段精讲

### 4.1 入口校验与张量准备

```python
if logps.dim() != 2:
    raise ValueError(...)
if old_logps.shape != logps.shape or ref_logps.shape != logps.shape:
    raise ValueError(...)
if response_mask.shape != logps.shape:
    raise ValueError(...)
batch_size, _seq_len = logps.shape
group_size = int(group_size)
if group_size <= 0: raise ValueError(...)
if batch_size % group_size != 0: raise ValueError(...)
```

这些校验把"形状不匹配"从难以定位的广播错误变成明确 `ValueError`。随后：

```python
current = logps.to(torch.float32)
old = old_logps.detach().to(torch.float32)
reference = ref_logps.detach().to(torch.float32)
mask = response_mask.detach().to(torch.float32)
```

- `current` 保留计算图；低精度输入会被 lift 到 fp32，梯度经 cast 回传。
- `old / ref / mask` 全部 `detach`：梯度只能回到当前策略 `logps`。`rewards` 在优势计算处单独 `detach().to(float32)`。
- `mask` 转 float32 以兼容 bool/int 输入（`[B, T]` 与 `logps` 同形）。

### 4.2 组内优势

```python
num_prompts = batch_size // group_size
reward_group = rewards.detach().to(torch.float32).reshape(num_prompts, group_size)
group_mean = reward_group.mean(dim=1, keepdim=True)
group_std = reward_group.std(dim=1, keepdim=True, unbiased=False)
advantage = (reward_group - group_mean) / (group_std + 1e-4)
advantage = torch.where(group_std > 1e-6, advantage, torch.zeros_like(advantage))
advantage = advantage.reshape(batch_size, 1)
```

- `reshape(num_prompts, group_size)` 是"组内"语义的根源：`mean/std` 沿 `dim=1`，每组独立统计；`keepdim=True` 便于广播。
- `unbiased=False` 是 `group_size=1` 不产生 `NaN` 的关键。
- `+1e-4` 防除零；`where(group_std > 1e-6, ...)` 显式把"无相对信息"的组归零，避免 $\epsilon$ 除法的极端放大。
- 最后 `reshape(batch_size, 1)` 变成列向量，与 `[B, T]` 广播。

### 4.3 ratio、裁剪与策略梯度项

```python
log_ratio = current - old
ratio = torch.exp(torch.clamp(log_ratio, min=-20.0, max=20.0))
surrogate_unclipped = ratio * advantage
surrogate_clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantage
surrogate = torch.minimum(surrogate_unclipped, surrogate_clipped)

token_count = mask.sum()
if float(token_count.item()) <= 0.0:
    return current.sum() * 0.0

pg_loss = -(surrogate * mask).sum() / token_count
```

- `log_ratio = current - old`：注意方向；写成 `old - current` 会让 `ratio` 变成倒数，等价于把策略更新方向反过来。
- `clamp(±20)` 再 `exp`：避免 `exp(大数)=inf` 导致 `inf * 0 = NaN`（当优势恰为 0 时尤其危险；虽然 `where` 已把 std=0 组的优势置 0，但其他组也可能有 0 优势，`inf * 0 = NaN` 会污染 batch）。
- `torch.minimum` 逐元素取小；`ratio` 与 `advantage` 都是 `[B, T]`（advantage 已广播）。
- `token_count` 用 `mask.sum()`；返回前检查 `<= 0`，用 `current.sum() * 0.0` 保持计算图。
- `pg_loss` 先乘 mask 再求和，除以 `token_count`；负号把"最大化 surrogate"转成"最小化 loss"。

### 4.4 无偏 KL 与总损失

```python
log_ref_ratio = torch.clamp(reference - current, min=-20.0, max=20.0)
kl_per_token = torch.expm1(log_ref_ratio) - log_ref_ratio
kl_loss = (kl_per_token * mask).sum() / token_count
return pg_loss + float(kl_beta) * kl_loss
```

- `reference - current` 对应 $x=\log(\pi_{\text{ref}}/\pi_\theta)$；`expm1(x)` 在 $x\approx0$ 附近比 `exp(x)-1` 更精确（$x=10^{-6}$ 时 `exp(x)-1` 会损失有效位，而 `expm1` 保留）。
- 对 `log_ref_ratio` 同样 clamp 到 ±20：若不 clamp，当前策略把某 token 概率压到 $e^{-30}$ 时 $e^{30}$ 虽未溢出但 $e^{100}$ 会溢出成 `inf`，KL 项爆炸；clamp 把单 token KL 上界限制在约 $e^{20}\approx4.85\times10^8$。
- `kl_beta` 默认 0.04；KL 项与策略项在**同一 token 归约**下相加，损失量纲与梯度尺度一致。
- 返回标量 float32；`pg_loss` 与 `kl_loss` 都是 0-dim Tensor，`pg_loss + float(kl_beta) * kl_loss` 保持 0-dim 与计算图。

### 4.5 不变量与检查点

1. **组内优势均值归零**：对任意 std 不归零的组，$\sum_i A_{g,i}=0$；对 std 归零的组，$A$ 全 0。
2. **边界安全**：`group_size=1`、全同奖励、全 0 mask 都不产生 `NaN/Inf`；全 0 mask 返回 0.0 且（当 `logps` 需要梯度时）保留计算图。
3. **padding 无关**：把 padding 位置的 `logps/old/ref` 改成任意有限值，loss 不变（`prime_variable_mask` 的 `post_check` 用 `[1.7, -2.5, 3.3]` 扰动验证，阈值 `1e-6`）。
4. **clip 语义**：当 `ratio` 超出 `[1-ε, 1+ε]` 时，`surrogate` 取裁剪值；测试里 `A≈±0.9998`、`log_ratio=±2` 分别得到 `loss = -1.2A` 与 `+0.8A`（见下）。
5. **KL 公式与边界**：`old=logps`、`ref=logps+0.5`、全同奖励时，loss 精确等于 $0.04\times(e^{0.5}-0.5-1)=0.005949$。
6. **梯度只到真实 token**：`loss.backward()` 后 `logps.grad[:, 3:]` 全 0（pytest `test_gradients_only_on_valid_tokens`）。

关于检查点 4 的具体核算：`test_ppo_ratio_clipping` 取 `G=2`、奖励 `[1,0]`，优势 $A=0.5/(0.5+10^{-4})=0.999800$。`mask_pos` 只保留第 0 行（$A>0$），`logps=2, old=0` ⇒ `ratio=e^2≈7.389`，被裁到 `1.2`，`surrogate=min(7.389×0.9998, 1.2×0.9998)=1.19976`，`pg_loss=-1.19976`（KL 项为 0，因为 `ref=logps`）；把 `logps` 改成 4（`ratio=e^4≈54.6`）loss 不变，证明裁剪生效。`mask_neg` 只保留第 1 行（$A<0$），`logps=-2, old=0` ⇒ `ratio=e^{-2}≈0.1353`，`surrogate=min(0.1353×(-0.9998), 0.8×(-0.9998))=-0.79984`，`pg_loss=+0.79984`。

### 4.6 测试套件如何覆盖

`post_check` 检查：输出是 0-dim float32 张量、有限；当 `logps.requires_grad` 时 `loss.requires_grad` 为 True；`degenerate_all_equal_rewards` 上额外核对 `loss == kl_beta * KL_reference`（`1e-6`）；`prime_variable_mask` 上做 padding 扰动不变性检查。pytest 还独立验证：组内平移不变性（整组奖励加同一常数 loss 不变）、全同奖励退化、mask 屏蔽、PPO clip 上下界、Schulman KL 公式、padding 位置梯度为 0、`G=1` 不产生 NaN。

## 5. 静默 Bug 复盘

### 5.1 变体 1：跨整个 batch 混合归一化

**根因。** `buggy_1` 把 `rewards` 展平成 `[B]`，在全部 $B=P\cdot G$ 个回答上求全局 `mean/std`，再 reshape 成 `[B,1]`：

```python
reward_flat = rewards.detach().to(torch.float32).reshape(-1)
global_mean = reward_flat.mean()
global_std = reward_flat.std(unbiased=False)
advantage = (reward_flat - global_mean) / (global_std + 1e-4)
```

**为什么静默。** 当所有 prompt 的组内奖励分布相同时，全局统计量**恰好等于**组内统计量：本测试套件里 `normal_group_matched` 两个 prompt 的奖励都是 `[1,0,1,0]`，`prime_variable_mask` 两个 prompt 都是 `[1,0,2]`，`degenerate_all_equal_rewards` 全是 1，`noncontiguous_view` 都是 `[1,0]`——因此 `buggy_1` 在这四个用例上与参考**逐位一致**（实测 `max_abs_diff = 0`）。只有 `degenerate_group_size_one` 暴露它：$G=1$ 时每组 std 必为 0、正确优势必为 0，而全局 std=0.2944、全局优势为 `[1.3583, -0.3396, -1.0187]`。真实训练里不同 prompt 难度差异巨大（有的全对、有的全错），全局归一化会把简单题与难题的奖励尺度混在一起，破坏"组内相对比较"这一 GRPO 核心语义，表现为训练信号错乱、reward 抖动或不涨，且完全没有任何报错。

**为什么测试要用 `old_shift=[0.7, 0.0, -0.7]`。** 仅靠"优势非零"还不够：如果所有行的 ratio 都等于 1，那么 $\mathcal{L}_{pg}=-\frac{1}{B}\sum_i A_i\cdot 1$，而全局优势之和 $\sum_i A_i=0$，政策梯度项会**恰好抵消为 0**，loss 与参考的差别只剩 KL 项（可能小到被容差吞掉）。`old_shift` 让 `old = logps - shift`，于是 `ratio = exp(shift) = [2.01375, 1.0, 0.496585]`，三行的非零优势不再被均匀权重抵消，缺陷立刻显形。这是测试设计中"构造让他项不抵消的输入"的典型手法。

**手算核算（`degenerate_group_size_one`）。** 奖励 `[1.0, 0.5, 0.3]`：全局均值 $0.6$，全局标准差

$$\operatorname{std}=\sqrt{\frac{(0.4)^2+(0.1)^2+(-0.3)^2}{3}}=\sqrt{\frac{0.26}{3}}=\sqrt{0.086667}\approx0.294392.$$

全局优势 $=[0.4/0.294492,\;-0.1/0.294492,\;-0.3/0.294492]\approx[1.3583,\;-0.3396,\;-1.0187]$。ratio $=[2.01375, 1.0, 0.496585]$，裁剪后 $=[1.2, 1.0, 0.8]$；逐行 surrogate 取 min：$[1.2\times1.3583,\;1.0\times(-0.3396),\;0.8\times(-1.0187)]=[1.62993,\;-0.33957,\;-0.81496]$；$\mathcal{L}_{pg}=-0.475395/3=-0.158465$；KL 项为 $+0.000148$；总损失 $-0.158317$。参考实现为 $+0.000148$（优势全 0，只剩 KL），差值 $0.158465$，被 `post_check` / 数值比对判失败。

**修复。** 先 reshape 再在 `dim=1` 求统计量：

```python
reward_group = rewards.detach().to(torch.float32).reshape(num_prompts, group_size)
group_mean = reward_group.mean(dim=1, keepdim=True)
group_std = reward_group.std(dim=1, keepdim=True, unbiased=False)
```

### 5.2 变体 2：逐 token 归约漏掉 `response_mask`

**根因。** `buggy_2` 正确算了组内优势，但归约时写成 `pg_loss = -surrogate.mean()`、`kl_loss = kl_per_token.mean()`，分母是 $B\cdot T$，`mask` 只被计算却没有参与。

**为什么静默。** 当 batch 内所有回答等长（mask 全 1）时，`.mean()` 与 `(x*mask).sum()/mask.sum()` 完全等价：`normal_group_matched`、`degenerate_all_equal_rewards`、`degenerate_group_size_one`、`noncontiguous_view` 四个用例上 `buggy_2` 与参考逐位一致。只有 `prime_variable_mask` 暴露：共 20 个 padding，其 `logps=-4, old=0, ref=4` 让每个 padding token 的 KL 达到 2971.958；正确实现完全屏蔽它们，错误实现把 20 个 2971.958 计入分子、把总 token 数从 58 放大到 78。

**手算核算（`prime_variable_mask`）。** 正确：$\mathcal{L}_{pg}=0.038303$、$\mathcal{L}_{kl}=0.003933$、总损失 $0.038460$。错误：$\mathcal{L}_{pg}=0.101541$、$\mathcal{L}_{kl}=762.043$、总损失 $0.101541+0.04\times762.043=30.583$。`compare_outputs` 报 `max_abs_diff=30.5448`（即 $30.5833-0.03846$）→ `NUMERICAL_FAIL`。`post_check` 还会把 padding 的 `logps/old/ref` 改成另一组垃圾值（`1.7 / -2.5 / 3.3`），若 loss 随之改变即判定 mask 未生效。真实 GRPO rollout 中 response 长度参差不齐（早停 EOS / 最大长度截断），padding 上的 logp 是模型从未生成位置的"垃圾值"，漏 mask 会让策略被这些伪 KL 带偏，且 padding 占比越高偏差越大。

**修复。** 用 mask 加权求和并除以 `token_count`：

```python
pg_loss = -(surrogate * mask).sum() / token_count
kl_loss = (kl_per_token * mask).sum() / token_count
```

### 5.3 Bug 复盘表

| 变体 | 根因 | 为什么常规输入能过 | 触发条件 | 被哪个 case / 断言抓到 | 修复方式 |
| --- | --- | --- | --- | --- | --- |
| `buggy_1` | 优势在全部 $B=P\cdot G$ 个回答上做全局 mean/std，而非 `[P,G]` 组内 | 各 prompt 奖励分布相同时全局统计量=组内统计量（normal/prime/all-equal/noncontig 均如此） | prompt 间奖励分布不同；或 $G=1$（组内 std=0 但全局 std>0） | `degenerate_group_size_one`：loss 为 $-0.158317$（参考 $0.000148$）；`old_shift` 保证 ratio 不同、优势不抵消 | reshape `[P,G]`，沿 `dim=1` 求 mean/std，再 reshape `[B,1]` |
| `buggy_2` | `pg_loss` / `kl_loss` 用 `.mean()`（分母 $B\cdot T$），未乘 `mask` | 等长回答（mask 全 1）时两种归约等价（normal/all-equal/G=1/noncontig 全部通过） | 变长回答存在 padding，且 padding 位置 logp 非零 | `prime_variable_mask`：loss 为 $30.583$（参考 $0.03846$）；`post_check` 的 padding 扰动不变性检查 | `(x * mask).sum() / mask.sum()`，分母用 `token_count` |

**各 case 上的捕获矩阵**（✓=与参考一致通过，✗=被数值比对/后置检查抓住）：

| case | `buggy_1` | `buggy_2` |
| --- | --- | --- |
| `normal_group_matched` | ✓ | ✓ |
| `prime_variable_mask` | ✓ | ✗ |
| `degenerate_all_equal_rewards` | ✓ | ✓ |
| `degenerate_group_size_one` | ✗ | ✓ |
| `noncontiguous_view` | ✓ | ✓ |

这张表说明：**没有哪一个单独用例能同时抓住两个 bug**；`degenerate_group_size_one` 是 `buggy_1` 的唯一克星，`prime_variable_mask` 是 `buggy_2` 的唯一克星——它们都是为各自缺陷"量身定做"的边界用例。

## 6. 面试防伪追问

### 追问 1（meta）：为什么 VLM 空间推理或数学强化学习中，GRPO 相比传统 PPO 能省掉将近一半显存？省掉的是哪个模型？

**省掉的是 Critic / Value 网络。** PPO 用 GAE 需要学习 $V_\phi(s)$ 来估 baseline 与优势，训练时必须同时持有 Actor、Critic、Reward、Reference 四套模型；GRPO 用"同 prompt 的 G 条回答的组内均值"作为 baseline，不再需要 Critic。省掉的不只是 Critic 的权重，还包括它的梯度、AdamW 一阶/二阶状态、以及 rollout 时每 token 一次额外 forward 的算力。

**数字核算（7B 模型，FP16 权重、训练状态按 10 B/参数）。**

| 项目 | 计算 | 显存 |
| --- | --- | --- |
| FP16 权重 | $6.7\times10^9\times2\text{ B}$ | 13.4 GB |
| 梯度（fp16） | $6.7\times10^9\times2\text{ B}$ | 13.4 GB |
| AdamW 一阶动量（fp32） | $6.7\times10^9\times4\text{ B}$ | 26.8 GB |
| AdamW 二阶动量（fp32） | $6.7\times10^9\times4\text{ B}$ | 26.8 GB |
| 一套"正在训练的模型" | 权重 + 梯度 + m + v | 80.4 GB |

- PPO：Actor 80.4 + Critic 80.4 + Ref 前向 13.4 ≈ **174.2 GB** → 单张 80 GB H100 放不下，至少 2～3 卡。
- GRPO：Actor 80.4 + Ref 前向 13.4 ≈ **93.8 GB**（配合 ZeRO/offload 可压进 1～2 卡）。
- 节省：$80.4/174.2\approx46.2\%$，即"将近一半"。

**【核算纠偏】** meta 的 roofline 写"+13.4 GB 梯度 + 26.8 GB AdamW 一阶/二阶动量 ≈ 53.6 GB"：其中 26.8 GB 是**单个**动量的量，一阶+二阶合计 53.6 GB；梯度+两动量合计应为 $13.4+53.6=67.0$ GB（加上 13.4 GB 权重才是 80.4 GB）。按表中拆分理解即可，不要被"26.8 已含两阶"误导。

### 追问 2（meta）：组内标准差归一化为什么要加 `1e-4`？和 PPO 的 GAE 优势相比，这种写法有什么偏差和风险？

**加 `1e-4` 的原因。** 奖励几乎全同（数学题全对/全错）时 $\operatorname{std}\to0$：不防除零，微小数值抖动会把优势放大到 $10^8$ 量级，策略被单个偶然差异带飞；加 $\epsilon$ 后 $\operatorname{std}\approx0$ 的组优势被压回 $O(1)$，同时对 $\operatorname{std}$ 正常（0.1～1）的组影响 $<0.1\%$。更严谨的实现（本题参考实现）再显式判 `std > 1e-6`，否则整组归零——此时该组没有任何相对信息可学。

**与 GAE 的偏差与风险。** (1) GAE 是带折扣的逐 token 优势，能区分"中间哪一步走错"；GRPO 的组内优势是**序列级常数**广播到每个 token，credit assignment 退化为"整条回答好/坏"，方差更低但时间分辨率更粗。(2) 组内 baseline 由同组样本估计，是**有偏**的；$G$ 越小偏差/方差越大，$G=2$ 时优势接近 $\pm1$，方差估计误差最大。实践中 $G$ 取 8～64，并在组内奖励完全一致时直接归零。

**数字核算。** 某组 $G=8$、奖励 `[1,1,1,1,1,1,1,0]`：

- 均值 $\bar r=0.875$；
- $\operatorname{std}=\sqrt{\frac{7\times0.125^2+0.875^2}{8}}=\sqrt{\frac{0.109375+0.765625}{8}}=\sqrt{0.109375}\approx0.330719$；
- 对的 7 个：$(0.125)/(0.330719+10^{-4})\approx0.37785$；错的 1 个：$(-0.875)/(0.330819)\approx-2.64495$；
- 组内和：$7\times0.37785-2.64495\approx0$（符合"均值为零"的构造）。

若 $G=2$、奖励 `[1,0]`：$\operatorname{std}=0.5$，优势 $=\pm0.5/(0.5+10^{-4})\approx\pm0.9998$，接近 $\pm1$，这就是"小 $G$ 时组内 baseline 波动大"的定量来源。

### 追问 3（meta 之外）：为什么 `response_mask` 的分母用 $\sum m_t$？它和 DeepSeekMath 原论文的"每条回答先平均再对 G 平均"有什么区别？

**本题契约**是 token 级加权平均：$\mathcal{L}=\frac{\sum_t m_t s_t}{\sum_t m_t}$，每个真实 token 等权，因此长回答贡献的总权重更大。**DeepSeekMath 原论文**的 GRPO 目标写的是 $\frac{1}{G}\sum_i\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\{\min(\dots)-\beta D_{KL}\}$：先对每条回答按长度取平均，再对 $G$ 条回答取平均，每条回答等权。两者在等长回答时等价，在变长回答时不等价：

- token 级加权：长回答的 token 多，对梯度的总贡献大；短回答可能被稀释。
- per-response 平均：长短回答各占 $1/G$ 权重，避免"长回答主导更新"；配合长度归一化还能减少长度偏置。

面试时主动指出这一差异是加分项：**实现前先确认契约用哪种归约**；若从论文迁移到工程，建议显式记录 loss 归约方式，因为它会改变有效学习率与长度偏置。本题的测试（`prime_variable_mask`）按契约断言 token 级平均，所以不能直接换成 per-response 平均。

### 追问 4（meta 之外）：`clamp(log_ratio, -20, 20)` 会不会改变 PPO clip 的语义？`old_logps`、`ref_logps`、`rewards`、`mask` 为什么都要 detach？

**clamp 的语义。** 对 $A>0$：当 `log_ratio > 20` 时 `ratio` 极大，`min` 本就选裁剪分支 $(1+\epsilon)A$，裁剪分支梯度为 0，所以 clamp 不改变结果；对 $A<0$：`log_ratio > 20` 时 `min` 选未裁剪分支 $rA$，未 clamp 时梯度会随 $r$ 增大，clamp 后 $r$ 变成常数 $e^{20}$、梯度被截断为 0。也就是说，clamp 在"$A<0$ 且策略概率比旧策略大约 $e^{20}\approx4.85\times10^8$ 倍"的病态区间里把梯度清零——这是用极端样本上的梯度精度换"绝不让 `exp` 溢出成 `inf`、再让 `inf*0` 产生 `NaN`"。正常训练中 `ratio` 在 $[0.8,1.2]$ 附近，clamp 完全不触发。KL 侧的 `clamp(reference - current, ±20)` 则是把单 token KL 上界限制在约 $e^{20}$，防止 policy 概率塌缩时 KL 项爆炸。

**为什么 detach。** `old_logps` 是采样时的行为策略，是 ratio 的固定分母；`ref_logps` 是冻结参考模型，是 KL 锚点；`rewards` 是环境/规则/RM 给出的标量，不对策略求导；`mask` 是数据布局信息，不是可学参数。梯度只应回到当前策略 `logps`。如果不 detach：轻则多算无用梯度、增加显存，重则把行为策略/参考模型/奖励也拖进优化（例如 `rewards` 若是可微 RM 输出，会被策略"钻空子"；`old_logps` 若被更新，ratio 恒为 1，PPO 失效）。测试里 `degenerate_*` 用例的 `requires_grad` 只加在 `logps` 上，反向梯度比对会检测叶子集合与数值是否正确。

**【核算纠偏】** meta roofline 的访存估算"3 个 float32 输入 + mask ≈ 13 B/token"按 $3\times4+1=13\text{ B}$（bool mask）理解成立，若 mask 用 fp32 则为 16 B；$524{,}288\times13\approx6.8\text{ MB}$、$3.35\text{ TB/s}$ 下约 $2.0\text{ µs}$ 无误。显存部分 meta 写"若 Critic 参与训练还要 +13.4 GB 梯度（fp16）+ 26.8 GB AdamW 一阶/二阶动量（fp32）≈ 53.6 GB"有歧义：26.8 GB 是**单个**动量的量，一阶+二阶合计 53.6 GB；梯度 + 两动量合计应为 $13.4+53.6=67.0\text{ GB}$（再加权重 13.4 GB 得 80.4 GB/训练模型，见追问 1 表）。按 174.2 GB vs 93.8 GB 计算，GRPO 节省约 46.2%。

## 7. 常见误区与边界清单

1. **全局归一化**：`rewards.mean()` / `rewards.std()` 作用在 `[B]` 上 → 跨 prompt 混合尺度，等分布 batch 完全看不出来。正确：`reshape(num_prompts, group_size)` 后沿 `dim=1` 统计，再 `reshape(B, 1)`。
2. **`torch.std` 默认 `unbiased=True`**：`group_size=1` 时返回 `NaN`；即使 `where` 可能把 NaN 分支替换掉，中间量已产生 NaN 并可能经其他路径传播。正确：显式 `unbiased=False`，并 `where(group_std > 1e-6, ..., 0)`。
3. **只靠 `+1e-4` 不归零**：奖励全同时优势应是 0；仅加 eps 会让浮点噪声变成 $O(1/\epsilon)$ 的伪优势。正确：显式归零（本题参考阈值 $10^{-6}$），eps 只作第二道保险。
4. **漏 `response_mask`**：`pg_loss=-surrogate.mean()`、`kl_loss=kl.mean()` 分母变成 $B\cdot T$，padding 垃圾值污染 loss 与梯度；等长 batch 完全正常，变长 batch 偏差巨大。正确：`(x*mask).sum()/mask.sum()`，并用 padding 扰动不变性做回归。
5. **`ratio` 方向写反**：`old - current` 会让 ratio 变成倒数，PPO 更新方向反向；应与 `exp(current - old)` 对照。正确：`log_ratio = current - old`。
6. **忘记 `exp` 溢出保护**：`log_ratio` 很大时 `exp` 得到 `inf`，若某 token 优势恰为 0，`inf * 0 = NaN` 污染整个 batch。正确：`clamp(log_ratio, -20, 20)` 后再 `exp`（注意它对 $A<0$ 极端情形的梯度影响，见追问 4）。
7. **KL 写成 `log_ratio**2` 或 `cur - ref` 等错误形式**：前者是 $k_2$（有偏），后者符号相反；参考公式是 `exp(ref - cur) - (ref - cur) - 1`，逐点非负、无偏。还要用 `expm1` 保持 $x\approx0$ 的精度。
8. **padding 不计入分母却计入分子，或反之**：必须统一用 `mask` 加权分子与 `mask.sum()` 作分母；全 0 mask 时返回 `current.sum()*0.0`（保留计算图），不要返回裸常量或 `0.0/0`。
9. **`warmup/梯度`陷阱：`old_logps`、`ref_logps`、`rewards`、`mask` 未 detach**：梯度只该回到 `logps`；否则会出现额外梯度、叶子集合不匹配或锚点漂移。
10. **`group_size` 与 reshape 校验缺失**：`B % G != 0` 时应报错；`G<=0` 应报错；`rewards` 长度与 `B` 不一致若被静默 reshape 会错位。正确：入口显式校验，并注意 `rewards` 行优先顺序与 `logps` 对齐。
11. **mask 归约口径混淆**：本题是 token 级平均（分母 $\sum m_t$），DeepSeekMath 是 per-response 平均再做 $G$ 平均；变长场景两者不等价，实现前要确认契约。

### 7.1 对应 meta `edge_cases` 的覆盖核对

| meta edge_case | 本讲义的落点与验收 |
| --- | --- |
| 组内奖励全相同（std=0）时优势安全归零、不产生 NaN | 2.1、2.6、4.2；`degenerate_all_equal_rewards` 断言 loss=0.005949；`test_all_equal_rewards_give_zero_advantage_and_kl_only_loss` |
| Schulman 一阶无偏非负 KL：`exp(ref-cur)-(ref-cur)-1` | 2.4 推导与无偏性证明、4.4；`test_schulman_kl_formula` |
| 优势必须在组内归一化，而非跨整个 batch 混合 | 2.1、5.1；`degenerate_group_size_one`；`test_advantage_is_normalized_within_group` |
| 变长 response 的 mask 逐 token 生效，padding 不污染梯度与分母 | 2.5、3.3、5.2；`prime_variable_mask` 数值比对 + padding 扰动检查；`test_response_mask_blocks_padding_pollution`、`test_gradients_only_on_valid_tokens` |
| ratio 超出 `[1-clip_eps, 1+clip_eps]` 时必须被 clip | 2.3、4.5；`test_ppo_ratio_clipping`（上界 1.2、下界 0.8 的解析值） |
| `group_size=1` 时组内 std=0（unbiased std 会 NaN），优势必须归零 | 2.1、2.6、4.2、5.1；`degenerate_group_size_one` 与 `test_group_size_one_std_zero_is_safe` |

## 8. 延伸与关联

**关联题目。**

- `T2-03`（DPO）：同样是"策略 vs 参考模型"的 KL 锚定；DPO 把偏好写成闭式 loss，GRPO 则在线采样并用 PPO clip + 显式 KL。对照两题的 `ref_logps`、`detach` 与 β 参数，能看清"离线偏好优化"与"在线 RL"的分工。
- `T2-05`（采样器）：GRPO 的 rollout 就是逐 token 采样；temperature/top-k/top-p 与可复现 generator 直接影响探索与训练稳定性。
- `T2-02`（LoRA）：RL 阶段常用 LoRA 降低训练显存；合并/不合并影响 rollout 与训练模型的参数同步方式。
- `T1-04`（KV Cache Decode）：决定 G 条回答的生成成本；`T3-01`（FlashAttention）与 `T3-02`（W8A8）分别优化长序列训练与推理，是 GRPO 大规模落地的算力基础。
- `T4-02`（Triton fused softmax）等 kernel 题：GRPO loss 的逐元素算子在 token 数极大时可融合以减少访存。

**推荐资料（真实存在）。**

- 论文：*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*（Shao et al., 2024，GRPO 提出）；*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*（DeepSeek-AI, 2025，GRPO 大规模应用）；*Proximal Policy Optimization Algorithms*（Schulman et al., 2017）；*High-Dimensional Continuous Control Using Generalized Advantage Estimation*（Schulman et al., 2016，GAE）。
- 博客/技术笔记：John Schulman, *Approximating KL Divergence*（2020，k1/k2/k3 估计器）。
- 框架源码：HuggingFace TRL 的 `GRPOTrainer`（`grpo_trainer.py` 中的 per-token loss 与 completion mask）；verl 的 `core_algos.py`（`compute_grpo_outcome_advantage`、`kl_penalty`）；OpenRLHF 的 GRPO/PPO 实现。

**下一题怎么学。** 建议接着看 `T2-05`（采样器）或 `T1-04`（KV Cache）：GRPO 的瓶颈在 rollout 而不是 loss，理解采样与 decode 才能理解"为什么 loss 要写成这么省访存的逐元素形式"。若想继续 RL 方向，可对比 `T2-03` 与 `T2-04` 的 KL/β 设计，再动手把本题的 `compute_grpo_loss` 默写一遍，并亲手构造一个变长 mask 用例验证 padding 无关性。

## 9. 自测题

**题 1（数值核算）** 某个 prompt 采样 $G=8$ 条回答，奖励为 `[1,1,1,1,1,1,1,0]`。求组内均值、总体标准差、每条回答的优势，并验证优势之和为 0。若 $G=2$、奖励 `[1,0]`，优势是多少？

**题 2（找错）** 下面这段优势计算错在哪里？为什么它在 `normal_group_matched`、`prime_variable_mask`、`degenerate_all_equal_rewards`、`noncontiguous_view` 上都能通过，却只在 `degenerate_group_size_one` 上失败？测试为什么给 `G=1` 用例设置 `old_shift=[0.7, 0.0, -0.7]`？

```python
reward_flat = rewards.reshape(-1)
global_mean = reward_flat.mean()
global_std = reward_flat.std(unbiased=False)
advantage = (reward_flat - global_mean) / (global_std + 1e-4)
advantage = torch.where(global_std > 1e-6, advantage, torch.zeros_like(advantage))
advantage = advantage.reshape(batch_size, 1)
```

**题 3（数值核算 + 边界）** `prime_variable_mask`：$B=6$、$T=13$、长度 `[13,9,13,7,11,5]`、`logps=-4`、`old=0`、`ref=4` 仅用于 padding。计算：mask 总数与 padding 数；单个 padding token 的 KL；正确的 masked KL 与漏 mask 的 KL；并解释漏 mask 的总损失为何约为 30.58。

**题 4（数值核算）** `degenerate_group_size_one`：`rewards=[1.0, 0.5, 0.3]`、`old_shift=[0.7, 0.0, -0.7]`、`clip_eps=0.2`。求全局均值/标准差、全局优势、ratio、裁剪后逐行 surrogate 与 $\mathcal{L}_{pg}$，并说明它为什么与参考 loss（0.000148）差 0.158465。

**题 5（设计）** 组内奖励全为 1.0 且 `old_logps = logps`、`ref_logps = logps + 0.5` 时，loss 等于多少？为什么全 0 mask 时参考实现返回 `current.sum() * 0.0` 而不是 `torch.tensor(0.0)`？

<details>
<summary>参考答案（点击展开）</summary>

**题 1**

- $G=8$、奖励 `[1,1,1,1,1,1,1,0]`：均值 $\bar r=7/8=0.875$；总体方差 $=\frac{7\times0.125^2+0.875^2}{8}=\frac{0.109375+0.765625}{8}=0.109375$；$\operatorname{std}=\sqrt{0.109375}\approx0.330719$。
- 优势：7 个正确回答 $A=0.125/(0.330719+10^{-4})\approx0.37785$；1 个错误回答 $A=-0.875/0.330819\approx-2.64495$；和 $=7\times0.37785-2.64495\approx0$。
- $G=2$、`[1,0]`：均值 0.5，总体 std 0.5，优势 $=\pm0.5/(0.5+10^{-4})\approx\pm0.999800$。

**题 2**

- 错在**跨整个 batch 做全局归一化**，而不是先 `reshape(num_prompts, group_size)` 再在 `dim=1` 求 mean/std。GRPO 的优势语义是"组内相对"，全局统计量会把不同 prompt 的奖励尺度混在一起。
- 通过原因：这四个用例中每个 prompt 的组内奖励分布完全相同（`[1,0,1,0]`、`[1,0,2]`、全 1、`[1,0]`），全局 mean/std 恰好等于组内 mean/std，所以 `buggy_1` 与参考逐位一致（实测 `max_abs_diff=0`）。
- 失败原因：`G=1` 时正确优势必为 0（组内 std=0），而全局 std $=0.294392>0$，得到非零优势 `[1.3583, -0.3396, -1.0187]`。
- `old_shift` 的作用：`old_logps = logps - shift` ⇒ `ratio = exp(shift) = [2.01375, 1.0, 0.496585]`。若没有 `old_shift`（ratio 全为 1），$\mathcal{L}_{pg}=-\frac{1}{3}\sum A_i$，而全局优势之和为 0，政策梯度项会恰好抵消为 0，缺陷只剩 KL 项、可能被容差掩盖。`old_shift` 让不同行权重不同，非零优势不再抵消，损失变为 $-0.158317$。

**题 3**

- mask 总数 $=13+9+13+7+11+5=58$；$B\cdot T=6\times13=78$；padding $=78-58=20$。
- padding 单 token KL：$x=\text{ref}-\text{cur}=4-(-4)=8$；$\mathrm{KL}=e^8-8-1=\operatorname{expm1}(8)-8=2980.958-8=2971.958$。
- 正确（mask 后）：$\mathcal{L}_{kl}=0.003933$、$\mathcal{L}_{pg}=0.038303$，总损失 $=0.038303+0.04\times0.003933=0.038460$。
- 漏 mask：$\mathcal{L}_{kl}=762.043$、$\mathcal{L}_{pg}=0.101541$，总损失 $=0.101541+0.04\times762.043=30.583$。其中 padding 的 KL 总和为 $20\times2971.958=59{,}439.16$，除以 $B\cdot T=78$ 得约 $762$，再乘 0.04 已有约 30.48，是偏差的绝对主因。

**题 4**

- 全局均值 $=(1.0+0.5+0.3)/3=0.6$；全局标准差 $\sqrt{((0.4)^2+(0.1)^2+(-0.3)^2)/3}=\sqrt{0.26/3}=\sqrt{0.086667}\approx0.294392$。
- 全局优势 $=[0.4, -0.1, -0.3]/(0.294392+10^{-4})\approx[1.3583,\;-0.3396,\;-1.0187]$。
- `ratio = exp(shift) = [e^{0.7}, 1, e^{-0.7}] = [2.01375, 1.0, 0.496585]`；裁剪到 $[0.8, 1.2]$ 得 `[1.2, 1.0, 0.8]`。
- 逐行 surrogate 取 min：第 0 行 $\min(2.01375\times1.3583,\;1.2\times1.3583)=1.62993$（选裁剪）；第 1 行 $-0.33957$；第 2 行 $\min(0.496585\times(-1.0187),\;0.8\times(-1.0187))=-0.81496$（因为 $A<0$，取更负的裁剪值）。
- $\mathcal{L}_{pg}=-(1.62993-0.33957-0.81496)/3=-0.47540/3=-0.158465$；加 KL 项 $+0.000148$ 得 $-0.158317$。
- 参考 loss $=+0.000148$（优势全 0，只剩 KL），两者差 $0.158317-0.000148=0.158465$，正好等于错误政策项的大小。

**题 5**

- 奖励全 1 ⇒ 组内 std=0 ⇒ 优势 $A=0$ ⇒ 政策梯度项为 0（`old_logps=logps` 时 ratio 也恒为 1）。`ref_logps = logps + 0.5` ⇒ $x=0.5$；$\mathrm{KL}_t=e^{0.5}-0.5-1=1.648721-1.5=0.148721$。全 1 mask 下 $\mathcal{L}=0.04\times0.148721=0.005949$（实测参考 loss `0.005949`）。
- 全 0 mask 时 `token_count=0`，若直接 `pg_loss = 0/token_count` 会 `0/0=NaN`。参考实现返回 `current.sum() * 0.0`：数值为 0.0，但 `current.sum()` 仍是 `logps` 的函数，因此 `loss.requires_grad` 为 True，门禁的"loss 与 logps 计算图相连"检查通过；若返回 `torch.tensor(0.0)`，`requires_grad` 为 False，会被判 `GRAD_FAIL`（或真实训练中 `loss.backward()` 报 "does not require grad"）。

</details>
