# T2-03 · Direct Preference Optimization (DPO) 偏好对齐 Loss 与隐式奖励计算 · 教学讲义

> 难度 Medium ｜ 限时 25 min ｜ 标签：dpo / rlhf / preference-optimization / logsigmoid / numerical-stability / implicit-reward ｜ 场景：对齐阶段拿到成对 chosen/rejected 序列的对数概率，直接优化策略并输出隐式奖励，替代"显式 Reward Model + PPO"。

> 阅读建议：先自己写出 `compute_dpo_loss` 的数学式与三行核心代码，再对照本讲义；重点检查你的**符号方向**与**数值稳定写法**。

## 0. 学习目标

学完本讲义后，你应当能够独立做到：

1. 从 RLHF 目标与 Bradley-Terry 模型推导出 DPO loss，写出隐式奖励 $r(x,y)=\beta\big(\log\pi_\theta(y\mid x)-\log\pi_{\text{ref}}(y\mid x)\big)$，并说明 $Z(x)$ 为何消掉。
2. 写出 DPO loss 对 policy 对数概率的梯度，解释"方向为 policy − ref"、为什么写反会让模型朝劣化回答优化，以及 $\beta$ 的定量作用。
3. 用 `F.logsigmoid`（或等价的 `softplus`）实现数值稳定版本，说明手写 `-log(sigmoid(x))` 在 $x<-88.72$ 时如何下溢成 `Inf` 并把梯度变成 `NaN`。
4. 处理 `ref_logps` 的 `detach`、三元组返回、非连续输入、极端 margin、policy 与 ref 完全相等（tie）等边界，并能为每个边界写出断言。

## 1. 题目在考什么

**考点定位。** DPO 的代码短到只有几行逐元素算子，但它是"看起来简单、写错很难发现"的典型：符号写反、手写 log-sigmoid、忘记 detach、返回结构不对，都能通过普通 smoke test，却在真实训练里造成灾难。面试官爱问 DPO，因为它同时考四样东西：偏好对齐的数学（BT 模型 + KL 正则）、数值稳定性（softplus/logsigmoid）、计算图隔离（哪些张量该参与梯度）、以及工程契约（返回 loss 与 rewards、支持非连续输入、0-dim float32）。

**与真实系统的对应。** 在 TRL 的 `DPOTrainer` 中，每个 step 会分别用 policy 与 reference 模型计算 `chosen_logps` / `rejected_logps`（参考模型前向在 `no_grad` 下运行），随后调用形如 `dpo_loss` 的函数得到 loss、chosen/rejected rewards 与 `reward_accuracy = (chosen_rewards > rejected_rewards).float().mean()`；OpenRLHF、LLaMA-Factory 等框架的 DPO 实现也遵循同一公式。本题只要求实现"给定四个 logps 向量"的 loss 与隐式奖励部分，**不包含**策略/参考模型的前向、token 级 logp 汇总与长度归一化——那是真实训练框架的另一半工作量。

**在 24 题体系中的位置。** 前置题：`T2-01`（多轮 SFT 的 shift-logits 交叉熵与手写 LogSumExp，DPO 的 logp 正是由 token 级 log-softmax 汇总而来）、`T1-07`（CLIP InfoNCE，同样是"成对/成组 log 概率 + 稳定 log-sigmoid/softmax"结构）。后续/关联题：`T2-04`（GRPO，把偏好对换成组内奖励，并显式加入 KL 惩罚）、`T2-05`（采样器，负责生成 DPO 训练/评测所需的回答）、`T1-04`（KV Cache 推理，决定 logp 的计算成本）。`T2-03` 与 `T2-04` 构成"偏好对齐 → 在线 RL"的连续学习路径。

## 2. 数学推导

### 2.1 从 RLHF 到 DPO

RLHF 的目标是最大化期望奖励同时约束策略不要偏离参考模型太远：

$$\max_{\pi_\theta}\;\mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi_\theta(\cdot\mid x)}\big[r(x,y)\big]-\beta\,\mathrm{KL}\big(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\big).$$

对每个 $x$ 单独优化，可用拉格朗日乘子得到闭式最优解：

$$\pi^*(y\mid x)=\frac{1}{Z(x)}\,\pi_{\text{ref}}(y\mid x)\exp\!\left(\frac{r(x,y)}{\beta}\right),\qquad Z(x)=\sum_{y}\pi_{\text{ref}}(y\mid x)\exp\!\left(\frac{r(x,y)}{\beta}\right).$$

反解奖励：

$$r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\text{ref}}(y\mid x)}+\beta\log Z(x).$$

Bradley-Terry 模型假设人类偏好概率只取决于奖励差：

$$P(y_w\succ y_l\mid x)=\sigma\big(r(x,y_w)-r(x,y_l)\big).$$

把反解式代入，$\beta\log Z(x)$ 在两两相减时**恰好抵消**（它只依赖 $x$，与 $y$ 无关）：

$$P(y_w\succ y_l\mid x)=\sigma\!\left(\beta\Big[\log\frac{\pi^*(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}-\log\frac{\pi^*(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\Big]\right).$$

用 $\pi_\theta$ 替换 $\pi^*$，最大化偏好对数似然等价于最小化

$$\mathcal{L}_{\text{DPO}}=-\mathbb{E}_{(x,y_w,y_l)}\Big[\log\sigma\big(\beta(\Delta_w-\Delta_l)\big)\Big],$$

其中

$$\Delta_w=\log\pi_\theta(y_w\mid x)-\log\pi_{\text{ref}}(y_w\mid x),\qquad \Delta_l=\log\pi_\theta(y_l\mid x)-\log\pi_{\text{ref}}(y_l\mid x).$$

**隐式奖励**就是 $r_w=\beta\Delta_w$、$r_l=\beta\Delta_l$。注意 $\beta(\Delta_w-\Delta_l)=r_w-r_l$，所以 loss 也可写成

$$\mathcal{L}=\operatorname{mean}\big[-\log\sigma(r_w-r_l)\big].$$

### 2.2 数值稳定：为什么必须用 `logsigmoid`

记 $x=\beta(\Delta_w-\Delta_l)$。手写写法是

$$-\log\sigma(x)=-\log\frac{1}{1+e^{-x}}.$$

在 fp32 中，$e^{-x}$ 当 $-x>\ln(\text{FLT\_MAX})\approx 88.72$ 时溢出为 `inf`，于是 $\sigma(x)=1/(1+\text{inf})=0$，紧接着 $\log(0)=-\infty$，loss 变成 $+\infty$。反向更糟：$\frac{d}{dx}[-\log\sigma(x)]=-\frac{1}{\sigma(x)}\sigma(x)(1-\sigma(x))$，实现上是 $(-1/\sigma)\cdot\sigma(1-\sigma)$，当 $\sigma=0$ 时是 $(-1/0)\cdot 0$，得到 `NaN`，一个样本就能污染整个 batch 的均值和 Adam 动量。

稳定写法利用恒等式

$$-\log\sigma(x)=\log(1+e^{-x})=\operatorname{softplus}(-x)=\begin{cases}\log(1+e^{-x}), & x\ge 0,\\ -x+\log(1+e^{x}), & x<0.\end{cases}$$

当 $x\to-\infty$ 时它趋于 $-x$，线性增长且**有限**；PyTorch 的 `F.logsigmoid(x)` 正是按这个分支实现的（`log(sigmoid(x))` 的稳定版本），$x=-200$ 时返回 $-200$，取负得 $200$。

### 2.3 梯度与符号方向

对单个偏好对，令 $x=\beta(\Delta_w-\Delta_l)$：

$$\frac{\partial\mathcal{L}}{\partial \Delta_w}=-\beta\,\sigma(-x),\qquad \frac{\partial\mathcal{L}}{\partial \Delta_l}=+\beta\,\sigma(-x).$$

由于 $\sigma(-x)\in(0,1)$ 恒正：梯度下降会**增大** $\Delta_w$、**减小** $\Delta_l$，也就是提高 chosen 相对参考模型的对数概率、压低 rejected 的相对对数概率。若把方向写反成 $\Delta=\log\pi_{\text{ref}}-\log\pi_\theta$，梯度符号整体翻转，模型会提高 rejected、压低 chosen——loss 数值可能只差一点、形状 dtype 全合法，但偏好准确率会从 50% 一路跌向 0%。

对 batch 求平均时再除以 $N$：$\partial\mathcal{L}/\partial\Delta_w=-\beta\sigma(-x)/N$。这解释了"$\beta$ 与 batch size 如何共同决定有效步长"：$\beta$ 既出现在 sigmoid 参数里，也作为整体乘子出现在梯度中。

### 2.4 手算数字例子

取 $\beta=0.1$，计算不同 margin 下的 loss 与梯度权重 $\sigma(-x)$（其中 $x=\beta\cdot\text{margin}$）：

| margin（nats） | $\beta$ | $x=\beta\cdot\text{margin}$ | loss $=-\log\sigma(x)$ | 梯度权重 $\sigma(-x)$ |
| --- | --- | --- | --- | --- |
| 0 | 0.1 | 0 | 0.693147（=ln2） | 0.500000 |
| 5 | 0.1 | 0.5 | 0.474077 | 0.377541 |
| 5 | 1.0 | 5.0 | 0.006715 | 0.006693 |
| 5 | 0.01 | 0.05 | 0.668460 | 0.487503 |
| 20 | 0.1 | 2.0 | 0.126928 | 0.119203 |
| −2000 | 0.1 | −200.0 | 200.000000 | 1.000000 |

这张表可以手工验证全部结论：margin=0 时 loss 恒为 ln2（DPO 随机初始化起点）；margin 越大 loss 越小；$\beta=1.0$ 时 $x=5$ 已进入饱和区，梯度权重只有 $0.0067$；$x=-200$ 时 $-\log\sigma(x)=200$ 仍有限，而手写 `-log(sigmoid(-200))` 会得到 `inf`。

**【核算纠偏】** meta 的 `defense_qa` 里写了"$\beta=0.01\to x=0.05$，loss $=0.699$"，按公式 $\log(1+e^{-0.05})=0.668460$，不是 0.699；同时"$\beta$ 每放大 10 倍，有效梯度权重下降约 10 倍"只在饱和区近似成立：$x=0.05$ 时权重 $0.4875$，$x=0.5$ 时 $0.3775$，$x=5$ 时 $0.0067$。准确说法是：$x\gg1$ 时 $\sigma(-x)\approx e^{-x}$ 指数衰减，而在 $x\ll1$ 的线性区 $\sigma(-x)\approx 0.5-x/4$，变化很平缓。本讲义以重算值为准。

另一个可核对的构造：`degenerate_extreme_margin` 用例中 $N=6$，前 3 对 margin 为 $-2000$、后 3 对为 $+2000$、$\beta=0.1$，因此

$$\mathcal{L}=\frac{3\times 200 + 3\times 0}{6}=100.0.$$

### 2.5 tie 与对称性

当 policy 与 ref 完全相同（$\Delta_w=\Delta_l=0$）时，$x=0$，$\mathcal{L}=\ln 2\approx0.693147$，两个 reward 均为 0。注意这个用例**无法区分符号方向**：无论写成 policy−ref 还是 ref−policy，tie 下都等于 0；同理极端用例的 loss 也恰好对称（$\pm200$ 成对时均值都是 100）。因此"方向"必须靠非对称数据（normal/prime/noncontiguous）与 rewards 的符号来验证，见第 5 节。

## 3. 维度推演

### 3.1 输入输出契约

| 名称 | shape | dtype | 语义 |
| --- | --- | --- | --- |
| `policy_chosen_logps` | `[N]` 或 `[B, ...]`，四个输入 shape 必须一致 | float32（低精度内部提升） | $\log\pi_\theta(y_w\mid x)$，序列对数概率之和 |
| `policy_rejected_logps` | 同上 | float32 | $\log\pi_\theta(y_l\mid x)$ |
| `ref_chosen_logps` | 同上 | float32 | $\log\pi_{\text{ref}}(y_w\mid x)$，必须 detach |
| `ref_rejected_logps` | 同上 | float32 | $\log\pi_{\text{ref}}(y_l\mid x)$，必须 detach |
| `beta` | Python float，默认 0.1 | float | KL 约束强度 |
| `loss` | `()` 标量 0-dim | float32 | batch 平均后的偏好 loss |
| `chosen_rewards` | 与输入完全一致 | float32 | $\beta(\log\pi_\theta(y_w)-\log\pi_{\text{ref}}(y_w))$，保留对 policy 的梯度 |
| `rejected_rewards` | 与输入完全一致 | float32 | $\beta(\log\pi_\theta(y_l)-\log\pi_{\text{ref}}(y_l))$，保留对 policy 的梯度 |

### 3.2 中间张量

| 中间量 | shape | 说明 |
| --- | --- | --- |
| `chosen_log_ratio` | 与输入相同（通常 `[N]`） | policy − ref，fp32 |
| `rejected_log_ratio` | 同上 | policy − ref，fp32 |
| `margin` | 同上 | chosen_log_ratio − rejected_log_ratio |
| `beta * margin` | 同上 | 送进 logsigmoid 的 $x$ |
| `-logsigmoid(beta*margin)` | 同上 | 逐元素 loss |
| `loss` | `()` | 对全部元素取 `.mean()` 归约得到 |
| `chosen_rewards` / `rejected_rewards` | 与输入相同 | `beta * log_ratio`，保留计算图 |

测试里四个输入都是 1-D：`normal_mixed_margin` $N=8$、`prime_shape` $N=37$、`degenerate_extreme_margin` $N=6$、`degenerate_zero_margin` $N=5$、`noncontiguous_slice` $N=13$。因为公式全是逐元素 + 全局 mean，任何四个相同 shape 的输入都能工作，输出 rewards 保持该 shape。

### 3.3 常规 shape 与质数 shape

以 `normal_mixed_margin`（$N=8$）为例：$N$ 不是 2 的幂也不影响逐元素算子；`prime_shape` 用 $N=37$ 专门验证"不能假设 batch 能整除/对齐"。`noncontiguous_slice` 的四个输入来自长度 26 的一维张量做 `[::2]` 切片，结果 shape `[13]`、stride 为 2，`is_contiguous()` 为 False。

### 3.4 非连续输入会发生什么

- `.detach()` 返回与源张量共享存储的 view，不改变 stride；`.to(torch.float32)` 对已是 fp32 的非连续张量是 no-op；`-`、`*`、`F.logsigmoid`、`.mean()` 都是逐元素/归约算子，天然支持非连续布局，**不需要** `.contiguous()`。
- 真正会出问题的是把非连续张量交给要求连续布局的操作，例如对 transpose 后的二维张量调用 `.view(-1)`。本题是 1-D slice，直接算即可。
- 反向传播：`policy_*` 是 `requires_grad=True` 的叶子，`ref_*` 经过 `detach` 后不进入计算图；梯度在非连续输入上同样正确回传。测试 `test_noncontiguous_slice_inputs_match_contiguous` 断言非连续与连续输入的三元组输出在 `1e-6` 内一致。

## 4. 参考实现逐段精讲

### 4.1 形状校验

```python
if policy_chosen_logps.shape != policy_rejected_logps.shape:
    raise ValueError("policy_chosen_logps / policy_rejected_logps shapes must match")
if ref_chosen_logps.shape != ref_rejected_logps.shape:
    raise ValueError("ref_chosen_logps / ref_rejected_logps shapes must match")
if policy_chosen_logps.shape != ref_chosen_logps.shape:
    raise ValueError("policy / reference logps shapes must match")
```

三条校验两两组合即可保证四者同形（`policy_chosen == policy_rejected`、`ref_chosen == ref_rejected`、`policy_chosen == ref_chosen`）。把错误提前显示为清晰信息，比让广播悄悄算出错误结果好得多——四张量形状不匹配时，PyTorch 广播可能"能跑"，那才是最危险的。

### 4.2 隐式奖励与方向

```python
chosen_log_ratio = policy_chosen_logps.to(torch.float32) - ref_chosen_logps.detach().to(torch.float32)
rejected_log_ratio = policy_rejected_logps.to(torch.float32) - ref_rejected_logps.detach().to(torch.float32)
chosen_rewards = float(beta) * chosen_log_ratio
rejected_rewards = float(beta) * rejected_log_ratio
```

- **方向**：`policy - ref`。因为 $\Delta=\log\pi_\theta-\log\pi_{\text{ref}}$，正的大 $\Delta$ 表示当前策略比参考模型更偏好该回答；$r=\beta\Delta$ 是"相对参考模型的改进量"。
- **fp32 提升**：先 `.to(torch.float32)` 再相减/相乘，低精度输入（如 fp16 序列 logp）不会在差分时丢精度；如果 `policy_*` 是低精度叶子，`.to(float32)` 是可微的 cast，梯度会以 fp32 计算后再 cast 回原 dtype。
- **`detach`**：参考模型是冻结锚点，不能接收梯度。即使调用方传入的 `ref_*` 带 `requires_grad=True`（测试 `test_ref_logps_do_not_receive_gradients` 正是这样构造的），`detach()` 也保证 `ref_*.grad is None`。
- **rewards 保留计算图**：`chosen_rewards` / `rejected_rewards` 直接从 policy 的计算图派生，因此既可用于日志/准确率统计（真实训练里会用 `.detach()` 再记录），也可参与反向（测试里对 `loss + chosen_rewards.sum() + rejected_rewards.sum()` 一起 backward 也工作）。不要为了"日志用"把返回的 rewards 提前 detach，否则违反本题契约。

### 4.3 margin 与 loss

```python
margin = chosen_log_ratio - rejected_log_ratio
loss = -F.logsigmoid(float(beta) * margin).mean()
return loss, chosen_rewards, rejected_rewards
```

- `margin = Δ_w − Δ_l = (policy_w − ref_w) − (policy_l − ref_l)`。注意它**不是** $\log\pi_\theta(y_w)-\log\pi_\theta(y_l)$，而是"相对参考的差值"；参考项在这里至关重要。
- `loss = mean(-logsigmoid(β·margin))`：0-dim float32；`F.logsigmoid` 内部走 `log1p(exp(-x))` 的稳定分支。
- 返回顺序严格为 `(loss, chosen_rewards, rejected_rewards)`，`post_check` 对此做硬性检查。
- 等价形式：`F.softplus(-float(beta) * margin).mean()` 与上式在数学上相同，`F.logsigmoid` 只是把 `softplus(-x)` 的符号反过来写；两者都数值稳定，但若用 `F.softplus(-x)` 要注意别把负号写错。

### 4.4 不变量与检查点

1. **方向**：`chosen_rewards - rejected_rewards == beta * margin`，且当 chosen 明显更好（margin 全正）时 `loss < ln2`、`chosen_reward > rejected_reward` 逐元素成立。
2. **tie**：policy 与 ref 逐元素相等 ⇒ margin=0 ⇒ `loss == ln2`（fp32 为 `0.6931472`，与真值差 $<2\times10^{-7}$）、rewards 全 0。
3. **极端**：$\beta\cdot\text{margin}=-200$ ⇒ loss $=200.000$（有限），且随负 margin 增大呈线性（$-\log\sigma(x)\approx -x$）。
4. **梯度隔离**：ref 侧无梯度（`grad is None`）；policy 侧有梯度且有限；loss 对 policy 保留 `requires_grad`。
5. **函数形式**：三元组、0-dim float32、rewards 与输入同形同 dtype、有限。
6. **数值阈值**：fp32 下 `sigmoid` 在 $x<-88.7228$ 精确下溢为 0；稳定实现对 $x=-200$ 返回 200，不产生任何 inf/nan。

### 4.5 测试套件如何覆盖

| case | 构造 | 验证重点 |
| --- | --- | --- |
| `normal_mixed_margin` | $N=8$，四个随机 1-D；policy 需梯度 | 方向、loss/rewards 数值、反向梯度 |
| `prime_shape` | $N=37$ 随机 | 质数 batch 下的同一组性质 |
| `degenerate_extreme_margin` | $N=6$：前 3 对 margin $=-2000$，后 3 对 $+2000$；ref 全 0；`atol=1e-4` | `logsigmoid` 稳定性；loss=100.0；rewards 为 $\pm200$ |
| `degenerate_zero_margin` | $N=5$，policy 与 ref 逐元素相同 | loss=ln2、rewards=0 |
| `noncontiguous_slice` | 四输入为 `[::2]` 切片（stride=2） | 非连续输入正确性 |

`post_check` 在比较之后再检查：返回的是长度 3 的 tuple/list；loss 是 0-dim float32 且有限；rewards 的 dtype 为 float32、有限、且逐元素等于 $\beta(\text{policy}-\text{ref})$（容差 `1e-6`）；若 margins 全正则 loss 必须小于 ln2，全负则大于 ln2，全零则等于 ln2；当 policy 输入 `requires_grad` 时 loss 必须保留计算图。

pytest 里另有两个独立 oracle：`_stable_neg_logsigmoid(x)` 用纯 Python 的 `log1p(exp(...))` 分支对照 `test_loss_and_rewards_match_manual_math`；`test_ref_logps_do_not_receive_gradients` 把四个输入都设为 `requires_grad=True`，backward 后断言 ref 的 `.grad is None`。

## 5. 静默 Bug 复盘

### 5.1 变体 1：手写 `-log(sigmoid(x))`

**根因。** `loss = -torch.log(torch.sigmoid(float(beta) * margin)).mean()`。当 $\beta\cdot\text{margin}$ 非常负时，`sigmoid` 下溢为 0，`log(0) = -inf`，loss 变成 `+inf`。

**为什么静默。** 在常规 margin（$|x|\lesssim 80$）上，`-log(sigmoid(x))` 与 `-logsigmoid(x)` 逐位一致：实测 `normal_mixed_margin`、`prime_shape`、`degenerate_zero_margin`、`noncontiguous_slice` 四个用例上 `buggy_1` 与参考的 `max_abs_diff` 全部为 **0**。只有困难负样本 / 训练后期 margin 被拉开时才会爆炸——而真实 DPO 训练中，rejected 比 chosen 低 2000 nats 并不罕见（尤其在模型已经很强、偏好对区分度很大时）。更糟的是，单个 `Inf` 经 `.mean()` 会把整个 batch 的 loss 变成 `Inf`，反向得到 `NaN` 梯度，污染 Adam 一阶/二阶动量，之后参数全变 `NaN`。

**数字核算。** fp32 的 `sigmoid` 下溢阈值是 $x<-\ln(\text{FLT\_MAX})=-88.7228$：

- $x=-88.0$：`sigmoid(-88)=6.05e-39`，`-log(...)=88.0`，与稳定值一致（仍正常）；
- $x=-89.0$：`sigmoid(-89)=0.0`，手写得 `inf`，稳定值得 `89.000`；
- $x=-200.0$：手写得 `inf`，稳定值得 `200.000`；并且实测反向：`policy_chosen.grad = nan`、`policy_rejected.grad = nan`。

**被哪个 case 抓到。** `degenerate_extreme_margin`：参考 loss 为 100.0，`buggy_1` 返回 `tensor(inf)`，`compare_outputs` 直接以 non-finite 判 `NUMERICAL_FAIL`；`post_check` 的有限性检查同样会拦。pytest 的 `test_extreme_negative_margin_is_finite_and_linear` 断言 `torch.isfinite(loss)` 且 loss 约等于 200。

**修复。** 一行替换：

```python
loss = -F.logsigmoid(float(beta) * margin).mean()
```

### 5.2 变体 2：对数比方向写反（ref − policy）

**根因。** `chosen_log_ratio = ref_chosen_logps - policy_chosen_logps`（rejected 同理）。隐式奖励整体取反：$r'=-r$，margin 变成 $-(\Delta_w-\Delta_l)$，loss 变成"惩罚 chosen、奖励 rejected"。

**为什么静默。** 形状、dtype、有限性全部合法；常规数值检查只会看到 loss 与基准略有不同。更隐蔽的是两个特殊用例：

- `degenerate_zero_margin`：policy == ref，$\Delta=0$，反向后还是 0，loss 仍是 ln2，rewards 仍是 0——**完全通过**。
- `degenerate_extreme_margin`：前 3 对 margin=-2000、后 3 对 +2000，正负对称，loss 都是 100.0，**loss 数值完全相同**；只有 rewards 的符号翻转（参考为 $[-200,-200,-200,0,0,0]$，`buggy_2` 为 $[200,200,200,0,0,0]$，最大差 400），被 rewards 断言抓住。

在非对称用例上它就没那么幸运了（实测）：

| case | 参考 loss | `buggy_2` loss | 说明 |
| --- | --- | --- | --- |
| `normal_mixed_margin` | 0.675211 | 0.712939 | 偏差 0.037728 |
| `prime_shape` | 0.691713 | 0.697296 | 偏差 0.005583 |
| `noncontiguous_slice` | 0.674149 | 0.714196 | 偏差 0.040046 |
| `degenerate_extreme_margin` | 100.0 | 100.0 | loss 相同，rewards 差 400 |
| `degenerate_zero_margin` | 0.693147 | 0.693147 | 完全通过 |

**被哪个 case 抓到。** `normal_mixed_margin`、`prime_shape`、`noncontiguous_slice` 的前向数值比对首先失败；`post_check` 的 rewards 公式检查（`chosen_rewards == beta*(policy-ref)`）与方向单调性检查（margin 全正时 loss 必须小于 ln2）也能独立抓住；`degenerate_extreme_margin` 则靠 rewards 符号抓住。训练层面的症状是：`chosen_reward < rejected_reward`，偏好准确率从约 50% 一路跌向 0%。

**修复。** 交换减数与被减数：

```python
chosen_log_ratio = policy_chosen_logps.to(torch.float32) - ref_chosen_logps.detach().to(torch.float32)
```

### 5.3 Bug 复盘表

| 变体 | 根因 | 为什么常规输入能过 | 触发条件 | 被哪个 case / 断言抓到 | 修复方式 |
| --- | --- | --- | --- | --- | --- |
| `buggy_1` | `-log(sigmoid(x))` 数值不稳定 | $\lvert x\rvert\lesssim 80$ 时与 `-logsigmoid` 逐位一致 | $x=\beta\cdot\text{margin}<-88.72$（极端负 margin） | `degenerate_extreme_margin`：loss 非有限；pytest `test_extreme_negative_margin_is_finite_and_linear` | 改用 `-F.logsigmoid(x)` 或 `F.softplus(-x)` |
| `buggy_2` | $\Delta=\log\pi_{\text{ref}}-\log\pi_\theta$，符号写反 | tie 用例（policy==ref）下两者都是 0；极端对称用例 loss 相同 | 任意非对称偏好对 | `normal_mixed_margin` / `prime_shape` / `noncontiguous_slice` 数值不符；`post_check` 的 rewards 符号与单调性；extreme 的 rewards 差 400 | 改为 `policy - ref` |

**启示**：这个测试矩阵是最小充分集——tie 抓不了符号、extreme 的 loss 抓不了符号、常规 margin 抓不了下溢。设计测试时要有意识地让每个断言只对某个性质敏感。

## 6. 面试防伪追问

### 追问 1（meta）：DPO 训练中经常观察到 chosen 和 rejected 的对数概率同时下降（只是 rejected 降得更快），原因是什么？工程上如何缓解？

**根因。** DPO 的目标只约束**差值** $\Delta_w-\Delta_l$，并不约束两条回答各自的绝对对数概率。从梯度看

$$\nabla_\theta\mathcal{L}\propto-\beta\,\sigma(-\beta m)\big(\nabla_\theta\log\pi_\theta(y_w)-\nabla_\theta\log\pi_\theta(y_l)\big),$$

优化方向是拉大 margin；但语言模型的 softmax 是全局耦合的，提高某些回答的相对似然往往以压低其它回答（包括 chosen 自己）的绝对似然为代价；再加上长度归一化、EOS 概率漂移、生成分布整体偏移，就表现为"两条 logp 都下降、rejected 降得更多"——文献里称为 *likelihood displacement*。只要 chosen 相对 rejected 仍有优势，偏好目标依然在被优化，但绝对似然下降会损害生成质量与下游能力。

**缓解措施。** (1) 在 loss 上加 SFT/NLL 辅助项（如 DPO+NLL、RPO 一类做法），把 chosen 的绝对似然锚住；(2) 调整 $\beta$（$\beta$ 越大越贴近参考模型）；(3) 用长度归一化的 logps，避免长回答在 logp 上天然吃亏；(4) 参考模型-free 的变体（如 SimPO、CPO）；(5) 用 held-out 集同时监控偏好准确率与绝对 logp/生成质量，而不是只看 reward。

**数字核算。** 设 ref 对两条回答的 logp 都是 $-50$（MLE 已收敛）。一步更新后 chosen 变为 $-60$、rejected 变为 $-80$：

- $r_w=\beta((-60)-(-50))=0.1\times(-10)=-1.0$；
- $r_l=\beta((-80)-(-50))=0.1\times(-30)=-3.0$；
- $\text{margin}=(-10)-(-30)=20$ nats，$\beta\cdot\text{margin}=2.0$；
- $\mathcal{L}=-\log\sigma(2.0)=\log(1+e^{-2})\approx0.126928$（远低于起点 ln2=0.6931）。

偏好目标确实学得很好（margin 20 nats），但两条回答的绝对似然都掉了——这正是"reward 上升、生成变差"的账。注意这里 $r_w>r_l$（$-1.0>-3.0$），但二者都为负。

### 追问 2（meta）：DPO 的 $\beta$ 起什么作用？$\beta\to0$ 与 $\beta\to\infty$ 分别退化成什么？为什么默认 0.1？

**作用。** $\beta$ 是隐式奖励里 KL 锚点的强度：$r=\beta\log(\pi_\theta/\pi_{\text{ref}})$，同时出现在 loss 的 sigmoid 参数与梯度乘子里。从闭式最优解看，$\pi^*(y\mid x)\propto\pi_{\text{ref}}(y\mid x)\exp(r^*(x,y)/\beta)$，$\beta$ 越小越允许策略偏离参考模型。

- **$\beta\to0$**：KL 惩罚消失，最优策略趋向于在偏好数据上过拟合（reward hacking、多样性崩塌）；从 DPO loss 本身看，固定 margin 时 $\beta\cdot\text{margin}\to0$、loss$\to\ln2$、梯度乘子 $\beta\sigma(-x)\to0$，训练对 logp 差值的响应变钝，需要更大的 logp 变化才能产生足够梯度。
- **$\beta\to\infty$**：只要 margin 不为 0，$\beta m$ 很大，$\sigma(-\beta m)\to0$，梯度消失，策略被钉死在参考模型附近，学不到偏好。
- **默认 0.1 的定量理由**：典型 margin 在 1～10 nats 量级，$\beta=0.1$ 时 $\beta\cdot\text{margin}\in[0.1,1]$，loss 处于梯度最敏感的非饱和区（梯度权重约 0.38～0.48）。

**数字核算（重算并纠偏）。** 取 margin $=5$ nats：

| $\beta$ | $x=\beta\cdot5$ | loss $=-\log\sigma(x)$ | 梯度权重 $\sigma(-x)$ |
| --- | --- | --- | --- |
| 0.1 | 0.5 | 0.474077 | 0.377541 |
| 1.0 | 5.0 | 0.006715 | 0.006693 |
| 0.01 | 0.05 | 0.668460 | 0.487503 |

【核算纠偏】meta 写"$\beta=0.01$ 时 loss=0.699"有误，正确值为 0.668460；"每放大 10 倍有效梯度权重下降约 10 倍"也不严格：$\beta$ 从 0.1 到 1.0 时权重从 0.3775 降到 0.0067（约 56 倍），而从 0.01 到 0.1 只从 0.4875 降到 0.3775（约 1.3 倍）。本质是 $\sigma(-x)$ 在 $x>3$ 后才进入指数衰减区。这个表也说明"$\beta$ 太小训崩、太大训不动"的定量边界。

### 追问 3（meta 之外）：为什么 loss 用 `.mean()` 而不是 `.sum()`？batch size 与 $\beta$ 如何耦合？

**梯度尺度。** 对 batch 内 $N$ 个偏好对，$\partial\mathcal{L}/\partial\Delta_w=-\beta\sigma(-x_w)/N$。若用 `.sum()`，梯度会随 $N$ 线性放大，等价于把学习率乘了 $N$；换 batch size 时如果不重调 LR，有效步长会漂移。`.mean()` 让 loss 与梯度对 batch 规模不敏感，是训练框架的默认选择。另一方面，$\beta$ 同时出现在 sigmoid 参数（决定饱和程度）和整体乘子（决定梯度大小）里：$\beta$ 调大 10 倍，梯度乘子先乘 10，但 $\sigma(-\beta m)$ 在饱和区指数衰减，实际有效步长取决于 $\beta m$ 所处区间。这就是为什么调 $\beta$ 时要同时看 margin 分布与 learning rate，而不能只看 loss 数值。

**与长度/样本权重的关系。** 真实 DPO 实现常按 pair 或按 token 加权；本题契约是"对四个 logp 张量全部元素取平均"，所以如果输入是 `[B, ...]`，mean 会覆盖所有元素。若要做 length-normalized DPO，应在构造 logps 时就除以序列长度，而不是在 loss 里改归约。

### 追问 4（meta 之外）：参考模型的 logp 在真实训练里怎么来？为什么必须冻结/`detach`？不 detach 会怎样？

**来源。** 参考模型通常是 SFT 结束后的初始策略副本，训练全程冻结参数；每个 batch 对 chosen/rejected 各做一次前向得到 logp，前向包在 `torch.no_grad()` 里（或用独立的 inference 模型/adapter）。为了让 ref 侧的数值确定且可复用，很多框架会离线预计算 ref logps 并缓存，或者共享 chosen/rejected 的公共 prefix 计算。

**为什么 detach。** (1) 语义上：DPO 的隐式奖励是"当前策略相对固定锚点的偏移"，锚点必须不动；如果 ref 也接收梯度并被优化，KL 锚点会跟着移动，$r=\beta(\log\pi_\theta-\log\pi_{\text{ref}})$ 失去参照，等价于让参考模型向偏好数据漂移。(2) 工程上：ref 侧不需要参数梯度，detach 可以省掉一整条反向路径；如果 ref 是独立冻结模型，不 detach 还可能因为 `requires_grad=True` 而在 backward 时触发对 ref 输入的梯度计算与显存占用。(3) 测试里 `test_ref_logps_do_not_receive_gradients` 直接构造 `requires_grad=True` 的 ref 张量，验证实现不依赖调用方"自觉"关闭梯度。修复方式是在参考侧调用 `.detach()`（参考实现放在 `.to(float32)` 之前，顺序不影响结果）。

**如果忘了 detach 会怎样？** 在测试/审阅层面，`ref.grad` 不为 `None`，违反契约；在真实训练里，如果 ref 是同一个计算图的一部分或 ref 参数被优化器包含，锚点漂移会让 loss 持续下降但偏好准确率不涨（甚至崩塌），属于很难从 loss 曲线上发现的静默对齐事故。

**【核算纠偏】** 核对 meta roofline 的 FLOPs：按 7B 模型、$S=512$、batch=64 对、policy 与 reference 各做一次前向，单 token 前向约 $2P$ FLOPs，则总前向 FLOPs

$$2(\text{模型})\times2(\text{chosen/rejected})\times64\times512\times2\times6.7\times10^9=1.756\times10^{15}\approx1.76\text{ PFLOP}.$$

meta 写的"≈3.5 PFLOP"与同一连乘式相差 2 倍（连乘结果应为 1.76 PFLOP）；按 400 TFLOPS 计约 $1.756\times10^{15}/400\times10^{12}\approx4.4\text{ s/step}$（若按 A100 稠密 FP16 约 312 TFLOPS 约 5.6 s），而非 8.8 s。结论（loss 本身微秒级、成本全在 logps 前向）不变。

## 7. 常见误区与边界清单

1. **手写 `-log(sigmoid(x))`**：常规 margin 完全正确，$x<-88.72$ 时 `log(0)=-inf`、梯度 `NaN`。正确：`-F.logsigmoid(x)` 或 `F.softplus(-x)`；并补极端负 margin 用例（如 $\beta\cdot\text{margin}=-200$）。
2. **忘记 `ref_logps.detach()`**：参考模型是冻结锚点，测试会构造带 `requires_grad=True` 的 ref 张量检查 `ref.grad is None`；真实训练里会导致锚点漂移/额外显存。正确：在差值计算前对 ref 侧 `.detach()`。
3. **方向和符号写反**：写成 `ref - policy`，loss 形状/dtype/有限性全合法，tie 与对称极端用例也看不出来，但模型会朝劣化方向优化。正确：`policy - ref`，并在正常用例上检查 `chosen_reward > rejected_reward` 与 `loss < ln2`。
4. **返回结构不对**：只返回 loss、返回二元组、或 loss 是 `[1]` 而非 0-dim。契约要求顺序固定为 `(loss, chosen_rewards, rejected_rewards)`，loss 为 0-dim float32；`post_check` 会做严格检查。
5. **提前把 rewards detach/`.item()`**：rewards 在本契约中要保留对 policy 的梯度（供反向与统计）；若只用 `.item()` 做日志，会把返回值变成 float，破坏三元组结构。日志与返回分离：返回保留图，写日志时再 `.detach()`。
6. **在 fp16/bf16 里直接算 margin**：$x=\beta\cdot\text{margin}$ 较大时低精度会丢精度甚至溢出；参考实现先提升到 fp32。极端 margin 用例（$-2000$）在 fp16 中直接相减也会失真。
7. **policy == ref 时以为可以省掉计算/返回 0**：tie 用例要求 loss 精确等于 ln2、rewards 为 0，而不是 loss=0；且注意 tie 用例无法验证符号方向，别把它当唯一测试。
8. **拿 tie/极端对称用例当"方向"回归**：两者对 symbol flip 不敏感（极端用例 loss 对称、tie 全 0），方向必须用非对称的随机 margin 验证。
9. **对非连续输入多做/少做 contiguous**：1-D `[::2]` 切片可直接计算；不需要 `.contiguous()`（多一次拷贝）。但也不要对 transpose 后的高维张量调用 `.view()`。
10. **$\beta$ 边界**：$\beta=0$ 时 loss 恒为 $\ln2$、梯度为 0（无学习信号）；$\beta<0$ 会把偏好方向整体反转，参考实现未显式校验，工程实现应拒绝非正 $\beta$；$\beta$ 过大则进入饱和区训练停滞。

### 7.1 对应 meta `edge_cases` 的覆盖核对

| meta edge_case | 本讲义的落点与验收 |
| --- | --- |
| 使用 `F.logsigmoid` 保证大负值不出现 `log(0)` 下溢 | 2.2 推导、2.4 表、5.1；`degenerate_extreme_margin` 与 `test_extreme_negative_margin_is_finite_and_linear` |
| `ref_logps` 不得携带梯度 | 4.2；`test_ref_logps_do_not_receive_gradients` 断言 `ref.grad is None` |
| 同时返回 `loss, chosen_rewards, rejected_rewards` | 4.3；`post_check` 三元组/顺序/0-dim 检查；`test_output_structure_is_strict` |
| 对数比相减方向必须是 `policy - ref` | 2.1、2.3、4.2；5.2；正常/质数/非连续用例与 rewards 符号断言 |
| 极端负 margin（$\beta\cdot\text{margin}=-200$）时 loss 有限（约 200） | 2.4、4.4 不变量 3、5.1；`degenerate_extreme_margin` |
| policy == ref 时 loss 精确等于 ln 2 | 2.5、4.4 不变量 2；`degenerate_zero_margin` 与 `test_zero_margin_loss_is_log_two` |
| 非连续（slice 后）1-D 输入必须能直接处理 | 3.4；`noncontiguous_slice` 与 `test_noncontiguous_slice_inputs_match_contiguous` |

## 8. 延伸与关联

**关联题目。**

- `T2-01`（SFT 交叉熵）：DPO 的 $\log\pi_\theta(y\mid x)$ 正是 SFT 中逐 token log-softmax 的求和；先理解 shift-logits 与 LogSumExp，才能理解"序列 logp 从哪里来、为什么长度会影响它"。
- `T2-04`（GRPO）：把"成对偏好"换成"同 prompt 的 G 条回答 + 标量奖励"，显式加入 Schulman KL；两者共享 `logp`、`ref_logp`、`detach` 与数值稳定这些工程底座。
- `T1-07`（CLIP InfoNCE）：同样是"log 概率 + 稳定 log-sigmoid/softmax"的成对/成组损失，可对照它的对称性与温度系数设计。
- `T2-05`（采样器）：DPO 训练前的 SFT 模型、以及 on-policy 变体的回答生成都依赖采样器；采样质量与可复现性直接影响偏好数据。

**推荐资料（真实存在）。**

- 论文：*Direct Preference Optimization: Your Language Model is Secretly a Reward Model*（Rafailov et al., NeurIPS 2023）；*SimPO: Simple Preference Optimization with a Reference-Free Reward*（Meng et al., 2024）；*Secrets of RLHF in Large Language Models Part I: PPO*（Zheng et al., 2023，理解 RLHF 全流程与 reward hacking）。
- 框架/源码：HuggingFace TRL 的 `DPOTrainer` 与 `DPOConfig`（`beta`、`label_smoothing`、`loss_type` 等）；OpenRLHF 的 DPO 实现；PyTorch `torch.nn.functional.logsigmoid` 文档。
- 工程阅读：TRL 中 `dpo_loss` 与 `get_batch_logps` 的实现（长度归一化、chosen/rejected 拼接方式），对照本题的简化契约看差异。

**下一题怎么学。** 直接进入 `T2-04`（GRPO）：把 DPO 的隐式奖励与 KL 锚点扩展成"组内相对优势 + PPO clip + Schulman KL"，你会看到同一套 `ref_logps` 与数值稳定技巧在 RL 训练里如何演化。做题时重点比较两题的 `detach` 边界与"哪些量需要保留梯度"。

## 9. 自测题

**题 1（数值核算）** 给定 `beta=0.1`：

- `policy_chosen = [-2.0, -3.0]`，`policy_rejected = [-3.0, -3.5]`
- `ref_chosen = [-2.0, -3.2]`，`ref_rejected = [-2.8, -3.0]`

求 `chosen_log_ratio`、`rejected_log_ratio`、`margin`、`chosen_rewards`、`rejected_rewards` 与 `loss`（保留 6 位小数）。

**题 2（找错）** 下面这个 loss 有两个静默 bug，指出它们，并说明哪些用例/断言能分别抓住：

```python
ratio_w = ref_chosen_logps - policy_chosen_logps
ratio_l = ref_rejected_logps - policy_rejected_logps
margin = ratio_w - ratio_l
loss = -torch.log(torch.sigmoid(beta * margin)).mean()
```

**题 3（极端边界）** 若某偏好对 chosen 比 rejected 低 2000 nats，`beta=0.1`：

1. 稳定实现的 loss 是多少？
2. 手写 `-log(sigmoid(x))` 会返回什么？fp32 的 `sigmoid` 下溢阈值是多少？
3. 若一个 batch 由 3 对 margin=-2000 和 3 对 margin=+2000 组成，两种实现的 loss 各是多少？方向写反的实现会在这里暴露吗？靠什么暴露？

**题 4（计算 + 纠偏）** 取 margin=5 nats，分别计算 `beta=0.1`、`beta=1.0`、`beta=0.01` 时的 `x=beta*margin`、loss 与梯度权重 $\sigma(-x)$，并判断"beta 每放大 10 倍，有效梯度权重下降约 10 倍"是否准确。

**题 5（设计）** 写出 DPO 对单个偏好对的梯度 $\partial\mathcal{L}/\partial\Delta_w$ 与 $\partial\mathcal{L}/\partial\Delta_l$，解释为什么梯度下降会提高 chosen 的相对对数概率。若 `ref_logps` 不做 `detach`，在测试层面与真实训练层面分别会出现什么后果？

<details>
<summary>参考答案（点击展开）</summary>

**题 1**

- `chosen_log_ratio` $= [-2.0-(-2.0),\;-3.0-(-3.2)] = [0.0,\;0.2]$；
- `rejected_log_ratio` $= [-3.0-(-2.8),\;-3.5-(-3.0)] = [-0.2,\;-0.5]$；
- `margin` $= [0.0-(-0.2),\;0.2-(-0.5)] = [0.2,\;0.7]$；
- `chosen_rewards` $= 0.1\times[0.0,0.2] = [0.0,\;0.02]$；`rejected_rewards` $= 0.1\times[-0.2,-0.5] = [-0.02,\;-0.05]$；
- 逐对 loss：$x_1=0.02\Rightarrow-\log\sigma(0.02)=\log(1+e^{-0.02})=0.683197$；$x_2=0.07\Rightarrow-\log\sigma(0.07)=\log(1+e^{-0.07})=0.658760$；
- `loss` $=(0.683197+0.658760)/2=0.670978$（fp32 计算约 0.67098）。

**题 2**

- **bug A（数值不稳定）**：`-torch.log(torch.sigmoid(...))` 在 $\beta\cdot\text{margin}<-88.72$ 时下溢为 `inf`，反向为 `nan`。被 `degenerate_extreme_margin` 抓住（`buggy_1` 在该用例 loss=`inf`；pytest `test_extreme_negative_margin_is_finite_and_linear` 也会失败）。修复：`-F.logsigmoid(beta * margin).mean()`。
- **bug B（符号写反）**：`ref - policy` 应为 `policy - ref`。被 `normal_mixed_margin` / `prime_shape` / `noncontiguous_slice` 的数值比对、`post_check` 的 rewards 公式与单调性检查抓住；`degenerate_extreme_margin` 的 loss 因对称性不变，但 rewards 符号翻转（差 400）会被抓住；`degenerate_zero_margin` 两者都通过，抓不住。修复：交换减数顺序。

**题 3**

1. $x=0.1\times(-2000)=-200$，稳定值 $-\log\sigma(-200)=\log(1+e^{200})=200.000000$（fp32 中 $e^{-200}$ 下溢为 0，结果为 200.000）。
2. 手写实现 `sigmoid(-200)=0.0`，`log(0)=-inf`，取负得 `inf`；反向为 `nan`。阈值：`sigmoid` 精确下溢发生在 $x<-\ln(\text{FLT\_MAX})\approx-88.7228$（在 $x=-88.0$ 时仍为 $6.05\times10^{-39}$，结果 88.0 正常；$x=-89.0$ 时已为 0）。
3. 稳定实现 loss $=(3\times200+3\times0)/6=100.0$；手写实现因前 3 个为 `inf`，batch mean 为 `inf`。方向写反实现的 loss 同样是 100.0（正负成对对称），**loss 不会暴露**；暴露它的是 rewards 的符号（参考 $[-200,\dots]$ vs 反向 $[+200,\dots]$）以及非对称的正常用例。

**题 4**

- $\beta=0.1$：$x=0.5$，loss $=\log(1+e^{-0.5})=0.474077$，$\sigma(-0.5)=0.377541$；
- $\beta=1.0$：$x=5.0$，loss $=\log(1+e^{-5})=0.006715$，$\sigma(-5)=0.006693$；
- $\beta=0.01$：$x=0.05$，loss $=\log(1+e^{-0.05})=0.668460$，$\sigma(-0.05)=0.487503$。

"每放大 10 倍下降约 10 倍"**不准确**：$\beta$ 从 0.1 到 1.0 时梯度权重下降约 56 倍；从 0.01 到 0.1 只下降约 1.3 倍。准确规律是 $\sigma(-x)\approx e^{-x}$（$x\gg1$ 饱和区）与 $\sigma(-x)\approx0.5-x/4$（$x\ll1$ 线性区）。另注：meta 原文把 $\beta=0.01$ 的 loss 写成 0.699，正确值是 0.668460。

**题 5**

- 梯度：令 $x=\beta(\Delta_w-\Delta_l)$，则
  $$\frac{\partial\mathcal{L}}{\partial\Delta_w}=-\beta\,\sigma(-x),\qquad \frac{\partial\mathcal{L}}{\partial\Delta_l}=+\beta\,\sigma(-x).$$
  因为 $\sigma(-x)>0$，对 $\Delta_w$ 的梯度为负：梯度下降沿负梯度方向更新，参数变化使 $\Delta_w$ 增大；对 $\Delta_l$ 的梯度为正，沿负梯度方向使 $\Delta_l$ 减小。于是 $\log\pi_\theta(y_w)-\log\pi_{\text{ref}}(y_w)$ 上升、$\log\pi_\theta(y_l)-\log\pi_{\text{ref}}(y_l)$ 下降，margin 增大、loss 减小。
- **不 detach 的后果**：测试层面，`ref_*.grad` 不为 `None`（`test_ref_logps_do_not_receive_gradients` 失败），且如果 ref 是叶子，会多出不应存在的梯度项；真实训练层面，参考模型一旦被优化（或共享计算图时梯度回传），KL 锚点会随策略漂移，隐式奖励失去固定参照，可能出现 loss 不降、偏好准确率塌陷或参考模型被"带偏"，且从 loss 曲线上很难察觉。

</details>
