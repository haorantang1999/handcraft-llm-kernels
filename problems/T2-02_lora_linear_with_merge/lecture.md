# T2-02 · LoRA 低秩适配线性层（初始化、冻结控制与推理无损权重合并/卸载）· 教学讲义

> 难度 Medium ｜ 限时 25 min ｜ 标签：LoRA / PEFT / merge / parameter-efficient / inference / idempotent ｜ 场景：把预训练 `nn.Linear` 改造成"冻结基座 + 可训练低秩旁路"，并在导出或推理前把增量折叠回基座权重。

> 阅读建议：本讲义是答案页。请先合上讲义独立手写一遍 `LoRALinear`，再回来逐段对照差异；不要把讲义当抄写稿。

## 0. 学习目标

学完本讲义后，你应当能够独立做到：

1. 不看资料手写 `LoRALinear`（`base` 冻结、`lora_A` 用 kaiming、`lora_B` 全 0、`scaling = alpha / r`、`merge / unmerge` 幂等），并解释每一行"为什么这样写"。
2. 用矩阵恒等式证明"未合并前向"与"合并后前向"数学等价，并能算出 fp16/fp32 下两者出现 $10^{-7}$ / $10^{-3}$ 量级差异的来源。
3. 独立核算 LoRA 的参数量、训练状态显存与 Decode 访存时间：例如 `in=out=4096, r=16` 时低秩参数占基座 0.78%、单层优化器状态从约 168 MB 降到约 1.3 MB。
4. 识别"merge 漏乘 scaling"与"merge 缺少幂等保护"两类静默 bug，为它们各写出能触发的输入构造与断言。

## 1. 题目在考什么

**考点定位。** 面试官爱问 LoRA，因为它在约 60 行代码里浓缩了参数高效微调的全部工程细节：初始化玄机（为什么是 B=0 而不是 A=0）、冻结边界、缩放因子、状态机（`merged` 标志）、推理期合并的幂等性，以及对 `nn.Linear` 权重布局 `[out, in]` 与 `F.linear` 语义的精确掌握。它同时考察"有状态接口"的设计能力——`merge()` 会原地修改权重，这种接口天然要求幂等。

**与真实系统的对应。**

- HuggingFace **PEFT**：`LoraLayer` / `Linear` 模块在基座 `Linear` 旁挂 `lora_A`、`lora_B`；`merge_and_unload()` 把增量合并回基座后卸载 adapter，导出普通模型。本题禁止 `import peft`，要求用 `nn.Parameter` 手写等价逻辑。
- **vLLM**：LoRA 推理支持（`--enable-lora`、`LoRARequest`）。多 adapter 并发服务时通常**不合并**，而是在基座 GEMV 之后追加 rank-$r$ 的旁路计算；如果服务只跑单个 adapter 且追求最低延迟，也可以在导出阶段合并（等价于 PEFT 的合并逻辑），此时不再保留 adapter 旁路。本题的 `merge/unmerge` 对应的正是"合并/卸载可切换"这套能力。
- **QLoRA**：4-bit 量化基座 + LoRA 微调。PEFT 的 `merge_and_unload` 只能把增量合并到反量化后的 FP16/BF16 基座，无法"无损合并回 4-bit"——这是 QLoRA 推理的固有限制，第 6 节会做定量说明。

**在 24 题体系中的位置。** 前置题：`T1-01`（RMSNorm / SwiGLU，理解线性层在 Transformer 中的位置）、`T2-01`（SFT 交叉熵，LoRA 常用于 SFT）。后续/关联题：`T2-03`（DPO，可用 LoRA 训练策略）、`T3-02`（W8A8 量化）、`T3-03`（W4A16 group-wise 量化，QLoRA 的量化基座）、`T4-04`（Triton W4A16 GEMV，量化权重推理的 kernel 落地）。`T2-02` 是把"训练显存"与"推理访存"两条线串起来的关键节点。

## 2. 数学推导

### 2.1 未合并与合并的等价性

设基座权重 $W_0 \in \mathbb{R}^{out \times in}$，低秩矩阵 $A \in \mathbb{R}^{r \times in}$、$B \in \mathbb{R}^{out \times r}$，缩放因子

$$s = \frac{\alpha}{r}.$$

训练期（未合并）的前向是"基座线性 + 低秩旁路"：

$$y = xW_0^\top + s\cdot\left((xA^\top)B^\top\right), \qquad x\in\mathbb{R}^{B\times S\times in}.$$

注意 `F.linear(x, A)` 计算的就是 $xA^\top$，形状 $[B,S,r]$；再乘 $B^\top$ 得 $[B,S,out]$。利用 $(xA^\top)B^\top = x(A^\top B^\top) = x(BA)^\top$，把低秩增量定义成

$$\Delta W = s\cdot BA \in \mathbb{R}^{out\times in},$$

那么合并后的权重是 $W' = W_0 + \Delta W$，前向退化为一次普通矩阵乘：

$$y = x(W_0 + sBA)^\top = xW'^\top.$$

**为什么 $BA$ 而不是 $AB$？** 只有 $BA$ 的形状是 $[out,r]\cdot[r,in]=[out,in]$，与 `nn.Linear.weight` 的布局一致；$AB$ 是 $[r,r]$，维度上就不对。这也是"写反/转置"类 bug 的常见来源。

### 2.2 初始化：为什么必须让 $B=0$

`lora_A` 用 kaiming 随机初始化，`lora_B` 全 0。第 0 步时

$$BA = 0 \;\Longrightarrow\; y\big|_{\text{step }0} = xW_0^\top,$$

模型输出与预训练基座**逐位相同**，SFT/RLHF 起步不会因随机低秩扰动导致初始 loss 爆炸。更关键的是梯度结构：记 $U = BA$，则

$$\frac{\partial L}{\partial A} = \left(\frac{\partial L}{\partial U}\right) B, \qquad \frac{\partial L}{\partial B} = \left(\frac{\partial L}{\partial U}\right) A^\top.$$

当 $B=0$ 时，$\partial L/\partial A=0$，第一步只有 $B$ 更新；于是模块从"零增量"出发，先学一个低秩方向，再随 $B$ 增长逐步放开 $A$ 的更新——这是 LoRA 收敛稳定的关键。反过来若 $A=0, B$ 随机，则 $B$ 的梯度为 0，虽然对称，但工程与论文惯例都定 $B=0$。

### 2.3 scaling 的数值推导

`kaiming_uniform_(A, a=sqrt(5))` 对 fan_in = `in_features` 的权重，均匀分布边界为

$$\text{bound} = \sqrt{\frac{6}{(1+a^2)\cdot in}} = \sqrt{\frac{1}{in}}, \qquad \operatorname{std}(A) = \frac{\text{bound}}{\sqrt{3}} = \frac{1}{\sqrt{3\cdot in}}.$$

以 $in=4096$ 为例，$\operatorname{std}(A)=1/\sqrt{12288}\approx 0.00902$。设训练中 $B$ 的元素标准差为 $s_B$，则

$$(BA)_{ij} = \sum_{k=1}^{r} B_{ik}A_{kj} \;\Longrightarrow\; \operatorname{Var}\big((BA)_{ij}\big) = r\,s_B^2\,\operatorname{std}(A)^2,$$

即 $\operatorname{std}(BA)\propto \sqrt{r}\cdot s_B\cdot \operatorname{std}(A)$。乘上 $s=\alpha/r$ 后：

$$\operatorname{std}(s\cdot BA) \propto \frac{\alpha}{r}\cdot\sqrt{r} = \frac{\alpha}{\sqrt{r}}.$$

这解释了"改 $r$ 不重调学习率"的工程直觉，但也暴露了它的近似性：**固定 $\alpha$ 时有效幅度仍按 $1/\sqrt{r}$ 变化；固定 $\alpha=2r$ 时 $\alpha/\sqrt{r}=2\sqrt{r}$ 反而随 $\sqrt{r}$ 增长**。所以 $\alpha/r$ 不是严格的尺度不变性，而是让"increment 的量级"与常见秩解耦的经验约定。具体对照：

| 配置 | $r$ | $\alpha$ | $s=\alpha/r$ | $\alpha/\sqrt{r}$ |
| --- | --- | --- | --- | --- |
| 常见默认 | 8 | 16 | 2.0 | 5.657 |
| 只放大秩、不改 $\alpha$ | 64 | 16 | 0.25 | 2.000 |
| 放大秩并保持 $s=2$ | 64 | 128 | 2.0 | 16.000 |

可以看到第三行虽然 $s$ 保持 2.0，但 $\alpha/\sqrt{r}$ 比第一行大 $2.83$ 倍（$\sqrt{8}$）。秩稳定缩放（rsLoRA）正是针对这一点提出 $s=\alpha/\sqrt{r}$。面试时把这一层讲清楚，比背"alpha/r 是为了不调学习率"更有说服力。

### 2.4 手算数字例子（小矩阵）

取 $in=3,\ out=2,\ r=1,\ \alpha=2$，于是 $s=\alpha/r=2$：

$$
W_0=\begin{bmatrix}1&0&-1\\0&1&1\end{bmatrix},\quad
A=\begin{bmatrix}0.5&-1&0\end{bmatrix},\quad
B=\begin{bmatrix}2\\-1\end{bmatrix},\quad
x=\begin{bmatrix}1&2&-1\end{bmatrix}.
$$

- 基座：$xW_0^\top = [1\cdot1+2\cdot0+(-1)(-1),\; 1\cdot0+2\cdot1+(-1)\cdot1] = [2,1]$。
- 低秩旁路：$xA^\top = 0.5-2+0=-1.5$；$(xA^\top)B^\top = -1.5\cdot[2,-1] = [-3,1.5]$；乘 $s=2$ 得 $[-6,3]$。
- 未合并输出：$[2,1]+[-6,3]=[-4,4]$。
- 合并：$BA = \begin{bmatrix}2\\-1\end{bmatrix}[0.5,-1,0]=\begin{bmatrix}1&-2&0\\-0.5&1&0\end{bmatrix}$，$sBA=\begin{bmatrix}2&-4&0\\-1&2&0\end{bmatrix}$，故
  $W'=\begin{bmatrix}3&-4&-1\\-1&3&1\end{bmatrix}$。
- 合并后：$xW'^\top = [3-8+1,\;-1+6-1]=[-4,4]$，与未合并完全一致。

### 2.5 数值精度：合并前后的差异从哪来

代数上两者恒等，但浮点运算不等价：

- 未合并路径做两次小矩阵乘：$(xA^\top)$ 再乘 $B^\top$，最后乘 $s$ 加到基座输出上。
- 合并路径先算 $s(B A)$（一次 $[out\times r]\cdot[r\times in]$），加到 $W_0$ 上做一次 $[out\times in]$ 的大矩阵乘。

舍入路径不同，fp32 下实测差异约 $9.5\times10^{-7}$（见第 4 节），远小于 `1e-5` 的契约容差；fp16 下实测输出最大差约 $2\times10^{-3}$，并且 `merge -> unmerge` 也不能逐位恢复（权重残差约 $6.1\times10^{-5}$，恰为权重量级上的一个 fp16 ulp）。因此 **"merge 前后 1e-5 对齐"和"unmerge 精确恢复"这两条契约只在 fp32 下严格成立**；工程上若要在 fp16/bf16 下合并，应该 (a) 在 fp32 里算 $\Delta W$ 再 cast，(b) 对合并/卸载保留误差预算，(c) 需要反复切换时优先保持未合并。

## 3. 维度推演

### 3.1 输入输出与中间张量契约

| 名称 | shape | dtype | 说明 |
| --- | --- | --- | --- |
| `x` | `[B, S, in]`，任意前导维 `[*, in]` | 与模块参数一致（fp32/fp16/bf16） | 支持 transpose 得到的非连续 view |
| `base.weight` | `[out, in]` | 同模块 | 与 `nn.Linear.weight` 布局一致，冻结 |
| `lora_A` | `[r, in]` | 同模块 | kaiming 随机初始化 |
| `lora_B` | `[out, r]` | 同模块 | 全 0 初始化 |
| `x @ A^T`（`F.linear(x, lora_A)`） | `[*, r]` | 同模块 | 低秩降维 |
| `(x @ A^T) @ B^T` | `[*, out]` | 同模块 | 低秩升维 |
| `lora_out = scaling * ...` | `[*, out]` | 同模块 | 与 `base(x)` 同 shape |
| `delta = scaling * (B @ A)` | `[out, in]` | matmul 结果，再 cast 到 `base.weight.dtype` | 仅 `merge/unmerge` 使用 |
| `y` | `[B, S, out]` | 与 `x.dtype` 严格一致 | 注意不是“与权重 dtype 一致” |

`merge()` 的原地修改对象是 `base.weight.data`，`delta` 必须**先 cast 到 `base.weight.dtype` 再 `add_`**，否则 fp32 的 delta 加到 fp16 权重上会触发 dtype 不匹配或隐式升级。

### 3.2 常规 shape 与质数 shape

测试套件里的四个用例配置如下（`scaling` 恰好都等于 2.0，这一点对第 5 节的 bug 暴露至关重要）：

| case | B | S | in | out | r | alpha | scaling | x 布局 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `normal_step0_grad` | 2 | 16 | 32 | 48 | 4 | 8.0 | 2.0 | 连续 |
| `prime_rank3` | 1 | 37 | 53 | 71 | 3 | 6.0 | 2.0 | 连续 |
| `degenerate_zero_input` | 1 | 5 | 16 | 24 | 2 | 4.0 | 2.0 | 全 0 连续 |
| `noncontiguous_view` | 3 | 11 | 64 | 32 | 8 | 16.0 | 2.0 | `[B,in,S].transpose(1,2)` |

以 `prime_rank3` 为例走一遍维度：`x [1,37,53]` → `F.linear(x, A[3,53])` → `[1,37,3]` → `F.linear(..., B[71,3])` → `[1,37,71]` → 乘 scaling → 加 `base(x)`（`[1,37,71]`）；`merge` 时 `B[71,3] @ A[3,53]` → `[71,53]`，与 `base.weight` 同形。

### 3.3 非连续输入发生了什么

`noncontiguous_view` 的 `x` 来自 `[3,64,11].transpose(1,2)`，形状 `[3,11,64]`，但 stride 不连续。逐条结论：

- `F.linear(x, lora_A)` 与 `self.base(x)` 都能直接处理任意 leading-dim 的 stride，**不需要**手动 `.contiguous()`；PyTorch 的 `addmm/linear` 路径会正确处理非连续输入。
- 反向传播同样支持非连续 `x`，测试 `requires_grad=True` 时梯度通过 `torch.equal` 的 step0 检查并参与梯度比对。
- 真正会踩坑的是自己写 `x.view(-1, in)` 或假设最后一维连续。用 `F.linear` / `@` 这类逻辑算符最稳。
- `merge` 时 `B @ A` 的结果是新建的连续张量，与 `base.weight` 的连续性无关；`base.weight.data.add_(delta)` 对连续权重原地生效。

## 4. 参考实现逐段精讲

### 4.1 `__init__`：冻结与初始化

```python
self.base = nn.Linear(self.in_features, self.out_features, bias=False)
self.base.weight.requires_grad_(False)
self.lora_A = nn.Parameter(torch.empty(self.r, self.in_features))
self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.r))
nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
self.merged = False
```

- `bias=False`：本题契约明确基座无 bias，合并只涉及权重。真实 LoRA 若基座带 bias，bias 单独处理、不参与低秩分支。
- `requires_grad_(False)` 是原地把 `Parameter.requires_grad` 置 False。只冻结基座，`lora_A/lora_B` 仍是 `nn.Parameter`，优化器只会看到它们。
- `lora_A` 先 `torch.empty` 再 `kaiming_uniform_`；`lora_B` 用 `torch.zeros`。注意 kaiming 的 fan 计算依赖权重形状，`A` 是 `[r, in]`，fan_in 正好是 `in_features`，与推导一致。
- `self.merged` 是普通 Python 属性而非 buffer；它不参与 `state_dict`，是纯运行时状态。`merge/unmerge` 必须维护它与权重的同步。

### 4.2 `_delta_weight`：唯一的增量定义

```python
def _delta_weight(self) -> torch.Tensor:
    return torch.matmul(self.lora_B, self.lora_A) * self.scaling
```

把缩放集中在一个函数里，`merge` 和 `unmerge` 都复用它；只要这里对了，合并/卸载就对称。注意 `torch.matmul` 在 fp16 模块上会走 fp16 矩阵乘，精度不如 fp32；若要更稳，可以 `self.lora_B.float() @ self.lora_A.float()` 再乘 scaling 后 cast，但本题参考实现保持与模块 dtype 一致，测试也只验证 fp32。

### 4.3 `forward`：合并态与未合并态两条路径

```python
if self.merged:
    return self.base(x)
lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
return self.base(x) + lora_out
```

- `self.merged` 为 True 时**必须只走基座**。如果写成"永远 `base(x) + lora_out`"，合并后增量就被加了两次，这是 merge 语义最常见的实现错误。
- 未合并时先降维到 `r` 再升维到 `out`：参数量是 $r(in+out)$，且计算量远小于全秩矩阵。
- `self.base(x)` 调用 `nn.Linear.forward`，等价于 `F.linear(x, self.base.weight)`，与手写 `x @ W0.T` 在浮点归约顺序上可能略有差异；测试中 step0 恒等性比较的是**模块自己的** `base(x)`，所以不会因外部 oracle 写法不同而误报。

### 4.4 `merge` / `unmerge`：原地、无梯度、幂等

```python
def merge(self) -> None:
    if self.merged:
        return
    delta = self._delta_weight().to(self.base.weight.dtype)
    with torch.no_grad():
        self.base.weight.data.add_(delta)
    self.merged = True

def unmerge(self) -> None:
    if not self.merged:
        return
    delta = self._delta_weight().to(self.base.weight.dtype)
    with torch.no_grad():
        self.base.weight.data.sub_(delta)
    self.merged = False
```

- **幂等守卫**：`merge` 入口 `if self.merged: return`；`unmerge` 入口 `if not self.merged: return`。两者对称，重复调用互为 no-op。
- **为什么 `no_grad` + `.data`**：合并是推理期权重改写，不应进入计算图。`base.weight` 已被冻结（`requires_grad=False`），但用 `with torch.no_grad()` 明确语义；`.data` 直接操作底层存储、绕过 autograd 版本计数。若将来有人解冻基座并在 merge 后继续训练，绕过版本计数的做法可能掩盖问题；本题场景下是安全的。
- **为什么 `delta` 先 cast**：`self.base.weight` 可能是 fp16/bf16，`_delta_weight` 的结果是参数 dtype（fp32 模块下也是 fp32）。`add_` 要求两边 dtype 一致，先 cast 避免隐式类型提升报错。
- **不变量**：`merged == True` 当且仅当 `base.weight` 已包含一份 $\Delta W$。`unmerge` 重新用当前 `A/B` 计算 delta 再减；如果合并期间 `A/B` 被改动（错误用法），减掉的就不是当初加的那份，权重无法恢复。真实框架在合并前会禁止继续训练。

### 4.5 不变量与检查点

1. **step 0 恒等**：`lora_B` 全 0，且对任意输入 `torch.equal(forward(x), base(x))` 为 True（实测所有用例 `max_abs_diff = 0`）。
2. **冻结边界**：`base.weight.requires_grad is False`；反向之后 `base.weight.grad is None`，`lora_A.grad`、`lora_B.grad` 有限非空。
3. **合并增量**：`(base.weight_after - base.weight_before)` 严格等于 `scaling * (lora_B @ lora_A)`（容差 `1e-6`）。
4. **合并对齐**：合并后前向与未合并前向在 `1e-5` 内一致；fp32 实测约 `9.5e-7`。
5. **幂等与可逆**：第二次 `merge()` 后权重逐位不变；`unmerge()` 后权重恢复到 `merge` 前（容差 `1e-6`）。
6. **形状/dtype**：输出 shape 为 `x.shape[:-1] + (out,)`，dtype 与 `x.dtype` 一致，且有限。

### 4.6 测试套件怎么验

`post_check` 在每个 case 上都检查：输出是 Tensor、shape/dtype 正确、有限；`base.weight.requires_grad` 为 False；`lora_B=0` 时 `forward(x)` 与 `base(x)` **逐位相等**（`torch.equal`）。随后只在 `normal_step0_grad` 和 `prime_rank3` 上做深拷贝合并实验：注入非零 `lora_B`（`randn * 0.5`）→ 比较未合并前向 → merge 后校验 delta 与对齐 → 再 merge 一次校验幂等 → unmerge 校验恢复。`degenerate_zero_input` 与 `noncontiguous_view` 不做合并实验，但仍覆盖 step0 恒等、冻结、非连续路径。

一个值得注意的引擎细节：`make_entry` 用 `init_module(module, seed)` 重写所有**非零**参数（基座权重与 `lora_A` 被替换成同种子确定性随机值），但会保留全 0 的 `lora_B`。这样候选与参考拿到逐位相同的初始参数，同时 step0 的"零增量"语义不被破坏。

## 5. 静默 Bug 复盘

### 5.1 变体 1：`merge()` 漏乘 `alpha/r`

**根因。** `_delta_weight()` 写成 `torch.matmul(self.lora_B, self.lora_A)`，漏掉 `* self.scaling`。训练期 `forward` 走的是自己那条带 scaling 的低秩分支，所以 loss、梯度、step0 恒等全部正常；只有 `merge/unmerge` 使用了这个错误增量。

**为什么静默。** 当 `alpha == r` 时 `scaling == 1`，bug 完全不可见；工业配置几乎总是 `alpha = 2r` 甚至更大，而本题四个用例的 scaling 全是 2.0，所以一旦执行 merge 就立刻暴露。偏差可以精确写出来：设 $s=\alpha/r$，正确合并前向是 $x(W_0+sBA)^\top$，错误合并后是 $x(W_0+BA)^\top$，于是

$$y_{\text{merged,buggy}} - y_{\text{unmerged}} = (1-s)\cdot x(BA)^\top.$$

$s=2$ 时偏差就是 $-x(BA)^\top$。以 `normal_step0_grad` 为例，引擎注入 `lora_B ~ N(0, 0.5)` 后，`post_check` 测得 delta 与 `scaling*(B@A)` 的最大差为 `5.252e-01`；在单独的 32→48、r=4 实验里，merge 前后输出最大差约 `2.82`。它不报错、不告警，只在导出合并模型那一刻静默掉精度。

**检测与修复。** `normal_step0_grad` / `prime_rank3` 的 `post_check` 先算 `expected_delta = (lora_B @ lora_A) * scaling`，再与 `actual_delta = weight_after - weight_before` 比较，超过 `1e-6` 即 `NUMERICAL_FAIL`；即使跳过这一步，后面的"merge 前后前向 1e-5 对齐"也会失败。修复只需一行：

```python
return torch.matmul(self.lora_B, self.lora_A) * self.scaling
```

`unmerge` 复用 `_delta_weight()`，所以同一处修复同时修正卸载。

### 5.2 变体 2：`merge()` 缺少 `self.merged` 幂等保护

**根因。** `merge()` 直接 `base.weight.data.add_(delta)` 并置 `merged=True`，入口少了 `if self.merged: return`。第一次 merge 正确；第二次调用会把增量再叠一遍，得到 $W_0 + 2sBA$。

**为什么静默。** 第二次 merge 后 `forward` 走 `self.base(x)`，不会报错，只是输出偏离；`merged` 标志仍为 True，调用方以为状态正常。更隐蔽的是 `unmerge()` 只减一次，权重停在 $W_0 + sBA$，**再也回不到原始状态**。实测（32→48、r=4、scaling=2、注入 `lora_B ~ N(0,0.5)`）：第一次 merge 增量最大 `0.829`；第二次 merge 又叠加 `0.829`；随后 unmerge 一次，相对原始权重残差仍是 `0.829`。真实场景中的触发路径包括导出流程重试、checkpoint 恢复后重复执行合并、框架回调重复触发。

**检测与修复。** `post_check` 在第一次 merge 后克隆权重，再调用一次 `merge()`，要求权重逐位不变（`max_abs_diff > 1e-6` 即失败），并额外检查"重复 merge 后前向仍等于未合并结果"；`test_merge_is_exact_and_unmerge_restores` 用 `torch.equal` 做同样的断言。修复：

```python
def merge(self) -> None:
    if self.merged:
        return
    ...
```

注意 `unmerge` 入口原本就有 `if not self.merged: return`，所以只有 `merge` 漏了守卫；这类"一半有、一半没有"的缺陷在 review 时很容易被忽略。

### 5.3 Bug 复盘表

| 变体 | 根因 | 为什么常规输入能过 | 触发条件 | 被哪个 case / 断言抓到 | 修复方式 |
| --- | --- | --- | --- | --- | --- |
| `buggy_1` | `_delta_weight` 漏乘 `self.scaling` | 训练前向不经过 `_delta_weight`；`alpha==r` 时 scaling=1 不可见 | `alpha != r` 且执行 `merge()` | `normal_step0_grad`、`prime_rank3` 的 `post_check`：delta 不等于 `scaling*(B@A)`，且 merge 前后前向不一致 | `B @ A * scaling` |
| `buggy_2` | `merge()` 缺 `if self.merged: return` | 只调用一次 merge 时完全正确；前向不报错 | 重复调用 `merge()` | `normal_step0_grad`、`prime_rank3`：第二次 merge 后权重变化、重复 merge 前向偏移、unmerge 后权重不恢复 | 入口加幂等守卫 |

补充：两个变体都能通过 `degenerate_zero_input` 与 `noncontiguous_view`——因为这两个 case 不做深拷贝合并实验（`lora_B` 仍为 0，没有增量可叠）。这正说明"只跑默认路径"的 smoke test 抓不住合并类 bug。

## 6. 面试防伪追问

### 追问 1（meta）：对 W4A16 量化基座做 QLoRA 微调后，推理时能把 FP16 LoRA 权重无损 merge 回 Int4 权重吗？

**不能"无损"合并。** QLoRA 的基座按 group（常见 64/128 元素一组）非对称量化成 4-bit + zero/scale，可表示集合是离散的：$W_{\text{dequant}}=(q-\text{zero})\cdot\text{scale}$。LoRA 增量 $sBA$ 是任意浮点，若强行合并，只能先 $W_{\text{fp16}} = W_{\text{dequant}} + sBA$，再重新量化回 4-bit。第二步重新引入量化误差，而且增量可能抬高 group 的 absmax，使 scale 变大、组内其他元素的有效精度同步下降——合并不是恒等变换。

**数字核算。** 取 $in=out=4096$、group_size=128、4-bit：

- 4-bit 基座存储：$4096^2\times0.5\text{ B}=8{,}388{,}608\text{ B}\approx 8.39\text{ MB}$；FP16 反量化后 $33.55\text{ MB}$。
- LoRA $r=16$ 的增量参数：$16\times(4096+4096)=131{,}072$，FP16 仅 $0.26\text{ MB}$。
- 若某 group 原 absmax 为 0.5，把 4-bit 均匀码本近似为 15 个区间，则步长约 $0.5/7\approx0.0714$，半步长 $\approx0.0357$。每个元素被重新 round 后最大误差约 $0.036$；4096² 元素上的最坏 L2 误差上界为
  $\sqrt{16{,}777{,}216}\times0.0357 \approx 4096\times0.0357\approx 146$。
  即使按均匀量化 RMS 估计（步长/$\sqrt{12}\approx0.0206$），L2 也约 $84$——这不是"舍入噪声"级别，而是会显著改变权重本身。NF4 的非均匀码本在零附近更细，真实误差会小一些，但量级仍远大于"无损"。

**工程做法。** (1) 推理时保留 LoRA 分支，在反量化后的 FP16/BF16 激活路径上追加两次 rank-$r$ GEMV（vLLM 的 LoRA adapter 即此思路）；(2) 把量化基座反量化成 FP16 再 merge——但那就不是 W4A16 了。PEFT / bitsandbytes 的 `merge_and_unload` 提供的是合并到 FP16 基座，而不是 merge 回 4-bit。

### 追问 2（meta）：为什么把 `lora_B` 初始化为 0 而 `lora_A` 随机初始化？scaling 为什么定义成 `alpha/r`？

**B=0 的两个作用。** (1) step 0 时 $BA=0$，模型输出与预训练基座逐位相同，对齐训练起步不炸 loss；(2) 梯度上 $\partial L/\partial A = (\partial L/\partial U)B=0$，$\partial L/\partial B=(\partial L/\partial U)A^\top\neq0$，于是第一步只更新 $B$，模块从低秩扰动开始缓慢抬升，收敛更稳。若反过来 $A=0$、$B$ 随机，则 $B$ 的梯度恒 0，虽然数学对称，但论文与工程惯例都选 $B=0$。

**scaling 的核算。** 由 2.3 节，kaiming 后 $\operatorname{std}(A)=1/\sqrt{3\cdot in}$；对 $in=4096$，$\operatorname{std}(A)=1/\sqrt{12288}\approx0.00902$。设 $B$ 训练后元素标准差为 $s_B$，则 $\operatorname{std}(BA)\approx\sqrt{r}\,s_B\cdot0.00902$。乘 $s=\alpha/r$ 后：

- $r=8,\alpha=16$：$s=2.0$，$\alpha/\sqrt{r}=5.657$；
- $r=64,\alpha=16$：$s=0.25$，$\alpha/\sqrt{r}=2.000$（有效幅度约为前者的 $1/2.83$）；
- $r=64,\alpha=128$：$s=2.0$，$\alpha/\sqrt{r}=16.0$（有效幅度约为 $r=8$ 的 $2.83$ 倍）。

所以正确说法是："把 $\alpha$ 写成 $\alpha=k r$ 时，$s=\alpha/r=k$ 与秩解耦，避免 $s$ 随 $1/r$ 衰减；但 $BA$ 本身随 $\sqrt{r}$ 增长，整体有效幅度仍按 $\alpha/\sqrt{r}$ 变化。rsLoRA 用 $s=\alpha/\sqrt{r}$ 才让"改秩不调学习率"更接近严格成立。" 这样回答既给出公式，又主动指出常见简化说法的边界。

### 追问 3（meta 之外）：merge 后的前向和未合并前向"数学等价"，为什么实测还会有 $10^{-6}$～$10^{-3}$ 的差？如何取舍？

**差异来源有三层。** (1) 结合律在浮点下不成立：未合并先算 $xA^\top$（$r$ 维内积）再乘 $B^\top$；合并先算 $BA$（$out\times in$ 个内积）再加到 $W_0$。两次路径的乘加顺序、累加长度都不同。(2) 加法顺序：合并把 $sBA$ 加到 $W_0$ 上，改变了矩阵乘前的输入数值；若 $W_0$ 与 $sBA$ 量级差异大，小量可能被吸收。(3) dtype：fp16 下 $W'$ 的每个元素被舍入到 10-bit 尾数，约 $10^{-3}$ 相对误差；实测 64→64、r=8、alpha=16 的 fp16 模块，merge 前后输出最大差 `1.95e-3`，`merge/unmerge` 权重残差 `6.1e-5`（一个 ulp）。

**取舍。** 对齐要求是 $10^{-5}$ 时，测试与部署都应在 fp32 下做合并，或在 fp32 中计算 $\Delta W$ 后以更高精度保存合并结果；fp16 推理若必须合并，应把验收容差设为 dtype 相关（如相对 $10^{-2}$），并在合并前做一次数值抽检。若需要频繁 merge/unmerge 或服务多 adapter，保持未合并、按请求切换低秩旁路更划算。

### 追问 4（meta 之外）：为什么 vLLM 多 LoRA 场景选择"不合并"？代价是什么？

多 adapter 并发时，每个请求绑定不同 adapter。若每个 adapter 都合并进基座，就要为每个 adapter 复制一份基座权重；以 $in=out=4096$、FP16 计，一份基座 33.55 MB/层，7B 模型（约 200 层线性）就是数 GB 级额外权重，显存无法承受。不合并时，基座 GEMV 只算一次，再为每个请求追加 rank-$r$ 的小 GEMV（$A$、$B$ 合计仅 0.26 MB），显存与带宽开销极小；代价是多了两个小 kernel 与额外的 launch 开销，单请求极限延迟略高于合并模型（meta 估算约 +5%～10%）。这也是"合并省延迟、不合并省显存/支持多租户"的典型工程权衡。

**【核算纠偏】** 核对 meta 的 roofline 时发现两处数字需要更正：(1) "未合并的 LoRA 还要额外读 A、B（0.5 MB）"——$A$ 与 $B$ 各 $16\times4096=65{,}536$ 个 FP16 参数，合计 $131{,}072\times2=262{,}144\text{ B}\approx0.262\text{ MB}$，不是 0.5 MB（约差 2 倍）；(2) "单层优化器状态从 (4+4+2)×16.78M ≈ 168 MB 降到 0.8 MB 量级"——基座侧 168 MB 无误（梯度 2 B + AdamW 一阶/二阶各 4 B = 10 B/参数），低秩分支的对应训练状态为 $131{,}072\times10\text{ B}\approx1.31\text{ MB}$（仅 m/v 为 $131{,}072\times8=1.05\text{ MB}$），更接近 1.3 MB 而非 0.8 MB。结论（基座冻结带来约两个数量级的训练状态缩减）不变。

## 7. 常见误区与边界清单

1. **初始化写反**：`lora_A` 全 0、`lora_B` 随机 → $B$ 梯度恒 0，模块永远学不动。正确：`A` 随机（kaiming）、`B` 全 0（`torch.count_nonzero(lora_B) == 0`）。
2. **忘记冻结基座**：不调用 `base.weight.requires_grad_(False)` → 优化器会为全量权重建状态，显存暴涨、微调语义变成全参训练。验收：`base.weight.requires_grad is False` 且 `base.weight.grad is None`。
3. **merge 后 forward 仍然加低秩分支**：`return self.base(x) + lora_out` 无条件执行 → 合并后增量被加两遍。正确：`if self.merged: return self.base(x)`。
4. **漏乘 scaling**：`_delta_weight` 只算 `B @ A`，`alpha != r` 时导出精度静默下降；`alpha == r` 时完全无法发现。正确：`(B @ A) * scaling`，并用 `expected_delta` 断言。
5. **merge 不幂等 / unmerge 不幂等**：缺 `if self.merged: return` 或 `if not self.merged: return`；重复 merge 叠加、重复 unmerge 多减。正确：两个入口都加守卫。
6. **形状与转置**：写成 `A @ B` 得到 `[r, r]`；或把 `delta` 转置后与 `base.weight` 相加，小形状下可能靠广播"算出来"但语义全错。正确：`delta = B @ A`，形状严格 `[out, in]`。
7. **dtype 不还原/不匹配**：`base.weight` 是 fp16 而 delta 是 fp32 时直接 `add_` 会报错或产生隐式提升；输出若被中间量提升成 fp32 则违反"与 `x.dtype` 一致"。正确：`delta.to(base.weight.dtype)`；`forward` 保持输入 dtype。
8. **unmerge 无法恢复**：fp16 下 add/sub 舍入不可逆；或在 merged 状态下继续更新 `A/B`，导致 unmerge 减掉的增量与当初加入的不同。正确：合并期间冻结低秩参数；需要 fp16 精确恢复时保存原始权重或保持未合并。
9. **非连续输入**：对 transpose 后的 `x` 调用 `.view()`/`reshape()` 可能报"view size is not compatible"；直接用 `F.linear` / `@` 即可，不必手动 `.contiguous()`（手动 contiguous 只会多一次拷贝）。
10. **把 merge 当万能优化**：多 adapter 服务、需要频繁切换训练/推理时，合并破坏共享基座；合并的收益只在单 adapter、低延迟推理场景成立。

### 7.1 对应 meta `edge_cases` 的覆盖核对

| meta edge_case | 本讲义的落点与验收 |
| --- | --- |
| 初始化 `lora_B` 全 0，step=0 输出与原 Linear 完全相等 | 2.2 推导；4.5 不变量 1；`post_check` 用 `torch.equal`；`test_step0_identity_and_zero_init` |
| 基座 `weight.requires_grad` 必须为 False | 4.1；4.5 不变量 2；`post_check` 每个 case 都查；`test_base_weight_is_frozen_and_only_lora_gets_gradients` |
| 重复 `merge()` 幂等、不可二次叠加 | 4.4；5.2；`post_check` 第二次 merge 断言；`test_merge_is_exact_and_unmerge_restores` |
| merge 后前向与未 merge 前向 `1e-5` 内对齐 | 2.5 数值分析；4.5 不变量 4；`post_check` 与 pytest 容差 |
| 增量严格等于 `scaling · (lora_B @ lora_A)`，形状 `[out, in]` 不能转置 | 2.1、4.2；5.1；`post_check` 的 `expected_delta` 比较 |
| `unmerge()` 精确恢复原始基座权重 | 4.4；5.2；`post_check` 比较 `weight_before`；`test_merge_is_exact_and_unmerge_restores` |

## 8. 延伸与关联

**关联题目。**

- `T2-01`（多轮 SFT 交叉熵）：LoRA 常直接挂在 SFT 的线性层上，理解"冻结基座 + 低秩分支"后才能解释为什么 SFT 只更新 0.1% 参数也能学到对话格式。
- `T2-03`（DPO）：DPO 训练同样可以用 LoRA；`policy` 与 `ref` 的 logps 往往由"同一基座 + 不同 adapter"给出，合并/卸载语义决定了导出策略模型的行为。
- `T3-02`（W8A8）与 `T3-03`（W4A16 group-wise）：量化与 LoRA 在推理侧交汇成 QLoRA；对比"整数矩阵乘 + 反量化"与"低秩旁路"，能看清两种省显存/省访存路线的差异。
- `T4-04`（Triton W4A16 GEMV）：把量化权重读取与反量化融合进 kernel，是"merge 不回去"时的最终性能答案。

**推荐资料（真实存在）。**

- 论文：*LoRA: Low-Rank Adaptation of Large Language Models*（Hu et al., 2021）；*QLoRA: Efficient Finetuning of Quantized LLMs*（Dettmers et al., 2023）；*A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA*（Kalajdzievski, 2023，rsLoRA）；*S-LoRA: Serving Thousands of Concurrent LoRA Adapters*（Sheng et al., 2023）。
- 框架源码：HuggingFace PEFT 的 `peft/tuners/lora/`（`Linear`、`merge`、`unmerge`、`merge_and_unload`）；vLLM 的 LoRA 支持与 `LoRARequest` 文档；bitsandbytes 的 NF4 实现。

**下一题怎么学。** 建议先做 `T2-03`（DPO）：它同样围绕"冻结参考 vs 可训练策略"，但把问题从权重空间推进到对数概率空间，能顺带巩固 `detach` 与数值稳定；若更偏推理，可直接跳到 `T3-02`，对比"低秩增量"与"低比特量化"两种参数压缩方式。无论选哪条，先把本题的 `merge` 不变量默写一遍。

## 9. 自测题

**题 1（数值核算）** 设线性层 `in=out=4096`，LoRA 取 `r=16, alpha=32`，基座 FP16（2 Byte/参数）。

1. 低秩参数 $\Delta P$ 是多少？占基座参数的比例是多少？
2. `lora_A` 与 `lora_B` 在 FP16 下合计多少字节？
3. Decode 单 token 时，若只读基座权重，按 3.35 TB/s 有效带宽需要多少微秒？合并后权重总量是多少字节？

**题 2（找错）** 下面 `merge()` 有两个静默 bug，指出它们，并说明测试套件里哪类断言能抓住：

```python
def merge(self) -> None:
    self.base.weight.data.add_(self.lora_B @ self.lora_A)
    self.merged = True
```

**题 3（设计取舍）** 固定 `alpha=16`，把 `r` 从 8 提到 64。`scaling` 如何变化？若要维持 `scaling=2.0` 应把 `alpha` 设为多少？结合 kaiming 初始化分析"有效增量幅度"是否保持稳定，并说明 rsLoRA 的改法。

**题 4（边界）** 为什么 `lora_B` 全 0 就能保证 step 0 输出与基座逐位相同？如果只把 `lora_A` 置 0、`lora_B` 随机，会发生什么？测试里哪些断言依赖"保留全 0 的 `lora_B`"？

**题 5（工程）** fp16 模型下执行 `merge()` 再 `unmerge()`，权重无法逐位恢复。请解释原因，并给出两种生产环境下的处理策略。

<details>
<summary>参考答案（点击展开）</summary>

**题 1**

1. $\Delta P = r\cdot(in+out)=16\times(4096+4096)=131{,}072$；基座参数 $4096^2=16{,}777{,}216$；比例 $131{,}072/16{,}777{,}216=0.0078125=0.78125\%$。
2. 合计字节 $131{,}072\times2=262{,}144\text{ B}=0.262\text{ MB}$（`A`、`B` 各 65,536 个参数、各 0.131 MB）。
3. 基座权重 $16{,}777{,}216\times2=33{,}554{,}432\text{ B}=33.55\text{ MB}$；$33{,}554{,}432/3.35\times10^{12}\approx 10.02\text{ µs}$。合并后权重仍是 $[out,in]$ 单矩阵，即 33.55 MB；合并的代价是一次性写回约 33.55 MB 与一次 $[out,r]\cdot[r,in]$ 计算。

**题 2**

- 漏乘 `self.scaling`：`alpha != r` 时合并后的权重只含未缩放增量，merge 前后前向不再一致。测试中 `normal_step0_grad` / `prime_rank3` 的 `post_check` 用 `expected_delta = (lora_B @ lora_A) * scaling` 比较，`max_abs_diff > 1e-6` 即判 `NUMERICAL_FAIL`；后续的 merge 前后前向对齐也会失败。注入 `lora_B ~ N(0,0.5)` 后实测 delta 偏差约 `5.25e-01`。
- 缺少 `if self.merged: return`：第二次 `merge()` 会把增量再叠一遍，`post_check` 比较两次 merge 后的权重（要求逐位不变）即可抓住；`unmerge()` 只减一次，权重停在多一份增量的状态（实测残差 `0.829`）。

**题 3**

- `r=8, alpha=16`：`scaling=2.0`；`r=64, alpha=16`：`scaling=0.25`，缩小为原来的 $1/8$。要维持 `scaling=2.0`，需 `alpha = 2×64 = 128`。
- 由 kaiming，$\operatorname{std}(BA)\propto\sqrt{r}$，故有效幅度 $\propto (\alpha/r)\sqrt{r}=\alpha/\sqrt{r}$。`r=8,alpha=16` 时 $\alpha/\sqrt{r}=5.657$；`r=64,alpha=128` 时 $\alpha/\sqrt{r}=16.0$，是前者的 $2.83$ 倍（$\sqrt{8}$）。所以"保持 scaling 不变"并不等于"保持更新幅度不变"。
- rsLoRA 把缩放改为 $s=\alpha/\sqrt{r}$：固定 $\alpha$ 时 $s\cdot\sqrt{r}=\alpha$，与秩无关，因而改秩时有效幅度更稳定。注意：在 `alpha=2r` 惯例下，两种参数化仍需按实验调 $\alpha$。

**题 4**

- `lora_B` 为全 0 矩阵时，`F.linear(x, lora_A)` 得到有限值 $[*,r]$，再与零矩阵 $B$ 做线性变换，每个输出都是"有限值 × 0"之和，精确等于 0；`scaling * 0 = 0`；`base(x) + 0` 在 fp32 下逐位等于 `base(x)`（对有限随机输出不存在 `-0.0 + 0.0` 之外的有符号零问题）。因此恒等性与 `A` 是否随机无关。
- 若 `A=0, B` 随机：前向同样恒等，但 $\partial L/\partial B = (\partial L/\partial U)A^\top = 0$，$B$ 永远得不到梯度，模块学不动；所以**不能**用"只把 A 置 0"替代。
- 依赖点：`post_check` 在所有 case 上断言 `torch.equal(forward(x), base(x))`；`test_step0_identity_and_zero_init`、`test_merge_without_prior_lora_delta_is_noop_after_step0`；同时 `init_module` 的 `preserve_zeros=True` 会跳过全 0 的 `lora_B`、不重写它，否则 step0 恒等性会在初始化阶段被破坏。

**题 5**

- 原因：`merge()` 把 `delta` 加到 `base.weight` 时要舍入到 fp16 的 10-bit 尾数；`unmerge()` 再减同一个 `delta`，一次加一次减各引入一次舍入，$a\to \text{round}_{16}(a+d)\to \text{round}_{16}(\text{round}_{16}(a+d)-d)$ 一般不回到 $a$。实测 64→64、r=8、alpha=16 的 fp16 模块，权重残差约 `6.1e-5`（约一个 ulp），merge 前后输出最大差 `1.95e-3`，远超 `1e-5`。
- 策略一：在 fp32 中完成合并与推理（或仅把导出模型权重以 fp32 保存后再量化），保证 `1e-5` 对齐；策略二：保持未合并形态，推理时动态加低秩旁路（多 adapter 场景本来就必须如此）；如果必须 fp16 下合并且之后要恢复，应在 `merge()` 前保存 `base.weight` 原始副本，`unmerge()` 用副本恢复而不是重新减 delta。此外，合并前应确保 `A/B` 不再更新，避免"减掉的不是当初加的那份"。

</details>
