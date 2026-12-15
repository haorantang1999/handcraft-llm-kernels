# T1-06 · 多模态对齐 MLP Projector 与 Flamingo 式 tanh-Gated Cross-Attention · 教学讲义

> 难度 Medium / 限时 25 min / 考点 `multimodal`、`flamingo`、`cross-attention`、`gated-residual`、`mask`、`vlm` / 对应场景：在冻结的预训练 LLM 中插入视觉适配层（Flamingo / LLaVA / Qwen-VL 系），用 tanh 门控与恒等初始化保证“无害插入”。

## 0. 学习目标

- 能手写 cross-attention：Q 来自文本流、K/V 来自视觉流，输出序列长度恒为 `S_txt`，并解释为什么视觉分支**绝不能**加语言模型的 causal mask。
- 能解释 `y = text + tanh(alpha) * update` 的门控设计与 `alpha` 零初始化的意义：初始输出逐位等于 `text_tokens`，并用 `d tanh/d alpha |_{0} = 1` 说明它为什么能立刻开始学习。
- 能手写 `vision_mask` 的 `-inf` 屏蔽与全 mask 行的 NaN 处理（`nan_to_num` → 0），保证该样本输出退化为 `text_tokens` 且不产生 NaN。
- 能定位“误加 causal mask”和“K/V 投影用反”两类静默 bug，说明它们为什么在 `alpha=0` 与全 mask 用例下完全隐身。

## 1. 题目在考什么

### 考点定位

这道题是多模态 VLM 适配层的核心，面试官想确认四件事：

1. **cross-attention 与 self-attention 的区别**。Q/K/V 来自不同模态、序列长度可以不同（`S_txt != S_vis`）、输出长度由 Q 决定；图像 patch 没有时间先后，**不能**叠加 causal mask。这是 VLM 里最经典的一类静默 bug。
2. **“无害插入”的工程思想**。给冻结的 LLM 加新层时，step 0 必须严格等于恒等映射，否则随机初始化的视觉特征会立刻污染 hidden state、造成 loss 尖峰。Flamingo 的答案是 `tanh(α)` 门控 + `α=0` 初始化；LLaVA 的答案是先将 projector 训练到对齐再解冻；LoRA（T2-02）的答案是 `B=0`。同一个思想在不同题里反复出现。
3. **全 mask 的数值安全**。当某个样本的所有视觉 patch 都被屏蔽时，softmax 整行是 $-\infty$，直接算会得到 NaN；而 NaN 一旦进入残差流，后面的层全毁。注意 `gate * NaN = NaN`，即使 `alpha=0` 也救不了——必须在 softmax 之后显式把 NaN 置 0。
4. **无 bias 投影的必要性**。全 mask 时 `weights=0 → context=0`，只有当 `out_proj` 没有 bias 时 `update` 才严格为 0；否则非零门控会把 `bias` 注入文本，破坏“视觉全无效 → 输出等于文本”的契约。

### 与真实系统的对应

- **Flamingo（Alayrac et al., 2022）**：在冻结的视觉编码器与冻结的 LLM 之间插入 Perceiver Resampler（把可变数量 patch 压成固定数量 latent）与 gated cross-attention 层；cross-attn 的 Q 来自文本、K/V 来自视觉，输出经 `tanh(α)` 门控后加到文本残差流，`α` 初始化为 0。论文 Figure 3 用训练 loss 曲线对比了加 tanh 门控与不加门控的差异（不加门控时 loss 出现明显尖峰、收敛更差）。
- **LLaVA / LLaVA-1.5**：用 2 层 MLP projector 把视觉 token 映射到 LLM 维度后直接拼接进文本序列（不走 cross-attention），因此它的“对齐”阶段只训练 projector。
- **Qwen-VL**：在 LLM 中插入 cross-attention 适配层，视觉 token 经 LayerNorm 后作为 K/V，文本作为 Q。
- **BLIP-2 / Q-Former**：用一组可学习 query 去“检索”视觉特征，属于把 cross-attention 用作压缩器的另一条路线。
- **本题的模块定位**：输入是 T1-05 产出的视觉 token `[B, S_vis, D]`（`S_vis` 如 24×24=576、或 Pixel Unshuffle 后的 144/256），输出是长度不变的文本表示 `[B, S_txt, D]`，可以无缝插进任意 decoder layer 的残差流。

### 在 24 题体系中的位置

- **前置**：T1-05（视觉 token 的生成与压缩）、T1-03（attention 的 QKᵀ + mask + softmax 手写基础）。
- **后续**：T1-07（CLIP 对称 InfoNCE：把视觉塔与文本塔对齐的另一条路线）、T2-01（多模态 SFT：图像 patch 位置的 labels 置 `-100`，只有 Assistant 文本产生 loss）、T2-02（LoRA：另一种“初始恒等”的适配器）。
- **关联**：T3-01（online softmax：把 `[B,H,S_txt,S_vis]` 的打分矩阵分块计算）、T1-04（KV Cache：如果 cross-attn 层参与自回归生成，视觉 K/V 可按图像缓存）。

## 2. 数学推导

### 2.1 Cross-Attention 的定义

记文本 $T\in\mathbb{R}^{B\times S_{txt}\times D}$，视觉 $V_{is}\in\mathbb{R}^{B\times S_{vis}\times D}$。参考实现先分别过两套 LayerNorm，再投影并分头：

$$
Q = W_q\,\mathrm{LN}_{txt}(T)\in\mathbb{R}^{B\times H\times S_{txt}\times D_h},\qquad
K = W_k\,\mathrm{LN}_{vis}(V_{is}),\quad V = W_v\,\mathrm{LN}_{vis}(V_{is})\in\mathbb{R}^{B\times H\times S_{vis}\times D_h}.
$$

打分矩阵、mask、softmax 与输出：

$$
S = \frac{QK^\top}{\sqrt{D_h}}\in\mathbb{R}^{B\times H\times S_{txt}\times S_{vis}},\qquad
A_{b,h,i,j}=\begin{cases}0 & \text{vision\_mask}_{b,j}=1\\ -\infty & \text{vision\_mask}_{b,j}=0\end{cases}
$$

$$
P_{b,h,i,:}=\operatorname{softmax}_j(S_{b,h,i,:}+A_{b,:,:}),\qquad
C_{b,h,i,:}=\sum_{j=1}^{S_{vis}}P_{b,h,i,j}\,V_{b,h,j,:},
$$

$$
U = W_o\,\operatorname{merge\_heads}(C)\in\mathbb{R}^{B\times S_{txt}\times D},\qquad
Y = T + \tanh(\alpha)\cdot U.
$$

关键结构点：

- **输出长度 = Q 的长度 = `S_txt`**。只有 Q 来自文本时，$C$ 与 $U$ 才是 `[B,S_txt,D]`，才能与 $T$ 直接做残差相加。
- **$S$ 是矩形 `[S_txt, S_vis]`，不是方阵**；$S_{txt}\neq S_{vis}$ 是常态（37 vs 13、1 vs 9、256 vs 576）。
- **没有 causal mask**：图像 patch 没有先后顺序，第 0 个文本 token 必须能看到最后一块 patch。若误加 `tril(S_txt, S_vis)`，第 $i$ 行只能看 $j\le i$ 的 patch：当 $S_{vis}>S_{txt}$ 时，下标 $\ge S_{txt}$ 的 patch 对所有文本 token 都不可见；当 $S_{txt}>S_{vis}$ 时，靠前的文本 token 只能看到极少数 patch。第 0 行永远只能看到 1 个 patch。
- **门控**：$\tanh(\alpha)\in(-1,1)$ 把注入幅度限制在单位区间内；$\alpha=0$ 时 $\tanh(0)=0$，$Y=T$ 逐位成立（因为 `0 * 任何有限值 = 0`）。

### 2.2 手算例子 1：mask 与 softmax

设某个文本 token 对 4 个视觉 patch 的 logits 为 $[1,2,3,4]$，其中第 4 个 patch 被 `vision_mask` 屏蔽。正确做法的有效集合是前 3 个：

$$
e^1=2.7183,\ e^2=7.3891,\ e^3=20.0855,\quad \text{分母}=30.1929,
$$
$$
P=[0.0900,\ 0.2447,\ 0.6652,\ 0],
$$

行和 1.0000，被屏蔽位置严格为 0。若不屏蔽直接 softmax，第 4 个 patch 会分走 $e^4/(e^1+e^2+e^3+e^4)=54.598/84.791\approx0.644$ 的权重，输出被无效 patch 主导。测试 `test_masked_vision_positions_do_not_affect_output` 把被屏蔽 patch 的数值放大 1000 倍再加 1234，输出必须保持不变（容差 `rtol=1e-6, atol=1e-8`），验证的正是“被屏蔽位置的权重严格为 0”。

### 2.3 手算例子 2：全 mask 行为什么会 NaN

若某个样本所有 patch 都被屏蔽，softmax 的每一行输入都是 $-\infty$：

$$
\exp(-\infty)=0,\quad \text{分母}=0,\quad \frac{0}{0}=\mathrm{NaN}.
$$

于是 $P$ 全为 NaN，$C$、$U$ 也全为 NaN；最后 $Y=T+\tanh(\alpha)\cdot U$，即使 $\alpha=0$ 也有 $0\times\mathrm{NaN}=\mathrm{NaN}$——**恒等门控救不了 NaN**。参考实现的处理是：

```python
weights = torch.softmax(scores32, dim=-1)
weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0).to(dtype)
```

把 NaN 置 0 后，$P=0$、$C=0$；因为四个投影都是 `bias=False`，`out_proj(0)=0`，所以 $U=0$，最终 $Y=T$（对任意 $\alpha$）。实测 `degenerate_all_masked`（`alpha=-0.75`、float 全 0 mask）的输出与 `text_tokens` 逐位相等且全有限。

### 2.4 门控的量级核算：为什么必须零初始化

设 $D=4096$，四个投影用常见初始化 $\sigma\approx0.02$；视觉 token 经 LayerNorm 后每维近似均值 0、标准差 1。逐层估算：

1. $V=W_v\mathrm{LN}_{vis}(V_{is})$：每维标准差 $\approx\sigma\sqrt{D}=0.02\times64=1.28$；
2. $P$ 每行是概率（和为 1）的凸组合，故 $C$ 每维标准差 $\lesssim1.28$；
3. $U=W_o C$：每维标准差 $\approx\sigma\sqrt{D}\times1.28\approx1.28^2\approx1.64$；
4. 文本 hidden 自身 RMS 量级约 1。

于是：

- $\alpha=0$：$\tanh(0)=0$，注入扰动严格为 0，输出与插入前逐位一致，SNR $=\infty$；
- 若误把 $\alpha$ 初始化成 1：$\tanh(1)=0.7616$，每维注入噪声标准差约 $0.7616\times1.64\approx1.25$，与文本信号（std≈1）同量级，SNR $=20\log_{10}(1/1.25)\approx-1.94$ dB——第一步就把等量级噪声灌进残差流，需要额外的 warmup 才能“救回来”。

为什么用 $\tanh$ 而不是直接乘 $\alpha$：$\tanh$ 把门控压到 $(-1,1)$，训练后期不会因为 $\alpha$ 无界增长让 cross-attn 输出爆炸；同时 $\frac{d\tanh(\alpha)}{d\alpha}\big|_{0}=1$，零初始化处梯度尺度无损，门控能以正常速度离开 0（对比 sigmoid：$\sigma(0)=0.5$，若用 sigmoid 门控并零初始化，门控初始输出 0.5 而不是 0，或若对 sigmoid 做偏置修正则会牺牲起点梯度）。

> 说明：判题引擎的 `init_module` 会用确定性随机数重采样二维参数（本仓库实现取 std≈0.15），但**保留全零参数**，所以 `alpha` 在未显式赋值时仍为 0；测试中 `alpha` 非零的 case 会用 `fill_()` 显式写入候选与参考共享的值。上面的 $0.02$ 是 LLM 常见初始化，用于量级直觉，不改变“$\alpha=0$ 严格恒等、$\alpha=1$ 注入量与文本同量级”的结论。

### 2.5 视觉 token 压缩与 cross-attn 显存

Cross-attn 的 K/V 只依赖图像，与已生成的文本无关，因此每张图只需在 Prefill 时算一次，之后所有 Decode 步与多轮对话复用。但它是“每层一份”的：

$$
\text{Visual KV Bytes}=2\times L\times H\times S_{vis}\times D_h\times \text{bytes\_per\_elem}.
$$

以 $L=32,H=32,D_h=128,S_{vis}=576$、FP16 计：

$$
2\times32\times32\times576\times128\times2=301{,}989{,}888\ \text{Byte}\approx288\ \text{MiB}.
$$

对比主 LLM 的文本 KV Cache（$L=32,H_{kv}=8,D_h=128,S=256$、FP16）：$2\times32\times8\times256\times128\times2=33{,}554{,}432\text{ Byte}=32$ MiB。视觉 K/V 是文本 K/V 的约 **9 倍**。这正是端侧 VLM 要先用 T1-05 的 Pixel Unshuffle 把 $S_{vis}$ 从 576 压到 144 的原因：缓存直接 /4，从 288 MiB 降到 72 MiB。

## 3. 维度推演

### 3.1 输入输出契约（与 `meta.yaml` 的 `io_contract` 一致）

| 名称 | shape | dtype | 约束 |
|---|---|---|---|
| `text_tokens` | `[B, S_txt, D]` | float32 / float16 / bfloat16 | Q 来源；支持非连续（transpose 后） |
| `vision_tokens` | `[B, S_vis, D]` | 与 `text_tokens` 一致 | K/V 来源；`S_vis` 与 `S_txt` 可以不同 |
| `vision_mask` | `Optional[B, S_vis]` | bool 或 0/1 浮点 | True/1 表示有效；无效 patch 在 softmax 前用 `-inf` 屏蔽 |
| 输出 `y` | `[B, S_txt, D]` | 与 `text_tokens.dtype` 严格一致 | `alpha=0` 时逐位等于 `text_tokens`；全 mask 样本退化为 `text_tokens` 且无 NaN |

构造：`GatedMultimodalCrossAttn(hidden_size, num_heads=4)`；校验 `hidden_size % num_heads == 0`；`head_dim = hidden_size // num_heads`；成员包括 `ln_text`、`ln_vision`（各一个 `nn.LayerNorm(D)`）、`q_proj`、`k_proj`、`v_proj`、`out_proj`（四个 `nn.Linear(D, D, bias=False)`）、`alpha`（`nn.Parameter(torch.zeros(1))`）。

### 3.2 五个测试用例的 shape

| case | `B` | `S_txt` | `S_vis` | `D` | `H` | `D_h` | `alpha` | mask | 输出 |
|---|---|---|---|---|---|---|---|---|---|
| `normal_aligned` | 2 | 16 | 24 | 32 | 4 | 8 | `None`→0 | 无 | `[2,16,32]`，须逐位等于 text |
| `prime_shape` | 1 | 37 | 13 | 48 | 6 | 8 | 0.6 | 部分（13 中 9 个有效） | `[1,37,48]` |
| `degenerate_all_masked` | 2 | 5 | 7 | 32 | 4 | 8 | -0.75 | 全 0 浮点 | `[2,5,32]`，须逐位等于 text |
| `degenerate_single_text_token` | 1 | 1 | 9 | 32 | 4 | 8 | 0.4 | 无 | `[1,1,32]` |
| `noncontiguous_view` | 2 | 11 | 9 | 32 | 4 | 8 | 0.35 | 无 | `[2,11,32]` |

`prime_shape` 的 `_build_partial_mask` 规则是 `(j+1) % 3 != 0`：$j=0,1$ 有效、$j=2$ 屏蔽，循环到 $j=12$，所以 13 个 patch 中 $j\in\{2,5,8,11\}$ 被屏蔽、9 个有效；两行 mask 相同。

### 3.3 `prime_shape` 的关键中间张量

| 步骤 | 表达式 | shape | 布局 / 说明 |
|---|---|---|---|
| 文本归一化 | `ln_text(text)` | `[1, 37, 48]` | 输出连续 |
| Q 投影 + 分头 | `q_proj(...).view(1,37,6,8).transpose(1,2)` | `[1, 6, 37, 8]` | `ln_text` 输出连续，`.view` 安全；transpose 后非连续 |
| 视觉归一化 | `ln_vision(vision)` | `[1, 13, 48]` | 参考实现对 key、value 各调一次（结果相同） |
| K / V | `k_proj(...).view(1,13,6,8).transpose(1,2)` | `[1, 6, 13, 8]` | 同上，非连续 |
| 打分 | `q @ k.transpose(-1,-2) / sqrt(8)` | `[1, 6, 37, 13]` | 先按输入 dtype 算出，再 `.to(float32)` |
| mask 广播 | `vision_mask.to(bool)[:, None, None, :]` | `[1, 1, 1, 13]` | 广播到 `[1,6,37,13]` |
| 概率 | `softmax(scores32, -1)` → `nan_to_num` → `.to(dtype)` | `[1, 6, 37, 13]` | 全 -inf 行被置 0 |
| 上下文 | `weights @ v` | `[1, 6, 37, 8]` | — |
| 合并头 | `transpose(1,2).reshape(1,37,48)` | `[1, 37, 48]` | `reshape` 自动处理非连续 transpose，无需显式 `.contiguous()` |
| 更新量 | `out_proj(context)` | `[1, 37, 48]` | `bias=False` |
| 门控 | `tanh(alpha.float()).to(dtype)` | 标量 | `tanh(0.6)≈0.53705` |
| 输出 | `text + gate * update` | `[1, 37, 48]` | dtype 与 text 一致 |

### 3.4 退化形状与广播

- **`S_txt=1`（`degenerate_single_text_token`）**：`scores [1,4,1,9]`，Q 只有一行，`weights [1,4,1,9]`，输出 `[1,1,32]`。这是自回归生成时“每步只算一个新文本 token”的 cross-attn 形态；此时 K/V 可以全部来自缓存。
- **`S_txt=37>S_vis=13`**：`scores` 行多列少；每行看 13 个 key，其中 9 个有效。
- **`S_txt=5<S_vis=7`**：若误加 causal mask，行可见数只有 1..5（且 $j\ge5$ 的 patch 无任何文本可见）；正确实现每行看 7 个 key（其中部分被 mask）。
- **全 mask**：对 `all_false` 样本，`weights` 整行 NaN → `nan_to_num` 置 0 → `context=0` → `update=0` → `y=text`。`post_check` 在 `normal_aligned` 与 `degenerate_all_masked` 上用 `torch.equal(out, text)` 做**逐位**检查。
- **非连续输入**：`text = randn((B,D,S_txt)).transpose(1,2)`、`vision = randn((B,D,S_vis)).transpose(1,2)`；两路都是非连续视图。`nn.LayerNorm` 的输出是连续的，因此后面的 `.view(...)` 是安全的；如果省掉 LayerNorm 直接对非连续输入 `.view`，会报 stride 错误。

### 3.5 为什么这里不需要 `repeat_interleave`

本题 Q/K/V 都是 $H$ 个头（没有 GQA），`num_heads` 对三路相同；`S_txt` 与 `S_vis` 只是序列维不同，head 维一一对应。若把本项目其他题目的 GQA 写法搬过来（例如对 K/V 做 `repeat_interleave`），会改变 head 数并破坏 shape。跨模态对齐靠的是 Q 与 K/V 来自不同输入，而不是 head 共享。

## 4. 参考实现逐段精讲

### 4.1 构造与“初始恒等”的三个支点

```python
self.ln_text = nn.LayerNorm(hidden_size)
self.ln_vision = nn.LayerNorm(hidden_size)
self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
self.alpha = nn.Parameter(torch.zeros(1))
```

- **两套 LayerNorm**：文本流与视觉流来自不同分布（文本是 embedding/LLM hidden，视觉是 ViT 输出），各用一套仿射变换避免统计量与尺度互相污染。
- **四个 `bias=False`**：门控为 0 时 `0 * update` 恒为 0 不依赖 bias；但当全 mask 且 `alpha != 0` 时，`weights=0 → context=0`，只有 `out_proj` 无 bias 才能保证 `update=0`，从而 `y=text`。这是“全 mask 退化为恒等”的必要条件。
- **`alpha` 形状 `[1]`、初始 0**：`tanh(alpha)` 是标量门控，广播到 `[B,S_txt,D]`；初始 0 保证 step 0 严格恒等。

### 4.2 forward 入口校验

```python
if text_tokens.dim() != 3 or vision_tokens.dim() != 3:
    raise ValueError("text_tokens / vision_tokens 必须是 [B, S, D] 三维张量")
batch, text_len, hidden = text_tokens.shape
vis_batch, vision_len, vis_hidden = vision_tokens.shape
if vis_batch != batch or vis_hidden != hidden or hidden != self.hidden_size:
    raise ValueError(...)
```

这里显式校验两路 batch 一致、hidden 一致、且等于构造时的 `hidden_size`。参考实现没有校验 `text_tokens.dtype == vision_tokens.dtype`（契约要求一致，测试也满足），但会在类型提升时把结果 dtype 弄成提升后的类型；写自己的实现时建议校验或统一 cast。

### 4.3 Q/K/V 的来源与投影

```python
query = self.q_proj(self.ln_text(text_tokens)).view(batch, text_len, heads, head_dim).transpose(1, 2)
key = self.k_proj(self.ln_vision(vision_tokens)).view(batch, vision_len, heads, head_dim).transpose(1, 2)
value = self.v_proj(self.ln_vision(vision_tokens)).view(batch, vision_len, heads, head_dim).transpose(1, 2)
```

- Q 来自 `ln_text(text_tokens)`，K、V 来自 `ln_vision(vision_tokens)`——这是 cross-attention 的语义核心。若 K/V 误用文本、或 Q 误用视觉，要么输出长度变成 `S_vis`、与 `text_tokens` 残差相加时形状不匹配（crash），要么语义反了（静默）。
- 参考实现在这里对 `ln_vision(vision_tokens)` 调用了两次（K 一次、V 一次），数值完全相同，只是重复计算了一层 LayerNorm；生产实现会先算一次 `vision_normed = self.ln_vision(vision_tokens)` 再分别投影（`buggy_2.py` 就是这么写的）。这属于无害的性能差异，不影响数值。
- `q_proj` 输出是连续的，所以 `.view(batch, text_len, heads, head_dim)` 安全；`transpose(1,2)` 后得到的 `[B,H,L,D_h]` 非连续，但紧接着 `torch.matmul` 可直接消费转置视图，参考实现没有在这里 `.contiguous()`。

### 4.4 打分、mask、softmax 与 NaN 治理

```python
scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(head_dim)
scores32 = scores.to(torch.float32)
if vision_mask is not None:
    valid = vision_mask.to(torch.bool)[:, None, None, :]
    scores32 = scores32.masked_fill(~valid, float("-inf"))
weights = torch.softmax(scores32, dim=-1)
weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0).to(dtype)
```

- `scores` 形状 `[B,H,S_txt,S_vis]`：**没有任何 causal mask**，只有可选的 `vision_mask`。
- `vision_mask` 支持 bool 或 0/1 浮点：`.to(torch.bool)` 把非 0 当 True；参考实现校验其 shape 恰为 `(batch, vision_len)`，然后广播成 `[B,1,1,S_vis]`。
- `-inf` 屏蔽必须在 softmax 之前：`exp(-inf)=0`，不参与分母。
- `softmax` 在 float32 中做（`scores32`），避免低精度下 `exp` 上溢；再 `nan_to_num` 把全 mask 行的 NaN 置 0，最后 `.to(dtype)` 还原输入 dtype。
- 注意 `nan_to_num` 同时把 `posinf/neginf` 置 0，防止极端输入把 inf 带进后续；正常有有效 patch 的行不会触发。
- 与 T1-03/T1-04 的差异：那两题在 matmul **之前**把 q/k 转 float32，本题参考实现是先按输入 dtype 做 `matmul` 再 cast scores。FP32 输入下完全等价；若输入 FP16 且 `S_vis` 很大，前者更稳，自己实现时可以把 q/k 提前 cast 到 float32。

### 4.5 输出投影与门控残差

```python
context = torch.matmul(weights, value)
context = context.transpose(1, 2).reshape(batch, text_len, hidden)
update = self.out_proj(context)
gate = torch.tanh(self.alpha.to(torch.float32)).to(dtype)
return text_tokens + gate * update
```

- `weights @ value`：`[B,H,S_txt,S_vis] @ [B,H,S_vis,D_h] → [B,H,S_txt,D_h]`。
- `transpose(1,2)` 后 `[B,S_txt,H,D_h]` 非连续；`.reshape(batch, text_len, hidden)` 在非连续输入上会自动连续化（等价于 `transpose(...).contiguous().reshape(...)`），所以这里没有显式 `.contiguous()`。
- `gate = tanh(alpha.float()).to(dtype)`：`alpha` 是 float32，先算 tanh 再 cast 到输入 dtype，保证 `gate * update` 与 `text_tokens` 同 dtype（否则 FP16 text + FP32 标量乘 FP16 update 可能得到 FP32 输出，违反 dtype 契约）。
- `text_tokens + gate * update`：残差相加。当 `gate=0` 时，只要 `update` 有限（全 mask 下已置 0），结果逐位等于 `text_tokens`。

### 4.6 不变量与检查点

1. **零门控恒等**：`alpha=0` 时 `y` 与 `text_tokens` 逐位相等（测试用 `torch.equal`）；部分 mask 下同样成立（`test_alpha_zero_is_exact_identity` 同时测无 mask 与部分 mask）。
2. **全 mask 恒等**：任意非零 `alpha`、全 0 mask 下，`y` 与 `text_tokens` 逐位相等且有限。
3. **mask 严格性**：被屏蔽 patch 的数值任意变化都不影响输出（权重严格为 0）。
4. **非因果性**：只保留最后一个视觉 patch 有效时，第 0 个文本 token 的输出相对 `text_tokens` 必须有非零变化（`test_cross_attention_is_not_causal` 断言 `delta[:,0].max() > 1e-6`）。
5. **输出长度**：对 `(3,17),(1,9),(12,12),(37,13)` 等组合，输出长度恒为 `S_txt`、dtype 与 text 一致、全有限。
6. **梯度**：`text_tokens`、`vision_tokens`、四个投影、两套 LayerNorm 的 weight/bias、以及 `alpha` 都有有限梯度；`alpha.grad` 非零（因为 `tanh'(0.5)=1-\tanh^2(0.5)\approx0.786` 非零，且 update 非零），测试 `test_gradients_flow_to_inputs_params_and_alpha` 显式检查。
7. **mask 类型**：bool 与 0/1 浮点等价（全 mask 用例用 float 0 覆盖非 bool 输入契约）。

## 5. 静默 Bug 复盘

### 5.1 变体 1：Cross-Attention 误加语言模型的下三角 Causal Mask

- **注入的根因**：`buggy_1.py` 在 `[S_txt, S_vis]` 的 scores 上额外叠加 `torch.tril(torch.ones(text_len, vision_len, dtype=torch.bool))`，即第 $i$ 个文本 token 只能看到 $j\le i$ 的视觉 patch。
- **为什么静默**：mask 只做 `-inf` 填充，形状、dtype、有限性全部合法；`alpha=0` 的 `normal_aligned` 因门控为 0 完全看不出；`degenerate_all_masked` 中所有 patch 本就被屏蔽，causal 与否都得到 0 权重，也通过。只有 `alpha` 非零且视觉 patch 有效时，靠前文本 token 的视觉上下文被截断，输出静默偏离。
- **数字影响**：`prime_shape`（`S_txt=37,S_vis=13`，9 个有效 patch）下，正确每行可见 9 个有效 patch；加 causal 后第 0 行只能看 $j=0$（1 个，恰好有效），平均每行可见有效 patch 数只有 $281/37\approx7.59$（$281=1+2+2+3+4+4+5+6+6+7+8+8+9+24\times9$），平均损失约 15.6% 的视觉上下文（$(9-7.59)/9\approx15.6\%$）；`degenerate_single_text_token`（`S_txt=1,S_vis=9`）更极端：第 0 行只能看 $j=0$，9 个 patch 里只看 1 个（11%）。此外任何 $j\ge S_{txt}$ 的 patch 对所有文本 token 都不可见。
- **最小修复**：删除 `causal` 的构造与 `masked_fill`，只保留可选的 `vision_mask`：
```python
if vision_mask is not None:
    valid = vision_mask.to(torch.bool)[:, None, None, :]
    scores32 = scores32.masked_fill(~valid, float("-inf"))
```
- **测试如何抓住**：Gate 3 在 `prime_shape` 上最大绝对差 1.55138 → `NUMERICAL_FAIL`；`degenerate_single_text_token` 差 0.743686、`noncontiguous_view` 差 0.825415；`normal_aligned` 与 `degenerate_all_masked` 通过。pytest 的 `test_cross_attention_is_not_causal`（只让最后一个 patch 有效，断言第 0 个文本 token 的 delta > 1e-6）能直接拦住：buggy 的第 0 行只能看到被屏蔽的 $j=0$，权重全 0，输出等于 `text_tokens`，delta 为 0，断言失败。

### 5.2 变体 2：K/V 两路投影矩阵用反

- **注入的根因**：`buggy_2.py` 中 Q 正常来自文本，但视觉侧写成 `key = self.v_proj(ln_vision(vis))`、`value = self.k_proj(ln_vision(vis))`，即 K/V 的投影矩阵互换。四个投影都是 `D→D`，形状完全相同，输出长度仍由 Q 决定（`S_txt`），dtype/有限性全部合法。
- **为什么静默**：`alpha=0` 时门控关断，输出仍逐位等于 text；全 mask 时权重为 0，输出仍等于 text；形状、梯度都正常。只有 `alpha` 打开且视觉有效时，attention logits 是用“value 投影”算的、加权和乘到“key 投影”上，两路语义错配，输出静默错误。
- **关于 meta 中“误用 vision_tokens 做 Query”的说明**：manifest 的原始描述是“误用 vision_tokens 做 Query”，但若按字面实现，输出长度会变成 `S_vis`；当 `S_txt != S_vis` 时 `text + update` 立刻抛 shape mismatch（crash，而非静默）。例如 LLaVA-1.5 配置下视觉 576 token、文本约 256 token，`[B,576,D] + [B,256,D]` 必然报错。因此 `buggy_2` 取同一根因族里唯一能静默的形态：K/V 投影互换。讲义与代码以 `buggy_2.py` 的实际实现为准。
- **最小修复**：`key = self.k_proj(vision_normed)`、`value = self.v_proj(vision_normed)`。
- **测试如何抓住**：Gate 3 在 `prime_shape` 上最大绝对差 1.71248 → `NUMERICAL_FAIL`；`degenerate_single_text_token` 差 0.39789、`noncontiguous_view` 差 0.516868；`normal_aligned`、`degenerate_all_masked` 通过。pytest 中 `test_cross_attention_is_not_causal` 对 buggy_2 仍能通过（权重非零、只是算错），所以它主要靠 Gate 3 的数值比对与 `post_check` 的恒等断言之外的部分来抓。

### 5.3 Bug 复盘总表

| 变体 | 根因 | 触发条件 | 被哪个 case 抓到 | 修复方式 |
|---|---|---|---|---|
| `buggy_1.py` | `[S_txt,S_vis]` scores 误加 `tril` causal mask | `alpha≠0` 且有效视觉 patch 存在；`alpha=0`、全 mask 时不可见 | `prime_shape`（1.55138）、`degenerate_single_text_token`（0.743686）、`noncontiguous_view`（0.825415）；`normal_aligned`、`degenerate_all_masked` 通过 | 删除 causal mask，只保留 `vision_mask` |
| `buggy_2.py` | 视觉侧 K/V 投影矩阵互换（`k=v_proj(...)`、`v=k_proj(...)`） | `alpha≠0` 且有效视觉 patch 存在；`alpha=0`、全 mask 时不可见 | `prime_shape`（1.71248）、`degenerate_single_text_token`（0.39789）、`noncontiguous_view`（0.516868）；`normal_aligned`、`degenerate_all_masked` 通过 | `key=k_proj(vision_normed)`、`value=v_proj(vision_normed)` |

## 6. 面试防伪追问

### 追问 1：为什么在冻结预训练 LLM、插入多模态 Cross-Attention 层时，要把门控标量初始化为 0？用 tanh 而不是直接乘 alpha 或 sigmoid 有什么讲究？

**标准回答**：这是 Flamingo 的“无害插入”技巧：新增 cross-attn 层在 step 0 必须严格等于恒等映射，让冻结 LLM 的行为与插入前逐位一致；否则随机初始化的视觉特征会立刻污染 hidden state，导致 loss 尖峰。Flamingo 论文 Figure 3 对比了带 tanh 门控与不带门控的训练 loss 曲线：不带门控时 loss 出现明显 spike、收敛更差；加 tanh gating 后平滑收敛。tanh 把门控限制在 $(-1,1)$，训练后期不会因为 $\alpha$ 无界增长让 cross-attn 输出爆炸；同时 $\tanh'(0)=1$，门控一开始就以完整梯度尺度离开 0。sigmoid 在 0 处只有 0.5，若用 sigmoid 门控且不修正偏置，初始输出是 $0.5\cdot\text{update}$ 而不是 0；若学 $\alpha$ 直接乘，则没有界、易发散。

**数字核算**：设 $D=4096$、$W_o$ 用 $\sigma=0.02$ 初始化、视觉 token 经 LayerNorm 后每维 std≈1：$V=W_v\mathrm{LN}(V_{is})$ 每维 std≈$\sigma\sqrt{D}=1.28$；$A$ 是行和为 1 的凸组合，故 $(AV)$ 每维 std≲1.28；$U=W_o(AV)$ 每维 std≈$\sigma\sqrt{D}\times1.28\approx1.64$；文本 hidden 自身 std≈1。$\alpha=0$：$\tanh(0)=0$，注入为 0，SNR $=\infty$（严格恒等）。若误初始化 $\alpha=1$：$\tanh(1)=0.7616$，每维注入噪声 std≈$0.7616\times1.64\approx1.25$，与文本信号同量级，SNR $=20\log_{10}(1/1.25)\approx-1.94$ dB，等于第一步就把等量级噪声灌进残差流。

### 追问 2：Flamingo 式 cross-attention 为什么必须让 Q 来自文本、K/V 来自视觉？把 Query 换成 vision_tokens 会怎样？

**标准回答**：根本原因是**输出序列长度必须与残差相加的对象一致**。文本流是宿主，我们要把图像信息注入每个文本 token 的表示，输出必须是 `[B,S_txt,D]`；只有 Q 来自文本，注意力输出长度才是 `S_txt`。若用 `vision_tokens` 做 Query，输出长度变成 `S_vis`，而视觉 patch 数与文本长度没有任何相等保证，`text + update` 会立刻形状不匹配；即使强行相等，语义也反了——那是在问“每个图像 patch 该吸收多少文本信息”，而不是“每个文本 token 该检索哪块图像”。另外 K/V 只依赖图像，可按图缓存并跨 Decode 步/多轮对话复用；Q 随 prompt 变化，无法缓存。

**数字核算**：典型 LLaVA-1.5 配置：图像 336×336、patch 14 → 24×24=576 个视觉 token；文本 prompt 平均约 256 token。正确方向：Q `[B,256,D]` × K/V `[B,576,D]` → 输出 `[B,256,D]`，可与 text 相加；反向：Q `[B,576,D]` × K/V `[B,256,D]` → 输出 `[B,576,D]`，与 `[B,256,D]` 相加抛 shape mismatch（576 vs 256）。这正是 `buggy_2` 没有按字面实现“vision 做 Query”的原因：字面版会 crash，违反静默 bug 铁律。

### 追问 3：Flamingo 式 cross-attn 在推理时 K/V 该怎么缓存？一层占多少显存？为什么说它是端侧 VLM 的显存黑洞？

**标准回答**：cross-attn 的 K/V 只依赖图像、与已生成文本无关，因此每张图只需在 Prefill 时算一次，之后所有 Decode 步复用（multi-turn 也复用）。但它是“每层一份”的：总共 $2\cdot L\cdot H\cdot S_{vis}\cdot D_h$ 个元素，与主 LLM 的 KV Cache 一样是 $O(S_{vis})$ 的显存开销，而视觉 token 数通常远大于单轮文本长度（576 vs 256）。工程上常用三种手段降压：(1) 先用 Pixel Shuffle / Pooling 把 $S_{vis}$ 压 4 倍（576→144 时缓存直接 /4）；(2) 跨层共享同一份 K/V，或像 Flamingo 的 Perceiver Resampler 把任意数量 patch 压成固定数量 latent；(3) 把 cross-attn K/V 放 CPU / 分页换入（代价是 decode 延迟）。

**数字核算**：32 层、$H=32$、$D_h=128$、$S_{vis}=576$、FP16：单层 K $=32\times576\times128=2{,}359{,}296$ 个元素 $=4.72$ MB（十进制），单层 V 同尺寸 → 9.44 MB/层；32 层合计 $2\times32\times32\times576\times128\times2=301{,}989{,}888$ Byte $\approx288$ MiB。对比主 LLM 的文本 KV Cache（32 层、$H_{kv}=8$、$D_h=128$、$S=256$）：$2\times32\times8\times256\times128\times2=33{,}554{,}432$ Byte $=32$ MiB。视觉 K/V 约是文本 K/V 的 **9 倍**；$576\to144$ 后从 288 MiB 降到 72 MiB。注：`meta.yaml` 中“568->144”是笔误，应为 576→144。

### 追问 4（meta 之外）：如果把这个 cross-attn 层插进 32 层、$D=4096$、$H=32$ 的 LLM 每一层，Decode 每 token 的计算量与显存增量大概多少？瓶颈在哪？

**标准回答**：每层新增 4 个 $D\times D$ 的 `bias=False` 投影（Q、K、V、out），参数量 $4D^2=4\times4096^2=67.1$ M，FP16 权重 134.2 MB/层；32 层新增 $32\times134.2\text{ MB}\approx4.29$ GB 权重。Decode 时 K/V 可缓存，每步每层只需算 Q 投影（$2D^2$ FLOPs）与 out 投影（$2D^2$ FLOPs），再加一次 QKᵀ（$2\cdot H\cdot D_h\cdot S_{vis}=2 D S_{vis}$）与 AV（同量级）；合计约 $4D^2+4DS_{vis}\approx67.1\text{ M}+9.4\text{ M}\approx76.5$ MFLOP/层/token；32 层约 2.45 GFLOP/token。权重读取 4.29 GB + 每层视觉 K/V 9.44 MB（32 层共 302 MB），总流量约 4.59 GB/token，在 3.35 TB/s 上理论上限约 1.37 ms/token；算术强度约 $2.45\times10^9/4.59\times10^9\approx0.53$ FLOP/Byte，是极度 Memory-bound，且权重占流量约 93%。因此插层数量、是否跨层共享投影/KV、以及视觉 token 压缩率，直接决定端侧 VLM 的 decode 延迟；这也是 Flamingo 用 Perceiver Resampler 把 $S_{vis}$ 压成固定数量、并用跨层共享/稀疏插层控制参数量的原因。

## 7. 常见误区与边界清单

1. **`alpha` 没有零初始化或不是可学习参数**。错误写法：`self.alpha = torch.zeros(1)`（普通张量，不在 `parameters()` 里，`alpha.grad` 为 None）、或随机初始化、或写死 `0.0`。正确写法：`self.alpha = nn.Parameter(torch.zeros(1))`，形状 `[1]`；`alpha=0` 时必须逐位等于 `text_tokens`（测试用 `torch.equal`，不是 `allclose`）。对应 edge case：学习目标里的“初始恒等残差”。
2. **Q/K/V 来源写错或长度假设错误**。错误写法：用 `vision_tokens` 做 Q、或假设 `S_txt == S_vis`、或输出长度取 `S_vis`。正确写法：Q 来自 `ln_text(text_tokens)`、K/V 来自 `ln_vision(vision_tokens)`；输出 `[B,S_txt,D]`；测试 `prime_shape` 37 vs 13、`degenerate_single_text_token` 1 vs 9 都要求 `S_txt != S_vis`。
3. **`vision_mask` 用 0 填充或不屏蔽 key**。错误写法：`scores = scores * mask`（事后乘 0 类似 T1-03 的问题）、`scores + (1-mask)*0`、把 mask 广播错维（`[B,S_vis]` 直接加到 `[B,H,S_txt,S_vis]` 会因维数不匹配报错，或错加到文本维）。正确写法：`valid = vision_mask.to(torch.bool)[:, None, None, :]`，softmax 前 `masked_fill(~valid, float("-inf"))`。对应 edge case：无效 patch 必须在 softmax 前用 `-inf` 屏蔽。
4. **全 mask 样本出现 NaN**。错误写法：只做 `softmax` 不做 `nan_to_num`，或认为 `alpha=0` 能挡住 NaN。正确写法：`weights = torch.nan_to_num(softmax(...), nan=0.0, posinf=0.0, neginf=0.0)`；并确保 `out_proj` 无 bias，使 `update=0`、输出退化为 text。对应 edge case：全 mask 样本输出退化为 `text_tokens` 且无 NaN。
5. **误加 causal mask**。错误写法：`scores.masked_fill(~torch.tril(torch.ones(S_txt,S_vis)), -inf)`。现象：第 0 个文本 token 只能看第 0 个视觉 patch；`S_vis>S_txt` 时后面的 patch 对所有 token 不可见。正确写法：cross-attn 只受 `vision_mask` 约束，不加任何下三角；`test_cross_attention_is_not_causal` 专门验证。
6. **非连续输入直接 `.view()`**。错误写法：对 transpose 后的 `text_tokens`/`vision_tokens` 直接 `.view(batch, len, heads, head_dim)`；会因 stride 不兼容报错（本题先过 LayerNorm，输出已连续，所以 `view` 安全；若省掉 LN 就会踩坑）。正确写法：用 `reshape`，或在进入分头前显式 `.contiguous()`；`noncontiguous_view` 对两路输入同时测。
7. **requires_grad 断链或漏掉 alpha**。错误写法：把 `alpha` 放在 `torch.no_grad()` 里、对 `ln_vision` 输出 `.detach()`、或用 `torch.tensor(float(self.alpha))` 重新包一层（梯度断）。正确写法：直接 `torch.tanh(self.alpha.to(torch.float32))`；测试检查两路输入、所有参数（含 `alpha`）都有有限梯度且 `alpha.grad` 非零。
8. **门控与 dtype 不匹配**。错误写法：`gate = torch.tanh(self.alpha)`（float32）直接乘 FP16 的 `update`，再与 FP16 `text` 相加，结果可能被提升成 float32，违反“输出 dtype 与 text 严格一致”。正确写法：`gate = torch.tanh(self.alpha.to(torch.float32)).to(dtype)`；`weights` 也要 `.to(dtype)` 后再与 value 相乘。
9. **两路共用一套 LayerNorm 或用错 LN**。错误写法：`self.ln = nn.LayerNorm(D)` 同时归一化文本和视觉，或 K/V 错用 `ln_text`。现象：文本与视觉的均值/方差统计被混在一起，且归一化参数无法分别适配两种模态；数值可能仍有限但输出偏差。正确写法：`ln_text`、`ln_vision` 各一套，跨模态只通过 Q×Kᵀ 交互。
10. **在 `out_proj` 上加 bias 或忘记 `bias=False`**。错误写法：`self.out_proj = nn.Linear(D, D)`（默认 bias=True）。现象：`alpha=0` 时 `0*update` 仍为 0（看起来没事），但全 mask + 非零 `alpha` 时 `update = bias`，输出 `text + gate*bias ≠ text`，`degenerate_all_masked` 的逐位断言失败。正确写法：四个投影都 `bias=False`。
11. **mask 接入顺序/类型**。错误写法：把 `vision_mask` 当作 `1=屏蔽`（与契约相反），或对浮点 mask 用 `masked_fill(vision_mask, -inf)`（浮点 0/1 不能当 bool 索引，0 会被当 False、非 0 当 True，结果语义反了）。正确写法：统一 `vision_mask.to(torch.bool)` 表示“有效”，再用 `~valid` 屏蔽；测试既用 bool 部分 mask，也用 float 全 0 mask。
12. **性能陷阱**：每次 forward 都重算 `ln_vision(vision_tokens)` 两次（参考实现如此，为可读性）、Decode 每步重算视觉 K/V（应缓存）、或把 `context` 先 `.contiguous()` 再 reshape（多余拷贝）。生产实现应缓存 `vision_normed`、按图像缓存 K/V，并把 Q 与 K/V 投影融合进 kernel。

## 8. 延伸与关联

### 关联题目

- **T1-05 · ViT 纯张量 Patch Embedding 与端侧 4x Pixel Shuffle 视觉压缩器**：本题的 `vision_tokens` 来源；Pixel Unshuffle 把 `S_vis` 压 4 倍后，cross-attn 的 K/V 缓存与打分矩阵同步缩小。
- **T1-03 · 带 Causal Mask 的 Grouped-Query Attention (GQA)**：self-attention 的对照面——那题必须加 causal mask，本题绝不能加；两题一起学能彻底分清“什么场景该有 causal”。
- **T1-07 · 带可学习温度系数截断的对称 CLIP InfoNCE 对比学习 Loss**：另一条多模态对齐路线：用对比学习把视觉塔与文本塔拉到同一空间，再交给 projector/LLM；可与本题的 cross-attn 对齐互为补充。
- **T2-01 · 多轮对话 SFT Shift-Logits 交叉熵 Loss**：多模态 SFT 时，图像 patch 与用户 prompt 位置的 labels 置 `-100`，只有 Assistant 回答产生 loss；本题的 cross-attn 用于把视觉信息注入这些回答位置。
- **T2-02 · LoRA 低秩适配线性层**：同样讲“初始恒等”的适配器设计（`B=0`），与本题 `alpha=0` 的思想互为镜像。
- **T3-01 · 单趟分块 Online Softmax 与 FlashAttention 原型**：把 `[B,H,S_txt,S_vis]` 的显式打分矩阵分块计算，是长视觉序列下的下一步优化。

### 推荐论文与源码

- **Flamingo**：Alayrac et al., *Flamingo: a Visual Language Model for Few-Shot Learning*, NeurIPS 2022（tanh-gated cross-attention、Perceiver Resampler、冻结 LLM 的无害插入）。
- **Perceiver / Perceiver IO**：Jaegle et al., *Perceiver: General Perception with Iterative Attention*, 2021（把任意长度输入压到固定 latent 的 cross-attention 结构）。
- **LLaVA**：Liu et al., *Visual Instruction Tuning*, NeurIPS 2023；**LLaVA-1.5**：Liu et al., *Improved Baselines with Visual Instruction Tuning*, 2023（MLP projector 路线）。
- **BLIP-2**：Li et al., *BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models*, 2023（Q-Former）。
- **Qwen-VL**：Bai et al., *Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond*, 2023（cross-attention adapter）。
- **LayerNorm**：Ba et al., *Layer Normalization*, 2016。
- **PyTorch 文档**：`torch.nn.LayerNorm`、`torch.nn.functional.layer_norm`、`torch.nan_to_num`、`torch.nn.Parameter`。

### 下一题怎么学

先独立在 `starter.py` 里实现 `GatedMultimodalCrossAttn`，写完后做三个自检：`alpha=0` 时输出是否用 `torch.equal` 等于 `text_tokens`；全 mask 且 `alpha=-0.75` 时是否也逐位等于 `text_tokens` 且无 NaN；`S_txt=37,S_vis=13` 时输出 shape 是否为 `[1,37,48]`。通过后再学 T1-07 看“对比学习对齐”的路线，或学 T2-01 看视觉 token 在 SFT loss 中的掩码处理；若想深入系统，读 Flamingo 的 gated cross-attention 与 Perceiver Resampler 章节，并算一算把 576 个视觉 token 压成 64 个 latent 对 KV 缓存的影响。

## 9. 自测题

**Q1（数值核算）** 设 $D=4096$、投影初始化 $\sigma=0.02$、视觉 token 经 LayerNorm 后每维 std≈1。估算 `update` 每维 std；并计算 $\alpha=0.6$、$\alpha=-0.75$、$\alpha=1$ 时的门控值与注入噪声 std；$\alpha=1$ 时相对文本（std≈1）的 SNR 是多少 dB？

**Q2（找错题）** 下面是一段 Gated Cross-Attention 实现，在 `alpha=0` 与全 mask 用例上“看起来正常”，但有至少三处错误。请指出并修复：

```python
scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(head_dim)
causal = torch.tril(torch.ones(text_len, vision_len, dtype=torch.bool))
scores = scores.masked_fill(~causal, float("-inf"))
if vision_mask is not None:
    scores = scores.masked_fill(~vision_mask.to(torch.bool)[:, None, None, :], float("-inf"))
weights = torch.softmax(scores, dim=-1).to(dtype)
update = self.out_proj(torch.matmul(weights, value).transpose(1, 2).reshape(batch, text_len, hidden))
return text_tokens + torch.tanh(self.alpha) * update
```

**Q3（手算题 + 设计）** 设 $S_{txt}=3$、$S_{vis}=4$：若错误地加 `tril(S_txt,S_vis)`，三行分别能看到哪些视觉 patch？哪个 patch 永远不可见？若 `vision_mask` 全为 False、`alpha=0.5`，正确实现的输是什么？为什么 `alpha=0` 也不能省略 NaN 处理？

**Q4（设计取舍）** `S_txt=1`（单步 Decode）时，cross-attn 每层每步的计算量由哪几部分组成？为什么说 K/V 可以“每张图只算一次”，而 Q 不行？用 $D=4096,H=32,D_h=128,S_{vis}=576$、FP16 估算此时的算术强度。

<details>
<summary>参考答案（先独立做完再看）</summary>

**A1**：$\sigma\sqrt{D}=0.02\times64=1.28$，所以 $V$ 每维 std≈1.28；$U=W_o(AV)$ 每维 std≈$\sigma\sqrt{D}\times1.28=1.28^2\approx1.64$。门控：$\tanh(0.6)\approx0.53705$，$\tanh(-0.75)\approx-0.63515$，$\tanh(1)\approx0.76159$。注入噪声 std：$\alpha=1$ 时约 $0.7616\times1.64\approx1.25$；$\alpha=0.6$ 时约 $0.537\times1.64\approx0.88$；$\alpha=-0.75$ 时幅度约 $0.635\times1.64\approx1.04$（符号为负）。$\alpha=1$ 时 SNR $=20\log_{10}(1/1.25)\approx-1.94$ dB，说明随机初始化（非零门控）会在第一步注入与文本同量级的噪声；$\alpha=0$ 时注入严格为 0。

**A2**：三处错误。
1. 误加 causal mask：`causal = tril(ones(text_len, vision_len))` 让第 $i$ 行只能看 $j\le i$ 的 patch，图像 patch 没有先后顺序，必须删掉这两行（只保留 `vision_mask`）。
2. 没有 `nan_to_num`：全 mask 行 softmax 得到 NaN，`0 * NaN = NaN`，即使 `alpha=0` 也会污染输出；应在 softmax 后加 `weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)`。
3. `out_proj` 不能带 bias（若构造时用了默认 `nn.Linear(D,D)`）：全 mask 且 `alpha≠0` 时 `context=0` 但 `update=bias`，输出不等于 `text_tokens`；应使用 `bias=False`。
另外建议：`gate = torch.tanh(self.alpha.to(torch.float32)).to(dtype)`，避免 FP16 下 `gate * update` 的 dtype 被提升；`scores` 最好在 float32 中做 softmax（此处 `softmax` 前若 scores 是 FP16 应先 `.float()`，再在最后 `.to(dtype)`）。

**A3**：`tril(3,4)` 为行 0 `[T,F,F,F]`、行 1 `[T,T,F,F]`、行 2 `[T,T,T,F]`：第 0 行只看 patch 0，第 1 行看 0~1，第 2 行看 0~2；patch 3（下标 3）对所有文本 token 都不可见。全 mask + `alpha=0.5` 时，正确实现把整行 $-\infty$ 的 softmax NaN 置 0，`weights=0 → context=0 → update=0`（`out_proj` 无 bias），所以输出逐位等于 `text_tokens`，且全有限。`alpha=0` 不能省略 NaN 处理：`gate=0` 时表达式是 `0 × NaN`，按 IEEE 754 等于 NaN，残差流会被污染，因此必须在 softmax 后、乘 value 前把 NaN 置 0。

**A4**：`S_txt=1` 时：
- Q 投影：$2D^2$ FLOPs；out 投影：$2D^2$ FLOPs；QKᵀ：$2\cdot H\cdot D_h\cdot S_{vis}=2D S_{vis}$ FLOPs；AV 同量级 $2D S_{vis}$。K/V 投影已在 Prefill 时按图算过一次，Decode 每步不需要重算。
- 数值：$4D^2=4\times4096^2=67.1$ MFLOP；$4D S_{vis}=4\times4096\times576\approx9.44$ MFLOP；合计约 76.5 MFLOP/层/token。
- 权重读取：Q/o 两个 $D\times D$ 矩阵 FP16 $=2D^2\times2\text{B}=67.1$ MB；视觉 K/V 缓存（每层）$=2\times H\times S_{vis}\times D_h\times2\text{B}=2\times32\times576\times128\times2=9.44$ MB；合计约 76.5 MB → 算术强度 $\approx76.5\times10^6/76.5\times10^6\approx1.0$ FLOP/Byte（若把每层权重与 K/V 都算上，量级约 1），远低于 H100 约 300 的脊点，是极度 Memory-bound；在 3.35 TB/s 下每层每 token 理论下限约 $76.5\text{ MB}/3.35\text{ TB/s}\approx22.8\ \mu\text{s}$。
- K/V 之所以能只算一次：K/V 只由图像决定，与已生成文本无关，因此 Prefill 时算好后缓存在显存/CPU，后续所有 Decode 步与多轮对话复用；Q 由当前文本 hidden 投影而来，每步都变，必须每步重算。这也是 cross-attn 适合跨层共享/压缩视觉 token（T1-05）的原因。

</details>
