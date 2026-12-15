# T1-07 · 带可学习温度系数截断的对称 CLIP InfoNCE 对比学习 Loss · 教学讲义

> 难度 Easy / 限时 20 min / 考点 `clip`、`infonce`、`contrastive-learning`、`temperature`、`l2-normalize`、`symmetric-loss` / 对应场景：CLIP / OpenCLIP / SigLIP 的图文对比对齐预训练，是 VLM 视觉塔与文本塔对齐的核心目标函数。

## 0. 学习目标

- 能手写带 eps 保护的 L2 归一化、log 空间温度 `exp → clamp(100)`、`[B,B]` 余弦相似度 logits、i2t/t2i 双向交叉熵（`logits - logsumexp`）与 0 维 float32 标量输出。
- 能解释每一处数值保护（L2 归一化、`eps=1e-12`、`clamp(max=100)`、`logsumexp` 减行最大值、float32 统计量）分别在防什么事故。
- 能证明三条性质：特征整体缩放不改变 loss；全 0 特征 loss 恰为 $\ln B$；对称相似度矩阵下“单向与双向”前向相同、但梯度不同。
- 能定位“漏 L2 归一化”和“漏反向项”两类静默 bug，并解释后者为什么在前向逐位一致时仍会被梯度比对抓住。

## 1. 题目在考什么

### 考点定位

CLIP 的 InfoNCE 公式只有几行，但处处是工程细节，面试官通常沿四条线追问：

1. **为什么必须归一化**：不归一化时 logits 量级 $=$ 温度 × 两个特征模长之积，特征模长放大 10 倍 logits 放大 100 倍，softmax 立刻饱和成 one-hot，交叉熵趋近 0、梯度消失——loss 曲线“漂亮”地降到 0，模型却学不到东西。
2. **温度参数为什么存 log 空间、为什么 clamp**：$\tau$ 与 $1/\tau$ 互为倒数，直接学 $\tau$ 时梯度尺度随 $\tau^2$ 变化；存 `logit_scale = log(1/τ)` 等价于乘性更新；前向 `exp` 后 `clamp(max=100)` 对应 $\tau\ge0.01$，既防 `exp` 上溢成 `inf/NaN`，又防 softmax 饱和导致温度参数学不回来。
3. **为什么必须对称双向**：只算 i2t 时，text encoder 只能从“列方向”间接拿到梯度，两个塔的学习信号不对称；对称平均让 i2t 与 t2i 各占一半。更微妙的是：当相似度矩阵对称时，单向与双向的**前向完全一样**，只有反向梯度不同——这是“前向静默、反向露馅”的典型。
4. **为什么用 `[B,B]` 全局矩阵**：B 是 global batch，logits 与反向保存的 softmax 概率都是 $O(B^2)$ 显存；这是 SigLIP 用成对 sigmoid 替代 softmax 的直接动机。

### 与真实系统的对应

- **CLIP（Radford et al., 2021）**：双塔分别编码图像与文本，L2 归一化后做 `scale * I @ T^T`，对角线为正样本；温度参数 `logit_scale` 初始化为 $\log(1/0.07)\approx2.6593$（$\tau=0.07$），可学习；损失为对称交叉熵。
- **OpenCLIP / HuggingFace CLIPModel**：同样的 `logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))` 与 `exp().clamp(max=100)`；分布式训练先 `all_gather` 各卡特征拼出全局 `[B_global, D]` 再算 $B_{global}^2$ logits。
- **SigLIP（Zhai et al., 2023）**：把 softmax 换成成对 sigmoid 二分类，每对 $(i,j)$ 独立判断是否匹配，不需要行归一化，可对 logits 分块计算与反传，也不必做“全局 B×B 再 softmax”的同步 barrier。
- **多模态检索/对齐**：CLIP loss 训练出的视觉塔被 LLaVA、InternVL 等直接复用为视觉编码器；T1-05 的 patchify 与 T1-06 的 projector 都建立在这套对齐表示之上。

### 在 24 题体系中的位置

- **前置**：T1-05（视觉 token/patch 投影）、T1-06（多模态 cross-attn 对齐）、T1-03（softmax 数值稳定）、T2-01（logsumexp 手写）。
- **后续**：T2-03（DPO 偏好损失：同样依赖 log-sigmoid / log-prob 与数值稳定）、T2-04（GRPO 的 per-token KL：同样是“对分布做对数比”的稳定计算）、T2-05（采样温度：与这里的温度参数互为对照，但采样温度不参与训练）。
- **关联**：T3-01（online softmax 与分块 logsumexp）、T2-02（LoRA 微调双塔时的参数高效训练）。

## 2. 数学推导

### 2.1 L2 归一化与余弦相似度

对两路特征 $I,T\in\mathbb{R}^{B\times D}$，定义

$$
z_i^I=\frac{I_i}{\max(\lVert I_i\rVert_2,\varepsilon)},\qquad
z_j^T=\frac{T_j}{\max(\lVert T_j\rVert_2,\varepsilon)},\qquad \varepsilon=10^{-12}.
$$

归一化后 $\lVert z\rVert_2=1$，内积即余弦相似度 $z_i^I\cdot z_j^T\in[-1,1]$（Cauchy–Schwarz）。零向量经 `max(||x||, eps)` 后变成 $0/\varepsilon=0$，不会出现 $0/0=\mathrm{NaN}$。注意参考实现在 **float32** 中做归一化：FP16 下长向量的平方和可能上溢（$D$ 大且分量大时更明显），转 FP32 后既安全又保持精度。

### 2.2 温度与 logits 矩阵

记可学习参数 $s=\text{logit\_scale}$（log 空间），前向

$$
\text{scale}=\min(e^{s},\,100.0),\qquad
L_{ij}=\text{scale}\cdot(z_i^I\cdot z_j^T)\in[-\text{scale},\,\text{scale}].
$$

- $L_{ii}$ 是第 $i$ 对图文的正样本 logit，$L_{ij}\ (i\neq j)$ 是负样本。
- $s$ 的物理含义是 $\log(1/\tau)$：$s=\log(1/0.07)=2.6593$ 对应 $\tau=0.07$、$\text{scale}=14.2857$；clamp 上限 100 对应 $\tau_{\min}=0.01$。
- **为什么存 log 空间**：学 $s$ 时 $\partial L/\partial s$ 自动带上 $\text{scale}$ 因子，等价于对温度做乘性更新，梯度尺度稳定；且 $e^s>0$ 天然保证尺度为正，不需要约束优化。
- **为什么 exp 后 clamp**：$e^{s}$ 在 s 较大时可能上溢；FP32 的指数上溢点约 $s=\ln(3.4028\times10^{38})\approx88.72$，$e^{90}$ 在 FP32 中就是 `inf`。先 `exp` 再 `clamp(max=100)` 时 `clamp(inf)=100`，整条链路仍然有限；如果先 `clamp(max=100)` 再 `exp`，`exp(100)` 仍是 `inf`，没兜住（除非先 clamp 到 $\log 100\approx4.605$ 再 exp）。此外 scale 过大时 softmax 退化成 argmax，$\partial L/\partial \text{scale}\to0$，温度参数再也学不回来，clamp 给温度设了下界。

### 2.3 对称 InfoNCE

记 $P=\operatorname{softmax}_{\text{row}}(L)$，即 $P_{ij}=e^{L_{ij}}/\sum_k e^{L_{ik}}$。Image-to-Text 方向把每一行当作 $B$ 类分类（第 $i$ 行的正类是列 $i$）：

$$
\mathcal{L}_{i2t}=-\frac{1}{B}\sum_{i=1}^{B}\log P_{ii}
=\frac{1}{B}\sum_{i=1}^{B}\Big[\operatorname{LSE}_j(L_{ij})-L_{ii}\Big].
$$

Text-to-Image 方向把列当作分类（等价于对 $L^\top$ 的每一行做 softmax）：

$$
\mathcal{L}_{t2i}=-\frac{1}{B}\sum_{i=1}^{B}\log Q_{ii}
=\frac{1}{B}\sum_{i=1}^{B}\Big[\operatorname{LSE}_j(L_{ji})-L_{ii}\Big],\qquad Q=\operatorname{softmax}_{\text{row}}(L^\top).
$$

最终对称损失：

$$
\mathcal{L}=\frac{1}{2}\big(\mathcal{L}_{i2t}+\mathcal{L}_{t2i}\big).
$$

其中 $\operatorname{LSE}_j(x_j)=\log\sum_j e^{x_j}$。参考实现用 `logits - torch.logsumexp(logits, dim=-1, keepdim=True)` 得到逐元素 log 概率，再取对角线（`diagonal(dim1=-2, dim2=-1)`）求负均值；`t2i` 方向只需把 `logits` 转置再调用同一个函数。

### 2.4 梯度推导：为什么前向对称不代表梯度对称

记 $I$ 为单位矩阵。对 i2t 方向，标准的 softmax+交叉熵梯度给出

$$
\frac{\partial\mathcal{L}_{i2t}}{\partial L}=\frac{P-I}{B}.
$$

对 t2i 方向，令 $C$ 为**列归一化**矩阵 $C_{ij}=e^{L_{ij}}/\sum_k e^{L_{kj}}$（即 $C=\operatorname{softmax}_{\text{row}}(L^\top)^\top$），则

$$
\frac{\partial\mathcal{L}_{t2i}}{\partial L}=\frac{C-I}{B}.
$$

所以对称损失的梯度是

$$
\frac{\partial\mathcal{L}}{\partial L}=\frac{P+C-2I}{2B}.
$$

关键观察：当 $L$ 对称（$L=L^\top$）时——

- 前向：$\mathcal{L}_{t2i}=-\frac{1}{B}\sum_i\log Q_{ii}$，而 $Q_{ii}=e^{L_{ii}}/\sum_k e^{L_{ki}}=e^{L_{ii}}/\sum_k e^{L_{ik}}=P_{ii}$，故 $\mathcal{L}_{t2i}=\mathcal{L}_{i2t}$，双向与单向**数值完全相等**；
- 反向：$P$ 通常**不是**对称矩阵（第 $i$ 行与第 $j$ 行的分母不同），所以 $(P-I)/B\neq(P+C-2I)/(2B)$；对称 $L$ 下 $C=P^\top$，梯度相差 $(P^\top-P)/(2B)$，这是反对称矩阵，一般非零。

这就是 `prime_shape` 上 `buggy_2` 前向逐位一致、却在 Gate 3 梯度比对中失败的数学原因。

### 2.5 手算例子：B=2、D=2 的不对称输入

取 $I=\begin{bmatrix}1&0\\0&1\end{bmatrix}$，$T=\begin{bmatrix}1&1\\0&1\end{bmatrix}$，$\text{scale}=2$（即 `logit_scale=log 2`）。

归一化：$z^I=I$，$z^T=\begin{bmatrix}1/\sqrt2&1/\sqrt2\\0&1\end{bmatrix}\approx\begin{bmatrix}0.7071&0.7071\\0&1\end{bmatrix}$。于是

$$
L=2\,z^I(z^T)^\top=\begin{bmatrix}1.4142&0\\1.4142&2\end{bmatrix}.
$$

**i2t**：行 0：$e^{1.4142}=4.1133$，$e^0=1$，$\operatorname{LSE}=\ln(5.1133)=1.6318$，$-\log P_{00}=1.6318-1.4142=0.2176$；行 1：$\operatorname{LSE}=\ln(4.1133+7.3891)=\ln(11.5024)=2.4425$，$-\log P_{11}=2.4425-2=0.4425$。故 $\mathcal{L}_{i2t}=(0.2176+0.4425)/2=0.3301$。

**t2i**：列 0：$[1.4142,1.4142]$，softmax 均匀，$-\log Q_{00}=\ln2=0.6931$；列 1：$[0,2]$，$\operatorname{LSE}=\ln(1+7.3891)=\ln(8.3891)=2.1269$，$-\log Q_{11}=2.1269-2=0.1269$。故 $\mathcal{L}_{t2i}=(0.6931+0.1269)/2=0.4100$。

**对称损失** $\mathcal{L}=0.5(0.3301+0.4100)=0.3701$。单向 i2t 会少 0.04，约 10.8% 的相对偏差；`buggy_2` 在该例上返回 0.3301，参考实现返回 0.3701。

### 2.6 两条可直接验证的性质

- **尺度不变性**：对任意 $\alpha,\beta>0$，$z(\alpha I)=z(I)$、$z(\beta T)=z(T)$，故 $\mathcal{L}(\alpha I,\beta T)=\mathcal{L}(I,T)$（只要不把向量缩成 0）。测试用 `image*5.0`、`text/7.0` 验证 loss 不变（实测差值 0.0），并断言“未归一化的裸内积版本”与它相差 $>10^{-3}$。
- **均匀相似度 = $\ln B$**：若所有特征相同（或全 0），则 $L$ 每行元素相同，softmax 均匀，$-\log P_{ii}=\ln B$，故 $\mathcal{L}=\ln B$。$B=5$ 时 $\ln5=1.60944$（实测 1.60944）。注意 $B=1$ 时任何输入都有 $\mathcal{L}=0$（只有正样本），所以测试都用 $B\ge2$。

### 2.7 Roofline 与显存

InfoNCE 的开销几乎全部集中在 $[B,B]$ 相似度矩阵，$B$ 是全局 batch。以 local $B=1024$、$D=1024$ 为例：

- logits 元素数 $B^2=1{,}048{,}576$；参考实现内部统一 float32，单份 $=4.19$ MB（若用 FP16 存/matmul 可降到 2.1 MB）；
- 主 matmul FLOPs $=2B^2D=2\times1024^2\times1024\approx2.15$ GFLOP；
- softmax/logsumexp 约 $5B^2\approx5.24$ MFLOP（可忽略 FLOPs，但要读/写整份 $B^2$）；归一化 $2BD\approx2.1$ MFLOP；
- 若前向读写约 3~4 遍 $B^2$（写 logits、读做 LSE、写/读 log_probs），流量约 12.6~16.8 MB，算术强度约 $2.15\times10^9/16.8\times10^6\approx128$ FLOP/Byte，与 A100 的 FP16 脊点（约 156）同量级——也就是说主 matmul 已接近拐点，**真正的瓶颈是 $B^2$ 矩阵的显存与反向保存的 softmax 概率**。

把 global batch 拉到 32768（大规模 CLIP 常见配置）：$B^2=1.074\times10^9$ 个元素。FP32 单份 4.29 GB，logits + 反向保留的概率约 8.59 GB；FP16 单份 2.15 GB，两份约 4.3 GB。两者分别约占 A100 80 GB 的 10.7% 与 5.4%——**仅对比损失就把一张 80 GB 卡吃掉 5%~11% 显存**，这正是 SigLIP 改用成对 Sigmoid Loss 的直接动机。

## 3. 维度推演

### 3.1 输入输出契约（与 `meta.yaml` 的 `io_contract` 一致）

| 名称 | shape | dtype | 约束 |
|---|---|---|---|
| `image_embeds` | `[B, D]` | float32 / float16 / bfloat16 | 未归一化或已归一化都必须正确；支持非连续（transpose 后） |
| `text_embeds` | `[B, D]` | 与 `image_embeds` 一致 | 与 `image_embeds` 严格同形状，第 $i$ 对互为正样本；非连续支持 |
| `logit_scale` | 0 维 tensor（或 `[1]`） | float32 | log 空间温度；前向 `exp` 后 `clamp(max=100.0)` |
| 输出 `loss` | 0 维标量 | float32 | 对称 InfoNCE 均值；非负且有限 |

注意：**无论输入 dtype 是什么，输出都必须是 float32 标量**。参考实现把两路特征 `.to(torch.float32)` 后做归一化、相似度、logsumexp，全程 float32；`logit_scale` 也 `.to(torch.float32)` 后再 `exp`（若 `logit_scale` 是 FP16 且值 > 11.09，`exp` 会直接溢出成 `inf`，转 FP32 后 `exp(12)=162754.79` 仍有限，再被 clamp 到 100）。

### 3.2 五个测试用例

| case | `B` | `D` | 特征构造 | `logit_scale` | 期望 scale | `requires_grad` |
|---|---|---|---|---|---|---|
| `normal_aligned` | 4 | 16 | 两路共享同一组**已归一化**特征 | $\log2$ | 2.0 | 否 |
| `prime_shape` | 3 | 13 | 两路共享同一组**未归一化**原始特征 | 0.0 | 1.0 | 是 |
| `degenerate_huge_scale` | 3 | 8 | 近正交（图像取基向量 $e_i$，文本取 $\mathrm{norm}(e_{3+i}+0.01\cdot\text{noise})$） | 12.0 | exp(12)≈162754.79→clamp 100 | 否 |
| `degenerate_zero_vectors` | 3 | 8 | 两路随机归一化特征，但文本第 0 行置全 0 | $\log15$ | 15.0 | 否 |
| `noncontiguous_view` | 2 | 16 | 两路互不相同的未归一化特征（$I$ ×2、$T$ ×3，transpose 视图） | $\log25$ | 25.0 | 是 |

`normal_aligned` 两路共享特征且已归一化，因此相似度矩阵对称、且归一化是恒等操作；`prime_shape` 共享未归一化特征，相似度矩阵同样对称但需要归一化；`noncontiguous_view` 两路不同、矩阵不对称，是检验双向项的天然用例。

### 3.3 中间张量（以 `prime_shape` 为例：`B=3, D=13`）

| 步骤 | 表达式 | shape | 布局 / 说明 |
|---|---|---|---|
| 输入 | `image_embeds`, `text_embeds` | `[3, 13]` | 两路为同一 `base` 的 clone，值相同但为不同叶子 |
| 归一化 | `_l2_normalize` | `[3, 13]` | float32；`norm(dim=-1, keepdim=True)` → `[3,1]` |
| logits | `scale * image_normed @ text_normed.T` | `[3, 3]` | 对称；对角线正样本 |
| log 概率 | `logits - logsumexp(logits, -1, keepdim=True)` | `[3, 3]` | 每行减去行 LSE |
| 对角线 | `log_probs.diagonal(dim1=-2, dim2=-1)` | `[3]` | 取 $P_{00},P_{11},P_{22}$ |
| i2t | `-diag.mean()` | 标量 | 0 维 float32 |
| t2i | `-log_probs_T.diagonal().mean()` | 标量 | `logits.transpose(-1,-2)` |
| 输出 | `0.5*(i2t+t2i)` | 标量 | 0 维 float32 |

其余用例只需替换 $B,D$：`normal_aligned` 为 `[4,16]→[4,4]`，`degenerate_huge_scale` 与 `degenerate_zero_vectors` 为 `[3,8]→[3,3]`，`noncontiguous_view` 为 `[2,16]→[2,2]`。注意 `logit_scale` 是 0 维标量，广播到 `[B,B]`；若传入 `[1]` 形状，广播同样成立，但最终 `.mean()` 仍是 0 维标量。

### 3.4 非连续、零向量与边界

- **非连续输入**：测试先造 `[D,B]` 再 `transpose(0,1)` 得到逻辑 `[B,D]` 的视图；`features.to(float32)` 在 dtype 已匹配时不改布局，`norm`、除法、`matmul`、`logsumexp`、`diagonal` 都直接支持任意 stride，无需 `.contiguous()`。`test_noncontiguous_input_matches_contiguous` 核对非连续与连续输出逐位接近。
- **零向量**：`degenerate_zero_vectors` 把文本第 0 行置 0。归一化后该行为 0，$L$ 的第 0 列为全 0；softmax 行与列仍正常（分母不为 0，因为 logits 是有限数）；loss 有限（实测 2.99595）。
- **全 0**：两路都为 0 时 logits 全 0，softmax 均匀，loss $=\ln B$；`test_uniform_similarity_gives_log_batch_size` 用 $B=5$ 验证 $\ln5=1.60944$。
- **`logit_scale=12`（huge scale）**：`exp(12)=162754.79`，必须被 clamp 到 100；测试用 `near_orthogonal` 让余弦相似度 $\sim10^{-2}$，从而 clamped logits 仍在 $O(1)$（loss 实测 1.46489），而未 clamp 时 logits 被放大到 $\pm10^3$、loss 变成 1595.04，差异远大于 0.1。

## 4. 参考实现逐段精讲

### 4.1 模块常量与 `_l2_normalize`

```python
_UNNORM_EPS = 1e-12
_MAX_LOGIT_SCALE = 100.0

def _l2_normalize(features: torch.Tensor) -> torch.Tensor:
    features32 = features.to(torch.float32)
    inv_norm = features32.norm(p=2, dim=-1, keepdim=True).clamp_min(_UNNORM_EPS)
    return features32 / inv_norm
```

- 先转 float32：既避免低精度平方和溢出/下溢，也保证统计量精度。
- `norm(p=2, dim=-1, keepdim=True)` 得到 `[B,1]`；`clamp_min(1e-12)` 把零向量的分母抬到 $10^{-12}$，使结果严格为 0 而不是 NaN。
- 用 `clamp_min` 而不是 `+ eps`：对正常单位量级的特征（模长 ~1），加 $10^{-12}$ 会带来极小的相对扰动（可忽略），但“除以 `max(norm, eps)`”的语义更直接；两者在零向量上分别给出 $0$ 与 $0/\varepsilon=0$，效果相同。参考实现选 `clamp_min`，与 CLIP 官方 `F.normalize(...)` 的 `eps` 语义一致。
- 为什么 eps 取 $10^{-12}$：FP32 最小正规数约 $1.18\times10^{-38}$，$10^{-12}$ 既远离下溢，又远小于正常特征模长（$O(1)\sim O(10^2)$），不会影响正常样本。

### 4.2 `_cross_entropy_rows`

```python
def _cross_entropy_rows(logits: torch.Tensor) -> torch.Tensor:
    log_probs = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    return -log_probs.diagonal(dim1=-2, dim2=-1).mean()
```

- `torch.logsumexp` 内部已做“减行最大值”的数值稳定实现，等价于手写 `m + log(sum(exp(x-m)))`；这里不自己写循环，既简洁又不易错。
- `logits - LSE` 得到每行的 log-softmax；取对角线即每个样本在其行分类中的 log 概率。
- `-diagonal().mean()`：对 $B$ 个正样本取平均，返回 0 维标量；对角线的内存是 $O(B)$，不需要构造 one-hot 或 gather 索引。
- 该函数在 `logits` 与 `logits.transpose(-1,-2)` 上各调一次：前者是 i2t，后者是 t2i；由于正样本固定在主对角线，转置后对角线元素不变（仍是 $L_{ii}$），但行归一化的分母变成原矩阵的列和。

### 4.3 主函数：校验 → 归一化 → 温度 → logits → 双向

```python
if image_embeds.dim() != 2 or text_embeds.dim() != 2:
    raise ValueError("image_embeds / text_embeds 必须是 [B, D] 二维张量")
if tuple(image_embeds.shape) != tuple(text_embeds.shape):
    raise ValueError(...)

image_normed = _l2_normalize(image_embeds)
text_normed = _l2_normalize(text_embeds)
scale = logit_scale.to(torch.float32).exp().clamp(max=_MAX_LOGIT_SCALE)
logits = scale * torch.matmul(image_normed, text_normed.transpose(-1, -2))
loss_image_to_text = _cross_entropy_rows(logits)
loss_text_to_image = _cross_entropy_rows(logits.transpose(-1, -2))
return 0.5 * (loss_image_to_text + loss_text_to_image)
```

- **形状校验**：只接受二维、两路同形；若 $B$ 不同，`matmul` 会报错或静默广播（若其中一个是 1），显式校验更安全。
- **归一化**：两路都归一化，对角线是余弦相似度而非内积。
- **温度**：`logit_scale.to(torch.float32).exp().clamp(max=100.0)`。顺序不可换：必须 `exp` 后再 `clamp`，或者若先 clamp 则要 clamp 到 $\log 100$。注意 `clamp` 在 `logit_scale` 的梯度上表现为分段线性：当 $e^s>100$ 时梯度为 0（饱和），这是预期行为；当 $e^s\le100$ 时 $\partial \text{scale}/\partial s=\text{scale}$。
- **logits**：`matmul` 结果 `[B,B]`；`scale` 是 0 维 float32 标量，广播相乘。
- **双向**：先 i2t 再对转置做同一函数，最后 `0.5*(...)`；两次 `mean` 各自除以 $B$，再取平均等价于除以 $2B$。
- **输出**：0 维 float32 标量；`loss_image_to_text`、`loss_text_to_image` 都是 0 维。

### 4.4 不变量与检查点

1. **非负性与有限性**：交叉熵 $-\log p\ge0$，故 loss $\ge0$；输入全有限且分母经过 eps 保护时 loss 有限（`post_check` 检查 `finite` 与 `>= -1e-6`）。
2. **均匀相似度 = $\ln B$**：所有特征相同或全 0 时 loss 恰为 $\ln B$；$B=5$ 时为 1.60944。
3. **尺度不变性**：$I\to5I$、$T\to T/7$ 后 loss 差值实测为 0.0（`test_normalization_makes_loss_scale_invariant` 用 `rtol=1e-6, atol=1e-7`）。
4. **模态交换对称**：`clip_infonce_loss(I,T)` 与 `clip_infonce_loss(T,I)` 相等（`test_loss_is_symmetric_under_modality_swap`）。
5. **温度截断**：`logit_scale=12` 的输出必须与 `logit_scale=log(100)` 的输出一致（容差 `rtol=1e-5, atol=1e-6`），且与未截断版本差 $>0.1$。
6. **零向量安全**：含全 0 行时 loss 有限。
7. **梯度**：`image_embeds.grad`、`text_embeds.grad`、`logit_scale.grad` 均存在、有限且非零（`test_gradients_flow_to_inputs_and_logit_scale`）。
8. **输出契约**：0 维、float32、非负、有限（`post_check`）。

## 5. 静默 Bug 复盘

### 5.1 变体 1：忘记对两路特征做 L2 归一化

- **注入的根因**：`buggy_1.py` 把 `_l2_normalize` 换成了直接 `.to(torch.float32)`：
```python
image_normed = image_embeds.to(torch.float32)
text_normed = text_embeds.to(torch.float32)
```
  随后 `logits = scale * image_normed @ text_normed.T`，点积变成“带模长的内积”，特征模长直接进入 logits。
- **为什么静默**：当输入特征已经是单位模长（`normal_aligned` 共享已归一化特征；`degenerate_huge_scale` 的图像是基向量、文本已归一化；`degenerate_zero_vectors` 两路都已归一化、仅文本第 0 行为 0，归一化对 0 仍是 0；`noncontiguous_view` 虽然未归一化但输出仍有限）时，归一化是恒等或近似恒等，前向与参考实现接近甚至一致。这 5 个用例中 `normal_aligned`、`degenerate_huge_scale`、`degenerate_zero_vectors` 三个都通过，只有真正未归一化的 `prime_shape` 与 `noncontiguous_view` 暴露。
- **后果**：特征模长每放大 10 倍，logits 放大 100 倍；softmax 饱和成 one-hot，交叉熵趋近 0、梯度消失。`prime_shape`（`logit_scale=0`，scale=1）下参考 loss 为 0.46759，而 `buggy_1` 的 loss 只有 $1.14\times10^{-5}$（最大差 0.467577），几乎塌缩到 0；`noncontiguous_view` 下参考 0.01304、`buggy_1` 约 $-0.0$。训练日志会显示“loss 很漂亮地降到 0”，但模型没有学到对齐关系。
- **最小修复**：恢复 `_l2_normalize`，或等价的 `features32 / features32.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12)`。
- **测试如何抓住**：Gate 3 在 `prime_shape` 上最大绝对差 0.467577 → `NUMERICAL_FAIL`；`noncontiguous_view` 差 0.0130394；其余三个 case 通过。pytest 的 `test_normalization_makes_loss_scale_invariant` 直接在性质层面验证“缩放不变”，并断言未归一化版本与参考 loss 相差 $>10^{-3}$；`test_reference_matches_manual_symmetric_formula` 的手写参考也包含归一化。

### 5.2 变体 2：只算 Image-to-Text 单向交叉熵

- **注入的根因**：`buggy_2.py` 的归一化、eps、`exp+clamp` 全部正确，最后只算了行方向：
```python
log_probs = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
return -log_probs.diagonal(dim1=-2, dim2=-1).mean()
```
  漏掉了对 `logits.transpose(-1, -2)` 再算一次并取平均。
- **为什么静默**：当 $L$ 对称时（`normal_aligned`、`prime_shape` 两路共享特征），$\mathcal{L}_{t2i}=\mathcal{L}_{i2t}$ 严格相等，单向与双向**前向逐位一致**（`prime_shape` 实测前向差 0.0）；`normal_aligned` 无梯度检查，直接通过。但梯度并不一致：如 2.4 节所证，单向梯度是 $(P-I)/B$，对称平均是 $(P+C-2I)/(2B)$，对称 $L$ 下 $C=P^\top$ 而 $P\neq P^\top$，二者相差 $(P^\top-P)/(2B)$。在 `prime_shape` 上实测梯度最大绝对差 $2.3825\times10^{-4}$，恰好超过 Gate 3 的梯度容差 $\max(\text{rtol},2\times10^{-4})=2\times10^{-4}$ → `GRAD_FAIL`。这就是“前向静默、反向露馅”。
- **两路特征不同时前向也会错**：`degenerate_huge_scale`（差 0.00086）、`degenerate_zero_vectors`（差 1.25977）、`noncontiguous_view`（参考 0.01304 vs 0.01872，差 0.00568）都失败；其中 `zero_vectors` 因文本第 0 行为 0 导致矩阵明显不对称，差异最大。
- **最小修复**：补回转置方向并平均：
```python
loss_i2t = _cross_entropy_rows(logits)
loss_t2i = _cross_entropy_rows(logits.transpose(-1, -2))
return 0.5 * (loss_i2t + loss_t2i)
```
- **测试如何抓住**：Gate 3 在 `prime_shape` 上报 `GRAD_FAIL`（`input:image_embeds` 与 `input:text_embeds` 的梯度最大差约 $2.38\times10^{-4}$）；`degenerate_huge_scale`（0.000860691）、`degenerate_zero_vectors`（1.25977）、`noncontiguous_view`（0.00568）报 `NUMERICAL_FAIL`；`normal_aligned` 通过。pytest 的 `test_loss_is_symmetric_under_modality_swap` 交换两路输入后比较；对不对称特征，单向 i2t 在交换后变成 CE(Lᵀ)，必然与原来不等，直接拦截。

### 5.3 Bug 复盘总表

| 变体 | 根因 | 触发条件 | 被哪个 case 抓到 | 修复方式 |
|---|---|---|---|---|
| `buggy_1.py` | 去掉 L2 归一化，特征模长进入内积 | 输入未归一化（模长 $\neq1$）且 `scale` 足够大；已归一化输入不可见 | `prime_shape`（0.467577，loss 从 0.4676 塌到 $1.14\times10^{-5}$）、`noncontiguous_view`（0.0130394）；`normal_aligned`、`degenerate_huge_scale`、`degenerate_zero_vectors` 通过 | 恢复 `_l2_normalize`（float32 + `clamp_min(1e-12)`） |
| `buggy_2.py` | 只算 i2t，漏掉 t2i 转置方向 | 相似度矩阵不对称时前向即错；矩阵对称时前向一致但梯度错 | `prime_shape`（前向一致，梯度差 $2.38\times10^{-4}$ → `GRAD_FAIL`）、`degenerate_huge_scale`（0.00086）、`degenerate_zero_vectors`（1.25977）、`noncontiguous_view`（0.00568）；`normal_aligned` 通过 | 追加 `_cross_entropy_rows(logits.transpose(-1,-2))` 并取 `0.5*(i2t+t2i)` |

> 注意 `buggy_2` 在 `prime_shape` 的失败发生在 **Gate 3 的梯度阶段**（前向与 `post_check` 都通过），而 `buggy_1` 在 `prime_shape` 的失败发生在**前向数值阶段**。阅读 `engine/harness.py` 的 `run_case` 顺序（前向 → `post_check` → 反向梯度）有助于理解为什么同一个数值比对框架能区分这两类错误。

## 6. 面试防伪追问

### 追问 1：SigLIP 把 CLIP 的 InfoNCE Softmax Loss 换成成对 Sigmoid Loss，在大规模多卡训练中解决了什么通信与显存痛点？

**标准回答**：CLIP 的 softmax 需要**全局**归一化：每一行 logits 的分母要对所有卡上的正负样本求和，因此必须先 `all_gather` 所有卡的 embedding 拼出完整 $B\times B$ 矩阵，再对整行做 softmax。这带来两个问题：(1) 显存——$B_{global}^2$ 的 logits 与反向要保留的 softmax 概率都随全局 batch 平方增长；(2) 通信/同步——每个 step 都要 `all_gather` embedding 并等所有卡到齐才能归一化，通信量与 batch 线性相关并形成全局同步 barrier。SigLIP 的成对 sigmoid 对每个 $(i,j)$ 对独立做二分类（正对 $y_{ij}=+1$、负对 $y_{ij}=-1$，$\ell_{ij}=-\log\sigma(y_{ij}(\text{scale}\cdot\cos_{ij}+b))$），不需要行归一化，因此可以对 logits 按 chunk 计算、逐块反传，不必同时驻留完整 $B\times B$；跨卡只需交换 embedding 分片，显存从 $O(B^2)$ 降到 $O(\text{chunk}\cdot B)$。

**数字核算**（global $B=32768$、$D=1024$、FP16）：embedding all-gather 后每卡持有 $[32768,1024]$ FP16 $=67.1$ MB；logits $[32768,32768]$ FP16 $=1.074\times10^9\times2\text{B}=2.15$ GB，反向保留 softmax 概率再 +2.15 GB → 对比损失部分峰值约 4.3 GB/卡。SigLIP 若按 chunk=1024 分块：单块 logits $1024\times32768=3.355\times10^7$ 元素 $\approx67$ MB（FP16），峰值约降低 $2.15\text{ GB}/67\text{ MB}\approx32$ 倍；同时省掉“先拼完全局 $B\times B$、再做全局 softmax”的同步 barrier。注意：分块 sigmoid 仍需保证每个正样本对在某个 chunk 中被计算（通常按块遍历所有图文对）。

### 追问 2：CLIP 的 `logit_scale` 为什么要作为可学习参数、为什么存 log 空间、为什么还要 clamp 上限？

**标准回答**：温度 $\tau$ 与 $\text{scale}=1/\tau$ 是倒数关系；直接学 $\tau$ 时 $\partial L/\partial \tau$ 随 $\tau^2$ 变化、对学习率极其敏感；存 log 空间（$s=\log(1/\tau)$）后更新等价于对温度做乘性缩放，梯度尺度稳定，且 $e^s>0$ 天然保证 scale 为正。前向 `exp` 后 `clamp(max=100)` 对应 $\tau_{\min}=0.01$：(1) 数值保护：$s$ 很大时 `exp` 在 FP32 上溢为 `inf`，先 `exp` 再 `clamp` 可把 `inf` 兜成 100；(2) 训练稳定：scale 过大会让 softmax 饱和成 argmax，$\partial L/\partial \text{scale}\to0$，温度参数再也学不回来，clamp 给温度设下界。

**数字核算**：CLIP 官方初始化 $s_0=\log(1/0.07)=2.65926$，$\text{scale}=14.2857$。上界：$\text{clamp}=100\Rightarrow\tau_{\min}=0.01$。FP32 指数上溢点 $\ln(3.4028\times10^{38})\approx88.72$：$s=90$ 时 $e^{90}=+\infty$，`clamp(inf, max=100)=100` 仍有限；若先 clamp 到 100 再 exp，则 $e^{100}=+\infty$，整条链路仍会 NaN。梯度视角：$\partial L/\partial s=\text{scale}\cdot\partial L/\partial \text{scale}$，一旦 softmax 饱和，$\partial L/\partial \text{scale}\to0$，温度参数学不回来——这正是必须设下界的原因。测试 `degenerate_huge_scale` 里 $s=12$、$e^{12}=162754.79>100$，输出必须等于 `log(100)` 输入的结果（实测 clamped loss 1.46489），而未 clamp 时 loss 为 1595.04。

### 追问 3：为什么 InfoNCE 必须做对称双向平均？只算 Image-to-Text 单向会怎样？

**标准回答**：对比学习要同时对齐两个模态的表示空间。单向 i2t 只对“每个图像找到自己的文本”负责，text encoder 只能通过列方向间接得到一部分梯度，两个塔的学习信号不对称；当 batch 很大、两个编码器容量不对称时，text→image 检索会明显弱于 image→text。对称平均让 i2t 与 t2i 各贡献 0.5 权重，两个方向都受到直接监督。

**数字核算**：对 $[B,B]$ logits，记 $P=\operatorname{softmax}_{\text{row}}(L)$、$Y=I$。单向 i2t 的梯度 $\partial\mathcal{L}_{i2t}/\partial L=(P-Y)/B$；对称平均后 $\partial\mathcal{L}/\partial L=(P+C-2Y)/(2B)$，其中 $C$ 是列归一化矩阵（$C_{ij}=e^{L_{ij}}/\sum_k e^{L_{kj}}$）；当 $L$ 对称时 $C=P^\top$，于是梯度为 $(P+P^\top-2Y)/(2B)$。注意 $P$ 一般不对称，所以对称化确实改变梯度。用 2.5 节的手算例子：i2t $=0.3301$、t2i $=0.4100$、对称 $=0.3701$；`prime_shape` 上共享特征使 $L$ 对称，前向一致（差 0.0），但梯度最大差 $2.38\times10^{-4}$，证明“前向对称 ≠ 梯度对称”。在共享特征案例中，对称损失下两路梯度范数相等（实测均为 0.03645），而单向时两路梯度不再对称（实测 0.03658 vs 0.03632）。`meta.yaml` 里“image:text 从 1:0.5 变为 1:1”是直觉性经验说法，具体比例取决于数据分布，不能当普适定量结论；`OpenCLIP` 等消融中“只保留 i2t 会让 text→image R@1 掉点”是定性事实，具体点数随规模变化。

### 追问 4（meta 之外）：$B=1024$、$D=1024$、FP32 时，这个 loss 的显存、FLOPs 与瓶颈分别是什么？为什么参考实现内部统一用 float32？

**标准回答**：logits $[1024,1024]=1{,}048{,}576$ 个元素，FP32 占 4.19 MB；主 matmul $2B^2D=2.15$ GFLOP；softmax/logsumexp 约 $5B^2=5.24$ MFLOP；归一化约 $2BD=2.1$ MFLOP。前向若读写 3~4 遍 logits（写、读做 LSE、写/读 log_probs），流量约 12.6~16.8 MB，算术强度约 128~170 FLOP/Byte，接近 A100 FP16 脊点（约 156）——主 matmul 只是“接近拐点”，真正瓶颈是 $B^2$ 矩阵的显存与反向保存的 softmax 概率（再一份 4.19 MB）；当 $B=32768$ 时单份 logits 已 2.15 GB（FP16）/4.29 GB（FP32）。参考实现内部统一 float32 的原因：(1) 归一化的平方和与 $B^2$ 规模的 logits/softmax 归约需要足够动态范围与精度，低精度容易在长向量、极端 logits 下溢出或累计误差；(2) loss 输出必须是 float32 标量，反向梯度尺度稳定；(3) 训练框架通常用 FP32 存 logits/统计量、只在 matmul 用低精度（或混合精度），避免“softmax 在 FP16 中上溢”。代价是 $B^2$ 矩阵显存翻倍，这正是 SigLIP 分块思路与混合精度实现要权衡的点。

## 7. 常见误区与边界清单

1. **忘记 L2 归一化**。错误写法：`logits = scale * image_embeds @ text_embeds.T`。现象：已归一化输入下完全正常；未归一化输入下 logits 随模长暴涨，softmax 饱和、loss 塌到接近 0（`prime_shape` 上从 0.4676 掉到 $1.14\times10^{-5}$），梯度消失。正确写法：两路先 `x / max(||x||_2, 1e-12)`，且在 float32 中算模长。对应 edge case：未归一化输入需先 L2 归一化。
2. **零向量 0/0 产生 NaN**。错误写法：`x / x.norm(dim=-1, keepdim=True)`（不 `clamp_min`）。现象：全 0 或部分 0 行得到 NaN，整条 loss 变 NaN。正确写法：`norm(...).clamp_min(1e-12)`；全 0 特征的 loss 应恰为 $\ln B$，部分 0 行 loss 应有限（`degenerate_zero_vectors`）。对应 edge case：全 0 / 部分零向量不得产生 NaN/Inf。
3. **`logit_scale` 忘记 `exp` 或忘记 `clamp`**。错误写法：`scale = logit_scale`（把 log 空间参数直接当温度/尺度）或 `scale = logit_scale.exp()`（不截断）。现象：前者 scale 量级只有 2~3、温度过高；后者 `logit_scale=12` 时 scale=162754，logits 爆炸（loss 1595 vs 1.46）。正确写法：`logit_scale.to(torch.float32).exp().clamp(max=100.0)`；顺序是“先 exp 后 clamp”。对应 edge case：log 空间参数、exp 后上限 clamp 到 100.0。
4. **只算单向交叉熵**。错误写法：只对 `logits` 取对角线均值，漏掉 `logits.T`。现象：相似度矩阵对称时前向逐位一致（`prime_shape`/`normal_aligned` 通过），但梯度不同（Gate 3 `GRAD_FAIL`）；矩阵不对称时前向即错（`zero_vectors` 差 1.26）。正确写法：`0.5 * (CE(logits) + CE(logits.T))`。对应 edge case：图文双向交叉熵取平均。
5. **温度参数 dtype 问题**。错误写法：`logit_scale.exp()` 在 FP16 下做（`exp(12)` 溢出为 inf，clamp 前已是 inf 虽可被 clamp 兜住，但若 `logit_scale` 本身在 FP16 且值域受限，精度差；若忘记 clamp 则直接 NaN）。正确写法：先 `.to(torch.float32)` 再 `exp().clamp(max=100)`；输出 loss 始终 float32。对应 edge case：`logit_scale` 为 float32、输出 float32 标量。
6. **非连续输入处理错误**。错误写法：对 `transpose` 后的特征做 `.view()`、或假设 `.is_contiguous()`。现象：报错或读错布局。正确写法：用 `norm`、除法、`matmul`、`logsumexp`、`diagonal` 等支持任意 stride 的算子；测试 `noncontiguous_view` 与 `test_noncontiguous_input_matches_contiguous` 核对。对应 edge case：非连续输入必须支持。
7. **requires_grad 断链**。错误写法：在 loss 里用 `.item()`、`.detach()`、`torch.tensor(float(loss))`，或把 `logit_scale` 当普通 Python 浮点；会导致 `image_embeds.grad`、`text_embeds.grad` 或 `logit_scale.grad` 为 None。正确写法：全程张量运算；测试检查三者的梯度都存在、有限且非零。对应 edge case：loss 对两路特征与 `logit_scale` 都有有限梯度。
8. **用 `exp(logits).sum()` 再取 log 的数值不稳定实现**。错误写法：`logsumexp = torch.log(torch.exp(logits).sum(-1))`；当 `logits` 较大（如 scale=100 时 logits 可达 100）在 FP16 下直接上溢为 inf；FP32 下 100 尚可、但更大值仍会溢出。正确写法：`torch.logsumexp(logits, -1)` 或先减行最大值。本题参考实现直接用 `torch.logsumexp`。
9. **正样本索引搞错**。错误写法：假设正样本在第 0 列，或把 i2t/t2i 的对角线取错（例如转置前取了一次、转置后又取错）。正确写法：同 batch 内第 $i$ 对互为正样本，正样本恒在主对角线；`diagonal(dim1=-2, dim2=-1)` 在 `L` 与 `L.T` 上都取 `L[i,i]`。
10. **loss 非负性被破坏**。错误写法：在 `log_probs` 上漏掉负号、或把 `logsumexp` 写成 `sum`；`post_check` 会检查 `value < -1e-6`。正确写法：`-(logits - logsumexp).diagonal().mean()`。
11. **把 `[1]` 形状的 `logit_scale` 当成问题**。参考实现支持 0 维或 `[1]`（广播），输出仍是 0 维；若把 `logit_scale` 展开成 `[B,B]` 再算，会多占 $B^2$ 显存，纯属浪费。
12. **混淆“采样温度”与“对比学习温度”**。T2-05 的采样温度 $T$ 是 `logits / T`（T 越大越平），而这里的 `scale = 1/τ` 乘在余弦相似度上（scale 越大越尖）；两者方向相反，不要套公式。

## 8. 延伸与关联

### 关联题目

- **T1-06 · 多模态对齐 MLP Projector 与 Flamingo 式 tanh-Gated Cross-Attention**：另一种对齐路线（cross-attention 注入冻结 LLM）；CLIP loss 负责把双塔表示对齐，T1-06 负责把视觉表示注入语言模型，二者在多模态 pipeline 中上下游衔接。
- **T1-05 · ViT Patch Embedding 与 Pixel Shuffle**：CLIP 视觉塔的输入来自 patch embedding；视觉 token 数与压缩率影响对比学习的 batch/序列预算。
- **T2-03 · Direct Preference Optimization (DPO)**：同样处理“成对比较 + 对数概率 + 数值稳定”，DPO 的 `logsigmoid` 与这里的 `logsumexp` 是同一类数值稳定工具。
- **T2-04 · GRPO 组内相对优势与 KL 惩罚**：KL 项同样是两个分布的对数比，需避免 `exp` 上溢与 `log(0)`。
- **T2-05 · Temperature + Top-K + Top-P 采样**：与本题的温度参数对照：采样温度作用于 LM logits 且不参与训练，对比学习温度可学习且存 log 空间。
- **T2-01 · SFT Shift-Logits 交叉熵**：同样是手写 logsumexp 的交叉熵；那题是分类目标（gather 目标 logit），本题是 $[B,B]$ 矩阵对角线目标。

### 推荐论文与源码

- **CLIP**：Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021（对称 InfoNCE、可学习 `logit_scale`、`exp().clamp(max=100)`）。
- **SigLIP**：Zhai et al., *Sigmoid Loss for Language Image Pre-Training*, ICCV 2023（成对 sigmoid、分块与通信优化）。
- **InfoNCE**：van den Oord et al., *Representation Learning with Contrastive Predictive Coding*, 2018。
- **SimCLR**：Chen et al., *A Simple Framework for Contrastive Learning of Visual Representations*, ICML 2020（温度与归一化在对比学习中的作用）。
- **OpenCLIP**：Ilharco et al., *OpenCLIP*, 2021（开源实现，含分布式 `all_gather` 与对称损失）。
- **PyTorch 文档**：`torch.logsumexp`、`torch.Tensor.diagonal`、`torch.nn.functional.normalize`、`torch.Tensor.clamp`。

### 下一题怎么学

先独立在 `starter.py` 实现 `clip_infonce_loss`，跑通后用三个用例自检：`prime_shape`（未归一化 + 对称矩阵）看 loss 是否 0.46759；`degenerate_zero_vectors` 看是否有限；`noncontiguous_view` 看是否与连续输入一致。然后建议学 T2-01（同样是手写 logsumexp，但从 $[B,B]$ 矩阵换成 $[B,S-1,V]$ 词表）或 T2-03（DPO：把对比学习里的 log-sigmoid、参考模型与策略模型的对数比串起来）。若关注大规模训练，读 SigLIP 的分块思路并算一算 global batch 32768 时 $B^2$ logits 的显存开销。

## 9. 自测题

**Q1（数值核算）** 取 $I=\begin{bmatrix}1&0\\0&1\end{bmatrix}$、$T=\begin{bmatrix}1&1\\0&1\end{bmatrix}$、`logit_scale=log 2`。按参考实现手算 $\mathcal{L}_{i2t}$、$\mathcal{L}_{t2i}$ 与对称 $\mathcal{L}$；若只算 i2t 会得到多少、相对误差多少？

**Q2（找错题）** 下面实现有至少四处错误，请指出并给出修复：

```python
scale = logit_scale
logits = scale * torch.matmul(image_embeds, text_embeds.transpose(-1, -2))
log_probs = torch.log(torch.exp(logits) / torch.exp(logits).sum(dim=-1, keepdim=True))
return -log_probs.diagonal().mean()
```

**Q3（数值核算）** `logit_scale=12`，输入为 `near_orthogonal`（余弦相似度约 $\pm0.01$，对角余弦分别约 -0.00828、-0.00067、0.00870）。分别估算 clamp(100) 与不 clamp 时的 loss 量级，并说明 clamp 在这里保护了什么。

**Q4（设计题）** `logit_scale=90` 时 `exp` 在 FP32 中会怎样？为什么参考实现写成 `exp().clamp(max=100)`？如果写成 `logit_scale.clamp(max=100).exp()` 会有什么问题？应如何改写才等价？

<details>
<summary>参考答案（先独立做完再看）</summary>

**A1**：归一化后 $z^I=I$，$z^T=\begin{bmatrix}0.7071&0.7071\\0&1\end{bmatrix}$，$L=2z^I(z^T)^\top=\begin{bmatrix}1.4142&0\\1.4142&2\end{bmatrix}$。i2t：行 0 的 $-\log P_{00}=1.6318-1.4142=0.2176$；行 1 的 $-\log P_{11}=2.4425-2=0.4425$；$\mathcal{L}_{i2t}=0.3301$。t2i：列 0 均匀得 $\ln2=0.6931$；列 1 的 $-\log Q_{11}=2.1269-2=0.1269$；$\mathcal{L}_{t2i}=0.4100$。对称 $\mathcal{L}=0.5(0.3301+0.4100)=0.3701$。只算 i2t 得 0.3301，绝对少 0.0400，相对误差约 $0.0400/0.3701\approx10.8\%$。

**A2**：四处错误。
1. 缺少 L2 归一化：应先把两路特征除以 `norm(dim=-1, keepdim=True).clamp_min(1e-12)`（float32 中做）。
2. 温度没有 `exp` 与 `clamp`：`scale = logit_scale` 把 log 空间参数直接当尺度；应为 `scale = logit_scale.to(torch.float32).exp().clamp(max=100.0)`。
3. 手写 `log(exp(logits)/sum(exp(logits)))` 数值不稳定：`exp(logits)` 在 logits 较大时会溢出成 inf，`inf/inf=NaN`；应直接 `log_probs = logits - torch.logsumexp(logits, dim=-1, keepdim=True)`。
4. 只算 i2t 单向：应再对 `logits.transpose(-1, -2)` 调用一次同样的 CE 并取 `0.5*(i2t+t2i)`。
另外：`logit_scale` 若为 FP16 需先转 FP32；输出应确保是 0 维 float32 标量。

**A3**：`exp(12)=162754.79`，被 clamp 到 100。clamped logits $=100\times$ 余弦：对角约 $[-0.83,\ -0.07,\ 0.87]$，非对角约 $\pm1$（多为 $|0.1|$ 量级）；此时 softmax 仍有明显竞争，实测 loss $=1.46489$（$B=3$，略高于 $\ln3=1.0986$，因为正对角余弦偏小/有负值）。不 clamp 时 scale=162754.79，logits 被放大到 $\pm10^3$，softmax 几乎 one-hot：正对若不是行最大，loss 约等于“行最大 logit $-$ 对角 logit”$\sim O(10^3)$，实测 1595.04；即使正对是行最大，loss 也趋近 0、梯度消失。clamp 保护了两件事：(1) 防止 logits 过大导致 softmax 饱和、loss 与梯度病态（量级从 1595 回到 1.46）；(2) 给温度设下界 $\tau_{\min}=0.01$，避免训练早期温度塌陷、梯度消失。

**A4**：FP32 的指数上溢点约 $\ln(3.4028\times10^{38})\approx88.72$，所以 `exp(90)` 直接得到 `inf`。参考实现先 `exp` 再 `clamp(max=100)`：`clamp(inf, max=100)=100`，整条链路仍有限，`logits` 变成 `100 * cos`，不会出现 inf/NaN。若写成 `logit_scale.clamp(max=100).exp()`：`clamp` 把 90 截到 100，而 100 仍大于 88.72，再 `exp(100)` 还是 `inf`，没兜住上溢，后续 `inf * cos`、`softmax(inf)` 会产生 NaN。等价改法有两种：(1) 保持“先 exp 后 clamp”：`torch.minimum(s.exp(), torch.tensor(100.0))`，或直接参考实现的 `s.exp().clamp(max=100.0)`；(2) 先在 log 空间截断到 $\ln100\approx4.6052$ 再 exp：`logit_scale.clamp(max=math.log(100.0)).exp()`，结果与参考实现一致（此时再 `clamp(max=100)` 是冗余的）。核心原则：clamp 的阈值要么作用在 `exp` 的输出（scale）上，要么先把 log 空间参数截到 $\log 100$ 再 exp；把 log 参数截到 100 再 exp 是错的。

</details>
