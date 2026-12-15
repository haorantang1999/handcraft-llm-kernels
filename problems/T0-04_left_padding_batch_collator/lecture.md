# T0-04 · 自回归推理 Left-Padding 动态组批与 Position IDs 构造器 · 教学讲义

> 难度：Easy ｜ 限时：15 min ｜ 考点：Left-Padding、attention_mask、position_ids、dtype 契约 ｜ 工程场景：批量自回归 Decode 的组批与 KV Cache 位置对齐

## 0. 学习目标

- 能不看参考实现手写 Left-Padding 组批器：正确产出 `input_ids`、`attention_mask`、`position_ids` 三个 `[B, L]` 的 `torch.long` 张量。
- 能说清「为什么自回归批量 Decode 用 Left-Padding、SFT 训练常用 Right-Padding」，以及 `logits[:, -1, :]` 这一惯例背后的列语义。
- 能用 `(attention_mask.cumsum(-1) - 1).clamp(min=0)` 等价地构造 `position_ids`，并解释它为什么只适用于左填充、对空行与全 pad 行为什么安全。
- 能手工推演任意变长 batch（含长度 0、长度 1、空 batch、乱序长度）的三张输出表，并能指出右填充与 `arange` 两种静默 Bug 的暴露条件。

## 1. 题目在考什么

**考点定位。** 这道题代码量很小，但考的是「推理数据编排」的精确语义：**第一，列语义**。Left-Padding 要求所有序列右对齐，每行最后一列永远是真实 token；这样 Decode 阶段取「最后一个位置」的 logits 只需要一次切片 `logits[:, -1, :]`，不需要按每条序列的长度逐行 gather。**第二，三张表的一致性**。`input_ids`、`attention_mask`、`position_ids` 必须逐元素满足同一套偏移关系：左侧 pad 区 `input_ids=pad_token_id`、`mask=0`、`position=0`；真实 token 区 `input_ids=sequence`、`mask=1`、`position=0,1,...,len_i-1`。**第三，边界**。长度 0 的序列（整行 pad）、全等长 batch（没有 pad）、空 batch（三个 `[0,0]` 张量）、负的 `pad_token_id`、乱序长度，以及「不能修改调用方传入的 list」。面试官问这道题，通常是在检验你是否真的理解 batch 推理的「列对齐」与「位置对齐」，而不是只会调 `pad_sequence`。

**与真实系统的对应。** 真实推理引擎（vLLM、TensorRT-LLM、SGLang）的组批远不止 padding：vLLM 的 PagedAttention 把 KV Cache 切成块、用块表映射逻辑位置到物理块，Continuous Batching 每个 iteration 动态挑选还在生成的请求、Decode 每步每序列只送 1 个 token，从根上消除静态 padding 的浪费；TRT-LLM 用 packed/ragged 布局与自定义 kernel 处理变长输入。但「静态组批」仍然是训练、评测、离线批量推理、以及 HuggingFace `generate` 的标准路径：transformers 文档明确要求 decoder-only 模型批量生成时使用 left padding，否则短序列末列会取到 pad 的 logits。本题就是这条路径的最小可验证内核：它不依赖任何模型，只把「组批后每个位置装什么、mask 是什么、position 从几开始」三件事写对。

**在 24 题体系中的位置。** 本题是 T0 第 4 题，属于「推理数据编排」母题。前置：Python list 与 torch 张量基础；后续直接衔接 **T1-04（KV Cache Prefill 与增量 Decode）**：`position_ids` 决定 KV 写入哪个槽位、`attention_mask` 决定哪些位置参与注意力；**T1-02（1D/2D RoPE）**：RoPE 的相位由 `position_ids` 直接驱动，本题位置错一位，注意力里的旋转角就整体漂移；**T1-03（Causal GQA）**：Causal Mask 与 Padding Mask 叠加时，`attention_mask` 的形状与含义正是本题产出的 `[B, L]`。关联 **T2-01（SFT Shift-Logits 交叉熵）**：训练侧常用 Right-Padding + `labels=-100`，和本题形成「训练 vs 推理」的对照。

## 2. 数学推导

设 batch 中第 $i$ 条序列长度为 $\ell_i$（$i = 0, \dots, B-1$），最长长度

$$
L = \max_{0 \le i < B} \ell_i,\qquad \text{offset}_i = L - \ell_i \ \ (\text{左侧 pad 个数}).
$$

对每个位置 $j \in \{0, \dots, L-1\}$：

$$
\text{input\_ids}[i, j] = \begin{cases} \text{pad}, & j < \text{offset}_i,\\ \text{sequences}[i][j - \text{offset}_i], & j \ge \text{offset}_i, \end{cases}
$$

$$
\text{attention\_mask}[i, j] = \mathbb{1}\bigl[j \ge \text{offset}_i\bigr],\qquad
\text{position\_ids}[i, j] = \begin{cases} 0, & j < \text{offset}_i,\\ j - \text{offset}_i, & j \ge \text{offset}_i. \end{cases}
$$

等价地，把真实 token 区写成切片形式：`output[i, offset_i:] = ...`，长度为 $\ell_i$；左侧 `[0, offset_i)` 整段填 pad / 0 / 0。三个张量形状均为 $[B, L]$、dtype 均为 `torch.long`（int64）。

**关键性质 1：左填充下「最后一列」恒为真实 token。** 对任意非空行 $\ell_i \ge 1$，`offset_i + (len_i - 1) = L - 1`，即最后一列是真实 token。因此 Decode 时取 `logits[:, -1, :]` 永远取到每条序列最后一个真实 token 的分布；空行（$\ell_i=0$）本来就不该参与生成。若误用 Right-Padding（`input_ids[i, :len_i] = sequence`），短序列的最后一列就变成 pad，`logits[:, -1, :]` 取到的是 pad 位置的分布，生成会静默跑偏——这正是 `buggy_1`。

**关键性质 2：`position_ids` 的 cumsum 等价式。** 对左填充的 mask，行内形如 $[0,\dots,0,\underbrace{1,\dots,1}_{\ell_i}]$。前缀和 $c_j = \sum_{k \le j} \text{mask}[i,k]$ 在 pad 区为 $0$，在第 $t$ 个真实 token（$t = 0, \dots, \ell_i-1$ 对应 $j = \text{offset}_i + t$）处为 $t+1$。于是

$$
\text{position\_ids} = \max\bigl(\text{attention\_mask.cumsum}(-1) - 1,\; 0\bigr).
$$

逐位置验证：pad 区 $c_j - 1 = -1 \xrightarrow{\max(\cdot,0)} 0$；真实区 $c_j - 1 = t \ge 0$，无需截断。空行（全 0 mask）的 cumsum 恒 0，减 1 得 $-1$，截断为 0，仍满足「整行 position=0」。这个向量化写法与参考实现的逐行 `torch.arange(length)` 在所有用例上逐位相同（本讲义已用全部 `CASE_SPECS` 验证 `torch.equal` 为真）。注意它**只对左填充成立**：若 mask 是右填充 $[1,\dots,1,0,\dots,0]$，pad 区的 cumsum 停在 $\ell_i$，减 1 得到 $\ell_i - 1$，而不是 0——需要额外的 mask 清零。

**关键性质 3：空行与空 batch 的退化。** $\ell_i = 0 \Rightarrow \text{offset}_i = L$，整行落在「pad 区」：`input_ids[i,:] = pad`、`mask[i,:]=0`、`position_ids[i,:]=0`。若 $B=0$，$L = \max\emptyset$ 无定义，必须提前返回三个 `[0, 0]` 的 long 张量；若 $B>0$ 但所有序列都为空，则 $L=0$，三个张量形状为 $[B, 0]$（不是 `[0,0]`），逐行循环里 `length==0` 直接跳过即可。

**手算例子：`degenerate_len1_and_equal`。** `sequences=[[7],[11,12,13,14,15,16],[21,22,23,24,25,26],[9]]`，`pad=0`，$B=4$，$L=6$，各行 $\ell = (1, 6, 6, 1)$，偏移 $\text{offset} = (5, 0, 0, 5)$：

| 行 | $\ell_i$ | offset | `input_ids` | `attention_mask` | `position_ids` |
|---|---|---|---|---|---|
| 0 | 1 | 5 | `[0,0,0,0,0,7]` | `[0,0,0,0,0,1]` | `[0,0,0,0,0,0]` |
| 1 | 6 | 0 | `[11,12,13,14,15,16]` | `[1,1,1,1,1,1]` | `[0,1,2,3,4,5]` |
| 2 | 6 | 0 | `[21,22,23,24,25,26]` | `[1,1,1,1,1,1]` | `[0,1,2,3,4,5]` |
| 3 | 1 | 5 | `[0,0,0,0,0,9]` | `[0,0,0,0,0,1]` | `[0,0,0,0,0,0]` |

注意一个容易忽略的细节：对**长度为 1** 的行，正确左填充与右填充的 `position_ids` 恰好相同（都是全 0，因为唯一真实 token 的位置是 0、pad 位置也是 0），所以只比较 `position_ids` 抓不住「长度 1 行被右填充」；必须同时比较 `input_ids` / `attention_mask`。这也是为什么 `buggy_1` 在这个用例上由 `input_ids` 的首个差异暴露，而不是由 `position_ids` 暴露。

**手算例子 2：空行与负 pad。** `sequences=[[], [31,32], [41,42,43]]`，`pad=99`，$B=3, L=3$，$\ell=(0,2,3)$，offset$=(3,1,0)$：

| 行 | `input_ids` | `attention_mask` | `position_ids` |
|---|---|---|---|
| 0（空） | `[99,99,99]` | `[0,0,0]` | `[0,0,0]` |
| 1 | `[99,31,32]` | `[0,1,1]` | `[0,0,1]` |
| 2 | `[41,42,43]` | `[1,1,1]` | `[0,1,2]` |

最后一列 `attention_mask[:, -1]` 为 `[0,1,1]`，和为 2，即只有 2 个非空行参与末列取 logits——这正是 pytest `test_empty_sequence_rows_are_pure_padding` 里 `int(attention_mask[:, -1].sum()) == 2` 的断言含义。

**算力与显存账本（复核 meta，修正两处数字）。**

- 组批显存与 H2D：$B=32, L=2048$ 时，三个 int64 张量 $= 3 \times 32 \times 2048 \times 8\,B = 1{,}572{,}864\,B \approx 1.57\,MB$ 每批；按 PCIe 4.0 x16 有效带宽约 25 GB/s，H2D 约 $1.57\,MB / 25\,GB/s \approx 63\,\mu s$，相对一个 Transformer 层的毫秒级耗时可以忽略。
- 静态组批的算力浪费：设 32 条序列长度在 $[64, 2048]$ 均匀分布，平均长度 $\bar\ell = (64+2048)/2 = 1056$，有效 token 约 $32 \times 1056 = 33{,}792$；而每个 batch 的计算槽位是 $B \cdot L = 32 \times 2048 = 65{,}536$，利用率 $= 33{,}792 / 65{,}536 \approx 51.6\%$，即约 **48.4%** 的 Prefill 算力花在 pad 位置上（mask 只挡注意力，矩阵乘本身照样算）。
- 显存侧：7B 模型（32 层、$H_{kv}=4$、$d_{head}=128$、FP16）单序列长度 2048 的 KV $= 2 \times 32 \times 4 \times 128 \times 2048 \times 2\,B = 134{,}217{,}728\,B = 128\,MiB$；32 条静态按 2048 预留 $= 4\,GiB$；PagedAttention 按实际平均长度 1056 分配约 $1056/2048 \times 4\,GiB \approx 2.06\,GiB$，省下约 $1.94\,GiB$。
- **meta 两处需修正的数字**：① defense_qa 里「若实现不裁剪直接物化 `[B, L, V]` 且 $L=2048$：$32 \times 2048 \times 152{,}064 \times 2\,B \approx 19.9\,TB$」——正确结果是 $19{,}931{,}332{,}608\,B \approx 19.9\,GB$，**不是 TB，差了 1000 倍**；`[B,1,V]` 每步是 $32 \times 152{,}064 \times 2\,B \approx 9.73\,MB$，按 50 tokens/s 约 486.6 MB/s，这个量级才对。② defense_qa 里「单请求 2048 token 的 Prefill 在 A100 上耗 8ms……按 312 TFLOPS 理论值算 ~92ms 上限、实际约 20–30ms」内部矛盾：$2 \cdot N \cdot S = 2 \times 7\times 10^9 \times 2048 \approx 28.7\,TFLOPs$，除以 A100 80GB 的 FP16 峰值 312 TFLOPS 得 **92 ms，这是时间下限（100% MFU 才可能达到），不是上限**；按 50% MFU 约 184 ms、按 70% MFU 约 131 ms。8 ms 需要约 3.6 PFLOPS，单卡 A100 不可能。定性结论不变：静态组批约多算一倍，Continuous Batching 理论上省下约 48% 的 Prefill 工作。

## 3. 维度推演

接口契约与 `meta.yaml` 的 `io_contract` 完全对齐：

| 对象 | 形状 / 类型 | 约束 |
|---|---|---|
| `sequences` | `list[list[int]]`，$B$ 可不等长，$B$ 可为 0，元素可为空序列 | 不得修改调用方传入的 list |
| `pad_token_id` | 标量 `int` | 可为任意整数（含负数，如 `-1`、`-5`）；只填左侧 pad 区 |
| `input_ids` | `[B, L]`，`torch.long` | 序列右对齐，左侧填 `pad_token_id` |
| `attention_mask` | `[B, L]`，`torch.long` | 真实 token 为 1、左侧 pad 为 0 |
| `position_ids` | `[B, L]`，`torch.long` | 真实 token 从 0 严格递增，pad 位置为 0 |

**中间张量/切片形状表**：

| 中间量 | 形状 | 说明 |
|---|---|---|
| `batch`（深拷贝后的输入） | $B$ 个 list，长度 $\ell_i$ | 逐元素 `int()` 规范化，不触碰入参 |
| `max_len` $= L$ | 标量 | `max(len(seq) for seq in batch)`；$B=0$ 时不能调用 |
| 三个输出张量 | `[B, L]` | 先整块分配 `full` / `zeros` / `zeros` |
| `input_ids[row, offset:]` | `[len_i]` | 由 `torch.tensor(sequence, dtype=torch.long)` 赋入 |
| `position_ids[row, offset:]` | `[len_i]` | 由 `torch.arange(length, dtype=torch.long)` 赋入 |
| `attention_mask[row, offset:]` | `[len_i]` | 整段置 1 |
| 左侧 pad 区 `[0, offset)` | `[offset]` | 保持初值：pad / 0 / 0 |

**常规规模走查**：`normal_aligned`（`[[100..107],[200..207]]`，pad=0）：$B=2, L=8$，所有 offset=0，三张表无 pad，`mask` 全 1，`position` 每行 `0..7`。`prime_shape`（3 条长度 13，pad=-1）：$B=3, L=13$，同样无 pad；质数长度只是防止「按 2 的幂」的偶然性，注意 `pad_token_id=-1` 说明实现不能假设 pad 等于 0 或词表内某个特定 id。`degenerate_single_sequence`（`[[5,6,7,8,9]]`，pad=0）：$B=1, L=5$，无 pad，`mask` 全 1，`position` 为 `0..4`。`degenerate_empty_batch`（`[]`）：返回三个 `[0,0]` 的 long 张量。

**乱序长度 batch（`noncontiguous_shuffled`）**：输入长度依次为 $2, 7, 5, 1, 6$，$L=7$，pad=0。输出如下（行序保持输入顺序，绝不按长度排序）：

| 行 | 原序列 | `input_ids` | `attention_mask` | `position_ids` |
|---|---|---|---|---|
| 0 | `[51,52]` | `[0,0,0,0,0,51,52]` | `[0,0,0,0,0,1,1]` | `[0,0,0,0,0,0,1]` |
| 1 | `[61..67]` | `[61,62,63,64,65,66,67]` | `[1,1,1,1,1,1,1]` | `[0,1,2,3,4,5,6]` |
| 2 | `[71..75]` | `[0,0,71,72,73,74,75]` | `[0,0,1,1,1,1,1]` | `[0,0,0,1,2,3,4]` |
| 3 | `[81]` | `[0,0,0,0,0,0,81]` | `[0,0,0,0,0,0,1]` | `[0,0,0,0,0,0,0]` |
| 4 | `[91..96]` | `[0,91,92,93,94,95,96]` | `[0,1,1,1,1,1,1]` | `[0,0,1,2,3,4,5]` |

**关于「非连续」的含义**：`noncontiguous_shuffled` 是「乱序 / 交错长度的 batch 顺序」，不是张量非连续（本题是 CPU 侧构表，输出都是新分配的连续张量）。它验证的是：实现必须按行独立计算 `offset_i`，不能假设长度单调、不能排序、不能只算第一行然后广播。

**必须 `.contiguous()` 吗？** 不需要。三个输出都由 `torch.full` / `torch.zeros` 整块分配，再按行切片赋值，始终是连续张量；若实现改成先 `torch.cat` 或 `transpose` 再 reshape，才需要关心连续性，但本题没有这类操作。真正要注意的是 dtype：`torch.full(..., pad_id, dtype=torch.long)`、`torch.tensor(sequence, dtype=torch.long)`、`torch.arange(..., dtype=torch.long)` 三处都必须显式 `torch.long`；若漏写，`torch.tensor(sequence)` 对 int 列表默认是 int64 没问题，但 `torch.zeros` 默认是 float32，`attention_mask` / `position_ids` 会变成 float，触发 Gate 2 的 dtype 失败。

## 4. 参考实现逐段精讲

reference 只有 61 行，但每一行都有用意。

**① 规范化与拷贝（`reference.py:36-38`）。**

```python
pad_id = int(pad_token_id)
batch = [[int(token) for token in sequence] for sequence in sequences]
batch_size = len(batch)
```

`pad_id = int(...)` 允许传入 numpy 标量或 bool 类的整数；`batch` 重新构造，既把 token 统一成 Python `int`（避免 `torch.tensor` 遇到非法类型），又保证**不修改调用方传入的 list**（契约第 3 条）。如果你直接写 `sequences[i].insert(0, pad)` 去补左 pad，就会原地污染入参，调用方后续复用数据会出错。

**② 空 batch 早返回（`reference.py:41-43`）。**

```python
if batch_size == 0:
    empty = torch.zeros((0, 0), dtype=torch.long)
    return empty, empty.clone(), empty.clone()
```

`B=0` 时 `max(len(seq) for seq in batch)` 会抛 `ValueError: max() arg is an empty sequence`，所以必须先返回。返回三个相同的空张量，但用 `clone()` 让它们各自拥有独立存储——虽然题目不要求原地改返回张量，保留独立存储是更安全的工程习惯（下游若对其中一个做 in-place 操作不会影响另外两个）。dtype 必须是 `torch.long`，不能是默认的 float。

**③ 分配三张表（`reference.py:45-48`）。**

```python
max_len = max(len(sequence) for sequence in batch)
input_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
position_ids = torch.zeros((batch_size, max_len), dtype=torch.long)
```

`input_ids` 先整体填 `pad_id`，于是所有左侧 pad 区与空行天然正确；`attention_mask` 和 `position_ids` 先整体填 0，也恰好是 pad 区与空行的正确值。后续只需填「真实 token 区」的切片——这是「先填默认值、再覆盖有效区」的典型写法，避免为 pad 区写额外分支。

**④ 逐行填充（`reference.py:50-59`）。**

```python
for row, sequence in enumerate(batch):
    length = len(sequence)
    if length == 0:
        continue  # 整行保持 pad / mask=0 / position=0
    offset = max_len - length  # 左侧 pad 个数：序列右对齐
    if sequence:
        input_ids[row, offset:] = torch.tensor(sequence, dtype=torch.long)
    attention_mask[row, offset:] = 1
    position_ids[row, offset:] = torch.arange(length, dtype=torch.long)
```

- `if length == 0: continue`：空行整行已经是 `pad_id / 0 / 0`，跳过即可；若不跳过，`offset = max_len`，`input_ids[row, max_len:]` 是空切片、`torch.tensor([])` 与 `arange(0)` 也都是空，结果碰巧相同，但显式 `continue` 更清晰，也避免不必要的张量构造。
- `offset = max_len - length`：核心一行；错误地写成 `offset = length` 或 `offset = 0` 就是右填充。
- `if sequence:` 这层判断在 `length > 0` 时恒真，属于防御性冗余；`input_ids[row, offset:]` 的切片长度正好是 `length`，与 `torch.tensor(sequence)` 的长度一致，赋值才合法。若误写成 `input_ids[row, offset:] = torch.tensor(sequence)` 但 `offset` 算错，会报形状不匹配——虽然这是显式报错，但若改成 `input_ids[row, :length] = ...` 就变成右填充静默错误。
- `position_ids[row, offset:] = torch.arange(length, dtype=torch.long)`：真实 token 从 0 到 `length-1`；pad 区保持 0。**不能**写成 `torch.arange(max_len)` 广播到整行（`buggy_2`）。
- 三处切片赋值同时保证 `input_ids`、`mask`、`position` 在同一 `offset` 上对齐；这正是「三张表一致性」的实现方式。

**⑤ 返回（`reference.py:61`）**：`return input_ids, attention_mask, position_ids`，顺序严格为 `(input_ids, attention_mask, position_ids)`，契约与测试的 `forward` 都按此解包。

**等价向量化写法（不是 reference，但值得掌握）：**

```python
position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)
```

在左填充前提下与循环写法逐位一致；`cumsum` 在 GPU 上一次 kernel 完成，适合大 batch。注意它依赖 `attention_mask` 的正确性——如果 mask 错了，position 会跟着错；所以更稳妥的工程做法是先用循环/公式之一生成 position，再用 `(pos = clamp(cumsum(mask)-1,0))` 作为交叉校验。

**不变量 / 检查点：**

1. **形状与 dtype**：三张表都是 `[B, L]`、`torch.long`；$B=0$ 时都是 `[0, 0]`；$B>0$ 且全空时是 `[B, 0]`。
2. **逐行等式**：对每行 $i$，`input_ids[i, offset_i:] == sequences[i]`、`attention_mask[i, offset_i:] == 1`、`attention_mask[i, :offset_i] == 0`、`position_ids[i, offset_i:] == arange(len_i)`、`position_ids[i, :offset_i] == 0`；空行整行为 pad/0/0。
3. **最后一列**：对所有 $\ell_i > 0$ 的行，`attention_mask[i, -1] == 1`、`input_ids[i, -1] == sequences[i][-1]`；`attention_mask[:, -1].sum() ==` 非空行数。
4. **位置一致性**：`position_ids == (attention_mask.cumsum(-1) - 1).clamp(min=0)`；每行 `position_ids` 的最大值等于 $\ell_i - 1$（$\ell_i>0$）。
5. **入参不变**：调用前后 `sequences` 的深度内容完全相同（不能插入、排序或改写任何元素）。
6. **id 保真**：`input_ids` 中每个真实 token 值等于原值（含 0 与负 token 的情况；若序列里本身含 0，不能靠「值为 0 就是 pad」判断，必须看 `attention_mask`）。

## 5. 静默 Bug 复盘

| 变体 | 根因 | 触发条件 | 被哪个 case 抓到 | 判定 | 修复方式 |
|---|---|---|---|---|---|
| `buggy_1.py` | 填充方向写反：序列左对齐、pad 填在右侧（Right-Padding），`attention_mask` 与 `position_ids` 也按 `[0:length]` 填 | batch 内序列长度不齐；等长 batch、单条序列、空 batch 下与左填充完全一致 | `degenerate_len1_and_equal`（`lengths=[1,6,6,1]`，$L=6$） | `NUMERICAL_FAIL`（Gate 3）：`input_ids` 第 0 行期望 `[0,0,0,0,0,7]`，实际 `[7,0,0,0,0,0]`；`attention_mask` 同理错位 | 把三处 `[row, :length]` 改为 `[row, offset:]`，其中 `offset = max_len - length` |
| `buggy_2.py` | `input_ids` 与 `attention_mask` 左填充正确，但 `position_ids` 用 `torch.arange(max_len)` 广播到整个 batch（`expand().clone()`） | batch 内存在不等长序列；等长 batch / 单条序列 / 空 batch 下 `arange(max_len)` 恰好等于逐行 `arange(length)` | `degenerate_len1_and_equal`：第 0 行 `position_ids` 期望 `[0,0,0,0,0,0]`，实际 `[0,1,2,3,4,5]` | `NUMERICAL_FAIL`（Gate 3）：`first_bad_index=(0,1)`，`max_abs_diff=5` | 删除广播，改为逐行 `position_ids[row, offset:] = torch.arange(length)`（或等价 cumsum 公式） |

**为什么它们是「静默」的。**

- `buggy_1`：当 batch 内所有序列等长（`normal_aligned` 长度全 8、`prime_shape` 长度全 13）、只有一条序列（`degenerate_single_sequence`）、空 batch（`degenerate_empty_batch`）时，`offset=0`，左右填充完全相同，三个输出与参考实现逐位一致；`degenerate_single_sequence`、`normal_aligned`、`prime_shape` 全部通过。测试执行顺序是 `normal` → `prime` → `degenerate`（按 name 字典序）→ `noncontiguous`，所以 `degenerate_empty_batch` 之后第一个失败点是 `degenerate_len1_and_equal`。真实后果是：短序列的最后一列是 pad，调用方按惯例取 `logits[:, -1, :]` 得到 pad 位置的分布，生成结果静默错误；`position_ids` 也随右对齐整体错位（长度 1 的行除外，因为 0 与 0 巧合相同）。
- `buggy_2`：当所有序列等长（`normal_aligned`、`prime_shape`）或只有一条序列（`degenerate_single_sequence`）或空 batch（`degenerate_empty_batch`）时，`L - len_i = 0`，`arange(max_len)` 恰好就是每行应有的 `0..L-1`，因此这些用例全部通过；`degenerate_len1_and_equal` 是第一个不等长用例，`position_ids` 第 0 行变成 `[0,1,2,3,4,5]`。它不报错、dtype/shape 都对、`input_ids` 与 `attention_mask` 也完全正确；只有在批量 Decode / chunked prefill / prefix cache 场景里，`position_ids` 与 KV Cache 写入位置对不上，RoPE 相位从 `L - len_i` 开始漂移，才表现为生成质量下降或复现不一致。

**修复的 diff 级说明。**

- `buggy_1`：

```python
offset = max_len - length
input_ids[row, offset:] = torch.tensor(sequence, dtype=torch.long)
attention_mask[row, offset:] = 1
position_ids[row, offset:] = torch.arange(length, dtype=torch.long)
```

- `buggy_2`：

```python
# 删除末尾的 arange(max_len) 广播；改为在循环里逐行写：
position_ids[row, offset:] = torch.arange(length, dtype=torch.long)
```

**测试套件如何抓住它们。** `CASE_SPECS` 的 `degenerate_len1_and_equal`、`degenerate_zero_length_row`、`noncontiguous_shuffled` 都会让不等长暴露；`degenerate_zero_length_row` 对 `buggy_1` 的具体差异是第 1 行 `input_ids` 期望 `[99,31,32]` 实际 `[31,32,99]`，对 `buggy_2` 是第 0 行 `position_ids` 期望 `[0,0,0]` 实际 `[0,1,2]`。pytest 里另有手算期望值的独立测试：`test_left_padding_alignment_exact_values`（`[[1,2,3],[4]]` 精确三张表）、`test_position_ids_restart_from_zero_per_row`（`[[7,8],[9],[5,6,7,8]]` 的位置表）、`test_equal_length_batch_has_no_padding`、`test_single_sequence_has_no_padding`、`test_empty_batch_returns_empty_long_tensors`、`test_empty_sequence_rows_are_pure_padding`、`test_dtype_and_shape_contract`。这些测试直接断言张量内容，不依赖「候选 vs 参考」的同构比较。

## 6. 面试防伪追问

### 追问 1（meta）：为什么 SFT 训练通常可以用 Right-Padding，而批量自回归 Decode 必须用 Left-Padding（或 Continuous Batching）？

**回答。** 两者「取哪个位置的输出」不同。① SFT 训练：loss 在全部有效 token 上计算，并用 `labels = ignore_index(-100)` 把 pad 位置屏蔽；`position_ids` 可以由 `attention_mask` 的 cumsum 逐行推出（右填充时真实 token 在左侧，位置仍是 `0..len_i-1`），所以 pad 放左放右都不影响有效位置与 loss（只要 mask / labels 对齐）。② 批量 Decode：每一步只需要每条序列「最后一个真实 token」的输出 logits。Left-Padding 下所有行右对齐，最后一列恒为真实 token，直接 `hidden[:, -1, :]` 即可，零 gather；Right-Padding 下短序列最后一列是 pad，必须按每条序列长度做 `logits[i, len_i-1, :]` 的逐行 gather；一旦忘记 gather 就会静默取到 pad 的分布（`buggy_1` 正是这种事故的组批侧根因）。③ Left-Padding 让 `position_ids` 与 KV Cache 写入位置、`past_len` 的对齐更自然；Continuous Batching（vLLM）进一步按 step 动态增减 batch 成员，Decode 每步每序列只送 1 个 token，彻底去掉静态 padding。

**数字核算（修正 meta 的一处单位错误）。** 设 $B=32$、hidden $D=4096$、词表 $V=152{,}064$、FP16。

- 每步只物化 `[B, 1, V]` 的 logits：$32 \times 1 \times 152{,}064 \times 2\,B = 9{,}732{,}096\,B \approx 9.73\,MB$/step；50 tokens/s 下约 $486.6\,MB/s$ 的持续写回。
- 若不裁剪、直接物化 `[B, L, V]`（$L=2048$）：$32 \times 2048 \times 152{,}064 \times 2\,B = 19{,}931{,}332{,}608\,B \approx 19.9\,GB$（**meta 写成 19.9 TB，实际是 19.9 GB**，差 1000 倍；按二进制约 18.56 GiB）。这显然不可接受，必须只取最后位置。
- Left-Padding 下「最后位置」是 1 次切片 `logits[:, -1, :]`；Right-Padding 下需要 32 次逐行 gather（`logits[i, len_i - 1]`）加拼接，在 memory-bound 的 Decode 步上会额外增加读地址与 kernel 开销（微秒级，但每步都要付）。

### 追问 2（meta）：Left-Padding 后若直接用 `torch.arange(max_len)` 当 `position_ids`，RoPE 旋转角度会怎么漂移？为什么仍然必须逐行从 0 构造？

**回答。** 对纯 RoPE 的自注意力，q/k 只依赖相对位置差：一行内所有真实 token 统一平移 $\Delta$ 时，任意两个真实 token 的相对角度不变，所以「单行内」数学上确实不敏感。但 `position_ids` 在真实系统里不止服务注意力：① 长度不齐的 batch 中每行 $\Delta_i = L - \ell_i$ 不同，pad 位置也被赋了非 0 位置值；一旦实现把 pad 位置也写进 KV Cache（或 mask 写错），pad 的旋转相位就参与打分；② Decode 继续生成时，下一步 position 应该等于已缓存长度（$\ell_i$ 或当前总长度），若沿用 arange 口径会与 `past_len` 对不上，chunked prefill / prefix cache 复用时会错位；③ ALiBi、绝对位置 embedding、位置插值/外推、多模态位置编码等方案依赖绝对位置；④ 训练（SFT 常用 cumsum 推导）与推理（arange）口径不一致会造成分布偏移。正确做法只有一条：每行按 `attention_mask` 跳过左侧 pad，真实 token 从 0 严格递增。

**数字核算。** RoPE 角度 $\theta(\text{pos}, i) = \text{pos} \cdot \text{base}^{-2i/d}$，取 $d_{head}=128$、$\text{base}=10000$：$i=0$ 时频率 $=1.0$ rad/pos；$i=1$ 时 $10000^{-2/128} \approx 0.866$ rad/pos；$i=63$ 时 $10000^{-126/128} \approx 1.156\times 10^{-4}$ rad/pos。设 batch 内最长 $L=2048$、某序列 $\ell=10$，则 arange 口径下首真实 token 的位置是 $\Delta = 2048 - 10 = 2038$：

- $i=0$ 相位误差 $= 2038$ rad；对 $2\pi$ 取模：$2038 - 324 \times 2\pi \approx 2.248$ rad $\approx 128.8^\circ$（meta 写约 129°，一致）；
- $i=63$ 相位误差 $= 2038 \times 1.156\times 10^{-4} \approx 0.235$ rad $\approx 13.5^\circ$（meta 写 13.4°，一致）。

正确口径下首 token 位置为 0，误差为 0；每行位置必须独立计算，不能用 $L$ 广播。

### 追问 3（meta）：静态 batch + padding 的利用率损失有多大？Continuous Batching / PagedAttention 如何消除这部分浪费？

**回答。** 静态组批每个 batch 的计算槽位是 $B \times L$（$L$ 取 batch 内最长），有效 token 是 $\sum_i \ell_i$，利用率 $= \sum_i \ell_i / (B \cdot L)$。长度方差越大浪费越多，Prefill 的矩阵乘不会因为 mask 而少算。Continuous Batching 的做法：① 调度器每个 iteration 重新挑选「还有生成任务」的请求组成当前批次，完成后立即换出、新请求立即插入，batch 内不存在「等最长的空转槽位」；② Decode 阶段每步每序列只送 1 个 token，根本没有 padding 列；③ PagedAttention 把 KV Cache 切成固定大小 block 按需分配（常见 16 tokens/block），消除「按最大长度预留」造成的显存碎片与浪费；④ Prefill 也可以 chunked 化，与 Decode 混排（vLLM 的 chunked prefill / piggyback 思路）。

**数字核算（复核 meta，修正 Prefill 时间口径）。** $B=32$、长度在 $[64, 2048]$ 均匀分布：期望 $\sum_i \ell_i \approx 32 \times 1056 = 33{,}792$；每 batch 计算槽位 $32 \times 2048 = 65{,}536$ → 利用率约 $51.6\%$，即约 48.4% 的 Prefill 算力被 pad 吃掉。7B 模型单请求 2048 token 的 Prefill FLOPs $= 2 \cdot N \cdot S = 2 \times 7\times 10^9 \times 2048 \approx 28.7\,TFLOPs$；A100 80GB 的 FP16 峰值 312 TFLOPS，故理论时间下限 $28.7 / 312 \approx 92\,ms$（100% MFU 才可能），按 50% MFU 约 184 ms、70% MFU 约 131 ms。**meta 写的「8ms」与它自己算出的「~92ms 上限、实际 20–30ms」都不成立**：92 ms 是下限而非上限，8 ms 需要约 3.6 PFLOPS，单卡 A100 做不到。不过结论不变：静态组批要按 $L=2048$ 的槽位计算，比按有效 token 计算多花约 $1/0.516 \approx 1.94$ 倍；Continuous Batching 下 32 个请求总 Prefill 只需约 33,792 token 对应的算力，理论上省下约 48% 的 Prefill 时间。显存侧：按 $L=2048$ 预留，单序列 $128\,MiB$、32 条静态 $= 4\,GiB$；PagedAttention 按实际平均长度 1056 平均分配约 $2.06\,GiB$，省约 $1.94\,GiB$。

### 进阶追问（meta 之外）：`position_ids` 用 `(attention_mask.cumsum(-1) - 1).clamp(min=0)` 一定对吗？

**回答。** 在**左填充 + mask 为 0/1 + pad 位置要求为 0** 的契约下，这个公式与参考实现逐位等价（本讲义已在全部 `CASE_SPECS` 上验证 `torch.equal` 为真），并且能正确处理空行（全 0 mask → cumsum 0 → 减 1 得 −1 → clamp 成 0）和空 batch（不调用即可）。但它有三个前提，破坏任何一个都会错：① **只适用于左填充**。右填充 mask 形如 $[1,\dots,1,0,\dots,0]$，pad 区 cumsum 停在 $\ell_i$，减 1 得 $\ell_i - 1$，若契约要求 pad 位置为 0，就必须再乘 `attention_mask`（`(cumsum - 1) * mask`）或显式清零；② **mask 必须是 0/1 的数值张量**，若下游把 mask 变成 bool、4D `[B,1,1,L]` 或加性 `-inf` mask，需先还原成 `[B, L]` 的 0/1；③ **不能把 pad token 的 id 与 mask 混为一谈**：若序列本身含 pad_token_id（例如真实 token 恰好等于 0），必须靠 mask 判断，不能靠 `input_ids != pad`。此外，`cumsum` 与循环写法还差一个工程取舍：循环能显式保留「每行 position 从 0 开始」的意图、便于插桩；cumsum 更快、更短，但把位置语义耦合到了 mask 的正确性上。生产代码通常用 `position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)`，并在单测里与逐行 `arange` 交叉验证。

## 7. 常见误区与边界清单

1. **误用 Right-Padding**：把序列写在左侧、pad 写在右侧（`buggy_1`）。等长 batch / 单条序列 / 空 batch 下完全看不出来，一旦长度不齐，短序列末列变成 pad，`logits[:, -1, :]` 取到 pad 分布；`position_ids` 也整体错位。正确写法是 `offset = max_len - length`，所有有效区都写到 `[row, offset:]`。
2. **`position_ids` 直接广播 `torch.arange(max_len)`**：`buggy_2`。等长 batch 下恰好正确；不等长时短行 pad 位置拿到非 0 值、真实首 token 位置变成 $L-\ell_i$。正确写法是逐行从 0 构造（或使用 cumsum 等价式）。
3. **`position_ids` 的两种构造错法**：一是从 offset 开始而不是从 0 开始（自测题 Q2 的 `arange(offset, offset+length)`），让位置与绝对列号绑定，导致真实首 token 位置等于 $L-\ell_i$，在无 pad 行上看似正常、有 pad 行上漂移；二是只测 position 不测 ids/mask——左填充下长度 1 行的 `position_ids` 与右填充相同（全 0），只比较 position 会漏掉右填充 bug。`degenerate_len1_and_equal` 同时含长度 1 与长度 6，正是为了覆盖这一点。
4. **空 batch 未早返回**：`max()` 对空序列抛异常；$B=0$ 必须返回三个 `[0, 0]` 的 `torch.long` 张量。`degenerate_empty_batch` 与 `test_empty_batch_returns_empty_long_tensors` 覆盖。注意 $B>0$ 但所有序列为空时，结果是 `[B, 0]` 而不是 `[0, 0]`。
5. **长度为 0 的序列行**：整行必须是 `input_ids=pad_token_id`、`mask=0`、`position=0`；`degenerate_zero_length_row` 与 `test_empty_sequence_rows_are_pure_padding` 覆盖。若实现忘记跳过，`offset = L`，`input_ids[row, L:]` 是空切片，结果碰巧正确；但若写成 `input_ids[row, :0]` 或 `torch.arange(0)` 处理不当，会把 pad 区或空行弄错。
6. **`pad_token_id` 为负数或任意整数**：`prime_shape` 用 `pad_token_id=-1`，`test_dtype_and_shape_contract` 用 `-5`。实现不能假设 pad=0、不能把 pad 当「无效 token」过滤掉，也不能用 `input_ids < 0` 判 pad；只按位置填。
7. **dtype 不是 `torch.long`**：`torch.zeros` 默认 float32；若 `attention_mask` / `position_ids` 用 `torch.zeros` 而没写 `dtype=torch.long`，会输出 float32，Gate 2 的 dtype 比较直接失败。`test_dtype_and_shape_contract` 覆盖。
8. **原地修改调用方 `sequences`**：例如 `sequence.insert(0, pad)` 或排序 batch。契约明文禁止；reference 先深拷贝成 `batch` 再操作。乱序 batch（`noncontiguous_shuffled`）还要求不能按长度重排行顺序。
9. **用 `pad_sequence` / `DataCollator` 偷懒，或只看 `input_ids` 不看 mask**：`banned_calls` 明确禁用前者，Gate 1 会拦截，而且 `pad_sequence` 默认右填充，直接拿来用会踩 `buggy_1` 的坑（需额外 `padding_side='left'` 与位置构造）；真实 token 可能本身就是 0 或 pad_token_id，判断有效位置必须依赖 `attention_mask`，不能用 `input_ids != pad_token_id` 推断。
10. **「非连续」误解**：本题 `noncontiguous_shuffled` 是乱序长度 batch，不是张量非连续；输出张量始终连续，不需要 `.contiguous()`。

## 8. 延伸与关联

- **关联题目**：**T1-04（KV Cache Prefill 与增量 Decode）**——`position_ids` 决定 KV 写入槽位、`past_len`、chunked prefill 的连续性；**T1-02（1D/2D RoPE）**——本题产出的 `position_ids` 直接驱动 RoPE 相位，错位会整体漂移；**T1-03（Causal GQA）**——Causal Mask 与 Padding Mask 如何叠加、mask 的 shape 契约；**T2-01（多轮对话 SFT 交叉熵）**——训练侧 Right-Padding + `labels=-100` 与本题形成对照；**T0-01（LRU 块驱逐器）**——prefix cache 的块池与动态组批的请求生命周期。
- **论文 / 文档 / 源码**：vLLM 论文 *Efficient Memory Management for Large Language Model Serving with PagedAttention*（Kwon 等，SOSP 2023）；Orca 论文 *Orca: A Distributed Serving System for Transformer-Based Generative Models*（Yu 等，OSDI 2022，Continuous Batching 的代表工作）；HuggingFace `transformers` 文档中关于 decoder-only 模型批量生成需 left padding 的说明与 `GenerationMixin` 源码；vLLM 文档的 *Continuous Batching* 与 *Automatic Prefix Caching*；RoPE 论文 *RoFormer: Enhanced Transformer with Rotary Position Embedding*（Su 等，2021）与 Position Interpolation / YaRN 关于位置编号的讨论。
- **下一题怎么学**：合上讲义先手写 `collate_for_generation`，用 `[[1,2,3],[4]]`、`[[7],[11..16],[21..26],[9]]`、`[[],[31,32],[41,42,43]]`、`[]` 四组输入自测三张表；然后用 `(mask.cumsum(-1)-1).clamp(min=0)` 复核 `position_ids`，再尝试把 `pad_token_id` 设为 `-5`、把行顺序打乱。之后进入 **T1-04**，把 `position_ids` 接到 KV Cache 写入与 RoPE 上，你会看到「组批」与「注意力」在一个真实推理引擎里如何咬合。

## 9. 自测题

**Q1（数值核算）** `sequences=[[1,2,3],[4],[],[5,6]]`，`pad_token_id=99`。写出 `input_ids`、`attention_mask`、`position_ids` 三张表（$B=4$，$L=4$）。

**Q2（找错题）** 某实现把 `input_ids` / `attention_mask` 都正确地左填充了，但 `position_ids` 写成：

```python
offset = max_len - length
position_ids[row, offset:] = torch.arange(offset, offset + length, dtype=torch.long)
```

对 `sequences=[[51,52],[61,62,63,64,65,66,67],[71,72,73,74,75],[81],[91,92,93,94,95,96]]`、`pad_token_id=0`（$L=7$），第 0 行与第 2 行的 `position_ids` 会是什么？为什么错？正确值是什么？

**Q3（数值核算）** 设 $B=32$，序列长度在 $[64, 2048]$ 均匀分布；7B 模型（32 层、$H_{kv}=4$、$d_{head}=128$、FP16）。求平均有效 token 数、静态组批的槽位利用率与浪费比例；若按 $L=2048$ 预留 KV，单序列与 32 条的 KV 显存是多少？按实际平均长度分配省多少？若把 `[B, L, V]`（$V=152{,}064$，FP16）整块物化，显存是多少 GB？

**Q4（设计取舍）** 用 `(attention_mask.cumsum(dim=-1) - 1).clamp(min=0)` 构造 `position_ids` 有什么优势与风险？如果改为右填充，这个公式会得到什么？如何用一行修改让它同时适用于右填充且让 pad 位置保持 0？

<details>
<summary>参考答案与解析</summary>

**Q1.** $B=4$，$L=4$，各序列长度 $\ell=(3,1,0,2)$，offset $=(1,3,4,2)$。逐行：

| 行 | `input_ids` | `attention_mask` | `position_ids` |
|---|---|---|---|
| 0 | `[99,1,2,3]` | `[0,1,1,1]` | `[0,0,1,2]` |
| 1 | `[99,99,99,4]` | `[0,0,0,1]` | `[0,0,0,0]` |
| 2 | `[99,99,99,99]` | `[0,0,0,0]` | `[0,0,0,0]` |
| 3 | `[99,99,5,6]` | `[0,0,1,1]` | `[0,0,0,1]` |

要点：空行（行 2）整行是 pad/0/0；长度 1 的行（行 1）`position_ids` 全 0；行 0 的真实 token 位置是 `0,1,2`（对应列 1,2,3）；行 3 是 `0,1`（对应列 2,3）。

**Q2.** 第 0 行：$\ell=2$，offset$=5$，错误代码给出 `position_ids[0, 5:] = arange(5,7) = [5,6]`，其余为 0，即 `[0,0,0,0,0,5,6]`；正确应为 `[0,0,0,0,0,0,1]`。第 2 行：$\ell=5$，offset$=2$，错误代码给出 `[0,0,2,3,4,5,6]` ；正确应为 `[0,0,0,1,2,3,4]`。错误原因：真实 token 的位置应当从 0 开始按相对偏移递增，而不是沿用「绝对列号」；该写法让首 token 的位置等于 $L-\ell_i$，在无 pad 的行（行 1，offset=0）上恰好正确，在有 pad 的行上整体漂移，是 `buggy_2` 的变体，同样静默、不报错。

**Q3.** 平均长度 $\bar\ell = (64 + 2048)/2 = 1056$；有效 token 总数约 $32 \times 1056 = 33{,}792$；槽位 $= 32 \times 2048 = 65{,}536$；利用率 $= 33792/65536 \approx 51.6\%$，浪费约 $48.4\%$。KV：单序列 $2 \times 32 \times 4 \times 128 \times 2048 \times 2\,B = 134{,}217{,}728\,B = 128\,MiB$；32 条静态预留 $= 32 \times 128\,MiB = 4096\,MiB = 4\,GiB$（约 4.29 GB 十进制）；按平均长度 1056 分配 $= 4 \times 1056/2048 \approx 2.06\,GiB$，省约 $1.94\,GiB$。`[B, L, V]` 整块物化：$32 \times 2048 \times 152{,}064 \times 2\,B = 19{,}931{,}332{,}608\,B \approx 19.93\,GB$（约 18.56 GiB）。注意 `[B, 1, V]` 每步只要 $32 \times 152{,}064 \times 2\,B \approx 9.73\,MB$，这正是「只取最后位置」的意义。

**Q4.** 优势：一次向量化 kernel 完成，无需 Python 循环；与左填充语义严格等价（含空行与空 batch），并自动给出「pad 位置 = 0」。风险：① 强依赖 `attention_mask` 的 0/1 数值形式与左填充布局，mask 一旦是右填充、bool、4D 或加性 `-inf` 掩码，公式就失效；② 把位置语义耦合到 mask 上，mask 写错时 position 跟着错，且难以单独定位；③ 若序列中恰好含 `pad_token_id`，不能用 token 值反推位置，只能依赖 mask。若改为右填充（mask 形如 $[1,\dots,1,0,\dots,0]$）：pad 区 cumsum 停在 $\ell_i$，减 1 得 $\ell_i - 1$，`clamp` 后 pad 位置变成 $\ell_i - 1$ 而不是 0（例如 $\ell=2$ 的行会是 `[0,1,1,1]`），不符合「pad 位置为 0」的契约。一行修改：`position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0) * attention_mask`——右填充时 pad 区乘 0 归零，左填充时 pad 区本来已是 0、不受影响，真实 token 区乘 1 保持 `0..len_i-1`。

</details>
