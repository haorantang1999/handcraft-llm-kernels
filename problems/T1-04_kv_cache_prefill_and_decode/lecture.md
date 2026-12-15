# T1-04 · 支持 Prefill 与增量 Decode 的 KV Cache 自回归注意力 · 教学讲义

> 难度 Hard / 限时 30 min / 考点 `attention`、`kv-cache`、`prefill`、`decode`、`chunked-prefill`、`rope`、`gqa` / 对应场景：vLLM、SGLang、TensorRT-LLM 等推理引擎的 Prefill / Chunked Prefill / 逐 Token Decode 统一注意力路径，是“一次写对、三种模式复用”的工程核心。

## 0. 学习目标

- 能写出 `forward_with_kv_cache(q_proj, k_proj, v_proj, o_proj, x, past_kv, rope_fn)`，让一次全序列 Prefill、逐 Token Decode、Chunked Prefill（`past_len>0` 且 `T>1`）共用同一条代码路径，并保证分块输出与整段 Prefill 在 1e-5 内等价。
- 能推导并默写矩形右对齐 causal mask：打分矩阵形状 `[T, past_len+T]`，允许条件为 `j <= past_len + i`，等价于 `tril(diagonal=past_len)`；能说清为什么不能写成 `[T, T]` 方阵。
- 能说明 RoPE 在 KV Cache 场景下的三条铁律：只对新 K 施加、绝对位置从 `past_len` 开始、cache 里的 K 已是旋转后的结果；并能用相位角核算“二次旋转”和“位置从 0 重数”两种错误的后果。
- 能从现象反推两类静默 bug（对历史 K 重复旋转、mask 左对齐方阵），说明它们分别在哪些 case 下伪装通过、被哪条断言抓住。

## 1. 题目在考什么

### 考点定位

Prefill 与 Decode 是自回归推理的两段式工作负载，而它们对注意力的要求表面相同、细节完全不同：

- **Prefill**：一次喂 $S$ 个 token，query 与 key 同长，用标准下三角 mask；所有投影都是大矩阵乘，GPU 算力被打满。
- **Decode**：每次只喂 1 个 token，query 长度 1，但 key 是“历史缓存 + 当前 token”，总长 $past\_len+1$；此时 $QK^\top$ 只是向量-矩阵乘，瓶颈变成读 KV Cache 与权重。
- **Chunked Prefill**：介于两者之间——`past_len>0` 且本次 `T>1`；mask 既不是方阵也不是全 1，而是“矩形右对齐下三角”。能否把三者写成同一段代码，是这道题真正的区分点。

面试官想确认的是：你是否理解 KV Cache 的**追加写语义**、RoPE 的**绝对位置语义**、causal mask 的**绝对位置对齐**，以及这三者如何在 `cat` 与 `tril` 两个不起眼的 API 上同时出错且不报错。

### 与真实系统的对应

- **vLLM / PagedAttention**：把 KV Cache 切成固定大小的 block（通常 16 token/block），用 block table 做逻辑到物理页映射，避免连续大缓冲区的显存碎片；Decode 每一步只写新 token 对应的 slot。
- **SGLang / RadixAttention**：用基数树管理前缀，多轮对话/多请求共享同一段已计算的 KV，命中前缀直接复用 `past_kv`，本质上依赖“cache 里是已旋转的、逐位不变的 K”。
- **Orca / continuous batching**：把不同请求的 Decode 步与 Prefill 混批，提升 GPU 利用率；**SARATHI / chunked prefill** 把长 Prefill 切成 chunk，与 Decode 交错执行，正是本题 Chunked Prefill 的工程来源。
- **HuggingFace Transformers 的 `DynamicCache` / `past_key_values`**：每层返回 `(k_cache, v_cache)`，下一次调用传入；本题的接口就是它的“最小可手写版”。
- **RoPE 的位置来源**：vLLM 里由每条序列的 `seq_len` 与 `slot_mapping` 推导绝对位置，Decode 时位置是 `past_len` 而不是 0。

### 在 24 题体系中的位置

- **前置**：T1-02（1D RoPE：`rope_fn` 的位置编码语义）、T1-03（GQA：`repeat_interleave` 分组与 causal/padding mask 基础）。
- **后续**：T3-04（投机采样：一次验证多个草稿 token，需要处理 KV Cache 的写入与回滚）、T0-01（LRU KV block 驱逐器：把本题的 cache 管理成块）、T0-04（left-padding 动态组批与 position ids：把位置偏移用在变长 batch 上）。
- **关联**：T3-01（把本题 `[B,H,T,past+T]` 的显式打分矩阵换成 FlashAttention 的 online softmax 分块）、T2-05（采样器消费 LM head 输出，驱动下一步 Decode）。

## 2. 数学推导

### 2.1 单步增量注意力的定义

本次调用拿到新 token $x\in\mathbb{R}^{B\times T\times D}$，历史缓存 $past\_k,past\_v\in\mathbb{R}^{B\times H_{kv}\times past\_len\times D_h}$。记 $past\_len$ 为历史长度（`None` 时为 0），总长 $L=past\_len+T$。

1. **只对新 token 做投影**：
$$
Q=XW_q^\top\in\mathbb{R}^{B\times H_q\times T\times D_h},\quad
K_{new}=XW_k^\top,\quad V_{new}=XW_v^\top\in\mathbb{R}^{B\times H_{kv}\times T\times D_h}.
$$
2. **只对新 K 施加 RoPE**，绝对位置为 $past\_len, past\_len+1,\dots,past\_len+T-1$：
$$
K_{new}^{\text{rot}}=\operatorname{RoPE}(K_{new},\,past\_len).
$$
3. **拼接**（沿序列维 `dim=2`）：
$$
K_{all}=\operatorname{cat}([past\_k,K_{new}^{\text{rot}}],2)\in\mathbb{R}^{B\times H_{kv}\times L\times D_h},
\quad
V_{all}=\operatorname{cat}([past\_v,V_{new}],2).
$$
4. **GQA 头扩展**：$group=H_q/H_{kv}$，第 $h$ 个 Q 头使用第 $\lfloor h/group\rfloor$ 个 KV 头，即 `repeat_interleave(group, dim=1)`。
5. **矩形右对齐 causal mask**：本次第 $i$ 个 query 的绝对位置是 $past\_len+i$，它可以看绝对位置 $0\dots past\_len+i$ 的所有 key。打分矩阵列下标 $j$ 恰好等于 key 的绝对位置（因为 $K_{all}$ 从 0 开始存），于是
$$
A_{ij}=\mathbb{1}[\,j\le past\_len+i\,],\qquad i\in[0,T),\ j\in[0,L).
$$
矩阵形状 $[T,L]=[T,past\_len+T]$，等价于 `torch.ones(T, L).tril(diagonal=past_len)`。
6. **打分与输出**：
$$
s_{ij}=\frac{Q_{h,i}\cdot K_{g(h),j}}{\sqrt{D_h}},\qquad
p_{ij}=\frac{\exp(s_{ij})\mathbb{1}[A_{ij}]}{\sum_k \exp(s_{ik})\mathbb{1}[A_{ik}]},\qquad
O_{h,i}=\sum_j p_{ij}V_{g(h),j},
$$
再合并头、乘 $W_o^\top$ 得 `out [B, T, D]`；返回 `(out, (K_all, V_all))`。

### 2.2 三种模式如何从同一个公式退化出来

| 模式 | `past_len` | `T` | mask 形状 | 每行可见 key 数 | 说明 |
|---|---|---|---|---|---|
| 全序列 Prefill | 0 | 16 | `[16,16]` | $i+1$ | `tril(diagonal=0)` 标准下三角 |
| 逐 Token Decode | 11 | 1 | `[1,12]` | 12（全 1） | `tril(diagonal=11)` 唯一一行全是 True |
| Chunked Prefill（11+5） | 11 | 5 | `[5,16]` | 12,13,14,15,16 | 右对齐下三角，行 $i$ 允许 $j\le 11+i$ |
| 外部 cache（past=7, T=3） | 7 | 3 | `[3,10]` | 8,9,10 | 历史 K 原样保留、新 K 位置 7..9 |

这解释了为什么 mask 绝不能写成 `[T,T]`：只有 `past_len=0`（方阵就是全矩阵）或 `T=1`（1×1 方阵没有上三角）时，方阵才碰巧等于正确 mask。

### 2.3 等价性契约

题目核心契约是：

$$
\operatorname{Prefill}(x_{0:S}) \;\equiv\; \operatorname{concat}\big(\operatorname{Prefill}(x_{0:11}),\,\operatorname{Decode}(x_{11}),\dots,\operatorname{Decode}(x_{15})\big)
$$

逐位误差 $<10^{-5}$，且 cache 的每个历史前缀在后续步骤中逐位不变。

为什么必然等价？对绝对位置 $p$ 的 query：

- 它的 query 向量只依赖 $x_p$；
- 它看到的 key 集合在两种路径下都是绝对位置 $0\dots p$；
- 每个 key 的 RoPE 相位只由它的绝对位置决定，与它是在哪一次调用里计算的无关（因为每次新 K 都从正确的 `past_len` 开始编号）；
- 唯一差异是矩阵乘的分块顺序导致的浮点结合律误差（实测 `11+5` 的最大绝对差 $8.64\times10^{-7}$，`11+1×5` 为 $1.07\times10^{-6}$，远小于 $10^{-5}$）。

### 2.4 RoPE 的相位核算

题目的 `rope_fn` 是标准 1D RoPE：对最后一维 $D_h$（偶数）成对旋转，频率

$$
\theta_i=\text{base}^{-2i/D_h},\qquad i=0,1,\dots,D_h/2-1,
$$

作用在绝对位置 $p$ 上时，第 $i$ 对分量的旋转角为 $p\cdot\theta_i$。测试套件的 `_RotaryEmbedding` 用 `arange(0, head_dim, 2)/head_dim`，即 $\theta_i=10000^{-2i/D_h}$。

**手算 1：频率与周期**（$D_h=128$、base=10000）：

- 最高频：$\theta_0=10000^{0}=1$ rad/token，周期 $2\pi\approx6.28$ token；
- 最低频：$\theta_{63}=10000^{-126/128}=10^{-3.9375}\approx1.1548\times10^{-4}$ rad/token，周期约 $54{,}410$ token；
- 位置 100 处，最高频相位为 $100$ rad $\approx15.92$ 个完整周期；最低频相位仅 $0.01155$ rad。

**手算 2：二次旋转**（$D_h=2$、base=10000，$\theta_0=1$，初始向量 $t=(1,0)$，位置 $p=1$）：

- 旋转一次：$(\cos1,\sin1)=(0.5403,\,0.8415)$；
- 再以位置 1 旋转一次：变成 $(\cos2,\sin2)=(-0.4161,\,0.9093)$。

也就是说“对已旋转的 K 再旋转一次”等价于把相位从 $p\theta$ 变成 $2p\theta$。高频通道先乱（周期只有几个 token），低频通道在 100 步内只偏 0.01 rad、几乎看不出来——这解释了为什么位置编码错误往往表现为“生成质量慢慢漂移、复读、答非所问”，而不是立刻崩掉。

### 2.5 Prefill 与 Decode 的 Roofline 核算

先纠正一个常见核算口径：FP16 权重每个参数 2 Byte，每 token 每个参数贡献 2 FLOPs（乘加各算 1 次），因此**单 token 的线性层算术强度是 $2/2=1$ FLOP/Byte**；一次处理 $S$ 个 token 时，同一份权重被复用 $S$ 次，算术强度约 $S$ FLOP/Byte。

以 7B 模型（约 $6.7\times10^9$ 参数，FP16 权重约 14 GB，$L=32$、$D=4096$）、H100 SXM（FP16 约 1000 TFLOPS、HBM 3.35 TB/s、脊点约 300 FLOP/Byte）为例：

- **Prefill $S=2048$**：FLOPs $\approx2\times \text{params}\times S=2\times7\times10^9\times2048\approx2.87\times10^{13}$，算力时间 $2.87\times10^{13}/10^{15}\approx28.7$ ms；权重读取 $14\text{ GB}/3.35\text{ TB/s}\approx4.2$ ms。算力时间远大于带宽时间 → **Compute-bound**，算术强度约 2048 FLOP/Byte，远高于脊点。
- **Decode $T=1$**：FLOPs $\approx2\times7\times10^9=1.4\times10^{10}$，算力时间 $0.014$ ms；权重读取仍为 4.2 ms。算术强度约 1 FLOP/Byte，远低于脊点 → **Memory-bound**，算力利用率仅约 $0.014/4.2\approx0.33\%$，GPU 主要在等权重。

工程结论：Prefill 越大越划算、Decode 极度浪费算力；用 continuous batching 与 chunked prefill 把两者混批，才能同时填满算力与带宽；Decode 侧所有优化都围绕“少读字节”（GQA/MQA 缩小 KV Cache、FP8/INT4 量化权重、投机解码一次读权重产多个 token）。

## 3. 维度推演

### 3.1 输入输出契约（与 `meta.yaml` 的 `io_contract` 一致）

| 名称 | shape | dtype | 约束 |
|---|---|---|---|
| `q_proj` / `o_proj` | `nn.Linear`：`[H_q·D_h, D]` 与 `[D, H_q·D_h]`，`bias=False` | 与 `x` 一致 | `H_q` 由 `q_proj` 输出维 / `D_h` 推出 |
| `k_proj` / `v_proj` | `nn.Linear`：`[H_kv·D_h, D]`，`bias=False` | 与 `x` 一致 | `H_kv` 由 `k_proj` 输出维 / `D_h` 推出 |
| `x` | `[B, T, D]`，`T` 是本次新 token 数 | float32 / float16 / bfloat16 | 必须支持非连续（transpose 后）；`T=1` 即逐 Token Decode |
| `past_kv` | `Optional[(past_k, past_v)]`，各 `[B, H_kv, past_len, D_h]` | 与 `x` 相同 | `None`=首次 Prefill；`past_k` 是已旋转 K，禁止再旋转 |
| `rope_fn` | 可调用对象 `rope_fn(t, position_offset)`；`t: [B,H,T,D_h]` | — | 必须暴露 `.head_dim` 属性；只对新 K 调用 |
| 输出 `out` | `[B, T, D]` | 与 `x.dtype` 严格一致 | — |
| 输出 `(k_cache, v_cache)` | `[B, H_kv, past_len+T, D_h]` | 与 `x.dtype` 严格一致 | `k_cache` 存已旋转 K；历史前缀逐位保留 |

`D_h` 来自 `rope_fn.head_dim`，参考实现额外校验它是正偶数（RoPE 成对旋转）；`q_dim % D_h == 0`、`kv_dim % D_h == 0`、`H_q % H_kv == 0`；`o_proj` 必须把 `H_q·D_h` 映射回 `D`。

### 3.2 常规 shape：`normal_full_prefill`（`B=2, T=16, D=64, H_q=4, H_kv=2, D_h=16`）

`q_proj` 为 `64→64`，`k_proj`/`v_proj` 为 `64→32`（`kv_dim=2×16=32`），`o_proj` 为 `64→64`，`group=2`：

| 步骤 | 表达式 | shape |
|---|---|---|
| Q 投影 + 分头 | `q_proj(x)` → `reshape(2,16,4,16).transpose(1,2).contiguous()` | `[2, 4, 16, 16]` |
| K/V 投影 + 分头 | `k_proj(x)` → `[2,2,16,16]` | `[2, 2, 16, 16]` |
| `past_len` | `past_kv is None` → 0 | 标量 |
| RoPE | `rope_fn(k_new, 0)` | `[2, 2, 16, 16]` |
| 拼接 | `k_all = k_new`（无 cat） | `[2, 2, 16, 16]` |
| GQA 扩展 | `repeat_interleave(2, dim=1)` | `[2, 4, 16, 16]` |
| 打分 | `q32 @ k_rep32.transpose(-1,-2) * (16**-0.5)` | `[2, 4, 16, 16]` |
| causal | `ones(16,16).tril(diagonal=0)` | `[16, 16]` |
| 输出 | `probs @ v_rep` → `transpose(1,2).contiguous().reshape(2,16,64)` → `o_proj` | `[2, 16, 64]` |
| 新 cache | `(k_all, v_all)` | 各 `[2, 2, 16, 16]` |

### 3.3 Chunked Prefill：`prime_chunked_prefill`（`B=1, D=48, H_q=4, H_kv=2, D_h=12, chunks=(11,5)`）

第二段调用时 `past_len=11, T=5, total=16`：

| 张量 | shape | 说明 |
|---|---|---|
| `q` | `[1, 4, 5, 12]` | 只有 5 个新 token |
| `k_new` | `[1, 2, 5, 12]` | RoPE 位置 11..15 |
| `k_all` | `[1, 2, 16, 12]` | 前 11 个来自 cache，后 5 个新 K |
| `k_rep` | `[1, 4, 16, 12]` | `group=2` |
| `scores` | `[1, 4, 5, 16]` | 矩形，不是方阵 |
| `causal` | `[5, 16]` | `tril(diagonal=11)`，行可见数 12,13,14,15,16 |
| `out` | `[1, 5, 48]` | 本次 5 个新 token 的输出 |
| `k_cache` / `v_cache` | `[1, 2, 16, 12]` | 追加写后总长 16 |

### 3.4 退化与外部 cache

- **`degenerate_incremental_decode`**：`chunks=(11,1,1,1,1,1)`。第 1 次 `past=0,T=11`；之后每次 `T=1`，`past_len` 依次为 11,12,13,14,15。某一步 `T=1` 时：`scores [2,4,1,12]`、`causal [1,12]`（全 True）、`out [2,1,64]`、cache `[2,2,12,16]`。由于 softmax 行只有 12 个元素且全可见，输出是所有历史+当前 value 的加权和。
- **`degenerate_external_cache`**：`past_kv` 由测试直接喂入随机张量 `[2,2,7,16]`（不再由本模块生成），`chunks=(3,)`。`past_len=7`，新 K 的 RoPE 位置是 7,8,9；`scores [2,4,3,10]`；`causal [3,10]=tril(diagonal=7)`。`post_check` 用 `torch.equal(k_cache[..., :7, :], past_k)` 验证历史前缀逐位不变。
- **`noncontiguous_streaming`**：`x` 是 `randn((2,64,16)).transpose(1,2)` 的非连续视图，`chunks=(6,5,5)`。每段切片 `x[:, offset:offset+length]` 仍是逻辑 `[B,T,D]` 的非连续视图；`nn.Linear`、`reshape`、`cat` 都不要求连续。
- **`S=1` 单步 Decode**：mask 退化为全 1 行；GQA 扩展、RoPE 位置偏移、cache 追加都要照常执行；`scores` 的 softmax 不是单元素（有 `past_len+1` 列），所以与 T1-03 的“S=1 输出等于 value 路径”不同，这里输出依赖全部历史。

### 3.5 关键布局：为什么 `cat` 在 `dim=2`

KV Cache 的四个维度是 `[B, H_kv, S, D_h]`：`dim=0` 是 batch、`dim=1` 是头、`dim=2` 是序列、`dim=3` 是头内维度。追加 token 要沿序列维拼接，因此是 `torch.cat([past_k, k_new], dim=2)`。若误写 `dim=-1`，会在头内维度拼接，`past_len` 与 `D_h` 一起翻倍，形状校验或后续矩阵乘立刻报错（属于“会崩”的错误，不是静默 bug）。`torch.cat` 会分配新张量，因此返回的 `k_all` 前缀天然与 `past_k` 逐位相同，不会修改调用方的 cache。

### 3.6 非连续与 `contiguous`

- `x` 非连续时，`q_proj(x)` 正常；`_split_heads` 里 `reshape` 在必要时复制，再 `transpose(1,2).contiguous()`。
- `cat` 的输出是连续的 `[B,H_kv,total,D_h]`；`repeat_interleave` 输出连续。
- 输出合并头：`out.transpose(1, 2).contiguous().reshape(batch, cur_len, hidden)`，与 T1-03 一致。
- `past_kv` 在正常调用中来自上一次返回的 cache（连续）；测试里喂的随机 `past_k/past_v` 也是连续张量。

## 4. 参考实现逐段精讲

### 4.1 参数探测与校验

```python
def _out_features(proj) -> int:
    value = getattr(proj, "out_features", None)
    if value is not None:
        return int(value)
    weight = getattr(proj, "weight", None)
    if weight is None:
        raise TypeError(...)
    return int(weight.shape[0])
```

`_out_features` / `_in_features` 兼容两种投影：标准 `nn.Linear`（有 `out_features`）与只暴露 `weight` 的自定义投影。随后从 `rope_fn.head_dim` 取 $D_h$，校验其为正偶数，推算 `H_q = q_dim // D_h`、`H_kv = kv_dim // D_h`，并校验整除关系、投影输入输出维度与 `o_proj` 的形状。这些校验不是装饰：当 `past_k` 的头数或头内维度与 `rope_fn.head_dim` 不匹配时，若不提前拦截，错误会在 `cat` 或 `repeat_interleave` 处变成难以定位的形状异常。

### 4.2 只对新 token 做投影与分头

```python
q = _split_heads(q_proj(x), num_q_heads, head_dim)
k_new = _split_heads(k_proj(x), num_kv_heads, head_dim)
v_new = _split_heads(v_proj(x), num_kv_heads, head_dim)
past_len = 0 if past_kv is None else int(past_kv[0].shape[-2])
```

`past_len` 直接读 `past_k.shape[-2]`——cache 的序列维在 `dim=-2`（即 `[B,H_kv,past_len,D_h]` 的 `dim=2`）。这里只对新 token 做 Q/K/V 投影，历史 K/V 直接来自 cache；**绝不能为了省事把历史 token 重新投影一遍**（那会违背 KV Cache 的 O(1) 追加语义，也会重新引入位置错误）。

### 4.3 RoPE 只作用在新 K 上，位置从 `past_len` 开始

```python
# past_k 里的 K 已经旋转过，禁止再次旋转；这里只旋转 k_new。
k_new = rope_fn(k_new, past_len)
```

这是全题最容易被写错、也最隐蔽的一行。`past_k` 中每个 token 的 K 在它被写入 cache 的那次调用里、以它当时的绝对位置旋转过一次；本次只需要把新 token 以绝对位置 `past_len .. past_len+T-1` 旋转。参考实现把 `rope_fn` 放在 `cat` **之前**，从结构上杜绝了“对拼接后的整段重新旋转”的可能。

### 4.4 拼接与形状校验

```python
if past_kv is None:
    k_all, v_all = k_new, v_new
else:
    past_k, past_v = past_kv
    if tuple(past_k.shape) != tuple(past_v.shape):
        raise ValueError(...)
    if int(past_k.shape[1]) != num_kv_heads or int(past_k.shape[-1]) != head_dim:
        raise ValueError(...)
    k_all = torch.cat([past_k, k_new], dim=2)
    v_all = torch.cat([past_v, v_new], dim=2)
```

校验 `past_k` 与 `past_v` 形状一致，且头数/头内维度与当前配置匹配；batch 维没有显式校验（若 `past_k` 的 batch 与 `x` 不同，`cat` 会报错）。`torch.cat` 在 `dim=2`（序列维）拼接，且返回新张量，不修改输入 cache。

### 4.5 GQA + 矩形右对齐 mask + 打分

```python
k_rep = k_all.repeat_interleave(group, dim=1)
v_rep = v_all.repeat_interleave(group, dim=1)
scores = (q.to(torch.float32) @ k_rep.to(torch.float32).transpose(-1, -2)) * (head_dim ** -0.5)
causal = torch.ones(cur_len, total_len, dtype=torch.bool, device=x.device).tril(diagonal=past_len)
scores = scores.masked_fill(~causal, float("-inf"))
```

- `group = H_q // H_kv`；`repeat_interleave` 的连续分组语义与 T1-03 完全一致。
- 打分在 float32 中做；`transpose(-1,-2)` 只交换最后两维（`D_h` 与 `total`），得到 `[B,H_q,D_h,total]`。
- `torch.ones(cur_len, total_len).tril(diagonal=past_len)`：第 $i$ 行保留列 $0\dots i+past\_len$，正好是“绝对位置 $\le past\_len+i$”。注意 `diagonal` 是相对**矩阵左上角**的偏移量，这里传 `past_len` 而不是 `cur_len-1` 或 `total_len-1`。
- 没有 padding mask：本题的 KV cache 语义里所有历史与当前 token 都有效；padding 的处理留给 T0-04 的组批与 position ids（真实系统里通常传 `attention_mask` 或提前把 padding 排除出 batch）。

### 4.6 softmax、输出与返回 cache

```python
probs = torch.softmax(scores, dim=-1).to(v_rep.dtype)
out = probs @ v_rep
out = out.transpose(1, 2).contiguous().reshape(batch, cur_len, hidden)
out = o_proj(out)
return out, (k_all, v_all)
```

softmax 在 float32 中算完再 cast 回 `v_rep.dtype`；输出 dtype 跟 `x` 一致；cache 返回的是 `k_all, v_all`（已含新 token、K 已旋转）；`k_all` 与 `v_all` 是 `cat` 或新投影的结果，连续且 dtype 与 `x` 一致。

### 4.7 不变量与检查点

1. **全序列等价**：`full = invoke(x, None)` 与分块 `streamed = concat(invoke(x[:, :11], None), invoke(..., cache), ...)` 的最大绝对差必须 $\le10^{-5}$（实测 $8.6\times10^{-7}$ / $1.1\times10^{-6}$）。
2. **cache 前缀不变**：每一步的 `k_cache[..., :old_len, :]` 与上一步 `k_cache` 用 `torch.equal` 逐位相等（差值必须严格为 0.0）；`v_cache` 同理。
3. **mask 行可见性**：`past_len=11, T=5` 时 5 行可见 key 数依次为 12,13,14,15,16；`T=1` 时该行全为 True。
4. **RoPE 位置**：`T=1, past_len=p` 时新 K 的相位是 $p\theta$；若 cache 已有 `p` 个 token，则 `k_cache[p]` 必须等于对原始 `k_p` 在位置 $p$ 旋转一次的结果。
5. **dtype 契约**：`out`、`k_cache`、`v_cache` 的 dtype 与 `x.dtype` 相同；`probs` 在 softmax 后还原为 `v_rep.dtype`。
6. **GQA 分组**：`H_q=4,H_kv=2` 时 Q 头映射为 `[kv0,kv0,kv1,kv1]`。

> 说明：`meta.yaml` 把本题标为 `requires_grad: false`，但 `test_suite.py` 的 `normal_full_prefill` 标了 `requires_grad=True`，并包含 `test_gradients_flow_through_prefill`（对输出与 `k_cache` 求平方和反向）。参考实现全程使用可微算子（`cat`、`softmax`、`matmul`、`o_proj`），因此梯度能正常回传到 `x`、四个投影与 rope 参数（测试里的 `inv_freq` 是 buffer，不参与反传）。

## 5. 静默 Bug 复盘

### 5.1 变体 1：对已旋转的 `past_k` 在拼接后又重复施加 RoPE

- **注入的根因**：`buggy_1.py` 先把 cache 与新 K 拼好，再对整段调用 `rope_fn(..., 0)`：
```python
k_all = rope_fn(torch.cat([past_k, k_new], dim=2), 0)
```
  历史 K 被以位置 $0\dots past\_len-1$ 再旋转一次（相位从 $p\theta$ 变成 $2p\theta$）；而新 K 处在拼接后的第 $past\_len\dots past\_len+T-1$ 位，位置反而恰好正确。
- **为什么静默**：`past_kv=None` 时，`cat([past_k, k_new])` 不存在，`rope_fn(k_new, 0)` 与参考实现完全相同，所以**一次性完整 Prefill 逐位一致（最大差 0.0）**；形状、dtype、mask 全部合法。只有进入增量 Decode / Chunked Prefill / 外部 cache 时，历史 K 被二次旋转，输出从第二个 chunk 开始漂移。实测同初始化下：`full` 差 0.0，`streamed` 差 2.027，`k_cache` 差 6.800。
- **最小修复**：把 RoPE 移到 `cat` 之前、只作用于 `k_new`，并把偏移设为 `past_len`：
```python
k_new = rope_fn(k_new, past_len)
k_all = k_new if past_kv is None else torch.cat([past_k, k_new], dim=2)
```
- **测试如何抓住**：Gate 3 在 `prime_chunked_prefill` 上 `out.streamed` 最大差 1.05186、`k_cache` 差 3.84864；`degenerate_external_cache` 的 `k_cache` 差 6.55718（同时 `post_check` 的 `torch.equal` 前缀检查直接报“past_k 被再次施加了 RoPE”）；`degenerate_incremental_decode` 的 `streamed` 差 1.77709、`k_cache` 差 5.09064；`noncontiguous_streaming` 也失败。`normal_full_prefill` 通过，体现其静默性。pytest 侧 `test_full_prefill_equals_incremental_decode`、`test_chunked_prefill_equals_full_prefill`、`test_cache_prefix_is_immutable_across_steps`、`test_external_cache_is_not_rotated_again` 都能拦。

### 5.2 变体 2：Chunked Prefill 的 causal mask 用 `[T,T]` 方阵贴在最左侧

- **注入的根因**：`buggy_2.py` 先造 `square = ones(cur_len, cur_len).tril()`，再把它覆盖到 `[cur_len, total_len]` 的最左 `cur_len` 列，其余列初始化为 `ones`（全部允许）：
```python
square = torch.ones(cur_len, cur_len, dtype=torch.bool, device=x.device).tril()
causal = torch.ones(cur_len, total_len, dtype=torch.bool, device=x.device)
causal[:, :cur_len] = square
```
- **为什么静默**：`past_len=0` 时 `total_len=cur_len`，方阵覆盖全部列，恰好正确（`normal_full_prefill` 差 0.0）；`cur_len=1` 时 1×1 方阵没有上三角，等于全 1，恰好正确（`degenerate_incremental_decode` 差 $1.07\times10^{-6}$，通过）。只有 `past_len>0` 且 `cur_len>1` 的 Chunked Prefill 才暴露。
- **最小修复**：直接按绝对位置构造矩形右对齐下三角：
```python
causal = torch.ones(cur_len, total_len, dtype=torch.bool, device=x.device).tril(diagonal=past_len)
```
- **测试如何抓住**：Gate 3 在 `prime_chunked_prefill` 上 `out.streamed` 最大差 0.809436；`degenerate_external_cache` 差 2.36838；`noncontiguous_streaming` 差 3.11607；`normal_full_prefill` 与 `degenerate_incremental_decode` 通过。pytest 的 `test_chunked_prefill_equals_full_prefill`（11+5）与 `post_check` 的“全序列 vs 分块流式 ≤1e-5”断言同样命中。

### 5.3 11+5 的 mask 对照与“最后一行为何总是对的”

`past_len=11, T=5, total=16` 时：

| 行 $i$ | 正确 mask 允许列 | 错误 mask 允许列 | 错误行为 |
|---|---|---|---|
| 0 | 0..11 | 0, 5..15 | 漏历史 1..4；偷看新 token 1..4 |
| 1 | 0..12 | 0..1, 5..15 | 漏历史 2..4；偷看新 token 2..4 |
| 2 | 0..13 | 0..2, 5..15 | 漏历史 3..4；偷看新 token 3..4 |
| 3 | 0..14 | 0..3, 5..15 | 漏历史 4；偷看新 token 4 |
| 4 | 0..15 | 0..4, 5..15（全 1） | 与正确 mask 相同，输出正确 |

实测 `buggy_2` 在 11+5 上逐位置最大差为 `[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2.1108, 2.1591, 1.2310, 0.5919, 0.0]`：前 11 个位置来自第一段 Prefill，全对；位置 11..14 错；位置 15 因为是 chunk 的最后一行、其错误 mask 恰好等于正确 mask，所以也对。

> **meta 勘误（重要）**：`meta.yaml` 的 `defense_qa` 第 2 题把该 bug 解释成“错误方阵只覆盖 512 个 key、漏掉 1536 个历史 key、平均只看到 40% 上下文”。这与 `buggy_2.py` 的实际代码不符：它把 `causal` 初始化为全 `True`，只覆盖最左 `cur_len` 列，因此右侧所有列（包括 `cur_len` 之后的历史 key 与当前 chunk 的未来 key）**全部可见**。以 `past_len=2048, cur_len=512` 为例：正确行可见 $2049+i$ 个 key；错误行可见 $(i+1)+(2560-512)=2049+i$ 个，**数量完全相同**；但错误行漏掉了历史 key 的 $[i+1,511]$（平均 255.5 个），同时看到了当前 chunk 的未来 key $[i+1,511]$（平均 255.5 个，占平均可见 2304.5 个 key 的约 11.1%）。也就是说真正的危害是**同 chunk 内的因果泄漏 + 丢失 chunk 边界附近的历史**，而不是“丢掉 60% 上下文”。`silent_bugs` 段落自己的描述（“漏看一部分历史 key，同时能偷看同 chunk 内未来 token”）才是准确的。

### 5.4 Bug 复盘总表

| 变体 | 根因 | 触发条件 | 被哪个 case 抓到（Gate 3 数值） | 修复方式 |
|---|---|---|---|---|
| `buggy_1.py` | 先 `cat` 再对整段 `rope_fn(...,0)`，历史 K 被二次旋转 | `past_len>0` 的任意调用；`past_kv=None` 时不可见 | `prime_chunked_prefill`（streamed 1.05186 / k_cache 3.84864）、`degenerate_external_cache`、`degenerate_incremental_decode`、`noncontiguous_streaming`；`normal_full_prefill` 通过 | 只对 `k_new` 调 `rope_fn(k_new, past_len)`，再 `cat` |
| `buggy_2.py` | causal 用 `[T,T]` 方阵左对齐覆盖，右侧全放行 | `past_len>0` 且 `T>1`；`past_len=0` 或 `T=1` 时不可见 | `prime_chunked_prefill`（streamed 0.809436）、`degenerate_external_cache`（2.36838）、`noncontiguous_streaming`（3.11607）；`normal_full_prefill` 与 `degenerate_incremental_decode` 通过 | 改为 `ones(T, total).tril(diagonal=past_len)` |

## 6. 面试防伪追问

### 追问 1：为什么 Prefill 通常是 Compute-bound，而逐 Token Decode 是极度 Memory-bound？

**标准回答**：Prefill 一次算 $S$ 个 token，同一份权重被复用 $S$ 次，算术强度约 $S$ FLOP/Byte（FP16：每参数 2 FLOPs、2 Byte，单 token 为 1 FLOP/Byte，$S$ 个 token 为 $S$ FLOP/Byte）。$S=2048$ 时约 2048 FLOP/Byte，远高于 H100 约 300 FLOP/Byte 的脊点，因此瓶颈是 tensor core 算力。Decode 每步只算 1 个 token，算术强度约 1 FLOP/Byte，远低于脊点，瓶颈是读权重与 KV Cache 的 HBM 带宽。

**数字核算**（7B，FP16 权重 14 GB；H100：1000 TFLOPS、3.35 TB/s）：

- Prefill $S=2048$：FLOPs $=2\times7\times10^9\times2048=2.87\times10^{13}$ → 算力时间 $28.7$ ms；权重读取 $14\text{ GB}/3.35\text{ TB/s}=4.2$ ms；算力时间是带宽时间的 6.8 倍 → Compute-bound。
- Decode $T=1$：FLOPs $=1.4\times10^{10}$ → 算力时间 $0.014$ ms；权重读取仍是 4.2 ms；带宽时间是算力时间的约 300 倍 → 极度 Memory-bound，实测每 token 约 4~6 ms，与理论下限 4.2 ms 基本吻合，算力利用率约 0.33%。

工程结论：用 continuous batching 把多个请求的 Decode 拼批、用 chunked prefill 把长 Prefill 切块与 Decode 混跑，才能同时利用算力与带宽；Decode 侧优化围绕“少读字节”：GQA/MQA、FP8/INT4 权重、投机解码。

### 追问 2：Chunked Prefill 的 causal mask 为什么必须是矩形 `[T, past_len+T]` 的右对齐下三角？写错成方阵会怎样？

**标准回答**：本次第 $i$ 个 query 的绝对位置是 $past\_len+i$，它能看所有绝对位置 $\le past\_len+i$ 的 key，即全部 $past\_len$ 个历史 key 加本 chunk 内下标 $0\dots i$ 的新 key。所以允许矩阵是 $A_{ij}=\mathbb{1}[j\le past\_len+i]$，形状 $[T,past\_len+T]$。$past\_len=0$ 时退化为标准下三角；$T=1$ 时退化为全 1 行。

若错写成 `[T,T]` 方阵贴左侧，并按 `buggy_2` 的写法让右侧列保持全 1：$past\_len=2048,T=512$ 时，第 $i$ 行仍看到 $2049+i$ 个 key（与正确相同），但其中漏掉历史 key $i+1\dots511$（平均 255.5 个），同时看到当前 chunk 的未来 key $i+1\dots511$（平均 255.5 个，约 11.1% 的可见 key 是未来 token）。这既是因果泄漏（训练与推理不一致，生成时未来 token 不可得），也丢掉了 chunk 边界前的历史信息。对 11+5 的具体影响是位置 11..14 错误、位置 15 碰巧正确。

### 追问 3：增量 Decode 时 RoPE 的 `position_offset` 为什么必须从 `past_len` 开始？每步都从 0 编号或对历史 K 再旋转会怎样？

**标准回答**：RoPE 是绝对位置编码，同一对 query/key 的注意力分数只依赖相对相位差 $(p_q-p_k)\theta$。Decode 第 $t$ 步时，当前 query 的绝对位置是 $t$，而 cache 里的 K 保存的是它们各自历史位置 $0\dots t-1$ 的相位。若新 query 从 0 编号，它与历史 key 的相位差会变成 $(0-k)\theta$ 而不是 $(t-k)\theta$，相对位置被整体平移 $t$；若对历史 K 再旋转一次，历史相位变成 $2k\theta$。两种错误都不报错，只是生成质量随时间漂移（复读、答非所问、突然崩溃）。

**数字核算**（$D_h=128$、base=10000）：最高频 $\theta_0=1$ rad/token，第 $t=100$ 步正确相位差 $100$ rad $\approx15.92$ 个周期；从 0 编号则变成 0 rad。最低频 $\theta_{63}=10000^{-126/128}=1.1548\times10^{-4}$ rad/token，100 步只差 $0.01155$ rad。高频通道先崩、低频通道后崩，是位置偏移错误最典型的指纹。因此 Decode 每一步都必须把绝对位置显式传进 RoPE（vLLM 里就是 `slot_mapping` + 每条序列的 `seq_len`）。

**小例子**：$D_h=2$、$\theta_0=1$，$t=(1,0)$ 在位置 1 旋转一次得 $(0.5403,0.8415)$，再按位置 1 旋转一次得 $(-0.4161,0.9093)=(\cos2,\sin2)$，相位从 1 变成 2。

### 追问 4（meta 之外）：既然每步 Decode 都要 `cat([past_k, k_new])`，长上下文下这次拷贝有多大代价？PagedAttention 怎么解决？

**标准回答**：`cat` 会分配并复制整个新 cache，即每步复制 $O(S)$ 的 KV。以 7B、$L=32$、$H_{kv}=4$、$D_h=128$、FP16、$S=8192$ 计，KV Cache 为 512 MiB；每步 Decode 把它整份读+写一次约 1 GiB 流量，在 3.35 TB/s 上约 0.3 ms，相对“读 14 GB 权重”的 4.2 ms 约占 7%；当 $S$ 更大、并发更高时，这份拷贝还会放大成带宽与延迟的主要来源。PagedAttention 把 KV 切成固定大小 block（如每块 16 token），用 block table 做逻辑序列到物理块的映射：追加一个 token 只需写入当前块的对应 slot（必要时分配新块），**不需要复制历史**；同时不同序列可以共享前缀块（配合前缀缓存），并消除“按最大长度预留连续显存”的碎片。代价是 attention kernel 要按 block table 做 gather，比连续张量多一层间接寻址。

## 7. 常见误区与边界清单

1. **全序列与分块不等价（11+5 契约）**。错误现象：一次性 Prefill 正确，但先跑 11 再跑 5 步 Decode 时输出漂移。根因通常是 RoPE 位置、对 past 的二次旋转、或 mask 左对齐。正确做法：三种模式共用同一路径，只让 `past_len` 决定 RoPE 偏移与 mask 对角线；测试 `test_full_prefill_equals_incremental_decode` 用 1e-5 容差核对。
2. **Chunked Prefill 的 mask 用 `[T,T]` 方阵**。错误现象：`past_len=0` 或 `T=1` 时正确，只有 `past_len>0` 且 `T>1` 时数值错。正确写法：`tril(diagonal=past_len)`，形状 `[T,past_len+T]`；行 $i$ 可见 `past_len+i+1` 个 key。注意“最后一行永远正确”（它的 mask 在全 1 与右对齐下三角下恰好相同），不要因为最后一行对就误判整段正确。
3. **RoPE 位置从 0 重新数**。错误现象：单次 Prefill 完全正确；进入 Decode 后靠前 token 的相位错、生成质量快速劣化。正确写法：`rope_fn(k_new, past_len)`；位置 = `past_len + arange(T)`。测试 `_RotaryEmbedding` 的 `forward(t, position_offset)` 就是这个契约。
4. **对 `past_k` 再次施加 RoPE**。错误现象：首帧正确，历史 K 相位变成 2 倍；外部传入的 cache 前缀被改写。正确写法：只旋转 `k_new`，拼接后不再进 `rope_fn`；cache 前缀必须逐位保留（`torch.equal` 检查）。
5. **S=1 单步 Decode 的 mask 写成方阵或把对角线丢了**。错误现象：`tril(ones(1,1), diagonal=-1)` 或 `triu` 把唯一位置屏蔽 → 整行 $-\infty$ → NaN。正确写法：`tril(diagonal=past_len)`；`T=1` 时形状 `[1,past_len+1]` 全为 True。另注意 S=1 的 `scores` 有 `past_len+1` 列，不能套用 T1-03 的“单元素 softmax=1”特例。
6. **非连续 `x` 输入**。错误现象：`x` 是 transpose 视图时 `.view()` 报错或布局错误。正确写法：全程用 `reshape`/`cat`/切片等自动处理 stride 的算子，输出处 `transpose(1,2).contiguous().reshape(...)`；测试 `noncontiguous_streaming` 用三段流式验证。
7. **GQA 扩展用 `repeat` 而不是 `repeat_interleave`**。错误现象：`H_q=4,H_kv=2` 时 Q 头 1 读到 kv1；`H_q==H_kv` 时完全正确。正确写法：`repeat_interleave(group, dim=1)`，$h\mapsto\lfloor h/\text{group}\rfloor$。
8. **拼接维写错**。`cat` 必须沿 `dim=2`（序列维）；写成 `dim=-1` 会把 `D_h` 拼接，形状与语义都错，通常直接报错。
9. **重新计算历史 token 的投影**。错误现象：把整段 `x` 与 `past_kv` 一起重新投影，违背 cache 的 O(1) 追加语义，还会因为位置/拼接重复导致输出错误。正确写法：只对新 token 做 Q/K/V 投影，历史 K/V 只从 cache 读。
10. **缓存张量被就地修改 / dtype 不一致**。错误现象：在 `past_k` 上原地写入新 token，破坏调用方持有的旧 cache（破坏前缀不变性、还可能触发 autograd 的 in-place 报错）；或 cache 被转成 float32 返回，dtype 契约失败。正确写法：`cat` 生成新张量；`out`、cache 的 dtype 与 `x.dtype` 一致。
11. **`rope_fn.head_dim` 缺失或为奇数**。参考实现要求 `rope_fn` 暴露 `.head_dim` 且为正偶数；若缺失直接 `AttributeError`，奇数则 `ValueError`。自己设计接口时，`head_dim` 应与 Q/K 投影的 `out_features` 推导结果一致，否则 `past_k` 的头内维会在 `cat` 处错位。

## 8. 延伸与关联

### 关联题目

- **T1-02 · 1D 文本 RoPE 与 2D 动态分辨率视觉 RoPE**：本题的 `rope_fn` 位置偏移语义来自它；先理解 RoPE 的“绝对位置 → 相位”，再看本题的 `past_len` 偏移会非常顺。
- **T1-03 · 带 Causal Mask 的 Grouped-Query Attention (GQA)**：本题是 T1-03 的增量版——GQA 分组、`repeat_interleave`、FP32 打分、右 padding 都相同，新增的是 KV Cache、RoPE 偏移与矩形 mask。
- **T0-04 · 自回归推理 Left-Padding 动态组批与 Position IDs 构造器**：真实推理里 batch 内序列长度不同，需要 left-padding 与逐样本 `position_ids`；本题是“单序列、无 padding”的简化版。
- **T0-01 · O(1) LRU Cache（模拟 Prefix KV Cache 块驱逐器）**：把本题的连续 cache 张量升级为按块管理、可驱逐/可共享的 KV Block。
- **T3-04 · 投机采样（Speculative Decoding）**：草稿模型一次生成多个 token，验证时要把多个新 token 写入 KV Cache；接受/拒绝后还可能回滚未接受部分的 cache，直接考验本题的追加写语义。
- **T3-01 · 单趟分块 Online Softmax 与 FlashAttention 在线重缩放原型**：本题显式构造 `[B,H_q,T,past+T]` 的 scores；长上下文时这是主要显存与带宽开销，FlashAttention / FlashDecoding 用 online softmax 与分块 KV 读避免物化。

### 推荐论文与源码

- **RoFormer / RoPE**：Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, 2021。
- **PagedAttention / vLLM**：Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023。
- **Orca**：Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models*, OSDI 2022（continuous batching）。
- **SARATHI**：Agrawal et al., *SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills*, 2023（chunked prefill）。
- **FlashAttention**：Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, 2022；**FlashAttention-2**：Dao, 2023。
- **SGLang / RadixAttention**：Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs*, 2023。
- **HuggingFace Transformers 源码**：`DynamicCache` / `past_key_values` 的拼接与位置更新逻辑。

### 下一题怎么学

先独立实现 `forward_with_kv_cache`，写完后用三条自检确认：`incremental` 与 `full` 的差是否在 1e-5 内；外部 cache 的前缀是否逐位未变；`11+5` 的 mask 第 0 行是否恰好允许 12 个 key。通过后再做两件事：一是用 T3-01 的 online softmax 改写打分模块，观察 `[B,H,T,past+T]` 显存如何消失；二是读 vLLM 的 PagedAttention 设计，思考 `cat` 的 O(S) 拷贝如何被 block table 的 O(1) 追加取代。

## 9. 自测题

**Q1（数值核算）** 7B 模型：$L=32$、$D=4096$、$H_q=32$、$H_{kv}=4$、FP16、上下文 $S=8192$。求单个请求的 KV Cache（MiB）；Decode 每 token 至少要从 HBM 读多少字节的权重（按 14 GB 计）？H100（3.35 TB/s）上的理论下限是多少毫秒？

**Q2（找错题）** 下面这段 Chunked Prefill 代码有两个问题，请指出并修复：

```python
k_all = rope_fn(torch.cat([past_k, k_new], dim=2), 0)
v_all = torch.cat([past_v, v_new], dim=2)
scores = (q.float() @ k_all.repeat_interleave(group, 1).float().transpose(-1, -2)) / head_dim ** 0.5
square = torch.ones(cur_len, cur_len, dtype=torch.bool, device=x.device).tril()
causal = torch.ones(cur_len, cur_len, dtype=torch.bool, device=x.device).tril()
scores = scores.masked_fill(~causal, float("-inf"))
```

**Q3（手算题）** `past_len=11, cur_len=5`。写出正确 mask 的每一行允许列区间与可见 key 数；若改用“`[5,5]` 方阵贴最左侧、其余列置 True”的错误 mask，第 0 行和第 4 行分别漏掉哪些历史 key、偷看哪些未来 key？

**Q4（设计取舍）** 为什么 cache 里存“已旋转的 K”，而不是存原始 K、在每次 attention 时再统一旋转所有历史 K？请用元素数/时间估算说明。

<details>
<summary>参考答案（先独立做完再看）</summary>

**A1**：KV Cache $=2\times32\times4\times128\times8192\times2=536{,}870{,}912$ Byte $=512$ MiB。Decode 每 token 权重读取约 14 GB $=14\times10^9$ Byte；理论下限 $=14\times10^9/(3.35\times10^{12})\approx4.18$ ms（约 4.2 ms）。对照：Decode 的 FLOPs 约 $2\times7\times10^9=1.4\times10^{10}$，在 1000 TFLOPS 下仅 0.014 ms，所以瓶颈完全在 HBM 带宽。

**A2**：两个问题。
1. `rope_fn(cat([past_k, k_new]), 0)` 把已旋转的历史 K 又旋转了一次：应改为 `k_new = rope_fn(k_new, past_len)` 之后再 `cat([past_k, k_new], dim=2)`。
2. mask 写成 `[cur_len, cur_len]` 方阵、且没有覆盖到 `past_len+cur_len` 列（原代码里 `scores` 的列数是 `past_len+cur_len`，直接 `masked_fill` 形状不匹配；即使按 buggy_2 广播成左对齐方阵，也会漏历史、偷看未来）。应改为 `causal = torch.ones(cur_len, past_len + cur_len, dtype=torch.bool, device=x.device).tril(diagonal=past_len)`。
（另：`scores` 的缩放建议写成 `* self.scale` 且保持 FP32 计算；`head_dim ** 0.5` 写在分母等价，但可读性差、且若 `head_dim` 为整数变量要注意是浮点除法。）

**A3**：正确 mask：行 $i$ 允许列 $0\dots11+i$，可见数依次为 12,13,14,15,16；形状 `[5,16]`，即 `tril(diagonal=11)`。错误 mask 行 $i$ 允许 `{0..i} ∪ {5..15}`：
- 第 0 行：允许列 `{0, 5..15}`；漏掉历史 key 1,2,3,4；偷看当前 chunk 的新 token 1,2,3,4（绝对位置 12..15）。
- 第 4 行：允许列 `{0..4} ∪ {5..15}` 即全 1，与正确 mask 的第 4 行相同；不漏历史、不偷看未来，因此该行输出碰巧正确。
一般地，行 $i$ 漏历史 key $i+1\dots4$（$4-i$ 个），偷看新 token $i+1\dots4$（$4-i$ 个）。

**A4**：若 cache 存原始 K，每次 attention 都要对全部历史 K 重新旋转，代价是 $O(S\cdot H_{kv}\cdot D_h\cdot L)$ 次旋转与读写；而存已旋转 K，每步只需旋转新 token 的 $O(T\cdot H_{kv}\cdot D_h\cdot L)$。以 $S=8192$、$H_{kv}=4$、$D_h=128$、$L=32$ 计：每步重转历史需 $8192\times4\times128\times32=134{,}217{,}728$ 个元素；只转 1 个新 token 需 $1\times4\times128\times32=16{,}384$ 个元素，前者是后者的 **8192 倍**。而且历史 K 的旋转结果在写入后不再变化，缓存“已旋转”结果是标准做法（vLLM、HF `DynamicCache` 都存 post-RoPE K）；代价是必须严格遵守“新 K 从 `past_len` 编号、历史不再旋转”的契约。

</details>
