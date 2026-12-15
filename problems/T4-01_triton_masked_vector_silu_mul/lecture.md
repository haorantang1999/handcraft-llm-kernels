# T4-01 · Triton 破冰：带边界掩码的融合 SwiGLU 激活乘法 Kernel · 教学讲义

> 难度 **Easy** · 限时 20 min · 考点：triton / elementwise / mask / memory-bound / activation · 真实场景：LLaMA/Qwen 等 SwiGLU FFN 中 `silu(gate) * up` 的融合激活。

## 0. 学习目标

学完本节，你应该能独立做到：

1. 不查文档写出一个"一维展平 + `triton.cdiv` 网格 + lane 级 mask"的 Triton kernel，并逐行解释 `program_id`、`tl.arange`、`offsets`、`mask`、`grid`、`constexpr` 的 GPU 语义。
2. 计算融合 `silu(gate) * up` 相对于两次 PyTorch elementwise kernel 的 HBM 读写账本，并解释为什么这类算子一定是 memory-bound。
3. 说清为什么元素级运算要先 `.to(tl.float32)`、为什么 BF16 会出现精度问题、为什么输出必须保持输入 dtype、为什么非连续输入要先 `.contiguous()`。
4. 看到"尾部一段输出恒为 0"时，能在 30 秒内区分"store 掩码按整块对齐截断"与"grid 用整除漏掉尾块"这两个根因，并给出修复。

## 1. 题目在考什么

### 1.1 考点定位

这是 Track 4 的"破冰题"，面试官用它判断候选人是否真的理解 Triton 的**并行执行模型**，而不是只会背 API：

- **网格与程序的映射**：一个 program（CTA/block）处理多少个元素？`grid` 怎么算？为什么必须向上取整？`pid * BLOCK_SIZE + arange(0, BLOCK_SIZE)` 每个 lane 对应哪个元素？
- **掩码语义**：`mask` 是 per-lane 的布尔谓词；`tl.load` 越界必须 `mask` + `other`；`tl.store` 越界必须 `mask`，否则会写到相邻数据或非法显存。
- **内存瓶颈意识**：elementwise 算子的算术强度只有约 1 FLOP/byte，性能完全由 HBM 流量决定；融合能把 5 次全量访存降到 3 次。
- **数值/类型细节**：SiLU 在寄存器里用 fp32 计算；BF16 只有 7 位显式尾数；输出要隐式 cast 回输入 dtype；非连续张量必须先物化。

### 1.2 与真实系统的对应

SwiGLU 是 LLaMA、Qwen、Mistral 等模型 FFN 的标准结构：输入 $x$ 同时经过 `gate_proj` 与 `up_proj`，再做

$$
\text{FFN}(x) = \big(\operatorname{SiLU}(W_{\text{gate}}x) \odot W_{\text{up}}x\big) W_{\text{down}}.
$$

- 在 **LLaMA**（Touvron 等，2023）中，FFN 使用 SwiGLU，中间维度约为 $8/3\,d$ 并对齐到 128/256 的倍数；`silu(gate) * up` 就是每个 FFN block 必经的激活乘法。
- 在 **vLLM** 里，`SiluAndMul` 是一个专门的自定义算子（CUDA kernel 实现 `act_fn(x) * y` 的融合），避免 `silu` 与 `*` 两次读写；**TensorRT-LLM** 也把 gated activation 融合进 FFN 插件；其他推理框架（SGLang、MLC、TensorRT-LLM 的 Triton 后端等）同样提供融合激活。
- **Triton** 官方教程的 "Vector Addition" 展示了 `program_id` + `arange` + `mask` 的基本范式，本题就是这个范式在 SwiGLU 上的直接应用；真实框架里的 fused activation 还会处理 bias、残差、不同激活函数（GELU/SiLU/GeGLU）和 2D/3D 布局，但一维展平 + lane mask 的核心语义与本题完全一致。

### 1.3 在 24 题体系中的位置

- **前置题**：`T1-01`（混合精度安全版 RMSNorm 与 SwiGLU 前馈网络）建立了 SwiGLU 的数学定义与"高精度计算、原 dtype 输出"的约定；本题把这套数学搬到 GPU，用 Triton 手写。
- **后续题**：`T4-02`（row-wise fused softmax）会把"一维 elementwise"升级为"行内归约"，mask 的 `other` 从 `0.0` 变成 `-inf`；`T4-03`（RMSNorm + 残差融合）会把"单输出"升级为"双输出 + 行归约"；`T4-04`（W4A16 GEMV）会把"逐元素"升级为"解包 + 点积归约"。
- **关联题**：`T4-01` 的 HBM 账本方法可直接迁移到 `T4-02`/`T4-03`；`T3-03`（W4A16 量化）与本题共同服务于端侧/推理的 memory-bound 优化。`mock_fit` 为 `["T1", "T2"]`。

## 2. 数学推导

### 2.1 SiLU / SwiGLU 的定义

SiLU（Sigmoid Linear Unit，也称 swish，$\beta=1$）定义为

$$
\operatorname{SiLU}(x) = x\cdot\sigma(x), \qquad \sigma(x)=\frac{1}{1+e^{-x}}.
$$

SwiGLU 把门控分支与上投影分支逐元素相乘：

$$
\operatorname{SwiGLU}(g,u) = \operatorname{SiLU}(g)\odot u = \frac{g}{1+e^{-g}}\odot u.
$$

参考实现用 `gate * tl.sigmoid(gate) * up`，与定义完全一致。注意这里**没有偏置、没有跨元素归约**：输出第 $i$ 个元素只依赖 `gate[i]` 和 `up[i]`。这是它可以用一维展平 + lane mask 处理的前提。

### 2.2 数值稳定性：sigmoid 的两种写法

- 推荐写法：$\sigma(x) = \frac{1}{1+e^{-x}}$。当 $x$ 很大（如 $x=1000$）时，$e^{-x}=0$，$\sigma=1$，结果稳定；当 $x$ 很小（如 $x=-1000$）时，$e^{-x}=+\infty$，$1/(1+\infty)=0$，结果稳定。`tl.sigmoid` 采用的正是这种形式（不同版本可能用 `exp`/`exp2` 或硬件近似，但语义等价）。
- 危险写法：$\sigma(x) = \frac{e^{x}}{1+e^{x}}$。当 $x=1000$ 时，$e^{x}=+\infty$，得到 $\infty/\infty=\mathrm{NaN}$；当 $x=-1000$ 时 $0/1=0$，看似正常。因此**不要自己写成 $e^x/(1+e^x)$**。
- 另一种等价形式：$\sigma(x)=\frac{1}{2}\left(1+\tanh(x/2)\right)$，数值上也稳定，但通常比 `exp` 形式多一次乘法/加法；`tl.sigmoid` 已封装好。

在本题的测试矩阵中，BF16 输入取 `scale=1e3`（`gate`、`up` 都是约 $10^3$ 量级），如果写成危险的 $e^x/(1+e^x)$ 形式，`gate=1000` 会直接得到 `NaN`，被 `post_check` 的有限性断言拦住。因此用 `tl.sigmoid` 或 $1/(1+e^{-x})$ 是正确选择。

### 2.3 手算数字例子：BF16 大激活

取 `gate = 1000`、`up = 1000`，BF16 输入（两个值在 BF16 中都是精确可表示的：$1000 = 1.953125\times 2^9$，1.953125 的小数部分正好是 7 位二进制）。

- 若在 fp32 中计算：$\sigma(1000) = 1/(1+e^{-1000}) = 1$（$e^{-1000}$ 在 fp32 中下溢为 0）；$\operatorname{SiLU}(1000)=1000$；输出 $=1000\times 1000=10^6$。
- 写回 BF16：$10^6$ 附近的 BF16 ulp 为 $2^{19-7}=2^{12}=4096$。$10^6/4096=244.140625$，ties-to-even 取 244，得到 $244\times4096=999{,}424$，误差 $-576$，相对误差 $5.76\times10^{-4}$。
- 若在 BF16 中直接做 sigmoid：$\sigma(1000)$ 在 BF16 中也能得到 1（因为 $e^{-1000}$ 下溢为 0），这个特定点看不出差别；但在 $x\sim 1$ 附近，BF16 只有 7 位显式尾数（8 位有效精度），单位舍入误差 $u=2^{-8}\approx3.9\times10^{-3}$。以 $x=1$ 为例：$\sigma(1)=0.7311$，导数 $\sigma'(1)=\sigma(1)(1-\sigma(1))=0.7311\times0.2689\approx0.1966$；输入若带 $3.9\times10^{-3}$ 的表示误差，输出绝对误差约 $0.1966\times3.9\times10^{-3}\approx7.7\times10^{-4}$，相对误差约 $1.1\times10^{-3}$；再叠加后续 BF16 舍入与 `up` 的舍入，单次算子误差在 $10^{-3}$ 量级。逐层累积后会变成可见的精度退化。

> 这里顺手纠正一个常见口误：BF16 的"单次舍入相对误差"上界是 $2^{-8}\approx3.9\times10^{-3}$（半 ulp 相对于 $[1,2)$ 区间首端），而不是 $2^{-9}\approx1.95\times10^{-3}$；$2^{-9}$ 是 $[1,2)$ 区间内相对误差的平均/某些位置的值，不是全局上界。无论取哪个数，结论都是：BF16 的精度远不如 BF16 的指数范围"看起来那么够用"，中间运算应升到 fp32。

这也解释了为什么测试 `degenerate_bf16_extreme` 的容差是 `rtol=2e-2, atol=5e-3`：输出量级 $10^6$ 时，BF16 写回的 $5.76\times10^{-4}$ 相对误差完全在 2% 容差内；但如果在中间把 `sigmoid` 写成溢出形式，会直接得到 NaN，连容差都谈不上。

### 2.4 HBM 流量与 roofline 账本

设元素总数 $N = B\cdot S\cdot D = 8192\times4096 = 33{,}554{,}432$，FP16 输入，每个元素 2 字节，则单个张量为

$$
33{,}554{,}432 \times 2\ \text{B} = 67{,}108{,}864\ \text{B} \approx 67.11\ \text{MB}.
$$

**原生 PyTorch（两次 elementwise kernel）**：

1. `tmp = F.silu(gate)`：读 `gate` 67.11 MB + 写 `tmp` 67.11 MB；
2. `out = tmp * up`：读 `tmp` 67.11 MB + 读 `up` 67.11 MB + 写 `out` 67.11 MB。

总流量 $= 5\times67.11 = 335.5$ MB；此外还多占 67.11 MB 中间张量显存，并多一次 kernel launch（约 5 μs 量级）。

**融合 Triton kernel**：读 `gate`、读 `up`、写 `out`，共

$$
3\times67.11 = 201.3\ \text{MB}.
$$

节省 $134.2$ MB（相对原生 $134.2/335.5\approx40\%$），中间结果只存在于寄存器/L1/L2，不落 HBM。在 H100（HBM3 3.35 TB/s）上：

$$
t_{\text{fused}} = \frac{201.3\ \text{MB}}{3.35\ \text{TB/s}} \approx 60.1\ \mu\text{s}, \qquad
t_{\text{naive}} = \frac{335.5\ \text{MB}}{3.35\ \text{TB/s}} \approx 100.2\ \mu\text{s}.
$$

节省约 40 μs。算子 FLOPs 约 $6N = 2.01\times10^8$ FLOP，算术强度

$$
\frac{6N}{6N\ \text{bytes}} = 1\ \text{FLOP/byte},
$$

远低于 GPU 的 compute/memory 拐点（按 H100 的 FP16 算力与 3.35 TB/s 带宽，ridge point 在几十到数百 FLOP/byte 量级；T4 系列题目统一按约 80 FLOP/byte 的量级讨论），所以这是**纯 memory-bound** 算子：HBM 流量降多少，耗时基本就降多少。

> 一个面试加分点：PyTorch 的 `torch.compile` / Inductor 也能把 elementwise 链融合掉，因此"手写 Triton 一定比 `F.silu * up` 快 40%"并不总是成立——如果编译已经融合，差距会缩小。手写 Triton 的价值在于：可控的精度策略（显式 fp32 中间量）、可预测的寄存器/occupancy、与其他逻辑（bias、残差、量化解包、采样）融合、以及避免 graph break/fallback。回答时先给流量账本，再补这句限定，会显得更专业。

### 2.5 边界掩码的手算：N=100003

取 `BLOCK_SIZE=1024`，$N=100003$。

- 网格大小：

$$
\left\lceil \frac{100003}{1024}\right\rceil = 98, \qquad
\left\lfloor \frac{100003}{1024}\right\rfloor = 97, \qquad
100003 - 97\times1024 = 100003 - 99328 = 675.
$$

- 第 0~96 个 program 覆盖 `[0, 99328)`；第 97 个 program 的 `offsets = 99328 + arange(0,1024)`，覆盖 `[99328, 100352)`。
- 其中有效 lane 是 `offsets < 100003`，即 `99328..100002` 共 **675** 个；其余 `100003..100351` 共 **349** 个 lane 越界。
- 用 `triton.cdiv(100003, 1024)=98` 启动时，98 个 program 都会被调度；第 97 个 program 用 mask 只读写 675 个有效 lane，349 个越界 lane 被 `mask=False` 保护，`tl.load` 返回 `other=0.0`，`tl.store` 不写。
- 若网格用 `100003 // 1024 = 97`，第 97 个 program 根本不存在，尾部 675 个元素保持输出初值（参考实现用 `torch.zeros_like`，所以是 0）。
- 若网格用 `cdiv` 但 `store` 的 mask 写成 `offsets < 97*1024 = 99328`，第 97 个 program 的 675 个有效 lane 全部被掩掉，尾部同样保持 0。两种 bug 的输出**黑盒表现完全相同**，但根因不同：前者没启动 block，后者启动了但不写有效 lane。

当 $N=2048$（`normal_aligned`）：`cdiv(2048,1024)=2`，`floor=2`，没有尾部；`97*1024` 式的对齐掩码也不存在，所以两种 bug 都完全不可见。这就是"静默"的来源。

## 3. 维度推演

### 3.1 输入输出契约

| 名称 | shape | dtype | 说明 |
|---|---|---|---|
| `gate` | `[B, S, D]` 或任意形状 | float32 / float16 / bfloat16 | kernel 按 `numel` 展平；支持非连续输入；元素总数可为质数 |
| `up` | 与 `gate` 完全一致 | 与 `gate` 一致 | 逐元素对齐，不做广播 |
| `out` | 与 `gate` 完全一致 | 与 `gate`/`up` 严格一致 | 数值为 `silu(gate) * up`；尾部越界元素不得被写 |

`gate.shape != up.shape` 直接报错；`dtype` 不一致时契约要求一致（参考实现没有显式检查 dtype 是否相等，但若不同，`tl.load` 的指针类型与 `out` 的写入类型会不一致或产生隐式转换，应避免传入混合 dtype）。

### 3.2 中间张量/变量 shape 推演

| 名称 | 表达式 | shape | 说明 |
|---|---|---|---|
| `gate_c` / `up_c` | `gate.contiguous()` / `up.contiguous()` | 与输入同 shape | 连续化后的视图/拷贝 |
| `out` | `torch.zeros_like(gate_c)` | 与输入同 shape | 与输入同 dtype/device |
| `n_elements` | `gate_c.numel()` | 标量 | 展平后的元素总数 $N$ |
| `grid` | `(triton.cdiv(n_elements, 1024),)` | 1D 网格，长度 1 | program 数量 |
| `pid` | `tl.program_id(0)` | 标量 | 当前 program 的下标 |
| `offsets` | `pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)` | `[BLOCK_SIZE]` | 每 lane 的全局元素下标 |
| `mask` | `offsets < n_elements` | `[BLOCK_SIZE]` bool | lane 级有效谓词 |
| `gate`（寄存器） | `tl.load(..., mask, other=0.0).to(tl.float32)` | `[BLOCK_SIZE]` | fp32 寄存器向量 |
| `up`（寄存器） | 同上 | `[BLOCK_SIZE]` | fp32 寄存器向量 |
| `activated` | `gate * tl.sigmoid(gate) * up` | `[BLOCK_SIZE]` | fp32；`tl.store` 时隐式 cast 到输出 dtype |

### 3.3 常规 shape 与质数 shape 的走查

| 用例 | 输入 shape | 元素数 $N$ | BLOCK_SIZE | grid | 尾部有效 lane | 是否触发边界 bug |
|---|---|---:|---:|---:|---:|---|
| `normal_aligned` | `(2,16,64)` | 2048 | 1024 | 2 | 无（恰好整除） | 否（两种 bug 都不可见） |
| `prime_size` | `(1,100003)` | 100003 | 1024 | 98 | 675（最后一块） | 是（前后两个 bug 都暴露） |
| `degenerate_bf16_extreme` | `(64,32)` | 2048 | 1024 | 2 | 无 | 否；但考验 BF16 数值 |
| `degenerate_zero` | `(3,7,64)` | 1344 | 1024 | 2 | 320（第二块） | 是（但全 0 输入下尾部 0 与正确值 0 相同，数值上不可见） |
| `noncontiguous_view` | `(2,16,64)` 转置视图 | 2048 | 1024 | 2 | 无 | 考验连续化 |

一个容易忽略的点：`degenerate_zero` 的元素数 1344 也不能被 1024 整除（尾部 320），但输入全 0，正确输出也全 0，与 `zeros_like` 的未写初值相同，所以它**抓不住**掩码/grid 的尾部 bug；真正能抓的是 `prime_size`。这也说明测试设计需要"非对齐 + 非零值"才能暴露尾部错误。

### 3.4 非连续输入会发生什么

`noncontiguous_view` 用 `base_gate` 形状 `(2,64,16)`，再 `transpose(1,2)` 得到 `(2,16,64)` 的视图。此时 strides 不是连续行优先的 `(1024,64,1)`，而是类似 `(1024,16,64)` 的转置布局。参考实现：

```python
gate_c = gate.contiguous()
up_c = up.contiguous()
```

`contiguous()` 会检测到非连续并**拷贝**出一份连续内存，随后 kernel 内的线性寻址 `gate_ptr + offsets` 才成立。如果不做这一步：

- 直接传非连续张量给 kernel，`gate_ptr + offsets` 仍按"连续展平"的顺序读，读到的元素与逻辑下标不一致；
- 结果 shape/dtype 全对，但数值完全错，且是静默的；
- 如果 kernel 自己用 `.view(-1)` 或 `reshape` 展平，PyTorch 对非连续张量会拷贝或报错，反而可能在 host 侧引入一次不必要的拷贝（与显式 `.contiguous()` 等价，但更不直观）。

代价：非连续输入需要额外拷贝 `gate` 与 `up`，每次拷贝约读+写 2 趟全量 HBM；对于 67 MB 张量，两个输入各多 134 MB 流量，与融合本身省的 134 MB 相抵。因此性能敏感场景要尽量保证输入连续，或改写成带 stride 的 kernel（见第 6 节追问）。本题的正确性优先：先 `.contiguous()`，再融合。

另外，`out = torch.zeros_like(gate_c)` 保证输出是连续张量，且未被写入的尾部 lane 是确定的 0；如果用 `empty_like`，尾部是未初始化内存，bug 的表现会从"稳定为 0"变成"随机垃圾"，更难调试，但测试仍会失败。参考实现刻意用 `zeros_like`，让静默 bug 的表现可复现。

## 4. 参考实现逐段精讲

### 4.1 模块导入与无卡降级

```python
try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False
```

参考实现在 import 阶段不假设有 GPU：无卡机器上 import 模块不会失败，只有真正调用 `triton_swiglu_mul` 时才由 `_require_cuda()` 抛出 `RuntimeError("requires CUDA: ...")`。这样题库可以在 CPU 机器上做静态扫描、AST 检查与契约校验（本仓库的 `SKIPPED_CUDA` 静态模式就依赖这一点），而 GPU 机器上则正常编译执行。

`_require_cuda()` 同时检查 `torch.cuda.is_available()` 与 `_HAS_TRITON`：只装了 PyTorch 没装 Triton，或者 Triton import 失败（版本/驱动不匹配），都会在这里给出明确错误，而不是在 kernel 编译阶段抛出一堆底层异常。

### 4.2 `@triton.jit` 与 `BLOCK_SIZE: tl.constexpr`

```python
@triton.jit
def _swiglu_mul_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    gate = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    activated = gate * tl.sigmoid(gate) * up
    tl.store(out_ptr + offsets, activated, mask=mask)
```

逐行解释：

- `@triton.jit`：把 Python 函数编译成 Triton IR，再下沉到 PTX/cubin。函数参数中的张量被当作指针；`n_elements` 是运行时标量；`BLOCK_SIZE: tl.constexpr` 是编译期常量，编译器会针对具体的 1024 做常量折叠与展开。
- `pid = tl.program_id(0)`：取 1D 网格中当前 program 的编号；grid 是 `(98,)` 时，`pid` 取值 `0..97`。不同 program 之间不共享数据，各自独立处理一段连续区间。
- `tl.arange(0, BLOCK_SIZE)`：生成长度为 `BLOCK_SIZE` 的整型向量 `[0, 1, ..., 1023]`。**`tl.arange` 的长度必须是 2 的幂**，所以 `BLOCK_SIZE` 取 1024，而不是任意值。
- `offsets = pid * BLOCK_SIZE + ...`：把 block 内 lane 映射到全局一维下标。`pid` 是标量，`arange` 是向量，结果是向量；Triton 的编程模型里，"向量"是分布在一个 CTA 的多个线程上的寄存器值，编译器负责把 1024 个元素切分给 warp/thread。
- `mask = offsets < n_elements`：逐 lane 比较，得到布尔向量；越界 lane 为 `False`。
- `tl.load(gate_ptr + offsets, mask=mask, other=0.0)`：对 `mask=True` 的 lane 读取 `gate_ptr[offsets]`，对 `mask=False` 的 lane 返回 `other=0.0`，**不会真正访问越界地址**。`other` 的选择在这里是安全的，因为本题没有任何跨 lane 归约；越界 lane 的计算结果最终不会被 `tl.store` 写出。如果本题像 softmax 那样做 `tl.sum` / `tl.max`，`other` 就必须是对应的归约单位元（sum 用 0，max 用 $-\infty$），否则会污染归约结果——这是 T4-02 的核心考点。
- `.to(tl.float32)`：把 fp16/bf16 输入提升到 fp32 寄存器再算。注意这里的 fp32 是"寄存器里的临时精度"，不是输出 dtype。
- `activated = gate * tl.sigmoid(gate) * up`：计算 $\operatorname{SiLU}(gate)\odot up$；乘法从左到右结合，全程 fp32。`tl.sigmoid` 是 Triton 提供的 sigmoid 原语。
- `tl.store(out_ptr + offsets, activated, mask=mask)`：只对 `mask=True` 的 lane 写入；`activated` 是 fp32，而 `out_ptr` 指向的 `out` 是输入 dtype（fp16/bf16/fp32），Triton 在 store 时做隐式 cast。因此输出 dtype 与输入一致，无需 host 侧再 `.to()`。

**`from __future__ import annotations` 的坑**：Triton 在解析 `@triton.jit` 函数签名时，需要识别 `BLOCK_SIZE: tl.constexpr` 这种注解。如果在文件顶部写了 `from __future__ import annotations`，所有注解会被推迟成字符串，Triton 可能无法识别 `tl.constexpr`，导致编译/参数绑定错误。因此本题的 `reference.py`、`starter.py`、`buggy_*.py` 都刻意**不加** `from __future__ import annotations`。这是一个真实的工程细节，很多"从其他文件复制模板"的同学会在这里踩坑。

### 4.3 Host 侧入口 `triton_swiglu_mul`

```python
_require_cuda()
if not isinstance(gate, torch.Tensor) or not isinstance(up, torch.Tensor):
    raise TypeError("gate / up 必须是 torch.Tensor")
if tuple(gate.shape) != tuple(up.shape):
    raise ValueError(...)
gate_c = gate.contiguous()
up_c = up.contiguous()
out = torch.zeros_like(gate_c)
n_elements = gate_c.numel()
if n_elements == 0:
    return out
grid = (triton.cdiv(n_elements, _BLOCK_SIZE),)
_swiglu_mul_kernel[grid](gate_c, up_c, out, n_elements, BLOCK_SIZE=_BLOCK_SIZE)
return out
```

- **类型与 shape 校验**：两个输入都必须是 Tensor 且 shape 完全一致；本题不做广播，避免"以为在算逐元素，实际在算广播"的隐式错误。
- **`.contiguous()`**：连续化，理由见 3.4；对已经连续的张量是 no-op，不会拷贝。
- **`zeros_like`**：输出与 `gate_c` 同 shape/dtype/device；零初始化让"漏写"的尾部可复现地表现为 0。
- **空张量保护**：`n_elements == 0` 时直接返回，避免 `grid=(0,)` 这种可能不被 Triton 接受的启动配置；空张量的输出就是空的 `zeros_like`。
- **`grid = (triton.cdiv(n_elements, _BLOCK_SIZE),)`**：`triton.cdiv(a, b)` 即 `(a + b - 1) // b`，向上取整；对 $N=100003$ 得到 98。必须用 `cdiv` 而不是 `//`。
- **启动语法**：`kernel[grid](args..., BLOCK_SIZE=_BLOCK_SIZE)`；`BLOCK_SIZE` 是 `tl.constexpr`，通过关键字传入，Triton 会按该常量值做特化编译。`grid` 必须是 tuple（如 `(98,)`），不能直接传 int。
- **返回 `out`**：没有额外同步或拷贝；kernel 异步提交，PyTorch 的 stream 语义保证后续使用 `out` 时数据已就绪。

### 4.4 不变量与检查点

1. **形状/dtype/device 不变量**：`out.shape == gate.shape`，`out.dtype == gate.dtype`，`out.requires_grad == False`（本题无梯度）；输出必须 finite。
2. **逐元素不变量**：对任意 $i$，`out[i] = gate[i] * sigmoid(gate[i]) * up[i]`（在 fp32 中计算，写回时按输出 dtype 舍入）；`gate/up` 为 fp16/bf16 时，与 fp32 参考的误差应在输出 dtype 的舍入范围内。
3. **尾部不变量**：`grid * BLOCK_SIZE >= N`，且最后一个 program 中有效 lane 数为 $N - (grid-1)\cdot BLOCK_SIZE \in [1, BLOCK_SIZE]$；所有有效元素都被写入，所有越界 lane 都未被读写。
4. **非连续一致性**：非连续输入的结果必须与 `.contiguous()` 后输入的结果逐元素一致。
5. **零输入不变量**：全 0 输入时 $\operatorname{SiLU}(0)=0.5$，$0\times0.5\times0=0$，输出全 0；不能因为 `sigmoid` 或 mask 的 `other` 产生非零值。
6. **无越界写**：`store` 的 mask 必须是 lane 级 `offsets < n_elements`；如果把输出写成 `aligned` 上界或去掉 mask，会漏写尾部或写坏相邻内存。

## 5. 静默 Bug 复盘

### 5.1 变体 1：`buggy_1.py` —— store 掩码按整块对齐截断

**根因**：kernel 的 load 使用了正确的 lane 掩码 `mask = offsets < n_elements`，但 store 写成：

```python
aligned = (n_elements // BLOCK_SIZE) * BLOCK_SIZE
tl.store(out_ptr + offsets, activated, mask=offsets < aligned)
```

当 $N=100003$ 时，`aligned = 97 * 1024 = 99328`；第 97 个 program 的 `offsets` 是 `99328..100351`，全部满足 `offsets >= 99328`，因此该 block 的 store 掩码**全为 False**：675 个有效元素一个都没写回，输出尾部保持 `zeros_like` 的 0。前面 0~96 个 program 的 offsets 都小于 99328，正常写入。

当 $N$ 是 `BLOCK_SIZE` 的整数倍时（如 2048），`aligned == n_elements`，两个 mask 完全等价，结果与参考逐位一致；因此常规对齐 shape 完全通过。

**为什么"静默"**：不抛异常、不越界写（store 的 mask 只是更严格）、shape/dtype/finite 全部满足；尾部 675 个 0 在打印前几个元素时完全看不出；如果没有非零的质数长度用例，测试会全绿。`degenerate_zero` 虽然也有尾部，但全 0 输入的正确输出就是 0，不会暴露。

**测试套件哪类断言能抓住它**：`prime_size`（$N=100003$，非零随机输入）前向数值与参考不一致 → Gate 3 `NUMERICAL_FAIL`。`post_check` 的 shape/dtype/finite 检查都通过，真正拦截的是候选与参考的逐元素比对。`test_suite.py` 里的纯 PyTorch oracle `_masked_block_oracle` 也在 CPU 侧复刻了"cdiv 网格 + lane mask"语义，并用 `test_tail_elements_are_covered_by_cdiv_grid` 断言尾部 675 个元素被覆盖。

**最小修复**：

```diff
- aligned = (n_elements // BLOCK_SIZE) * BLOCK_SIZE
- tl.store(out_ptr + offsets, activated, mask=offsets < aligned)
+ tl.store(out_ptr + offsets, activated, mask=mask)
```

### 5.2 变体 2：`buggy_2.py` —— grid 用整除，尾部 block 根本没启动

**根因**：kernel 与参考完全一致，问题在 host 侧：

```python
# buggy_2.py（错误）
grid = (n_elements // _BLOCK_SIZE,)
# 参考实现（正确）
grid = (triton.cdiv(n_elements, _BLOCK_SIZE),)
```

当 $N=100003$ 时，`grid = (97,)`：只启动 97 个 program，覆盖 `[0, 99328)`；尾部 675 个元素所在的第 97 号 block 从未被调度，输出保持 `zeros_like` 的 0。当 $N=2048$ 时，`2048 // 1024 = 2`，与 `cdiv` 相同，结果正确。

**为什么"静默"**：没有异常；grid 数量合法；launch 成功；输出 shape/dtype 正确；只是尾部 675 个元素没被计算。与 `buggy_1` 的黑盒现象完全相同（尾部 0），但根因不同：

| 维度 | `buggy_1` | `buggy_2` |
|---|---|---|
| 启动的 program 数 | 98（cdiv） | 97（floor） |
| 第 97 个 program | 启动了，但 store 掩码全 False | 根本没有启动 |
| 有效尾部元素（675 个） | 全部未被写 | 全部未被写 |
| 越界 lane（349 个） | 被 mask 正确保护 | 无（block 未运行） |
| $N=2048$ 时 | 正确（aligned == N） | 正确（floor == cdiv） |
| 修复 | store 用 lane mask | grid 用 `triton.cdiv` |

两者都是"最后不足一块的部分静默丢失"，如果只看输出日志或只跑对齐用例，都无法定位；必须读 host 侧 grid 计算与 kernel store mask。

**测试套件哪类断言能抓住它**：同样是 `prime_size`，Gate 3 `NUMERICAL_FAIL`；对齐用例 `normal_aligned`、`degenerate_bf16_extreme`、`noncontiguous_view` 都抓不住，`degenerate_zero` 也抓不住（正确值本来就是 0）。

### 5.3 Bug 复盘总表

| 变体 | 根因 | 触发条件 | 被哪个 case 抓到 | 修复方式 |
|---|---|---|---|---|
| `buggy_1.py` | `tl.store` 用 `aligned = floor(N/BLOCK)*BLOCK` 作为掩码上界，尾部有效 lane 被误掩 | $N$ 不是 `BLOCK_SIZE` 的整数倍（$N=100003$，尾部 675 个有效 lane） | `prime_size`（Gate 3 数值） | store 使用 lane 级 `mask = offsets < n_elements` |
| `buggy_2.py` | host 侧 grid 用 `n // BLOCK_SIZE` 而非 `triton.cdiv`，尾部 block 未启动 | $N$ 不是 `BLOCK_SIZE` 的整数倍（$N=100003$，少启动 1 个 block，漏 675 个元素） | `prime_size`（Gate 3 数值） | `grid = (triton.cdiv(n_elements, _BLOCK_SIZE),)` |

补充：`test_suite.py` 末尾的 `test_buggy_variants_are_caught_by_suite` 只在 CUDA 可用时执行；本机无 CUDA 时由 `SKIPPED_CUDA` 静态模式跳过。CPU 侧的 `_masked_block_oracle` 与 `test_tail_elements_are_covered_by_cdiv_grid` 用于离线验证公式与尾部索引逻辑，不直接执行两个 buggy 变体。

## 6. 面试防伪追问

### 追问 1（meta defense_qa）：原生 PyTorch 执行 `F.silu(gate) * up` 需要启动几个 CUDA kernel、往返读写几次 HBM？融合后省了多少带宽？

**标准回答**：原生 eager 写法是两次 elementwise kernel：① `tmp = silu(gate)`：读 `gate`、写 `tmp`；② `out = tmp * up`：读 `tmp`、读 `up`、写 `out`。合计 2 次 kernel launch、5 次全量 HBM 读写（3 读 2 写）加一次中间张量写入。融合 Triton kernel 只需 1 次 launch，读 `gate`、读 `up`、写 `out`，共 3 次全量访存；`silu` 的中间结果只存在于寄存器/L1/L2，不落 HBM。对纯 memory-bound 的 elementwise 算子，HBM 流量下降就是耗时下降。

**可核对数字**（$B\cdot S\cdot D = 33{,}554{,}432$，FP16）：

- 单张量 $= 33{,}554{,}432\times2 = 67{,}108{,}864$ B ≈ 67.11 MB；
- 原生：$5\times67.11 = 335.5$ MB；融合：$3\times67.11 = 201.3$ MB；
- 节省 $134.2$ MB，相对原生 $134.2/335.5\approx40\%$；
- H100 3.35 TB/s 下：原生 ≈ 100.2 μs，融合 ≈ 60.1 μs，节省约 40 μs；
- 另外省掉 67.11 MB 中间张量显存，以及一次 kernel launch（约 5 μs 量级）。

**追问**：H100 上 FP32 算力约 67 TFLOP/s，FP16 tensor core 算力更高，为什么不用 tensor core？——这是逐元素算子，没有矩阵乘的复用；每个元素约 6 FLOP，算术强度 1 FLOP/byte，用 CUDA core 和 SFU 就够了，tensor core 无用武之地，瓶颈在 HBM。也正因如此，优化方向是减少访存、提升 occupancy、隐藏延迟，而不是堆算力。

### 追问 2（meta defense_qa）：BF16/FP16 输入下，为什么要把 `gate/up` 先在寄存器里转成 float32 再算 sigmoid？对性能和精度分别有什么影响？

**标准回答**：FP16 的最大有限值只有 65504、最小正规数约 $6.1\times10^{-5}$；BF16 的指数范围与 FP32 相同（不易溢出），但只有 7 位显式尾数（8 位有效精度）。直接用低精度算 `exp`、除法与乘法会引入额外舍入：

- BF16 单位舍入误差 $u=2^{-8}\approx3.9\times10^{-3}$；以 $x=1$ 为例，$\sigma'(1)\approx0.1966$，输入误差 $3.9\times10^{-3}$ 带来约 $7.7\times10^{-4}$ 的 sigmoid 绝对误差（相对约 $1.1\times10^{-3}$），再叠加 `up` 和输出写回的 BF16 舍入，单次算子相对误差在 $10^{-3}\sim4\times10^{-3}$ 量级；
- FP16 的指数范围窄，`exp(-x)` 在 $|x|>11$ 附近就会上溢/下溢，直接算 `sigmoid` 更容易触发边界问题（虽然 SiLU 的 $1/(1+e^{-x})$ 形式对 $x>0$ 会把 $e^{-x}$ 下溢成 0，得到正确极限 1，但对中间精度仍不利）；
- 升到 fp32 后，中间计算的相对误差降到 $10^{-7}$ 量级，最终误差主要由**写回输入 dtype** 的舍入决定，而不是由 sigmoid 计算决定。

**性能影响**：`tl.load` 后多做一次 fp32 转换、寄存器占用略增；但 sigmoid 的 `exp` 本来就在 SFU/fp32 通路上执行，转换成本远小于一次 HBM 读取。也就是说，这个精度提升几乎是"免费"的。真正的性能风险是寄存器压力过高导致 occupancy 下降，所以 `BLOCK_SIZE` 不宜盲目调大（见追问 3）。

**可核对数字**：BF16 在 $10^6$ 附近的 ulp 是 4096；`gate=up=1000` 时输出 $10^6$，BF16 写回为 999424，误差 576，相对误差 $5.76\times10^{-4}$。测试容差 `rtol=2e-2` 对应允许误差 $2\times10^4$，因此该用例主要检验"中间计算不要溢出/不要 NaN"，而不是检验 BF16 尾数精度。若在中间用 FP16 存 $h^2$ 式的量（见 `T4-03`）则会直接溢出为 Inf，与此处 BF16 的尾数问题不同。

### 追问 3（进阶，meta 之外）：`tl.load(..., other=0.0)` 在本题是安全的，但为什么在 `T4-02` 的 softmax 里必须用 `other=-inf`？另外，如果输入是非连续张量，除了 `.contiguous()` 还有别的办法吗？

**第一部分**：关键是**越界 lane 是否参与跨 lane 归约**。

- 本题只做逐元素运算：越界 lane 的 `gate`、`up` 被 `other=0.0` 填充，算出的 `activated` 是某个值，但 `tl.store` 的 mask 把它排除了，所以它对最终输出没有任何影响。这里 `other` 取什么都不会污染结果（只要不产生 NaN/Inf 影响寄存器/异常），取 0.0 只是最自然、最省事。
- `T4-02` 的 softmax 有 `tl.max(x, axis=0)` 与 `tl.sum(numerator, axis=0)` 两个跨 lane 归约。若越界 lane 填 0.0，它会被计入 max（可能把 $\max$ 变成 0）和 sum（$e^{0-m}$ 被加到分母），整行概率都被污染；必须填 $-\infty$，因为 $-\infty$ 是 max 的单位元，且 $\exp(-\infty-m)=0$ 对 sum 无贡献。同理，如果本题哪天要加一个"所有元素求和"的归约，`other` 也必须用 0（sum 的单位元）而不是随便的值。
- 一般规则：**mask + other 的正确值 = 该 reduction 的单位元**；没有 reduction 时，`other` 只需保证运算不产生 NaN/异常。

**第二部分**：`.contiguous()` 是最简单、最通用的办法，但它会引入一次额外拷贝（读+写 2 趟）。替代方案是**在 kernel 内按 stride 寻址**：对于高维张量，传 `strides` 参数，用 `row * stride0 + col * stride1 + ...` 计算指针；对 1D 展平的非连续张量，无法用单一线性式表达，需要按逻辑维度展开。Triton 支持这种写法（例如 `offs_m[:, None] * stride_m + offs_n[None, :] * stride_n`），可以把 transpose/切片融合进访存，避免额外拷贝。代价是 kernel 变复杂、边界与对齐更难处理、非连续访存的合并（coalescing）可能变差；在逐元素场景，`.contiguous()` 的 2 趟拷贝（约 40 μs 量级）与省下的 134 MB（40 μs）差不多，所以真实框架通常会在上游保证连续（例如在进入激活前把 gate/up 布局调整为连续），或者把激活融合进前一个 GEMM 的 epilogue。工程上要根据 profile 决定。

## 7. 常见误区与边界清单

1. **grid 用整除而不是向上取整**：错误 `grid = (N // BLOCK,)`；正确 `triton.cdiv(N, BLOCK)`。$N=100003$ 时尾部 675 个元素所在的 block 不会被调度；$N$ 为 `BLOCK` 整数倍时（2048）完全不可见（`buggy_2`）。
2. **load/store 掩码**：错误是 store 用对齐上界 `aligned = floor(N/BLOCK)*BLOCK`，或干脆不带 mask；正确是 load 与 store 都使用 lane 级 `mask = offsets < n_elements`。前者让尾部有效 lane 不写回（`buggy_1`），后者可能越界读写；对齐形状下两个 bug 都不可见。
3. **`other` 的语义**：本题无跨 lane 归约、越界 lane 不写出，`other=0.0` 安全；但任何含 `tl.sum` / `tl.max` 的 kernel，`other` 必须是归约单位元（sum→0、max→$-\infty$），否则会污染整块/整行结果（`T4-02` 的 `other=-inf`）。
4. **SiLU 写法与混合精度**：`tl.exp(x)/(1+tl.exp(x))` 在 $x$ 大时得到 $\infty/\infty=\mathrm{NaN}$；应使用 `tl.sigmoid(x)` 或 $1/(1+e^{-x})$ 形式。load 后必须 `.to(tl.float32)`：BF16 只有 7 位显式尾数（单位舍入约 $3.9\times10^{-3}$），FP16 指数范围窄；`F.silu` 被禁止，必须手写。
5. **输出 dtype/device**：用 `zeros_like` / `empty_like` 建同 shape/dtype/device 输出，`tl.store` 隐式 cast；不要返回 fp32 或 host 侧 `.float()`。本题用 `zeros_like`，让"未写回"的尾部可复现地表现为 0。
6. **非连续输入与输入契约**：transpose/切片视图必须先 `.contiguous()`，否则线性寻址会读错；`gate` 与 `up` 的 shape 必须完全一致（不允许广播），dtype 也应一致；对非连续张量 `.view()` 可能报错，`.reshape` 可能拷贝。
7. **`tl.arange` 与空张量**：`tl.arange(0, BLOCK_SIZE)` 要求长度为 2 的幂；$N=0$ 时提前返回空输出，避免 `grid=(0,)`。$N=2048$ 时 `cdiv` 与整除相等，不能拿它验证边界逻辑。
8. **`from __future__ import annotations`**：延迟注解会让 Triton 无法识别 `BLOCK_SIZE: tl.constexpr`；带 Triton kernel 的文件不要加这个 future import，`BLOCK_SIZE` 通过关键字传入。
9. **`BLOCK_SIZE` / `num_warps` 调优与 `torch.compile` 边界**：1024 元素/block 在 4 warp 下约每线程 8 元素，寄存器压力适中；盲目调大到 8192 可能 spill、occupancy 下降。`torch.compile`/Inductor 也能融合 elementwise 链，手写 Triton 的价值在精度策略、与相邻算子融合、可预测寄存器/occupancy；不要宣称一定比编译版快。
10. **边界用例设计**：`degenerate_zero` 元素数 1344 也不是 1024 的倍数，但输入全 0、正确输出也是 0，抓不住尾部漏写；必须用"非对齐 + 非零"的 `prime_size`（$N=100003$）。全 0 输入时 $\operatorname{SiLU}(0)=0.5$，乘 0 得 0；BF16 `1e3` 用例主要验证不溢出/不 NaN，写回误差由输出 dtype 决定（$10^6$ 附近 BF16 ulp 为 4096，写回 999424，相对误差 $5.76\times10^{-4}$）。

## 8. 延伸与关联

**关联题目**

- **`T4-02`（Row-wise Fused Softmax）**：从 elementwise 升级到行内归约；核心对比是 `mask + other` 的语义——本题 `other=0.0` 安全，T4-02 必须 `-inf`；同时引入"整行驻留寄存器"与长行 online softmax。
- **`T4-03`（RMSNorm + 残差融合）**：同样是一维/行级融合，但一次 kernel 输出两个张量（`out` 与 `h`），需要同时处理读 `x`、读 `residual`、写 `h`、写 `out` 四趟访存，以及真实维度 $D$ 非 2 次幂时的 mask 与均值分母。
- **`T4-04`（W4A16 在线解包 GEMV）**：把"逐元素"升级为"位运算解包 + 点积归约"；`BLOCK_K`、mask、`other`、`tl.sum` 在本节的语义都会再次出现，只是多了 nibble 与 group 索引。
- **`T1-01`（混合精度安全版 RMSNorm 与 SwiGLU）**：SwiGLU 的数学与"fp32 中间计算、原 dtype 输出"约定；`T1-01` 在 CPU 上练数学，本题在 GPU 上练执行模型。
- **`T3-03` / `T3-04`**：端侧量化与投机解码都在讲"memory-bound 下如何减少权重读取"；本题的 HBM 账本方法是后续所有 T4 题与量化题的基础。

**论文与文档推荐**

- Noam Shazeer, *GLU Variants Improve Transformer*（2020）——SwiGLU 的提出与实验。
- Hugo Touvron 等, *LLaMA: Open and Efficient Foundation Language Models*（2023）——LLaMA 采用 SwiGLU FFN 与 RMSNorm。
- Triton 官方文档与教程：`Vector Addition`（`program_id` + `arange` + mask 的基础范式）、`Fused Softmax`、`Matrix Multiplication`，以及 `tl.load` / `tl.store` / `tl.sigmoid` / `tl.constexpr` 的 API 说明。
- vLLM 的 `SiluAndMul` 自定义算子实现与 TensorRT-LLM 的 gated activation 插件文档——了解真实融合激活如何处理 bias、残差、布局与 dtype。
- PyTorch 文档中 `torch.compile` / TorchInductor 对 elementwise 链的融合说明——理解"手写 Triton"与"编译器融合"的边界。

**下一题怎么学**

建议先不写 Triton，用纯 PyTorch 在 CPU 上复刻 `_masked_block_oracle` 的语义（cdiv 网格 + 每块 lane mask），手算 $N=100003$ 的 grid 与尾部长，确认"哪 675 个元素属于最后一块"；再打开空白 `starter.py` 手写 kernel，重点检查三处：`grid` 用 `cdiv`、load/store 都用 lane mask、load 后 `.to(tl.float32)`。写完后对照 `buggy_1` 与 `buggy_2`，思考"同样的尾部 0，如何通过读代码而不是猜来区分根因"。接着进入 `T4-02`，把 `other=0.0` 换成 `-inf` 并理解为什么。

## 9. 自测题

**Q1（数值核算）** `BLOCK_SIZE=1024`，元素总数 $N=100003$。求：（a）`triton.cdiv(N, BLOCK_SIZE)` 与 `N // BLOCK_SIZE` 分别是多少；（b）最后一个 program 的 `offsets` 区间是什么；（c）该 program 中有效 lane 数与越界 lane 数分别是多少；（d）`buggy_1` 与 `buggy_2` 各漏掉哪些元素，漏掉多少个。

**Q2（找错题）** 某 kernel 写成：

```python
pid = tl.program_id(0)
offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
mask = offsets < n_elements
aligned = (n_elements // BLOCK_SIZE) * BLOCK_SIZE
tl.store(out_ptr + offsets, activated, mask=offsets < aligned)
```

当 $N=2048$ 和 $N=100003$ 时，结果分别如何？为什么 $N=2048$ 能通过？如果输出用 `torch.empty_like` 初始化，现象会有什么变化？

**Q3（数值核算）** $B\cdot S\cdot D=8192\times4096$，FP16。求融合与原生两次 elementwise kernel 的 HBM 流量、H100（3.35 TB/s）理论耗时、节省的流量百分比与中间张量体积；并说明该算子的算术强度与瓶颈类型。

**Q4（设计/找错）** 若把 `tl.load(..., other=0.0)` 改成 `other=float("nan")`，本题的结果会受影响吗？如果把这个 kernel 扩展成"先对 block 内所有 `activated` 求 `tl.sum` 再写回一个标量"，`other` 应该取什么？为什么？结合 `T4-02` 的 `other=-inf` 说明一般原则。

**Q5（边界）** `degenerate_zero` 用例的元素数是 1344（不是 1024 的倍数），为什么它抓不住 `buggy_1`/`buggy_2`？如果要设计一个"元素数非对齐 + 输入全 0"的用例来暴露尾部的 NaN/未初始化问题，应该怎么改写输出初始化与输入构造？

<details>
<summary>参考答案（先自己做完再看）</summary>

**A1**：（a）`cdiv = ceil(100003/1024) = 98`，`floor = 97`。（b）最后一个 program 的 `offsets = 99328 + arange(0,1024) = [99328, 100352)`。（c）有效 lane 为 `99328..100002` 共 675 个；越界 lane 为 `100003..100351` 共 349 个。（d）`buggy_1`：store 掩码 `offsets < 99328`，第 97 个 program 的 675 个有效 lane 全部被掩掉，尾部 675 个元素未写；`buggy_2`：grid 只有 97 个 program（0..96），第 97 个 program 根本没启动，同样漏掉尾部 675 个元素。两者在黑盒输出上是同一段 675 个 0。

**A2**：$N=2048$ 时 `aligned = 2*1024 = 2048`，`offsets < aligned` 与 `offsets < n_elements` 完全等价，所有元素正常写回，结果与参考一致；$N=100003$ 时 `aligned=99328`，最后一块的 675 个有效元素被误掩，尾部保持 `zeros_like` 的 0。若输出用 `torch.empty_like` 初始化，未被写回的 675 个元素是未初始化内存，现象从"稳定为 0"变成"不确定的垃圾值（可能偶尔为 0、也可能是 NaN/Inf）"，更不稳定、更难复现；但测试与参考比对时仍会失败。`zeros_like` 让 bug 表现确定，便于调试。

**A3**：单张量 $= 8192\times4096\times2 = 67{,}108{,}864$ B ≈ 67.11 MB。融合：$3\times67.11 = 201.3$ MB，$201.3\text{ MB}/3.35\text{ TB/s}\approx60.1\ \mu\text{s}$；原生：$5\times67.11 = 335.5$ MB，$\approx100.2\ \mu\text{s}$；节省 134.2 MB（约 40%），约 40 μs；中间张量 67.11 MB。算术强度 $6\ \text{FLOP}/6\ \text{bytes}=1$ FLOP/byte，远低于 GPU 的 ridge point，故为纯 memory-bound。

**A4**：本题中 `other=nan` 不会影响**有效输出**：越界 lane 的 `activated` 是 NaN，但 `tl.store` 的 mask 排除了它们，不会被写出；有效 lane 的 `gate`、`up` 都是正常值，计算不受跨 lane 影响。不过 `other=nan` 没有任何好处，且若将来加归约或 mask 写错，NaN 会扩散，因此应使用安全的填充值。若扩展成"对 block 内 `activated` 求 `tl.sum` 再写回"，`other` 应取 0：对越界 lane，`activated` 应该是 0（因为 `tl.load` 的 `other` 让 `gate=up=0`，`activated=0`），这样 sum 不受越界 lane 影响；如果 `other=1.0` 则会在 sum 中引入额外贡献。更一般地，`other` 必须让越界 lane 对 reduction 的贡献等于单位元：sum 用 0，max 用 $-\infty$，min 用 $+\infty$，prod 用 1；没有 reduction 时只需保证不产生 NaN/异常且不影响被写出的 lane。`T4-02` 的 softmax 有 max 与 sum 两个归约，因此必须 `other=-inf`：$-\infty$ 是 max 的单位元，且 $e^{-\infty-m}=0$ 是 sum 的单位元。

**A5**：`degenerate_zero` 输入全 0，正确输出也是全 0（$\operatorname{SiLU}(0)\times0=0$），与 `zeros_like` 未写的 0 完全相同，因此数值比对通过，尾部 bug 不可见。要暴露"未初始化"问题，可把输出改成 `empty_like`（会得到不确定值，但测试不可复现），或保留 `zeros_like` 但把输入尾部构造为非零值；更可控的设计是使用"非对齐长度 + 尾部非零"的用例（如 `prime_size` 的 $N=100003$），让"应写而未写"的尾部和正确值明显不同。若想专门验证"未初始化/越界保护"，可以在 CPU 侧用哨兵值（sentinel）初始化输出缓冲区，再检查越界区域未被改写、有效区域全部被写入；GPU 侧则用 fill 一个特殊值（如 `-999`）代替 `zeros_like`，这样尾部 bug 会表现为 `-999` 而不是 0。

</details>
