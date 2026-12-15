# 题库资产生成契约（Problem Asset Contract）

> 本文件是 `problems/<id>_<slug>/` 下 6 个文件的**唯一权威生成规范**。
> 判题引擎、CLI、Web 白板全部依赖这里的字段与函数协议，任何偏离都会导致自检失败。

---

## 0. 你的角色与写入范围

- 你是题库作者：为分配给你的每道题生成 `meta.yaml` / `starter.py` / `reference.py` /
  `buggy_1.py` / `buggy_2.py` / `test_suite.py` 共 6 个文件。
- **只允许写你被分配的 `problems/<id>_<slug>/` 目录**。禁止修改 `engine/`、`tools/`、
  `docs/`、`curriculum_manifest.yaml`、`web/` 或他人的题目目录。
- 题目目录名必须严格等于 `<id>_<slug>`（来自 manifest，例如 `T1-03_causal_gqa_attention`）。
- 所有代码必须**真实可运行**，严禁 `TODO` / `pass` 占位 / 伪代码 / 未实现分支。

必读文件：
1. `SPEC.md` —— 系统总体规范（四重门禁、静默 Bug 铁律）。
2. `curriculum_manifest.yaml` —— 你负责题目的 `banned_calls` / `edge_cases` / `silent_bugs` /
   `defense_questions` / `requires_grad` 等**权威字段**。
3. `problems/T1-01_rmsnorm_and_swiglu/` —— 已通过全量自检的**黄金范例**，请逐文件模仿其结构、
   注释密度与测试写法。
4. `engine/harness.py` —— 判题探针框架（含有完整 docstring）。

---

## 1. 文件清单

```text
problems/<id>_<slug>/
├── meta.yaml        # 题目元数据 + 数学/维度/Roofline + 静默Bug根因 + 防伪追问标准答案
├── starter.py       # 白板空白模板：只有签名、维度注释、raise NotImplementedError
├── reference.py     # 工业级官方参考实现（禁止泄露给白板模式）
├── buggy_1.py       # 静默 Bug 变体 1（能跑、不报错、但语义错误）
├── buggy_2.py       # 静默 Bug 变体 2
└── test_suite.py    # 判题探针 CASE_SPECS + 独立 pytest 边界测试
```

**硬性约束**：`reference.py` / `buggy_*.py` 必须提供与 `starter.py` **完全相同的公开 API**
（相同类名 / 函数名 / 参数名 / 默认值 / 返回结构），判题引擎靠同一份 `test_suite` 驱动三者。

---

## 2. `meta.yaml` 规范

必须包含以下顶层字段（`engine/curriculum.py::validate_assets` 会检查）：

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` / `track` / `slug` / `title` | str | 必须与 manifest 完全一致 |
| `difficulty` | str | `Easy` / `Medium` / `Hard` |
| `time_limit_min` | int | 与 manifest 一致 |
| `requires_grad` / `requires_cuda` | bool | 与 manifest 一致 |
| `banned_calls` | list[str] | **逐字复制 manifest**，顺序不限，不得增删（可追加如 `F.layer_norm` 等明显等价 API） |
| `signature` | str | 与 manifest 一致 |
| `core_formula` | str（多行） | 考点核心数学公式，LaTeX 风格纯文本 |
| `io_contract` | mapping | `inputs` / `outputs` 列表，每项含 `name` / `shape` / `dtype` / 可选 `note` |
| `roofline` | str（多行） | Roofline 瓶颈说明：FLOPs、访存量、算术强度、Compute/Memory-bound 判断与一个具体数字例 |
| `edge_cases` | list[str] | 与 manifest 一致（可补充），每条必须被 test_suite 覆盖 |
| `silent_bugs` | list[dict] | **恰好 2 项**，分别对应 `buggy_1.py` / `buggy_2.py` |
| `defense_qa` | list[dict] | ≥2 项面试官防伪追问 + 标准核算答案 |

`silent_bugs` 每项结构：

```yaml
silent_bugs:
  - variant: 1
    file: buggy_1.py
    title: "一句话根因标题"
    root_cause: |
      具体到"哪一行、哪个操作、为什么错"的根因分析。
    symptom: "观测到的错误现象（不报错！）"
    detection: "哪类用例、哪一重门禁能拦住它"
  - variant: 2
    ...
```

`defense_qa` 每项结构：

```yaml
defense_qa:
  - question: "面试官会怎么追问？"
    answer: |
      标准回答（讲清原理与工程取舍）。
    calculation: |
      必须给出可核对的数字核算过程（例如 KV Cache 显存 = 2 × layers × H_kv × d_head × S × bytes）。
```

`io_contract` 示例：

```yaml
io_contract:
  inputs:
    - name: x
      shape: "[B, S, D]"
      dtype: "float32 / float16 / bfloat16"
      note: "非连续输入必须支持"
  outputs:
    - name: y
      shape: "[B, S, D]，dtype 与输入严格一致"
      dtype: "同输入"
```

> 白板前端会把 `core_formula` + `io_contract` 渲染成"战前数学与维度卡片"（不含任何代码），
> 把 `defense_qa` 渲染成通关后的追问卡，把 `silent_bugs[].root_cause` 渲染成排错模式的答案。
> 因此内容必须**面向人**、可读、可核对。

---

## 3. `starter.py` 规范

- 只保留 import、函数/类签名、类型注解、维度契约 docstring、`raise NotImplementedError("...")`。
- **不得**出现任何实现提示（变量名如 `inv_rms`、注释如 "先转 float32" 都算泄题）。
- 不得出现 `banned_calls` 里的任何 API。
- docstring 必须写清：输入 shape/dtype、输出 shape/dtype、归一化轴/广播关系、禁止使用的 API。

---

## 4. `reference.py` 规范

- 工业级正确性：数值稳定（float32 统计量、logsumexp、eps 防除零、clamp 等）、支持混合精度、
  支持非连续输入、返回 dtype/shape 契约严格正确。
- 允许使用 `torch` / `torch.nn` 基础算子，**严禁**使用该题 `banned_calls` 中的高层融合 API
  （参考实现同样受 Gate 1 约束，自检会扫描）。
- 结构清晰、中文注释解释关键设计（为什么这样做而不是那样）。
- 必须能在 CPU 上运行（T4 除外）；`requires_grad: true` 的题必须梯度可回传。
- 单次前向 + 单次反向的耗时必须远小于 15s 预算（测试用例请用小 shape）。

### 4.1 混合精度铁律

- 涉及归约（平方和、方差、softmax、logsumexp、交叉熵）的题：**统计量在 float32 中累加**，
  计算完成后 `cast` 回输入 dtype。
- 输出 dtype 必须与契约一致（通常是输入 dtype）；**判题引擎会严格比对 dtype**，
  dtype 不一致直接 Gate 2 `SHAPE_ERROR`。
- CPU 上 `torch.float16` 的算子支持有限，写测试用例前先用 venv python 验证；
  如需在 CPU 上测 fp16，避免使用 `torch.finfo` 之外的自动混合。

---

## 5. `buggy_*.py` 规范（静默 Bug 铁律）

这是本项目的灵魂。变体必须：

1. **可以正常 import、可以无异常跑完前向传播**（常规输入下不 crash、不报 SyntaxError / NameError /
   RuntimeError）。
2. **只在特定边界/掩码/混合精度/梯度/量化/缓存场景下静默出错**（结果错误、NaN、梯度断裂、
   dtype 错误、越界读垃圾值等）。
3. **必须通过 Gate 1 AST 静态扫描**：`buggy_*.py` 里同样不能出现 `banned_calls` 中的 API ——
   它必须"看起来像一份正确的提交"，只能靠行为测试抓住。
4. 只制造 **1 个** 明确根因的缺陷（不要叠加多个 bug），且与 `meta.yaml.silent_bugs[i]` 一一对应。
5. 公共 API、类名、参数名、参数结构必须与 reference 一致（`test_suite` 会用同一套探针驱动）。
6. 缺陷必须能被 `test_suite.CASE_SPECS` 中至少一个用例**确定性地**抓到（不允许概率性/随机失败）。
7. 常规 `normal` 用例下**允许**通过（这正是静默 Bug 的可怕之处），但至少一个 `prime` /
   `degenerate` / `noncontiguous` 用例必须失败。

绝对禁止的"低级 bug"：语法错误、拼写错误、未定义变量、import 错误、形状对不上导致必然 crash、
把 `torch` 写成 `torch2` —— 这类 bug 会被判题引擎判为 `RUNTIME_ERROR`，**自检直接失败**。

可选根因方向（以 manifest 的 `silent_bugs` 为准）：广播维度静默扩张、causal mask 顺序/填充值错误、
fp16 未 fp32 累加、KV Cache 拼接轴 / RoPE 位置偏移、量化 zero-point 未 round/clamp、int4 位移符号扩展、
Triton mask 缺失、tie-breaker 缺失、dtype 未还原、softmax 归一化遗漏、重复 merge 未幂等保护等。

---

## 6. `test_suite.py` 协议（最重要）

判题引擎通过以下 **declarative 协议**驱动你的题目。完整定义见 `engine/harness.py` 顶部 docstring。

### 6.1 必须导出的符号

```python
PROBLEM_ID = "T1-03"                     # 必须与题目 id 一致

CASE_SPECS = [                            # ≥4 个用例，四个 kind 必须齐全
    CaseSpec(name="normal_aligned", kind="normal", seed=...,
             rtol=1e-4, atol=1e-5, requires_grad=True, note="覆盖哪条 edge_case"),
    CaseSpec(name="prime_shape", kind="prime", ...),
    CaseSpec(name="degenerate_extreme", kind="degenerate", ...),
    CaseSpec(name="noncontiguous_view", kind="noncontiguous", ...),
    # 可以更多，例如第二个 degenerate（全 0 输入 / S=1 decode）
]

def make_inputs(case: CaseSpec) -> dict: ...   # 必须是 case.seed 的纯函数（确定性！）
def make_entry(impl, inputs: dict): ...        # 用候选模块构造待测对象
def forward(entry, inputs: dict): ...          # 执行算子，返回 output
```

可选导出：

```python
def compare(impl_out, ref_out, case) -> dict | None: ...      # 自定义前向比较
def post_check(candidate, reference, case, ctx) -> dict | None: ...  # 额外行为断言
```

### 6.2 四个 `kind` 的语义（Gate 2 硬性要求）

| kind | 用途 | 典型 shape |
|---|---|---|
| `normal` | 常规对齐形状 | `B=2, S=16, H=8, D=64` |
| `prime` | 质数/非 2 次幂边界 | `B=1, S=37, H=4, D=48` |
| `degenerate` | 极端退化：`S=1`、全 0、极大/极小值、全 `-inf` mask、空 batch | 视题目而定 |
| `noncontiguous` | 输入经过 `.transpose(1,2)` 后的非连续张量 | 必须 `assert not x.is_contiguous()` |

`requires_grad: true` 的题：至少一个用例 `requires_grad=True`（建议 `normal` + `noncontiguous`），
Gate 3 会执行反向比对梯度。

### 6.3 `make_inputs` 确定性（会被引擎严格校验）

引擎会调用 `make_inputs(case)` **两次**（候选侧 / 参考侧）并逐元素比对；不一致直接判题库资产错误。
因此：

- 所有随机数必须用 `engine.harness.rng(seed)` / `randn(shape, seed)` / `rand(shape, seed)`，
  **禁止**使用全局 `torch.randn(...)`（除非先 `torch.manual_seed`）。
- 需要梯度的输入张量在 `make_inputs` 内部 `detach().clone().requires_grad_(True)`（必须是叶子节点）。
- 输入的 shape/dtype 必须由 `case.name` 唯一决定（可用 `_CASE_CFG[case.name]` 字典）。
- 不要返回巨大的张量（单用例 < 4MB），保持判题速度。

### 6.4 `make_entry` 与确定性参数初始化

函数式题目：直接返回候选模块里的函数或一个命名空间：

```python
from types import SimpleNamespace
def make_entry(impl, inputs):
    return SimpleNamespace(fn=impl.apply_2d_rope)
```

`nn.Module` 类题目：**必须**用 `init_module(module, seed=inputs["seed"])` 初始化参数，
这样候选实现与参考实现拿到**逐位相同**的权重，梯度才可比：

```python
from engine.harness import init_module

def make_entry(impl, inputs):
    gqa = impl.CausalGQA(hidden_size=inputs["d"], num_q_heads=inputs["hq"],
                         num_kv_heads=inputs["hkv"], ...)
    if inputs["x"].dtype != torch.float32:
        gqa = gqa.to(dtype=inputs["x"].dtype)
    return init_module(gqa, seed=inputs["seed"])
```

- `init_module` 会保留"故意全 0"的参数（例如 LoRA 的 `lora_B`），不要手动再随机化这些参数。
- 需要特殊初始化语义的（例如 LoRA 的 step=0 恒等性、门控 alpha=0）请让模块 `__init__` 自己设置，
  `init_module` 不会覆盖全零参数；如果某参数必须为特定常数但非零，请在 `make_entry` 中显式
  `with torch.no_grad(): module.param.copy_(...)`（候选与参考会执行同样的赋值）。

### 6.5 `forward`

- 只做前向；不要在里面调用 `.backward()`（引擎负责反向）。
- 不要修改 `inputs` 里的张量（in-place 会破坏梯度比对）；如需原地语义，先 clone。
- 返回结构就是契约：Tensor / tuple / list / dict / 标量均可，引擎会递归比较
  **结构 + shape + dtype + 数值**。

### 6.6 `post_check`（可选，但推荐用于"输出相同但行为错误"的题）

某些语义无法从输出张量体现（例如"打包后的 uint8 体积必须恰好是原来的一半"、
"第二次 merge() 不得再次叠加"、"bonus token 数量"），用 `post_check` 补充：

```python
def post_check(candidate, reference, case, ctx):
    # ctx: inputs / entry / out / ref_inputs / ref_entry / ref_out
    if case.name != "pack_double_sparsity":
        return None
    weight = ctx["inputs"]["weight"]
    packed = ctx["out"][0]
    expected_bytes = weight.numel() // 2
    if packed.numel() != expected_bytes:
        return {"ok": False, "stage": "shape",
                "detail": f"packed size {packed.numel()} != expected {expected_bytes}"}
    return None
```

### 6.7 pytest 独立测试（强制）

`test_suite.py` 还必须是**能独立 `pytest` 运行**的自动化测试套件，覆盖 `meta.yaml.edge_cases`
的每一条。请为每条 edge_case 写至少一个 `test_*` 函数，断言**独立性质/精确期望值**，
而不是简单重复"候选 vs 参考"：

```python
from engine.harness import load_sibling, rng, run_case

def _reference():
    return load_sibling(__file__, "reference")

def test_softmax_rows_sum_to_one():
    ref = _reference()
    x = torch.randn((4, 37), generator=rng(7))
    out = ref.tiled_flash_attention_proto(...)
    torch.testing.assert_close(out.sum(-1), torch.ones(4), rtol=1e-5, atol=1e-6)

def test_reference_case_matrix_is_self_consistent():
    reference = _reference()
    for case in CASE_SPECS:
        outcome = run_case(reference, reference, sys.modules[__name__], case)
        assert outcome["ok"], f"{case.name}: {outcome['detail']}"
```

要求：`python -m pytest problems/<dir>/test_suite.py -q` 必须全绿（建议 5~9 个测试函数）。

---

## 7. 判题语义与验收标准

引擎会按顺序执行：

- **Gate 1**：AST 扫描触发 `banned_calls` → `FORBIDDEN_API`（reference/buggy/starter 都必须干净）。
- **Gate 2**：四类用例任意一个出现结构/shape/dtype 不一致或运行期异常
  → `SHAPE_ERROR` / `RUNTIME_ERROR`。
- **Gate 3**：前向数值超差 → `NUMERICAL_FAIL`；反向梯度断裂/超差 → `GRAD_FAIL`。
- **Gate 4**：全部通过后跑 1~5 次 benchmark，输出 impl/ref 中位耗时与峰值显存（CPU 上为 tracemalloc）。

### 你的验收命令

```bash
# 单题验收（约 5~15s，必须看到 [PASS]）
.venv/Scripts/python.exe tools/verify_problem.py <PROBLEM_ID> --no-bench

# 单题 pytest
.venv/Scripts/python.exe -m pytest problems/<dir>/test_suite.py -q
```

`tools/verify_problem.py` 会检查：

1. 6 个文件齐全 + meta.yaml schema；
2. **全部资产（含 buggy）通过 Gate 1 静态扫描**；
3. `test_suite` 合约（4 类用例、≥4 个、grad 题有梯度用例）；
4. `reference.py` → `PASSED`；
5. `buggy_1.py` / `buggy_2.py` → 必须 `SHAPE_ERROR` / `NUMERICAL_FAIL` / `GRAD_FAIL` 之一
   （绝不能是 RUNTIME_ERROR / FORBIDDEN_API / TIMEOUT）。

> 你的交付标准：**分配给你的每一道题都跑出 `[PASS] <ID> 自检 通过`**。未通过前不得结束。

---

## 8. 常见坑（务必自查）

1. **确定性**：`make_inputs` 用全局 RNG / `torch.rand` 不带 generator → 引擎判资产错误。
2. **dtype 严格**：候选返回 float32 而参考是 float16 → 直接 Gate 2 失败（这是特性，不是 bug）。
3. **参数初始化不一致**：忘了 `init_module`，候选与参考权重不同 → 假失败。
4. **叶子张量**：对非叶子张量 `requires_grad_` → 反向梯度拿不到；务必 `detach().clone().requires_grad_(True)`。
5. **修改输入**：在 forward 里 in-place 改输入张量 → 第二次调用（参考侧）输入已被污染。
6. **CPU fp16**：写低精度用例前先跑一遍确认算子支持；不支持就改用 bfloat16 或 fp32 + 极端值。
7. **性能预算**：单次判题所有用例 + 反向必须 < 15s（T4 40s）。测试张量别开太大（S≤64 足够）。
8. **buggy 太容易抓**：如果 buggy 在 `normal` 用例就失败，说明缺陷暴露过明显 —— 尽量让它只在
   特定边界/低精度/非连续/梯度条件下暴露，保持"静默"。
9. **buggy 抓不住**：如果 `verify_problem.py` 显示 buggy `PASSED`，说明 test_suite 缺少对应边界用例，
   回到 manifest 的 `silent_bugs` 描述补一个能命中的用例（不要改 buggy 去迁就测试）。
10. **`banned_calls` 的等价 API**：例如 GQA 禁止 `F.scaled_dot_product_attention` /
    `nn.MultiheadAttention`；你可以在 meta 中追加明显等价的 API（如 `torch.nn.functional.scaled_dot_product_attention`、
    `torch.matmul` 不算），但**不得删除 manifest 中已有的项**。
11. **非连续用例**：一定要先 `.transpose(...)` 再传给实现，并 `assert not x.is_contiguous()`；
    如果你的实现需要 contiguous，**参考实现要自己 `.contiguous()`**，否则参考侧也会失败。
12. **T4（Triton）**：本机可能没有 CUDA，判题会优雅返回 `SKIPPED_CUDA`；此时
    `verify_problem.py` 仍会检查 Gate 1 AST + 结构 + 语法，你必须保证 `reference.py` /
    `buggy_*.py` 语法正确、API 结构完整、Triton kernel 逻辑可被有 GPU 的机器直接验证
    （mask、cdiv、group 索引等细节按 manifest 的 silent_bugs 设计）。
