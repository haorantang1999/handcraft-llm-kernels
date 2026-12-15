# handcraft-llm-kernels — 本地无 AI 手撕算子与排错特训系统架构规范 (SPEC.md)

## 1. 项目定位与核心设计原则
本项目是一个运行在本地的 **VLM 多模态、大模型后训练与端侧推理加速** 专项手写代码核验与刷题平台，旨在帮助开发者在完全脱离 AI 自动补全的环境下，建立 PyTorch 张量维度推演、数值稳定性控制、量化位运算与 Triton 融合算子编写的肌肉记忆。

### 核心工程约束
1. **严格的物理隔离（Engine vs. Workspace）：**
   - `engine/`、`web/`、`problems/` 存放判题逻辑、参考答案（Reference）与前端界面。
   - `workspace/` 为用户唯一手写答题沙盒目录，必须通过编辑器配置文件强制关闭该目录下的所有 AI 补全与智能提示。
2. **子进程沙盒判题（Subprocess Isolation）：**
   - 用户提交的 PyTorch / Triton 代码严禁在主 Web 进程中直接 `import` 执行，必须通过独立 Python 子进程运行并设置硬超时（CPU 题 15s，Triton 编译题 40s），防止死循环、CUDA OOM 或非法内存访问击穿主服务。
3. **双端交互支持（Web 白板 + 本地 IDE 监听）：**
   - **Web 白板模式（模拟大厂牛客网 / CoderPad 面试）：** 浏览器内置无补全 Monaco Editor、倒计时器、题目数学卡片与一键判题。
   - **CLI 本地文件模式：** 支持终端命令行拉取题目至 `workspace/`，保存文件自动触发增量测试。
4. **CPU / GPU 自适应降级：**
   - 启动时自动探测 `torch.cuda.is_available()` 与 `triton` 环境。无 NVIDIA GPU 时，Track 0-3 全量开启（自动回退至 CPU FP32/BF16 执行），Track 4（Triton 算子）标记为 `[需要 CUDA 环境]` 并跳过执行而不报错；有 GPU 时开启全量 24 题及显存带宽/延迟 Benchmark。

---

## 2. 目录结构规范

~~~text
handcraft-llm-kernels/
├── SPEC.md                       # 系统架构规范
├── curriculum_manifest.yaml      # 24 道核心母题结构化注册表
├── pyproject.toml                # 依赖管理 (fastapi, uvicorn, torch, pyyaml, pytest, rich)
├── .vscode/
│   └── settings.json             # 针对 workspace/ 禁用 AI 插件与参数提示
├── .cursorignore                 # 屏蔽 workspace/ 与 problems/**/reference.py
├── data/
│   └── progress.db               # SQLite 本地刷题记录、错因统计与艾宾浩斯复习表 (自动初始化)
├── workspace/                    # 【用户纯手写区】按题目生成当前作答文件，无任何参考答案
│   └── current/
├── problems/                     # 【题库资产区】由 Agent 根据 curriculum_manifest.yaml 自动生成
│   └── <problem_id>/             # 例如 T1-03_causal_gqa_attention/
│       ├── meta.yaml             # 题目元数据、考点公式、防伪追问与参考回答
│       ├── starter.py            # 空白手撕模板（仅含函数签名、类型注解与维度契约 Docstring）
│       ├── reference.py          # 官方等价标准实现（严禁暴露给前端白板，除非用户主动放弃查看）
│       ├── buggy_1.py            # 硅谷模式：静默 Bug 变体 1（可运行但结果/梯度/掩码静默出错）
│       ├── buggy_2.py            # 硅谷模式：静默 Bug 变体 2
│       └── test_suite.py         # 维度构造器、极端边界用例与数值精度配置
├── engine/
│   ├── cli.py                    # 命令行入口 `hclk` (list, start, judge, mock, stats)
│   ├── server.py                 # FastAPI 后端服务 (localhost:8765)
│   ├── db.py                     # SQLite 状态持久化与间隔重复调度算法 (SM-2)
│   ├── ast_guard.py              # AST 静态语法树扫描器（拦截禁用高层调包 API）
│   └── judge_runner.py           # 独立子进程判题与 Benchmark 核心引擎
└── web/                          # 轻量级单页前端 (React+Vite 或 零构建 HTML+Monaco)
    └── ...
~~~

---

## 3. 四重门禁判题引擎规范 (`engine/judge_runner.py`)

每次用户点击“提交核验”或运行 `hclk judge`，子进程必须依次执行以下 4 道门禁，任何一道失败立即返回结构化诊断 JSON：

### Gate 1: AST 静态反作弊门禁 (`ast_guard.py`)
- 解析用户代码的 `ast.AST`。
- 检查 `meta.yaml` 中配置的 `banned_calls`（例如手写 GQA 时禁止调用 `F.scaled_dot_product_attention` 或 `nn.MultiheadAttention`；手写 Top-K 堆时禁止 `heapq.nlargest` 或 `torch.topk`；手写 RMSNorm 时禁止 `F.rms_norm`）。
- 命中禁用调用时直接判定 `VERDICT: FORBIDDEN_API`，并指出违规行号与调用名称。

### Gate 2: 张量形状与极端边界契约 (`Shape & Edge Cases`)
所有算子必须通过至少 4 组确定性随机种子输入的测试：
1. **常规对齐形状：** 如 `B=2, S=16, H=8, D=64`。
2. **质数/非 2 次幂边界形状：** 如 `B=1, S=37, H=4, D=48`（专门击穿写死维度或 Triton 未加边界 Mask 的实现）。
3. **极端退化边界：** 如 `S=1`（单步 Decode）、全 `0` 输入、极大极小值输入（测试 Softmax / Norm 是否出现 `NaN` 或 `Inf` 溢出）。
4. **非连续内存张量输入：** 传入经过 `.transpose(1, 2)` 后的**非连续（Non-contiguous）Tensor**，专门检验用户是否遗漏 `.contiguous()` 或错误混用 `.view()` 与 `.reshape()`。

### Gate 3: 数值精度对齐与反向传播校验 (`Numerical & Autograd`)
- **前向精度比对：** 使用 `torch.testing.assert_close(user_out, ref_out, rtol=..., atol=...)` 校验 FP32 与 BF16/FP16 精度。若不匹配，输出最大绝对误差 `max_abs_diff`、最大相对误差及首个出错元素的索引坐标。
- **反向梯度校验（当 `requires_grad: true` 时强制开启）：** 对输出施加随机权重求和 `loss = (out * grad_out).sum()` 并执行 `.backward()`，比对所有输入张量与可学习参数的 `.grad` 是否与 `reference.py` 一致，拦截断梯度、In-place 修改破坏计算图或梯度 `NaN` 问题。

### Gate 4: 性能与显存账本剖析 (`Telemetry & Benchmark`)
- 在全部正确性测试通过后运行耗时与峰值显存采集（GPU 下使用 `torch.cuda.Event` 或 `triton.testing.do_bench` 及 `max_memory_allocated`）。
- 输出用户实现 vs. 参考实现的平均耗时（ms）与峰值显存（MB）。

---

## 4. 三大训练模式交互规范

### 模式 A：白板手撕模式 (`Mode: Handcraft`)
- 加载 `starter.py`，启动题目设定的倒计时（通常 20-35 分钟）。
- **零提示编辑器配置：** Monaco Editor 必须显式配置：
  ~~~json
  {
    "quickSuggestions": false,
    "parameterHints": { "enabled": false },
    "suggestOnTriggerCharacters": false,
    "wordBasedSuggestions": "off",
    "inlineSuggest": { "enabled": false },
    "snippetSuggestions": "none"
  }
  ~~~
- 提供**“战前数学卡片”**折叠面板（仅展示数学公式与输入输出 Shape 定义，不展示任何代码），锻炼看公式写 Tensor 变换的能力。

### 模式 B：硅谷静默 Bug 排错模式 (`Mode: Silent-Bug Hunt`)
- 随机或指定加载该题的 `buggy_1.py` 或 `buggy_2.py`，限时 15 分钟。
- **静默 Bug 注入铁律：** 严禁制造低级语法报错（SyntaxError / NameError）。所有 `buggy_*.py` 在常规简单输入下**必须能不报错跑完前向传播**，但存在以下深层缺陷之一：
  1. 广播维度静默扩张（如 `[B, S]` 与 `[B, S, 1]` 误广播成 `[B, S, B, S]` 或跨 Batch 污染）。
  2. Causal Mask 顺序写反（先 Softmax 再 Mask，或用 `0` 填充而非 `-inf`，或 `triu`/`tril` 对角线偏移 `diagonal=1` 写错导致首 Token 全 `-inf` 产生 `NaN`）。
  3. 混合精度下未做 FP32 累加导致方差或指数上溢。
  4. KV Cache 拼接轴写错，或 Decode 阶段的 RoPE `position_ids` 从 `0` 重新算起而非从 `past_len` 偏移。
  5. 量化零点（Zero-point）未做 `round` 与 `clamp` 截断导致整数回绕翻转，或 Int4 位移解包符号扩展错误。
  6. Triton Kernel 中 `tl.load` / `tl.store` 遗漏 `mask=offsets < n_elements` 导致非对齐维度越界读取垃圾内存。

### 模式 C：大厂限时模拟核验 (`Mode: Mock Interview`)
- 一键生成 45 分钟套卷：`1 道 Track 0 工程数据结构题` + `1 道 Track 1/2/3/4 核心算子手撕或排错题`。
- 模拟期内锁定参考答案与提示按钮，交卷后生成核验报告（含耗时、编译失败次数、Shape 报错次数）。

### 通关后防伪追问 (`Post-Pass Defense Check`)
- 当用户代码通过全部 4 道门禁后，界面自动弹出 `meta.yaml` 中的 2-3 道**面试官高频底层追问**（例如：“请口算当前配置下每增加 1K 上下文，GQA 相比 MHA 节省多少 MB 的 KV Cache？”），用户作答自检后可展开标准核算公式与解析，并选择自身熟练度（生疏 / 一般 / 熟练）写入 SQLite 触发间隔复习计划。

---

## 5. SQLite 数据库表结构 (`data/progress.db`)

~~~sql
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    problem_id TEXT NOT NULL,
    mode TEXT NOT NULL,               -- 'handcraft' | 'bug_hunt_1' | 'bug_hunt_2' | 'mock'
    verdict TEXT NOT NULL,            -- 'PASSED' | 'FORBIDDEN_API' | 'SHAPE_ERROR' | 'NUMERICAL_FAIL' | 'GRAD_FAIL' | 'RUNTIME_ERROR' | 'TIMEOUT'
    duration_sec INTEGER NOT NULL,
    max_abs_diff REAL,
    error_summary TEXT,
    submitted_code TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS mastery (
    problem_id TEXT PRIMARY KEY,
    handcraft_passed INTEGER DEFAULT 0,
    bughunt_passed INTEGER DEFAULT 0,
    best_time_sec INTEGER,
    efactor REAL DEFAULT 2.5,         -- SM-2 记忆曲线因子
    interval_days INTEGER DEFAULT 0,
    next_review_at TIMESTAMP
);
~~~