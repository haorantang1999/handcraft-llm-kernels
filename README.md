# handcraft-llm-kernels

> 本地 **无 AI 手撕算子 + 静默 Bug 排错** 特训系统。
> 面向 VLM 多模态、大模型后训练与端侧推理加速岗位的 **白板编码 + 底层防伪追问** 双维训练。

[![python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/pytorch-2.x-ee4c2c)](https://pytorch.org/)
[![fastapi](https://img.shields.io/badge/fastapi-0.110%2B-009688)](https://fastapi.tiangolo.com/)
[![license](https://img.shields.io/badge/license-MIT-green)](#license)

---

## 1. 这是什么

一个完全运行在你本机的刷题、学习与核验平台，由四部分组成：

| 模块 | 作用 |
|---|---|
| **24 道核心母题** | T0 工程数据结构 / T1 VLM+Transformer / T2 后训练与采样 / T3 量化与加速 / T4 Triton 融合算子 |
| **四重门禁判题引擎** | AST 反作弊 → 形状与极端边界 → 数值精度与反向梯度 → 性能与显存账本，全部在独立子进程中执行 |
| **双端交互** | Web 零补全 Monaco 白板（模拟牛客/CoderPad）+ CLI 本地文件模式，数据写入本地 SQLite 并用 SM-2 调度复习 |
| **学习中心（`/learn`）** | 24 份手撕题教学讲义 + **LeetCode Hot 100（100 题，含题解/参考代码/在线练习）** + **VLM 面试题（83 题，含答题要点/追问）** + 5 篇专题讲义 + 答疑检索/笔记 |

每道题都包含 **官方参考实现**、**两份"能跑但静默出错"的 Bug 变体**、**覆盖极端边界的测试套件**、
以及通关后弹出的 **面试官底层防伪追问卡**。学习中心额外提供「先独立写 → 再看题解/讲义 → 追问自测 →
记笔记/检索答疑」的完整学习闭环（见 [§7 学习中心](#7-学习中心教学--题解--答疑--扩展题库)）。

---

## 2. 快速开始

### 界面预览

| 白板手撕（零补全 Monaco + 战前数学卡片） | 静默 Bug 排错（15 分钟倒计时 · 根因已隐藏） |
|---|---|
| ![白板手撕](docs/screenshots/whiteboard.png) | ![静默排错](docs/screenshots/bughunt.png) |

| 四重门禁全部通过 + 用例矩阵 | 面试官底层防伪追问卡 + 熟练度打卡 |
|---|---|
| ![四重门禁](docs/screenshots/four_gates_passed.png) | ![防伪追问](docs/screenshots/defense_modal.png) |

**学习中心（`/learn`）：**

| 手撕题教学讲义（KaTeX + 代码高亮 + 静默 Bug 复盘） | Hot 100 题解精讲（暴力 → 最优 + 面试追问） |
|---|---|
| ![学习中心 · 讲义](docs/screenshots/learn_kernel.png) | ![学习中心 · Hot 100](docs/screenshots/learn_explain.png) |

| Hot 100 在线练习（零补全编辑器 + 逐用例结果） | VLM 面试题（答题要点 + 遮住答案自测 + 追问） |
|---|---|
| ![学习中心 · 练习](docs/screenshots/learn_practice.png) | ![学习中心 · VLM](docs/screenshots/learn_vlm.png) |

| 答疑中心（597 条 Q&A + 本地知识库检索） | 我的提问 / 笔记（SQLite 持久化） |
|---|---|
| ![学习中心 · 答疑](docs/screenshots/learn_qa.png) | ![学习中心 · 笔记](docs/screenshots/learn_notes.png) |

```bash
# 一键：环境探测 → 全量题库自检 → 启动 http://localhost:8765
./run.sh

# Windows Git Bash
bash run.sh

# 常用变体
./run.sh --quick            # 跳过自检，直接启动（秒开）
./run.sh --port 9000        # 指定端口
./run.sh --no-browser       # 不自动打开浏览器
./run.sh --full-bench       # 自检时同时跑 Gate 4 Benchmark
```

启动后浏览器打开 `http://localhost:8765`。左侧按 Track 选择题目，右侧 Monaco 白板手写，
`Ctrl/Cmd + Enter` 提交四重门禁核验；顶栏点「📚 学习中心」进入 `/learn` 看讲义、题解、答疑与扩展题库。

### 手动安装（可选）

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # 无 GPU 时
# 有 NVIDIA GPU：pip install torch triton --index-url https://download.pytorch.org/whl/cu124

python tools/selfcheck.py --jobs 4   # 72 次真实判题的全量自检
python -m engine.server --port 8765  # 启动 Web 刷题台
```

### CLI 本地模式

```bash
hclk list                                    # 题库导航 + 通关状态 + 今日待复习
hclk start T1-03 --mode handcraft            # 拉取空白模板到 workspace/current/
hclk judge T1-03                             # 四重门禁核验并写入 SQLite
hclk start T1-03 --mode bughunt --variant 1  # 静默 Bug 排错模式
hclk judge T1-03 --mode bughunt --variant 1
hclk mock                                    # 生成 45 分钟大厂模拟套卷
hclk stats                                   # 统计 + SM-2 复习计划
hclk surrender T1-03                         # 放弃本题，查看参考实现与追问答案
hclk learn list --category hot100            # 学习中心：浏览 Hot 100 / VLM / 讲义
hclk learn show LC001                         # 看题解精讲 + 参考代码
hclk learn ask "GQA 的 KV Cache 怎么算"        # 本地知识库检索（答疑）
hclk verify T1-03                            # 单题资产自检（reference 必过 / buggy 必被抓）
hclk selfcheck --jobs 4                      # 全题库自检
```

未安装 entry point 时等价于 `python -m engine.cli ...`。

---

## 3. 目录结构

```text
handcraft-llm-kernels/
├── SPEC.md / curriculum_manifest.yaml     # 架构规范 + 24 题结构化注册表
├── pyproject.toml / requirements.txt      # 依赖与 hclk 入口
├── run.sh                                 # 一键启动（环境探测 → 自检 → Web）
├── .cursorignore / .vscode/               # 零 AI 隔离配置
├── data/progress.db                       # SQLite：提交历史 + SM-2 复习 + 学习进度/答疑笔记（自动初始化）
├── library/                               # 【学习题库】Hot 100 + VLM 面试题 + 专题讲义 + 答疑
│   ├── leetcode_hot100/                   # 100 题：meta/statement/explanation/solution/tests + _raw
│   ├── vlm/                               # 83 题：meta.yaml + answer.md（+ key_points/follow_ups）
│   ├── tutorials/                         # 5 篇专题讲义 + 14 天学习路线
│   ├── qa/general.yaml                    # 16 条通用答疑
│   ├── sources/                           # 来源 SOURCE.md 与许可证全文（MIT / GPL-3.0）
│   └── README.md                          # 来源、许可、重新生成说明
├── workspace/                             # 【用户唯一手写区】无任何参考答案
│   ├── current/                           # hclk start 生成的作答文件
│   └── mock/                              # hclk mock 生成的套卷作答文件
├── problems/<id>_<slug>/                  # 【题库资产区】24 × 6 文件
│   ├── meta.yaml                          # 公式 / 维度契约 / Roofline / 静默Bug根因 / 防伪追问
│   ├── starter.py                         # 空白模板（签名 + 维度注释 + NotImplementedError）
│   ├── reference.py                       # 工业级参考实现
│   ├── buggy_1.py / buggy_2.py            # 静默 Bug 变体（可运行、无语法错误）
│   ├── test_suite.py                      # 四类边界用例 + 独立 pytest
│   └── lecture.md                         # 教学讲义（学习中心）
├── engine/
│   ├── cli.py                             # hclk 命令行入口
│   ├── server.py                          # FastAPI (localhost:8765) + /api/learn/*
│   ├── db.py                              # SQLite 持久化 + SM-2 + learn_progress/qa_notes
│   ├── learn.py                           # 学习中心资产加载 / QA 聚合 / BM25 知识检索
│   ├── leet_runner.py / leet_worker.py    # Hot 100 本地练习运行器（子进程 + 特殊编码）
│   ├── ast_guard.py                       # Gate 1：AST 静态反作弊
│   ├── harness.py                         # Gate 2/3 探针协议（形状/精度/梯度）
│   ├── judge_runner.py                    # 子进程隔离判题调度 + 硬超时
│   ├── worker.py                          # 沙盒子进程（唯一 import 用户代码的地方）
│   ├── curriculum.py / envprobe.py        # 题库注册表 / 环境探测
│   ├── sanitize.py                        # 排错模式：剥离 buggy 文件中的根因说明
│   ├── wincompat.py                       # Windows WMI 卡死兜底（import torch 前）
│   ├── console.py                         # GBK 控制台编码安全
│   └── results.py                         # 结构化判题结果模板
├── tools/
│   ├── selfcheck.py                       # 阶段 2 全量自检（24 reference + 48 buggy）
│   ├── verify_problem.py                  # 单题资产自检
│   ├── audit_assets.py                    # 题库资产深度审计（契约/泄题/覆盖度）
│   ├── audit_learning.py                  # 学习中心资产审计（100 Hot100 + 83 VLM + 讲义）
│   ├── validate_hot100.py                 # Hot 100 参考解 100/100 验证
│   ├── build_hot100_library.py            # Hot 100 转换脚本（从 _raw 重建）
│   └── capture_ui.js                      # 无依赖 CDP 截图/UI 自动化驱动
└── web/
    ├── index.html / assets/               # 零构建单页前端（Monaco 白板）
    ├── learn.html / assets/learn.*        # 学习中心（教学/题解/答疑/练习）
    ├── vendor/monaco/                     # 离线内置 Monaco Editor 0.52.2
    ├── vendor/marked/                     # 离线内置 marked（Markdown 渲染）
    └── vendor/katex/                      # 离线内置 KaTeX（数学公式）
```

---

## 4. 四重门禁判题引擎

每次提交（Web / CLI）都会启动一个 **独立 Python 子进程**，带硬超时（CPU 题 15s / Triton 题 40s + 启动预算），
逐层执行：

| 门禁 | 内容 | 失败 verdict |
|---|---|---|
| **Gate 1 · AST 静态反作弊** | 解析 `ast`，拦截题目 `banned_calls`（如手写 GQA 禁止 `F.scaled_dot_product_attention`、手写 Top-K 禁止 `heapq/torch.topk`），支持 import 别名解析与全限定名展开 | `FORBIDDEN_API` |
| **Gate 2 · 形状与极端边界** | ≥4 组确定性用例：常规对齐形状 / 质数非 2 次幂 / 极端退化（S=1、全 0、±1e3 低精度）/ 非连续 `.transpose` 张量；严格比对输出结构、shape、dtype | `SHAPE_ERROR` / `RUNTIME_ERROR` |
| **Gate 3 · 数值与反向梯度** | 前向 `max_abs_diff / max_rel_diff` 精度对齐（支持 fp32/fp16/bf16 容差）；`requires_grad` 题强制 `loss=(out*grad_out).sum().backward()` 逐张量比对输入与参数梯度，捕获断梯度 / in-place 破坏计算图 / NaN | `NUMERICAL_FAIL` / `GRAD_FAIL` |
| **Gate 4 · 性能与显存账本** | 全部正确性通过后测中位耗时；GPU 下统计 `torch.cuda` 峰值显存，CPU 下用 `tracemalloc`；输出 impl vs ref 与 speedup | 仅报告（不影响 verdict） |

> 无 NVIDIA GPU 时：Track 0-3 全量开启（CPU FP32/BF16 回退），Track 4 标记
> `[需要 CUDA 环境]` 并返回 `SKIPPED_CUDA` —— **优雅跳过、不报错、不计失败**。

### 静默 Bug 铁律

`buggy_1.py` / `buggy_2.py` **禁止制造低级语法错误**：必须能正常 import、常规输入下无异常跑完前向，
只在特定边界 / 掩码 / 混合精度 / 梯度 / 量化位运算 / KV Cache 场景下静默出错。
它们同样要通过 Gate 1 静态扫描 —— 只能被行为测试抓住。自检要求 **48/48 全部被精准拦截**。

---

## 5. 三大训练模式

### 模式 A · 白板手撕（20~35 分钟）
加载 `starter.py`，Monaco 强制关闭 **所有** 自动补全、参数提示、内联建议、单词建议、Snippet、
悬停文档与快速修复；左侧"战前数学与维度卡片"只展示公式、shape、dtype、禁用 API —— 不给任何代码提示。

### 模式 B · 硅谷静默 Bug 排错（15 分钟）
随机/指定加载 `buggy_1.py`（无 RoPE / 广播错误 / fp16 溢出 / mask 写反 / 位运算优先级 …）或
`buggy_2.py`（dtype 未还原 / 只算单向损失 / 二次 merge / 残差分布错误 …），定位并修复后提交。

### 模式 C · 45 分钟大厂模拟考
一键组卷：`1 道 Track 0 工程数据结构题 + 1 道 T1/T2/T3/T4 核心算子题`，全程锁定参考答案与追问，
交卷后生成核验报告。

### 通关后：面试官底层防伪追问
四重门禁全绿后自动弹出 2~3 道高频追问（例：*"7B 模型 32 层、GQA 4 KV 头、FP16、8K 上下文的 KV Cache 占用多少 MB？"*），
展开标准核算公式，并选择 **生疏 / 一般 / 熟练** 写入 SQLite，触发 SM-2 间隔复习。

---

## 6. 题库总览（24 题）

### Track 0 · AI Infra 工程与高频数据结构
| ID | 题目 | 难度 | 关键考点 |
|---|---|---|---|
| T0-01 | O(1) LRU Cache（Prefix KV Block 驱逐器） | Medium | 双向链表 + 哈希表、O(1) 驱逐 |
| T0-02 | 手写最小堆 · 流式 Top-K | Medium | heapify/sift_down、tie-breaker 确定性 |
| T0-03 | 手写 BPE 训练与编码 | Medium | pair 频次/重叠窗口、merge 优先级 |
| T0-04 | Left-Padding 组批与 Position IDs | Easy | 自回归左填充、position_ids 构造 |

### Track 1 · VLM 多模态与 Transformer 核心架构
| ID | 题目 | 难度 | 关键考点 |
|---|---|---|---|
| T1-01 | RMSNorm + SwiGLU 前馈块 | Easy | fp32 统计量、silu 手写、dtype 还原 |
| T1-02 | 1D RoPE + 2D 动态分辨率视觉 RoPE | Medium | 坐标切分、GQA 头数不等、rotate_half |
| T1-03 | Causal GQA | Medium | repeat_interleave 分组、causal+padding mask、缩放因子 |
| T1-04 | KV Cache Prefill + 增量 Decode | Hard | RoPE 只施加一次、矩形对齐 mask、逐位等价 |
| T1-05 | ViT Patch Embedding + Pixel Shuffle | Medium | reshape/permute 顺序、空间拓扑 |
| T1-06 | Flamingo 式 tanh-Gated Cross-Attn | Medium | Q/KV 来源、视觉无 causal、alpha=0 恒等 |
| T1-07 | 对称 CLIP InfoNCE Loss | Easy | L2 norm、logit_scale clamp、双向交叉熵 |

### Track 2 · 大模型后训练与解码采样
| ID | 题目 | 难度 | 关键考点 |
|---|---|---|---|
| T2-01 | SFT Shift-Logits CE Loss | Medium | shift 错位、有效 token 分母、logsumexp |
| T2-02 | LoRA Linear + merge/unmerge | Medium | B=0 恒等、冻结基座、merge 幂等 |
| T2-03 | DPO 偏好损失 | Medium | logsigmoid、log_ratio 方向、ref detach |
| T2-04 | GRPO 组内优势 + KL | Hard | 组内归一化、std=0 安全、Schulman KL |
| T2-05 | Temperature + Top-K + Top-P 采样 | Medium | cumsum 右移掩码、scatter 回原词表 |

### Track 3 · 端侧量化与推理加速
| ID | 题目 | 难度 | 关键考点 |
|---|---|---|---|
| T3-01 | 分块 Online Softmax（FlashAttention 原型） | Hard | running max/sum、rescale、非整除尾块 |
| T3-02 | W8A8 Per-Channel / Per-Token 量化 | Medium | int32 累加、归约轴选择、SQNR |
| T3-03 | W4A16 Group-wise + uint8 双 Int4 打包 | Hard | 位运算优先级、zero-point round/clamp、符号扩展 |
| T3-04 | 投机采样拒绝/接受与残差重采样 | Hard | 无损采样、残差分布、Bonus Token |

### Track 4 · Triton 融合算子（需要 CUDA）
| ID | 题目 | 难度 | 关键考点 |
|---|---|---|---|
| T4-01 | 带掩码的融合 SwiGLU Kernel | Easy | `mask=offsets<n`、`triton.cdiv` |
| T4-02 | Row-wise Fused Softmax | Medium | 越界 `-inf` 填充、max 减法 |
| T4-03 | Add + RMSNorm 融合前向 | Medium | 真实 D 归一化、非 2 次幂 D |
| T4-04 | W4A16 在线解包反量化 GEMV | Hard | 高低 4 位奇偶、group 索引映射 |

---

## 7. 学习中心（教学 / 题解 / 答疑 / 扩展题库）

除白板刷题外，本项目提供一个独立的 **学习中心** 页面：`http://localhost:8765/learn`
（主白板顶栏点「📚 学习中心」进入）。它解决「没有答案/没有讲解可学」的问题：
**24 道手撕题的全套教学讲义 + LeetCode Hot 100 题解与练习 + 83 道 VLM 面试题 + 专题讲义 + 答疑检索/笔记**。

### 7.1 学习中心能做什么

| 模块 | 内容 | 交互 |
|---|---|---|
| **手撕算子 · 24 题** | 每题一份 `lecture.md` 教学讲义（学习目标 / 数学推导 / 维度推演 / 参考实现逐段精讲 / 静默 Bug 复盘 / 防伪追问 / 常见误区 / 自测题）+ 参考实现 + 两个 Bug 变体代码 + 防伪追问标准核算 | 在线看讲义（KaTeX 公式 + 代码高亮）、收藏/已学、跳回白板或静默排错 |
| **LeetCode Hot 100（100 题）** | 中文题面、示例、输入输出/ACM 契约、题解精讲（暴力→最优、关键步骤、边界、复杂度、面试追问）、Python/C++ 参考代码、测试用例、公司频率 | 题目 / 题解 / 参考代码 / **在线练习**（零补全 Monaco 编辑器，提交候选代码逐用例运行）/ 测试用例 |
| **VLM 多模态面试题（83 题）** | 72 道来自 `km1994/AIGC-Interview-Book` + 11 道来自 `QiZishi/Autumn-Recruitment-Tutorials-for-LLM`；含答题要点、参考答案、1~2 条面试追问、关联手撕题、来源/许可证 | 阅读 + **「遮住答案」自测** + 追问折叠 + 关联题跳转 |
| **专题讲义（5 篇）** | 算法手撕模板手册、CV 与多模态高频考点、大模型 LLM 高频考点、LLM & VLM & Agent 面试问题总结（完整版）、14 天学习路线 | 长文阅读（Markdown + KaTeX + 代码高亮） |
| **答疑中心** | 聚合 4 类 Q&A：VLM 面试题、手撕题防伪追问、Hot 100 题解追问、通用答疑；支持分类筛选与关键词搜索 | Q&A 卡片展开；**本地知识库检索**（BM25，非 LLM 生成，结果带原文跳转）；**我的提问/笔记**（SQLite 持久化，可编辑/标记已解决/删除） |

> **本地知识库检索**：对 24 份讲义、100 份 Hot 100 题解、83 份 VLM 答案、5 篇专题讲义与通用答疑做
> 中文 bigram + ASCII 词的 BM25 检索，返回片段与来源链接。它不做 AI 生成，适合「带着具体问题查资料」。
> 学习中心的「已学习/收藏/浏览」与 24 题的 SM-2 复习是两套机制：SM-2 仍只覆盖手撕题。
>
> 讲义编写时逐题对照 `reference.py` / `buggy_*.py` / `test_suite.py` 做了实测复核；部分 `meta.yaml` 中的
> 早期估算口径与实测有出入（例如个别显存/吞吐/softmax 示例数字），讲义已在对应章节写出重算结果并标注
> 「核算纠偏」。如白板追问卡与讲义不一致，**以讲义与参考实现实测为准**（白板判题本身不依赖这些数字）。

### 7.2 学习数据与来源

导入资产位于 `library/`（详见 [`library/README.md`](library/README.md) 与 `library/sources/*/SOURCE.md`）：

| 资产 | 数量 | 来源仓库 | 许可证 |
|---|---|---|---|
| Hot 100 题目/题解/测试 | 100 | [Hubert-hwk/hot100-judge](https://github.com/Hubert-hwk/hot100-judge) `038c0b5` | MIT |
| VLM 面试题 | 72 | [km1994/AIGC-Interview-Book](https://github.com/km1994/AIGC-Interview-Book) `34966da` | GPL-3.0 |
| VLM 面试题 | 11 | [QiZishi/Autumn-Recruitment-Tutorials-for-LLM](https://github.com/QiZishi/Autumn-Recruitment-Tutorials-for-LLM) `8583d1f` | MIT |
| 专题讲义 | 3 | [Haotian14/Algorithm-Review-Handbook](https://github.com/Haotian14/Algorithm-Review-Handbook) `d96293c` | MIT |
| 专题讲义 | 2 | QiZishi（完整面试总结）+ 本项目 14 天学习路线 | MIT |
| 通用答疑 | 16 | 本项目原创 | MIT |
| 手撕题讲义 | 24 | 本项目原创（`problems/*/lecture.md`） | MIT |

每条资产都保留了 `source.repo/commit/path/license/url`；许可证全文在 `library/sources/`。
**版权归原作者所有，仅供本地个人学习**；GPL-3.0 部分（`library/vlm/` 的 km1994 内容）请遵守其相同方式共享要求。

### 7.3 CLI 学习入口

```bash
hclk learn list --category hot100 --search 动态规划   # 浏览/搜索题库（kernel/hot100/vlm/tutorials）
hclk learn show LC001                                 # 题面 + 题解 + 参考代码
hclk learn show T1-03                                 # 教学讲义 + 参考实现
hclk learn show VLM001                                # 面试题 + 答题要点 + 参考答案 + 追问
hclk learn qa --category kernel --search KV            # 答疑中心检索
hclk learn ask "GQA 的 KV Cache 怎么算"                 # 本地知识库检索
hclk learn notes                                      # 我的提问 / 笔记
```

### 7.4 运行器与安全

- Hot 100 练习：`POST /api/learn/run` → `engine/leet_runner.py` 把候选/参考代码写入 `.tmp/leet/<uuid>/`，
  通过一次性子进程 `python -m engine.leet_worker <payload.json>` 执行（硬超时 `timeout_sec + 10s`），
  支持 `list / tree / randomList / cycleList / intersectList / grid` 特殊编码、原地修改（`mutates`）、
  设计类 `ops` 题、多解比较（`unordered` / `unordered_deep`）、138 深拷贝检查与 240/207 等图/树语义校验。
- 学习中心的后端读取全部资产到内存并缓存；新增/修改 `library/` 后可重启服务或调用 `POST /api/learn/reload`。
- 白板/排错/模拟考的四重门禁与判题流程**完全不变**；学习中心只提供「学」与「练」。

---

## 8. 零 AI 隔离配置

| 层 | 文件 | 作用 |
|---|---|---|
| 编辑器（VSCode / Cursor） | `.vscode/settings.json` | 关闭 Copilot / Cursor Tab / Codeium / Tabnine / Continue / Supermaven；关闭 quickSuggestions、parameterHints、inlineSuggest、hover、lightbulb、AI 修复 |
| 索引与 AI 上下文 | `.cursorignore` | 屏蔽 `workspace/**` 与 `problems/**/reference.py`、`buggy_*.py` |
| Web 白板 | `web/assets/app.js` | Monaco 显式关闭补全/参数提示/单词建议/内联建议，仅保留语法高亮 |
| 判题隔离 | `engine/worker.py` | 用户代码只在一次性子进程中 import，硬超时 + 主进程零污染 |

---

## 9. 自检与测试

```bash
# 1) 手撕题库全量自检：24 道 reference 必须 PASSED + 48 个 buggy 必须被行为性拦截
python tools/selfcheck.py --jobs 4
# 产物: data/selfcheck_report.json

# 2) 单题资产自检
python tools/verify_problem.py T1-03 --no-bench

# 3) 全部 test_suite + 引擎/学习中心测试
python -m pytest problems tests -q

# 4) 学习中心资产深度审计 + Hot 100 参考解 100/100 验证
python tools/audit_learning.py --with-run
python tools/validate_hot100.py

# 5) 题库资产契约审计（含 24 份 lecture.md）
python tools/audit_assets.py
```

阶段 2 验收标准：

- ✅ `reference.py` × 24 → `PASSED`（无 GPU 时 Track 4 四题 `SKIPPED_CUDA`，T0-T3 20/20 PASSED）
- ✅ `buggy_1/2.py` × 48 → 100% `SHAPE_ERROR / NUMERICAL_FAIL / GRAD_FAIL` 行为性拦截
- ✅ 全部 `test_suite.py` pytest 全绿

> 本机实测结果见 [§11 阶段验收报告](#11-阶段验收报告)。

---

## 10. 数据库与 SM-2 复习

`data/progress.db`（启动时自动建表）：

- `attempts`：每次提交的 problem_id / mode / verdict / duration_sec / max_abs_diff / submitted_code / created_at
- `mastery`：白板与排错通关徽章、best_time_sec、SM-2 的 `efactor / interval_days / repetitions / next_review_at`
- `learn_progress`：学习中心「已学习 / 收藏 / 浏览计数 / 最近浏览时间」（kernel / hot100 / vlm / tutorials 共用）
- `qa_notes`：学习中心「我的提问 / 笔记」（question / note / resolved / item_id / category）

熟练度自评 → SM-2 quality：`生疏=2`（重置为 1 天）、`一般=4`、`熟练=5`；
EF' = EF + (0.1 − (5−q)(0.08 + (5−q)·0.02))，间隔按 1 → 6 → round(interval×EF) 递增。
Web 左侧导航的 🔁 即为"今日待复习"标记。

> 学习中心的「已学习/收藏」是轻量学习进度，**不参与 SM-2**；SM-2 仍只针对 24 道手撕题。
> 学习中心的「我的提问/笔记」保存在 `qa_notes`，重启服务后仍在；可通过 `hclk learn notes` 查看。

---

## 11. 阶段验收报告

> 由 `run.sh` / `python tools/selfcheck.py` 真实执行（每个 verdict 都是独立子进程跑完四重门禁的结果），
> 本地运行后会生成 `data/selfcheck_report.json`、`data/learning_audit.json`（报告为本地产物，未入库，避免提交本地路径/环境信息）。

本机实测环境：Windows 11 + Python 3.12.15 + PyTorch 2.15.0+cpu（无 CUDA → Track 4 按 SPEC 优雅跳过）。

| 验收项 | 结果 |
|---|---|
| manifest 题目数 | **24**（T0×4 / T1×7 / T2×5 / T3×4 / T4×4） |
| 题库文件完整性 | **24 × 6 = 144 个资产文件**，`tools/audit_assets.py` 深度审计 **24/24 通过** |
| 教学讲义 | **24/24** `lecture.md`（每份 5,279–7,791 中文字符；9 章节 / 手算例子 / 维度表 / Bug 复盘 / 自测题） |
| reference.py 四重门禁 | **24/24 `PASSED`**（其中 T0-T3 **20/20 PASSED**；T4 四题因无 CUDA 返回 `SKIPPED_CUDA`，Gate 1/合约/pytest 静态校验全部通过） |
| buggy_1/2 静默 Bug 拦截 | **40/40 行为性拦截**（`NUMERICAL_FAIL` / `SHAPE_ERROR` / `GRAD_FAIL`，0 个 RUNTIME_ERROR、0 个漏网） |
| Track 4 静态校验 | **8/8**（Gate 1 AST + 结构 + pytest；有 GPU 机器需复跑 Gate 2/3/4） |
| test_suite.py pytest | **24/24 全绿**（每套 6~10 个独立性质测试） |
| 引擎 / 学习中心单测 | `tests/` **38/38 全绿**（`test_engine.py` 20 + `test_learn.py` 18）；全库 `pytest problems tests` → **242 passed, 8 skipped** |
| LeetCode Hot 100 题库 | **100 题**，481 组 core 用例 + 478 组 ACM 用例；`tools/validate_hot100.py` → **reference 100/100 PASSED**；精讲 CJK ≥1,365、每篇 3–6 条面试追问 |
| VLM 多模态题库 | **83 题**（km1994 72 + QiZishi 11）；答案 ≥129 字符、`key_points` 3–4 条、`follow_ups` 2 条、逐题溯源；`tools/audit_learning.py` 通过 |
| 专题讲义 / 答疑 | 专题讲义 **5 篇**（含 14 天学习路线）；通用答疑 16 条；Q&A 聚合 **597 条**（VLM 83 / 手撕追问 65 / Hot 100 433 / 通用 16）；BM25 索引 2,267 个片段 |
| 学习中心资产审计 | `tools/audit_learning.py --with-run` → **ALL GREEN**（kernel 24 / hot100 100 / vlm 83 / tutorials 5 / qa 16 / run 100/100） |
| Web API 端到端 | 白板 47 项接口检查 + 学习中心 30+ 项（catalog/item/qa/ask/search/progress/notes/run）全部通过 |
| CLI 端到端 | `list / start / judge / mock / stats / surrender / verify / selfcheck` + `learn list/show/qa/ask/notes` 全部可用 |
| 全量自检耗时 | 手撕题自检 ≈ 1 分钟；Hot 100 100 题参考解验证 ≈ 2 秒 |

**关键结论：无 GPU 环境下 T0-T3 20/20 `PASSED`，48 个 buggy 变体 100% 被行为性拦截；Track 4 按规范优雅跳过；
学习中心 24 份讲义 + 100 道 Hot 100（100/100 参考解通过）+ 83 道 VLM 面试题 + 5 篇讲义全部就绪。**

---

## 12. CPU / GPU 自适应

| 环境 | Track 0-3 | Track 4 | Gate 4 |
|---|---|---|---|
| 无 CUDA | ✅ 全量（CPU fp32/bf16 回退） | `[需要 CUDA 环境]` → `SKIPPED_CUDA` | `tracemalloc` 峰值 + 中位耗时 |
| 有 CUDA | ✅ 全量 | ✅ Triton 真机执行 | `torch.cuda.Event` + `max_memory_allocated` |

---

## 13. FAQ

**Q: 为什么判题不是进程内直接 import？**
A: 用户代码可能有死循环、CUDA OOM、非法显存访问。`engine/judge_runner.py` 把每次提交写到
`.tmp/judge/<id>_<uuid>/candidate.py`，用 `python -m engine.worker` 启动一次性子进程并设置硬超时，
主服务/CLI 永远不会被提交代码拖垮。

**Q: 我没有 GPU，Track 4 会报错吗？**
A: 不会。判题引擎检测到 `requires_cuda` 且无 CUDA 时直接返回 `SKIPPED_CUDA`，
Web/CLI 都会显示"需要 CUDA 环境，已优雅跳过"，不计入失败。

**Q: 自检里 reference 与 reference 对比，会不会"自己和自己比"必然通过？**
A: 参考实现跑的是同一份 `test_suite` 探针（与候选完全同构），单题 PASS 只说明"探针可运行"。
真正证明题库质量的是 **48 个 buggy 变体必须被行为性拦截**（任何 buggy 只要漏网，自检即失败），
以及 `test_suite.py` 中不依赖候选的独立 pytest 性质测试。

**Q: 如何新增一道题？**
A: 在 `curriculum_manifest.yaml` 增加条目 → 按 `docs/PROBLEM_CONTRACT.md` 生成 6 个文件 →
`python tools/verify_problem.py <ID>` 直到 PASS → `python tools/selfcheck.py` 复跑。

**Q: 明明机器有 GPU，为什么系统显示 CPU 回退 / Track 4 被跳过？**
A: 系统探测的是 **当前 Python 解释器的 torch 是否带 CUDA**。若安装的是 CPU 版 wheel，
`torch.cuda.is_available()` 为 `False`，系统会按 SPEC 走 CPU 回退并跳过 Track 4（不报错）。
想启用 Track 4：`pip install torch triton --index-url https://download.pytorch.org/whl/cu124`（Windows 需 `triton-windows`），
然后重跑 `./run.sh`。

**Q: 判题启动很慢、`import torch` 要 100s+，甚至误报 TIMEOUT？**
A: 这是 Windows WMI 服务（`winmgmt`）卡死 + 杀软实时扫描造成的环境问题，不是题库问题。
本仓库已内置 `engine/wincompat.py`（在 import torch 前绕开 WMI 的 `platform.*` 查询）；
若仍遇到：管理员执行 `Restart-Service winmgmt -Force`，并把项目目录加入杀软排除项：
`Add-MpPreference -ExclusionPath "<repo>"`。

**Q: 端口 8765 被占用怎么办？**
A: `./run.sh --port 9000`，然后访问 `http://localhost:9000`。

**Q: 学习中心的 100 道 Hot 100 和 83 道 VLM 题是从哪来的？可以商用吗？**
A: 全部来自公开 GitHub 仓库，逐题保留了 `meta.yaml.source` 的 repo / commit / path / license / url：
Hot 100 数据/题解/测试来自 **Hubert-hwk/hot100-judge（MIT）**；VLM 面试题来自 **km1994/AIGC-Interview-Book（GPL-3.0，72 题）**
与 **QiZishi/Autumn-Recruitment-Tutorials-for-LLM（MIT，11 题）**；专题讲义来自 Haotian14（MIT）与 QiZishi（MIT）。
许可证全文在 `library/sources/`。**仅供本地个人学习，版权归原作者**；GPL-3.0 内容再分发需遵守相同方式共享要求。

**Q: 学习中心能代替白板手撕吗？**
A: 不能。学习中心负责「看懂 + 查漏 + 扩展题库」：讲义/题解/答案/答疑都在这里；白板/排错/模拟考负责「限时独立写 + 四重门禁」。
建议顺序：先独立写 → 卡住再看讲义/题解 → 通关后看追问 → 记笔记 → 隔天遮住答案重做。

**Q: Hot 100 的「提交练习」会像手撕题那样查 AST 禁用 API 吗？**
A: 不会。Hot 100 练习只跑 `tests.json` 的 core 用例，返回 PASSED / WRONG_ANSWER / RUNTIME_ERROR / TIMEOUT 与逐用例对比；
四重门禁（AST 反作弊、形状 dtype、梯度、性能）只用于 24 道手撕题。Hot 100 运行器同样在独立子进程中执行并有硬超时。

**Q: 「本地知识库检索」是 AI 自动回答吗？**
A: 不是。它是对 24 份讲义、100 份题解、83 份 VLM 答案、5 篇讲义与通用答疑做 BM25 关键词检索，
返回最相关的片段和原文链接；不会生成新内容，因此不会编造答案。需要提问/记录时用「我的笔记」。

---

## License

MIT
