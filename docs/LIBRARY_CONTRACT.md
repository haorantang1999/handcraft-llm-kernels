# 学习题库与教学模块契约（Library / Learn）

> 本文件定义「学习中心」的**数据资产格式**、**Hot 100 本地运行器 API**、**VLM 题库格式**、
> **专题讲义与答疑格式**。实现判题/前端时以本文件为准。

## 0. 总体布局

```text
library/
├── README.md                  # 来源、许可证、免责声明（lead 维护）
├── sources/
│   ├── hot100/SOURCE.md       # repo / commit / license / 抓取日期 / 转换说明
│   ├── vlm/SOURCE.md
│   ├── hot100/LICENSE-*.txt
│   └── vlm/LICENSE-*.txt
├── leetcode_hot100/
│   ├── README.md
│   ├── _raw/{problems,solutions,tests}.json   # 原始数据快照（MIT，用于复现）
│   └── <NNN>_<slug>/           # 100 个目录，例如 001_two-sum/
│       ├── meta.yaml
│       ├── statement.md
│       ├── explanation.md
│       ├── solution.py         # 参考实现（core 模式）
│       ├── solution_acm.py     # 参考实现（ACM 输入输出模式，可选展示）
│       ├── solution.cpp        # C++ 参考实现（可选展示）
│       ├── starter.py          # 空白模板（core 模式，含 TODO）
│       ├── starter_acm.py      # 空白模板（ACM 模式）
│       └── tests.json          # { core: [...], acm: [...] }
├── vlm/
│   ├── README.md
│   └── <NNN>_<slug>/           # 83 个目录
│       ├── meta.yaml
│       └── answer.md
├── tutorials/
│   └── <NNN>_<slug>/
│       ├── meta.yaml
│       └── content.md
└── qa/
    └── general.yaml            # 系统/学习路线/判题机制等通用答疑
```

学习中心统一把四类资产抽象为 **item**：

| category | 数量 | item id 形如 | 来源 |
|---|---|---|---|
| `kernel` | 24 | `T1-03` | `problems/<id>_<slug>/` + `lecture.md` |
| `hot100` | 100 | `LC001` … `LC300`（`LC` + LeetCode 题号 3 位补零） | `library/leetcode_hot100/` |
| `vlm` | 83 | `VLM001` … `VLM083` | `library/vlm/` |
| `tutorials` | ≥4 | `DOC001` … | `library/tutorials/` |

## 1. Hot 100 数据格式

原始数据来自 GitHub 仓库 **Hubert-hwk/hot100-judge**（MIT，commit `038c0b5dd5c8198017ad2c1f1450f94317542d13`，
已 clone 在 `.tmp/repos/Hubert-hwk__hot100-judge/`）。源文件：

- `public/data/problems.json`：100 题，含 `id/title/difficulty/topic/url/desc/acm/core/freq/explain`
- `public/data/solutions.json`：`{ "<id>": { "python3": {"core": "...", "acm": "..."}, "cpp": {...} } }`
- `public/data/tests.json`：`{ "<id>": { "acm": [{input,output}], "core": [{args,expected}] } }`

### 1.1 目录与 meta.yaml

目录名 `<NNN>_<slug>`，NNN 为题号 3 位补零，slug 为 LeetCode 英文 slug（源 `url` 最后一段）。
meta.yaml 字段：

```yaml
id: LC001                 # LC + 题号 3 位补零
number: 1                 # LeetCode 题号
slug: two-sum
title: 两数之和
difficulty: Easy          # 简单→Easy / 中等→Medium / 困难→Hard
topics: [数组, 哈希]       # 源 topic 按 "/" 拆分；也可补充
pattern: 哈希表            # 学习专题，见 §1.4
source:
  repo: Hubert-hwk/hot100-judge
  url: https://leetcode.cn/problems/two-sum/
  license: MIT
  commit: 038c0b5dd5c8198017ad2c1f1450f94317542d13
  data_path: public/data/problems.json#1
freq:
  rank: 14
  value: 305
  companies: [字节跳动, 美团, 腾讯, 阿里巴巴]
core:
  kind: function          # function | ops
  method: twoSum
  params: [{name: nums, type: "int[]"}, {name: target, type: int}]
  returns: "int[]"
  mutates: -1
compare: exact            # exact | unordered | unordered_deep | topo_order
summary: "一遍哈希表：边遍历边查补数，命中即返回。O(n)/O(n)。"
```

- `compare` 语义见 §2.3；默认 `exact`。
- `title`、`desc` 等中文来自源数据；`difficulty` 转英文枚举。
- `freq.companies` 取前 8 家即可（可保留全部，但 meta 不要过大）。
- `core` 字段尽量保留源 `core` 的关键信息（kind/method/params/returns/mutates/className）。

### 1.2 statement.md

自动生成，包含：

```markdown
# <题号>. <标题>

> 难度：Easy · 专题：哈希表 · Hot 100 出现频率：#14 · [LeetCode 原题](url)

## 题目描述
<源 desc，原文；可补充必要的边界说明，但不得改动题意>

## 示例
<从 acm.examples 与 core tests 中选 2~3 组，写成输入/输出代码块>

## 输入输出契约
- 核心代码模式：`def twoSum(nums, target) -> List[int]`
- 参数含义：
  | 参数 | 类型 | 说明 |
  ...
- 返回值/原地修改：...
- ACM 模式：<acm.input> / <acm.output>

## 数据范围
<若源数据有约束则写入；源数据没有则写“以原题为准”，不要编造具体上界>
```

### 1.3 explanation.md（教学精讲）

`explanation.md` 是学习中心的核心教学内容，**不能只有源 `explain` 一句话**。
按以下结构撰写（初版可由 ETL 生成，随后由 enrichment 代理逐题重写）：

```markdown
# <标题> · 题解精讲

## 一句话思路
...

## 从暴力到最优
...（为什么暴力不行、瓶颈在哪、如何一步步优化到参考解）

## 关键步骤（对照参考代码）
1. ...
2. ...

## 边界与易错点
- ...

## 复杂度分析
- 时间：O(...)，理由：...
- 空间：O(...)，理由：...

## 面试追问
- **问**：...
  **答**：...
- **问**：...
  **答**：...

## 关联题目与模板
- 关联：LCxxx / 模板：...
```

要求：每题 ≥ 600 中文字符；必须与 `solution.py` 一致；复杂度必须正确；至少 2 个追问；
必须覆盖至少 2 个边界/易错点。

### 1.4 pattern 专题（17 类，用于学习中心筛选）

建议映射（按题号/题意归入最贴切的一类；拿不准选主要考点）：

`哈希` / `双指针` / `滑动窗口` / `子串` / `普通数组` / `矩阵` / `链表` / `二叉树` /
`图论` / `回溯` / `二分查找` / `栈` / `堆` / `贪心` / `动态规划` / `多维动态规划` / `技巧`

### 1.5 tests.json

直接保留源数据每一题的 `{ "core": [...], "acm": [...] }`（core 4~6 组，acm 4~6 组）。
不要删改 expected（参考运行器会验证 reference 输出与 expected 完全一致；若发现源数据错误，
记录下来并在最终汇报中说明，不要私自修改 expected 来迁就参考实现）。

### 1.6 参考代码

- `solution.py` ← `solutions[id].python3.core`（只读参考实现；不要改算法；可加一行头部注释说明
  `ListNode/TreeNode/Node` 由评测环境提供）。
- `solution_acm.py` ← `solutions[id].python3.acm`；`solution.cpp` ← `solutions[id].cpp.core`。
- `starter.py` ← `problems[id].core.templates.python3`；`starter_acm.py` ← `problems[id].acm.template.python3`。
- `solution.py` 可能包含 `TreeNode` / `ListNode` / `Node`（138 随机链表）引用，运行器 prelude 提供这些类。
- 所有 100 个 `solution.py` 必须能被本地运行器 **100/100 通过**（见 §2）。

## 2. Hot 100 本地运行器（`engine/leet_runner.py` + `engine/leet_worker.py`）

### 2.1 对外 API

```python
# engine/leet_runner.py
def hot100_ids() -> list[str]: ...
def load_hot100_meta(problem_id: str) -> dict: ...
def run_hot100(
    problem_id: str,
    code: str | None = None,
    mode: str = "reference",       # "reference"（加载 solution.py）| "candidate"（运行 code）
    timeout_sec: float = 10.0,
) -> dict: ...
```

返回结构（前端/测试依赖；字段名不得更改）：

```json
{
  "problem_id": "LC001",
  "mode": "reference",
  "verdict": "PASSED",              // PASSED | WRONG_ANSWER | RUNTIME_ERROR | TIMEOUT | NOT_FOUND | ASSET_ERROR
  "passed": true,
  "total": 5,
  "passed_count": 5,
  "elapsed_ms": 12.3,
  "error_summary": null,
  "cases": [
    {
      "index": 0,
      "passed": true,
      "input": "nums=[2,7,11,15], target=9",
      "expected": "[0, 1]",
      "actual": "[0, 1]",
      "error": null
    }
  ]
}
```

- **用户代码严禁在 Web/CLI 主进程 import**；`candidate` 与 `reference` 都通过一次性子进程
  `python -m engine.leet_worker <payload.json>` 执行，父进程硬超时 `timeout_sec + 10s`。
- 临时文件写到 `.tmp/leet/<uuid>/`，结束即清理（支持 `keep` 调试开关）。
- 运行器不依赖 torch；import 要轻量（服务端启动快）。
- `NOT_FOUND`：未知 `problem_id`；`ASSET_ERROR`：题库缺文件 / tests 解析失败。
- `RUNTIME_ERROR` 默认包含 `error_summary` 第一行（如 `NameError: ...`）；`TIMEOUT` 给出超时秒数。
- 参考实现（`mode="reference"`）必须 100/100 PASSED；候选实现按 §2.2 规则判定。

### 2.2 worker 执行协议

1. 在子进程中构建 prelude（必须在候选代码之前）：

```python
from __future__ import annotations
import sys, json, math, heapq, bisect, itertools, functools, string, random, re, collections
from typing import *
from collections import *
from functools import *
from heapq import *
from bisect import *
from itertools import *
from math import *

class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right

class Node:  # 138 随机链表
    def __init__(self, val=0, next=None, random=None):
        self.val = val
        self.next = next
        self.random = random
```

2. 读取 `tests.json` 的 `core` 用例，按 `core.params` 类型把 JSON 参数转成 Python 对象：

| 类型 | 编码规则 |
|---|---|
| `int` / `long` / `double` / `bool` / `string` / `char` | 直接使用 JSON 值 |
| `int[]` / `long[]` / `string[]` | JSON 数组 |
| `int[][]` / `string[][]` | 嵌套 JSON 数组 |
| `grid` | `grid:["11110","..."]` → 每行字符串拆成字符列表；也兼容直接传二维数组 |
| `list` | `list:[1,2,3]` → 构造 `ListNode` 链，空为 `None`；`cycleList:[[3,2,0,-4],1]` → 构造带环链表（`1` 为环入口下标，`-1` 为无环） |
| `tree` | `tree:[3,9,20,null,null,15,7]` → 层序构造 `TreeNode`（`null` 为空）；`tree:[]` → `None` |
| `randomList` | `randomList:[[7,-1],[13,0],...]` → 每个元素 `[val, random_idx]`，`random_idx=-1` 表示 `None`；空为 `None` |
| `intersectList` | `intersectList:[[4,1,8,4,5],[5,0,1,8,4,5],2,3]` → 构造两条链表并让 A 从 skipA、B 从 skipB 起共享尾部；`intersectB:`（作为第二个参数）取 B 链头 |
| `void` + `mutates` | 调用后取第 `mutates` 个参数序列化作为 actual |

3. 调用：
   - `kind=function`：`getattr(module, core.method)(*args)`（PEP8 即 `fn(*args)`；若函数定义在
     `Solution` 类中则实例化后调用——源数据均为顶层函数，两者都兼容更好）。
   - `kind=ops`：`cls = getattr(module, core.className)`；`ops[0]` 为构造，`args[0]` 为构造参数；
     之后依次 `getattr(obj, ops[i])(*args[i])`，`None` 记为 `null`；`double` 返回按浮点比较。
4. 序列化返回值（与 expected 比较前）：
   - `tree` → `tree:[...]`（层序，`null` 占位，去掉末尾多余的 `null`）
   - `list` → `list:[...]`；`randomList` → `randomList:[[val, random_idx],...]`
   - `double` → 保留为 float（比较用 `abs(a-b) <= 1e-5 * max(1, abs(b))`）
   - 其余 → JSON 值
5. `void` + `mutates>=0`：actual 为被修改参数按参数类型序列化后的结果（如 114 为 `tree:[...]`，
   31/48/73/75/189/283 为数组/矩阵）。
6. 138 额外检查：返回的链表必须是**深拷贝**（输出节点不得与原输入节点有任何同一对象引用）；
   违反则判该用例失败（error = `deep-copy check failed: returned nodes reuse input nodes`）。
7. 候选代码的 stdout/stderr 必须被捕获，不能污染 worker 的 JSON 输出。
8. 每个用例独立计时；单个用例异常记为失败并继续后续用例；整体卡死由父进程超时杀进程。
9. 浮点比较：数值 expected/actual 任一为 float 时用相对容差 `1e-5`；整数严格相等。
10. 比较模式 `meta.compare`：
    - `exact`（默认）：深度严格相等（浮点按上条容差）。
    - `unordered`：最外层 list 视作无序多重集（内层顺序必须一致）。适用于 46/47/78/90/39/131/17/22/212/301/347 等。
    - `unordered_deep`：所有层级的 list 都视作无序多重集。适用于 15（三数之和）、49（字母异位词分组）。
    - `topo_order`：适用于 210/课程表 II，需校验输出是 0..n-1 的排列且满足先修约束（任何合法拓扑序都通过）。
    其他题目保持 `exact`；如发现某题存在多种合法输出但源 expected 只取一种，请在 meta 里选合适 compare，
    并保证 reference 仍通过。
11. 超时/异常：
    - 候选 import/执行失败 → `RUNTIME_ERROR`，`cases[i].error` 含异常行；
    - 父进程超时 → `TIMEOUT`；
    - `passed=true` 当且仅当全部 core 用例通过；`verdict=PASSED`。

### 2.3 验证脚本

`tools/validate_hot100.py`：

- 检查 100 个目录、meta 字段、必需文件；
- 用 `run_hot100(id, mode="reference")` 验证全部 100 题 reference 通过（100/100 PASSED）；
- 验证失败时打印题号、失败用例、期望/实际，exit 1；
- 输出汇总：`hot100 reference: 100/100 PASSED`。

## 3. VLM 题库格式

### 3.1 来源

1. **km1994/AIGC-Interview-Book**（GPL-3.0，commit `34966dae0672c56ac6a4486dc32251b164decc8d`）
   的 `26_Multimodal/readme.md`：72 道 `###` 级 Q&A（正文为答案）。
2. **QiZishi/Autumn-Recruitment-Tutorials-for-LLM**（MIT，commit `8583d1f8fee9e5cd7403faee9e58ee21f163b62c`）
   的 `tutorials/extra_doc/LLM & VLM & Agent 面试问题总结.md` 中 `## §2 VLM 八股` 下的 11 道
   `### 2.x` Q&A。
3. 可选：Haotian14/Algorithm-Review-Handbook（MIT）`docs/06-cv-multimodal.md` 中的 Q&A 可并入专题讲义，
   不强制拆成 VLM item。

合计 83 题。题目按上面顺序编号 `VLM001`–`VLM083`（km1994 72 题在前，QiZishi 11 题在后）。

### 3.2 目录与 meta.yaml

目录：`library/vlm/<NNN>_<ascii_slug>/`（NNN 三位补零；slug 用题目关键词的英文/拼音，ASCII 小写连字符）。

```yaml
id: VLM001
slug: multimodal-vs-llm-architecture
title: "多模态模型和纯文本 LLM，架构上差在哪？"   # 去掉 "1.1 " 编号，保留问号
category: "基础概念"        # 见 §3.3
section: "一、多模态的基本盘"
difficulty: Easy            # Easy / Medium / Hard，根据题目难度合理分配
tags: [架构, 编码器, 映射器, LLM]
source:
  repo: km1994/AIGC-Interview-Book
  path: 26_Multimodal/readme.md
  license: GPL-3.0
  commit: 34966dae0672c56ac6a4486dc32251b164decc8d
  url: https://github.com/km1994/AIGC-Interview-Book/blob/main/26_Multimodal/readme.md
key_points:                 # 3~4 条答题要点（从答案提炼，短句）
  - "..."
  - "..."
follow_ups:                 # 1~2 条追问 + 答案（由你撰写，忠实于答案内容，可延伸到工程实践）
  - question: "..."
    answer: "..."
related_items: [T1-03, T1-06]   # 可选，关联的手撕题 ID（本题库 T0-T4）；没有就写 []
```

`answer.md`：只放答案正文（源文本，去掉 `###` 标题行），保留段落；可做最小清理（去多余空行、
把 `**问**/**答**` 保留原样、保留代码块）。不要改写成与原文相悖的内容。若源答案含 `<details>` 等 HTML，
保留原样即可。题目本身的问句放在 meta.title，不要把标题重复放进 answer.md。

### 3.3 category 取值（用于筛选）

- `基础概念`（一、多模态的基本盘）
- `视觉编码器`（二、编码器）
- `映射器与对齐`（三、映射器）
- `生成与扩散`（四、生成器）
- `基石模型`（五、基石模型）
- `模型拆解`（六、系列模型拆解）
- `原生架构与落地`（七、原生架构与落地）
- `综合面试`（QiZishi §2 VLM 八股）

### 3.4 质量要求

- 83 题全部有 `meta.yaml` + `answer.md`，答案非空且 ≥120 字符。
- `key_points` 3~4 条、`follow_ups` 1~2 条，答案与源答案一致，不编造事实；不确定的数字不要写。
- 溯源信息（repo/path/license/commit/url）逐题保留。
- 许可证文件放进 `library/sources/vlm/`：
  - `LICENSE-km1994-AIGC-Interview-Book-GPL-3.0.txt`
  - `LICENSE-QiZishi-Autumn-Recruitment-Tutorials-for-LLM-MIT.txt`
  - `LICENSE-Haotian14-Algorithm-Review-Handbook-MIT.txt`
- `library/sources/vlm/SOURCE.md` 写明：仓库、commit、抓取日期、使用范围、GPL/MIT 归属声明。

## 4. 专题讲义（library/tutorials）

来自 MIT 许可仓库，原样保留正文并在开头加来源说明：

| id | 目录 | 来源 | 内容 |
|---|---|---|---|
| DOC001 | `001_algo_templates` | Haotian14 `docs/08-coding-leetcode.md` | 算法手撕模板手册 |
| DOC002 | `002_cv_multimodal` | Haotian14 `docs/06-cv-multimodal.md` | CV 与多模态高频考点 |
| DOC003 | `003_llm_basics` | Haotian14 `docs/04-llm.md` | 大模型 LLM 高频考点 |
| DOC004 | `004_llm_vlm_agent_qa` | QiZishi `tutorials/extra_doc/LLM & VLM & Agent 面试问题总结.md` | LLM/VLM/Agent 面试问题总结（完整版） |
| DOC005 | `005_learning_path` | 本项目原创（lead） | 14 天学习路线（手撕题 + Hot 100 + VLM + 专题讲义） |

`meta.yaml` 格式：

```yaml
id: DOC001
slug: algo-templates
title: 算法手撕模板手册
category: 算法模板            # 算法模板 | 多模态 | 大模型 | 综合面试 | 学习路线
description: 一句话说明这份讲义讲什么、适合什么时候读
order: 1
reading_min: 30
source:
  repo: Haotian14/Algorithm-Review-Handbook
  path: docs/08-coding-leetcode.md
  license: MIT
  commit: d96293cccfa40cf5bb3abf8f71bd6fbe94f2efcb
  url: https://github.com/Haotian14/Algorithm-Review-Handbook
```

`content.md`：正文（可在最前加 2~3 行来源引用 blockquote），保持原 markdown 内容。

## 5. 通用答疑（library/qa/general.yaml）

```yaml
- id: QA-GEN-001
  category: 使用指南          # 使用指南 | 学习方法 | 判题机制 | 面试策略
  question: "学习中心怎么用？先看题解还是先自己写？"
  answer: |
    ...
  tags: [学习中心, 学习方法]
  related: []                  # 可选：关联 item id
```

写 12~16 条，覆盖：学习中心用法、24 题学习顺序、四重门禁机制、静默排错模式、
SM-2 复习、无 GPU 时 Track 4、Hot 100 刷题策略、VLM 面试准备、知识库检索与笔记、
模拟考、如何判断掌握、为什么白板关 AI、常见报错（TIMEOUT / FORBIDDEN_API / SHAPE_ERROR）等。
内容必须与本仓库真实行为一致。

## 6. 许可证与归属（重要）

- `library/` 下的第三方内容按来源许可证分发：Hot 100 数据与题解为 **MIT**；
  VLM Q&A 中 km1994 部分为 **GPL-3.0**，QiZishi 部分为 **MIT**；讲义为 **MIT**。
- 每条 item 的 `meta.yaml.source` 必须保留 repo / commit / path / license / url。
- 许可证全文放在 `library/sources/`；`library/README.md` 写清归属与用途（仅供本地个人学习）。
- 不要删除或改写源内容中的版权/出处声明；不要声称这些内容是本项目原创。

## 7. 写入范围（并行代理请严格遵守）

| 负责方 | 允许写 |
|---|---|
| Hot 100 ETL 代理 | `library/leetcode_hot100/**`, `library/sources/hot100/**`, `engine/leet_runner.py`, `engine/leet_worker.py`, `tools/build_hot100_library.py`, `tools/validate_hot100.py` |
| VLM 题库代理 | `library/vlm/**`, `library/tutorials/**`, `library/qa/**`, `library/sources/vlm/**` |
| 讲义代理 | 各自题目的 `problems/<id>_<slug>/lecture.md` |
| 精讲 enrichment 代理 | 各自题目目录的 `explanation.md`（仅此文件） |
| lead | `engine/learn*.py`, `engine/db.py`, `engine/server.py`, `web/**`, `library/README.md`, `docs/**`, `README.md`, `tools/audit_assets.py`, `tests/**` |

禁止修改 `curriculum_manifest.yaml`、题目 JSON/参考解等源数据（除生成目录外）。
